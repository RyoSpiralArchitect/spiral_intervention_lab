from collections import Counter
from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
import torch

from SpiralInterventionLab.tests.test_first_object_window import RosterCodec
from scripts import audit_natural_write_timing as audit
from scripts import run_natural_write_timing as study


def test_new_combinations_and_counterbalanced_paths():
    cases = study.cohort()
    _, counts = study.prior_inputs(cases)
    assert counts["source"] >= 433 and counts["prompt_sha256"] >= 433
    expected = product((0, 1), (False, True), ("send", "give"), study.nouns.NOUNS)
    assert Counter((c["block"], c["swapped"], c["frames_evaluation_only"][0][1], c["second_noun"])
                   for c in cases) == Counter(expected)
    assert Counter(case["timing_order"][0] for case in cases) == {"early": 12, "late": 12}
    for case in cases:
        assert study.cross.task_from(case).case.source.startswith(f"In order to {case['purpose']} ")
        assert "prefix" not in case and "prefix_ids" not in case
        assert set(case["timing_order"]) == set(study.TIMINGS)
    previous = json.loads((study.ROOT / "results/first_object_nouns_20261216/manifest.json").read_bytes())
    with pytest.raises(ValueError, match="repeated source"):
        study.prior_inputs([previous["cases"][0]])


def test_disk_gate_prevents_model_load(tmp_path, monkeypatch):
    monkeypatch.setattr(study.shutil, "disk_usage", lambda _: SimpleNamespace(free=20 * 2**30 - 1))
    with pytest.raises(ValueError, match="before load"):
        study.preflight(tmp_path, {"preflight_free_gib": 20})


def test_unchanged_one_step_winner_cannot_change_suffix():
    base = {"first_token_id": 279, "continuation_token_ids": [279, 9, 6]}
    study.check_one_step(base, deepcopy(base))
    with pytest.raises(ValueError, match="greedy suffix"):
        study.check_one_step(base, dict(base, continuation_token_ids=[279, 93, 6]))


@pytest.mark.skipif("SIL_AUDIT_TOKENIZER_JSON" not in os.environ, reason="optional local tokenizer")
def test_triplets_on_offline_tokenizer():
    plan = study.manifest(Path(os.environ["SIL_AUDIT_TOKENIZER_JSON"]))
    assert len(plan["input_check"]["prompt_positions_no_bos"]) == 8
    assert len(set(plan["input_check"]["noun_ids"].values())) == 3
    assert plan["preflight_free_gib"] == 20 and plan["disk_floor_gib"] == 10
    assert plan["forward_caps_per_timing"] == study.bench.Meter.FORWARD_CAPS


class FixtureCodec(RosterCodec):
    def __init__(self, prompt):
        super().__init__()
        left, right = prompt.split("send the ticket", 1)
        self.pieces.update({7: left + "send", 8: " ticket" + right, 9: " a ticket before supper, with Felix",
                            study.TAKING: " taking", 91: "'s badge", 92: " badge to Stefan",
                            93: " ticket to Boris before supper, with Felix", 94: " has a ticket"})
        self.ids[prompt] = [7, 279, 8]


class FixtureTokenizer:
    def __init__(self, codec):
        self.codec = codec

    def encode(self, prompt, **kwargs):
        where = len(self.codec.pieces[7])
        return SimpleNamespace(ids=self.codec.ids[prompt], offsets=[(0, where), (where, where + 4),
                                                                   (where + 4, len(prompt))])

    def decode(self, tokens, **kwargs):
        return self.codec.decode(tokens)

    def get_vocab_size(self):
        return 4800


PLAN = {"seed": 0, "search_limit": 40, "max_generated_tokens": 64,
        "operation": {"relative_write_cap": 0.12, "cast_tolerance": 0.002},
        "forward_caps_per_timing": study.bench.Meter.FORWARD_CAPS}


@torch.no_grad()
def tiny_path(timing, tmp_path, monkeypatch, *, missed=False, article=False):
    tl = pytest.importorskip("transformer_lens")
    case = study.cohort()[0]
    task = study.bench.SurfaceV2Env(study.cross.task_from(case).case)
    prompt = task.reset(0)
    codec = FixtureCodec(prompt)
    raw = [codec.ids[" Yusuf"][0], 5, codec.ids[" Boris"][0], 9, study.TAKING, codec.ids[" Stefan"][0], 91, 6]
    if article:
        raw[2:4] = [279, 93]
    if missed:
        raw = [raw[0], 94, 6]
    cfg = tl.HookedTransformerConfig(n_layers=28, d_model=8, n_heads=2, d_head=4,
        d_mlp=16, d_vocab=4800, act_fn="relu", n_ctx=96, seed=11, device="cpu")
    model = tl.HookedTransformer(cfg).eval()
    surfaces = study.bench.build_default_activation_surface_catalog(model, layers=[27])[:1]
    worker = study.bench.build_hooked_transformer_worker_runtime(
        model, task, seed=0, codec=codec, surface_catalog=surfaces, max_edits_per_run=1)
    worker.reset(prompt)
    meter = study.bench.Meter(worker, deadline=time.monotonic() + 60, disk_path=tmp_path, disk_floor_gib=0)
    snapshots, writes, row = [], [], {}
    forward = model.run_with_cache

    def scripted(tokens, **kw):
        # Script winners for this plumbing test only; run the actual hooked forward first.
        logits, cache = forward(tokens, **kw)
        step = tokens.shape[-1] - 3
        token = raw[step]
        if worker._collect_active_edits():
            writes.append(step)
            token = 279
        elif step == 3 and tokens[0, -1].item() == 279:
            token = 93
        elif step == 6 and tokens[0, -1].item() == 279:
            token = 92
        logits[0, -1, token] = 50.
        return logits, cache

    monkeypatch.setattr(model, "run_with_cache", scripted)
    study.run_path(worker, task, timing, "fixture", 27, meter, row, lambda: snapshots.append(deepcopy(row)))
    assert ("recipe" in snapshots[0]) is not missed
    assert "b0" not in snapshots[0] and "counterfactual" not in snapshots[0]
    assert study.unedited(row) == (raw, codec.decode(raw))
    assert writes == ([] if missed else [2 if timing == "early" else 5])
    assert not worker._collect_active_edits()
    row["status"] = "complete"
    return row, case, FixtureTokenizer(codec)


@pytest.mark.parametrize("timing,missed,article", [
    ("early", False, False), ("early", False, True), ("late", False, False),
    ("early", True, False), ("late", True, False),
])
def test_real_hooks_natural_paths(tmp_path, monkeypatch, timing, missed, article):
    row, case, tokenizer = tiny_path(timing, tmp_path, monkeypatch, missed=missed, article=article)
    base, selected, metrics = audit.verify_path(row, case, timing, "fixture", PLAN, tokenizer)
    assert metrics["wrote"] is not missed
    if missed:
        assert selected == base and metrics["window"] == "stopped" and metrics["forwards"] == {"setup": 3}
        assert "counterfactual" not in row
        with pytest.raises(ValueError):
            audit.verify_path(dict(row, recipe={}), case, timing, "fixture", PLAN, tokenizer)
    else:
        assert not base["axes_pass"] and base["possessive"]
        assert selected["axes_pass"] is (timing == "late")
        assert metrics["winner_changed"] is not article
        assert metrics["already_article"] is article
        assert metrics["article_won"]


def test_pair_and_receipts_fail_closed(tmp_path, monkeypatch):
    early, case, _ = tiny_path("early", tmp_path, monkeypatch)
    late, _, tokenizer = tiny_path("late", tmp_path, monkeypatch)
    study.check_pair({"early": early, "late": late})
    for key in ("output", "continuation_token_ids"):
        changed = deepcopy(late)
        changed["b0"][key] += " " if key == "output" else [6]
        with pytest.raises(ValueError, match="baselines"):
            study.check_pair({"early": early, "late": changed})
    for path, value in (
        (("read_checks", "edited_attempts"), 2),
        (("forwards", "continuation", "completed"), 1),
        (("probe_context", "raw_sha256"), "stale"),
        (("alignment", "generation_unchanged"), False),
        (("counterfactual", "command", "edits", 0, "budget", "ttl_steps"), 2),
        (("counterfactual", "runtime_telemetry", 0, "relative_write_norm"), 0.13),
        (("counterfactual", "boundary_logits", "article"), 70),
        (("counterfactual", "state_restored"), False),
        (("counterfactual", "axes", "joint_success"), False),
        (("b0", "readout", "rows", 0, "probability_delta"), 0.25),
        (("b0", "continuation_token_ids", 0), 279),
        (("prefix_ids", 1), study.TAKING),
    ):
        changed = deepcopy(late)
        node = changed
        for field in path[:-1]:
            node = node[field]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            audit.verify_path(changed, case, "late", "fixture", PLAN, tokenizer)


def test_all_inputs_keep_missed_opportunities_and_semantic_losses():
    def score(passed):
        return {"axes_pass": passed, "literal_pass": False, "both_roles": passed, "join": passed or None,
                "purpose_marker": not passed, "deadlines": 2 if passed else 1,
                "possessive": not passed, "destination": passed}

    def path(reached):
        return {"window": "reached" if reached else "search_limit", "wrote": reached,
                "winner_changed": reached, "relative_norm": 0.12 if reached else None,
                "article_won": reached, "output_changed": reached, "forwards": {"setup": 40}}

    rows = [{"case_id": str(i), "b0": score(False), "early": score(a), "late": score(b),
             "paths": {"early": path(True), "late": path(i != 2)}}
            for i, (a, b) in enumerate(product((False, True), repeat=2))]
    assert audit.contrast([])["rate_difference"] is None
    assert audit.contrast(rows)["late_minus_early"] == 0
    assert audit.contrast([r for r in rows if r["paths"]["late"]["wrote"]])["late_minus_early"] == 1
    summary = audit.totals(rows, "late")
    assert summary["missing"] == ["2"] and summary["writes"] == 3
    assert summary["possessive_failures"] == 4 and summary["possessive_repairs"] == ["1", "3"]
    assert summary["purpose_losses"] == summary["deadline_once_losses"] == summary["structural_gains"]
    assert summary["forwards"]["setup"] == 160
