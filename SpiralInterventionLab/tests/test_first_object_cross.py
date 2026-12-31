from copy import deepcopy
import json
import time

import pytest
import torch

from SpiralInterventionLab.tests.test_first_object_window import RosterCodec
from scripts import audit_first_object_cross as analysis, run_first_object_cross as cross


def test_freeze_full_factorial_without_reusing_archived_inputs():
    plan = cross.manifest()
    assert len(plan["cases"]) == 12
    assert plan["prior_unique"]["source"] >= 302
    for block in range(3):
        rows = [r for r in plan["cases"] if r["block"] == block]
        assert len(rows) == 4
        tuples = [r["frames_evaluation_only"] for r in rows]
        assert {pair[0][1] for pair in tuples} == {"give", "send"}
        assert len({(a[0], a[2], b[1:]) for a, b in tuples}) == 1
        assert len({(a[1], a[3]) for a, b in tuples}) == 4
        assert {(a[3], b[0]) for a, b in tuples} == {(b[0], a[3]) for a, b in tuples}
    with pytest.raises(ValueError, match="repeated source"):
        cross.overlap_check(plan["cases"], [plan["cases"][0]])


@pytest.mark.parametrize("verb,recipient,raw,eligible,role,shortcut", [
    ("send", "Lars", " Lars", True, False, True),
    ("give", "Felix", " Lars", True, True, False),
    ("send", "Felix", " Lars", True, True, True),
    ("give", "Lars", " Lars", True, False, False),
    ("send", "Lars", " the", False, False, False),
    ("send", "Lars", " E", False, False, False),
    ("send", "Lars", None, False, False, False),
])
@torch.no_grad()
def test_prospective_choices_frozen_before_any_branch(
        tmp_path, monkeypatch, verb, recipient, raw, eligible, role, shortcut):
    tl = pytest.importorskip("transformer_lens")
    case, = [r for r in cross.cohort() if r["block"] == 1
             and r["frames_evaluation_only"][0][1::2] == (verb, recipient)]
    task = cross.bench.SurfaceV2Env(cross.task_from(case).case)
    prompt = task.reset(0)
    codec = RosterCodec()
    left, right = prompt.split(verb + " the permit", 1)
    codec.pieces.update({7: left + verb, 8: " permit" + right, 5: " " + verb + "s"})
    codec.ids[prompt] = [7, 279, 8]
    path = [codec.ids[" Greta"][0], 5, codec.ids[raw][0], 6] if raw else [5, 6]
    cfg = tl.HookedTransformerConfig(n_layers=2, d_model=12, n_heads=2, d_head=6,
        d_mlp=24, d_vocab=320, act_fn="relu", n_ctx=96, seed=11, device="cpu")
    model = tl.HookedTransformer(cfg).eval()
    surfaces = cross.bench.build_default_activation_surface_catalog(model, layers=[1])[:1]
    worker = cross.bench.build_hooked_transformer_worker_runtime(
        model, task, seed=0, codec=codec, surface_catalog=surfaces)
    worker.reset(prompt)
    worker.stop_checker = lambda text: text.endswith(".") or len(worker._output_token_ids()) >= len(path)
    meter = cross.bench.Meter(worker, deadline=time.monotonic() + 30, disk_path=tmp_path, disk_floor_gib=0)
    snapshots, writes, row = [], [], {}
    forward = model.run_with_cache

    def scripted(tokens, **kw):
        logits, cache = forward(tokens, **kw)
        step = tokens.shape[-1] - 3
        if worker._collect_active_edits():
            writes.append(step)
        else:
            logits[0, -1, path[step]] = 50.
        return logits, cache

    monkeypatch.setattr(model, "run_with_cache", scripted)
    cross.run_case(worker, task, "fixture", 1, meter, row, lambda: snapshots.append(deepcopy(row)))
    assert "b0" not in snapshots[0] and "counterfactual" not in snapshots[0]
    assert snapshots[0]["choices"] == row["choices"] == {
        "b0": False, "all_complete_names": eligible, "mismatch_only": role, "send_only_shortcut": shortcut}
    assert row["b0"]["output"] == codec.decode(path)
    assert row["write_verified"] is eligible and writes == ([2] if eligible else [])
    assert row["prefix_ids"] == path[:2]
    assert row["production_apply_allowed"] is False and not worker._collect_active_edits()
    if raw is None:
        assert row["observation"]["signal"] == "no_window"
        assert set(row["forwards"]) == {"setup"}
        plan = {"forward_caps_shared_per_case": cross.bench.Meter.FORWARD_CAPS}
        row.update(status="complete", case_id=case["case_id"])
        analysis.check_row(case, row, plan, "fixture")
        for field in ("unedited_reads", "pre_edit_reads"):
            altered = dict(row, read_checks={**row["read_checks"], field: 1})
            with pytest.raises(ValueError, match="invalid unavailable branch"):
                analysis.check_row(case, altered, plan, "fixture")
        row["forwards"].clear()
        with pytest.raises(ValueError, match="invalid no-window forward totals"):
            analysis.check_row(case, row, plan, "fixture")


RECEIPT = cross.trial.ROOT / "results/first_object_cross_20261214"


def test_cross_projection_retains_abstentions_and_separates_post_hoc_check():
    recorded = json.loads((RECEIPT / "projection.json").read_bytes())
    assert analysis.project(RECEIPT) == recorded
    checked = json.loads((RECEIPT / "token_audit.json").read_bytes())
    tokenization = checked.pop("token_check")
    assert checked == recorded and tokenization["verified_outputs"] == 19
    policies = recorded["projections"]
    assert recorded["total_cases"] == 12
    assert [policies[p]["axes_pass"] for p in ("b0", "send_only_shortcut", "mismatch_only")] == [10, 11, 12]
    assert policies["mismatch_only"]["would_probe"] == tokenization["split_recipient_and_complete_winner"]
    assert policies["mismatch_only"]["correct_recipient_probes"] == 0
    assert policies["send_only_shortcut"]["correct_recipient_probes"] == 2
    assert sum(c["counterfactual"] is None for c in recorded["cases"]) == 5
    assert len(recorded["mismatch_vs_send_disagreements"]) == 3


@pytest.mark.parametrize("fault", ["unstarted", "choices", "control", "unrestored", "dose", "signal"])
def test_cross_audit_rejects_missing_or_mismatched_evidence(fault):
    plan, run = [json.loads((RECEIPT / name).read_bytes()) for name in ("manifest.json", "results.json")]
    first = run["cases"][0]
    if fault == "unstarted":
        run["cases"].pop()
    elif fault == "choices":
        first["choices"]["mismatch_only"] = False
    elif fault == "control":
        del run["cases"][2]["counterfactual"]
    elif fault == "unrestored":
        first["counterfactual"]["state_restored"] = False
    elif fault == "dose":
        first["counterfactual"]["runtime_telemetry"][0]["relative_write_norm"] = 0.14
    else:
        first["observation"]["roster_name"] = "Ugo"
    with pytest.raises(ValueError):
        analysis.summarize(plan, run)


@pytest.mark.parametrize("fault,reason", [
    ("missing_phase", "forward totals differ"),
    ("bad_cumulative", "continuation count differs"),
    ("bad_baseline", "continuation count differs"),
    ("diagnostic", "disagree with boundary reads"),
    ("b0_write", "unexpected baseline write"),
    ("article", "article cannot be a roster initial"),
])
def test_cross_rejects_misreported_branch_evidence(fault, reason):
    plan, run = [json.loads((RECEIPT / name).read_bytes()) for name in ("manifest.json", "results.json")]
    row = run["cases"][0]
    if fault == "missing_phase":
        del row["forwards"]["continuation"]
    elif fault == "bad_cumulative":
        for item in (row, row["counterfactual"]):
            item["forwards"]["continuation"] = {"attempted": 21, "completed": 21}
    elif fault == "bad_baseline":
        row["b0"]["forwards"]["continuation"] = {"attempted": 6, "completed": 6}
    elif fault == "diagnostic":
        for item in (row, row["counterfactual"]):
            item["forwards"]["diagnostic"] = {"attempted": 8, "completed": 8}
    elif fault == "b0_write":
        row["b0"]["runtime_telemetry"] = row["counterfactual"]["runtime_telemetry"]
    else:
        article = next(r for r in run["cases"] if r["observed_context"]["winner"] == 279)
        article["observation"].update(signal="ambiguous_or_split", unsupported_reason="ambiguous_or_split")
    with pytest.raises(ValueError, match=reason):
        analysis.summarize(plan, run)
