import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from SpiralInterventionLab.examples import structural_rescue_benchmark_v2 as bench
from SpiralInterventionLab.runtime.adapter import HookedTransformerAdapter
from SpiralInterventionLab.runtime.codecs import CharacterCodec
from SpiralInterventionLab.runtime.tlens_runtime import HookedTransformerRuntimeState
from SpiralInterventionLab.runtime.worker import HookedTransformerWorkerRuntime
from scripts import replay_structure_b1_cache as replay_script


@pytest.fixture
def worker():
    tl = pytest.importorskip("transformer_lens")
    with torch.device("cpu"), torch.no_grad():
        cfg = tl.HookedTransformerConfig(n_layers=2, d_model=12, n_heads=2, d_head=6,
                                        d_mlp=24, d_vocab=32, act_fn="relu", n_ctx=96,
                                        seed=11, device="cpu")
        model = tl.HookedTransformer(cfg).eval()
        runtime = HookedTransformerRuntimeState(model)
        w = HookedTransformerWorkerRuntime(runtime_state=runtime, adapter=HookedTransformerAdapter(model),
            surface_catalog=[], codec=CharacterCodec(" abcdefghijklmnopqrstuvwxyz.,?!:"))
        w.reset("abc")
        w._append_output_token(3)
        runtime.run_with_cache(w._current_token_tensor())
        w.stop_checker = lambda text: len(text) >= 5
        yield w
        runtime.clear_edits()


def simulate(worker, **overrides):
    opts = dict(max_new_tokens=4, top_k=6, score_candidate_text=False, score_observer_check=False,
                transient_logits=True)
    return worker._simulate_decode(**{**opts, **overrides})


def test_tlens_transient_matches_full_cache_without_cloning_or_publishing(worker):
    full = simulate(worker, transient_logits=False)
    state = worker.runtime_state
    original = (state.last_tokens, state.last_logits, state.last_cache)
    before = bench.state_identity(worker)
    with patch.object(state, "_freeze_cache", side_effect=AssertionError("cache copied")), \
         patch.object(state.model, "run_with_cache", wraps=state.model.run_with_cache) as forward:
        lean = simulate(worker)
        assert lean is not None, worker._last_simulate_decode_error
        assert forward.call_count == 4
        assert all(call.kwargs["names_filter"] == [] for call in forward.call_args_list)
    assert state.last_cache is original[2] and state.last_tokens is original[0] and state.last_logits is original[1]
    assert bench.state_identity(worker) == before
    assert torch.equal(lean.pop("first_logits"), full.pop("first_logits"))
    assert lean == full


def test_meter_and_hint_restore_after_transient_failure(worker, tmp_path, monkeypatch):
    state = worker.runtime_state
    before = bench.state_identity(worker)
    initial_cache = state.last_cache
    meter = bench.Meter(worker, deadline=time.monotonic()+10, disk_path=tmp_path)
    meter.boundary_length = 4
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=20 * 2**30))
    original = state.model.run_with_cache
    def fail_on_second(tokens, **kwargs):
        if tokens.shape[-1] > meter.boundary_length:
            raise RuntimeError("injected failure")
        return original(tokens, **kwargs)
    monkeypatch.setattr(state.model, "run_with_cache", fail_on_second)
    with meter.install(), bench.matched.hint_context(worker, meter, "Keep clauses parallel."):
        meter.reset("branch")
        assert simulate(worker) is None
        assert "injected failure" in worker._last_simulate_decode_error
    assert state.last_cache is initial_cache and bench.state_identity(worker) == before
    assert meter.boundary_length == 4 and not worker._collect_active_edits()
    assert meter.counts == {"diagnostic": {"attempted": 1, "completed": 1},
                            "continuation": {"attempted": 1, "completed": 0}}


def test_scoring_pre_roll_and_active_hooks_keep_full_cache(worker):
    state = worker.runtime_state
    calls = []
    def observe(act, hook):
        calls.append(act.shape[1])
        return act
    with patch.object(state, "_freeze_cache", wraps=state._freeze_cache) as freeze:
        assert simulate(worker, score_candidate_text=True) is not None
        assert freeze.call_count == 4
        assert simulate(worker, pre_roll_token_ids=[1]) is not None
        assert freeze.call_count == 8
        state.register_hook(hook_name="blocks.0.hook_resid_pre", hook_fn=observe,
                            edit_id="observe", ttl_steps=1, revertible=True)
        assert simulate(worker) is not None
        assert freeze.call_count == 12 and calls == [4, 5, 6, 7]
        with pytest.raises(ValueError, match="unedited"):
            state.run_with_cache(worker._current_token_tensor(), transient_logits=True)
        assert state.hooks["observe"].ttl_steps == 1


def test_recovery_and_transient_b1_paths_match_without_combining_cache_modes(worker, tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=20 * 2**30))
    before = bench.state_identity(worker)
    task = SimpleNamespace(evaluate=lambda text: {"output": text})
    results = []
    for recovery in (False, True):
        meter = bench.Meter(worker, deadline=time.monotonic()+10, disk_path=tmp_path)
        meter.boundary_length = 4
        meter.skip_tail_cache = recovery
        arm = {}
        with meter.install(), patch.object(worker.runtime_state.model, "run_with_cache",
                                          wraps=worker.runtime_state.model.run_with_cache) as forward:
            bench.record_branch(worker, task, None, meter, arm, None, prompt_hint="Keep clauses parallel.")
        filters = [call.kwargs.get("names_filter") for call in forward.call_args_list]
        assert filters == ([None] * 3 + [[]] * 3 if recovery else [[]] * 6)
        assert bench.state_identity(worker) == before and arm["state_restored"]
        results.append(arm)
    for field in ("baseline_logits_sha256", "continuation_token_ids", "output", "forwards"):
        assert results[0][field] == results[1][field]


def test_metered_b1_branch_returns_no_hint_and_charges_every_forward(worker, tmp_path, monkeypatch):
    before = bench.state_identity(worker)
    meter = bench.Meter(worker, deadline=time.monotonic()+10, disk_path=tmp_path)
    meter.boundary_length = 4
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=20 * 2**30))
    task = SimpleNamespace(evaluate=lambda text: {"output": text})
    with meter.install(), bench.matched.hint_context(worker, meter, "Keep clauses parallel."), \
         patch.object(worker.runtime_state, "_freeze_cache", side_effect=AssertionError("cache copied")):
        outcome, _ = bench.branch(worker, task, None, meter, None)
    assert outcome["state_restored"] and len(outcome["output"]) == 5
    assert before == bench.state_identity(worker)
    assert outcome["forwards"] == {"diagnostic": {"attempted": 3, "completed": 3},
                                   "continuation": {"attempted": 3, "completed": 3}}


@pytest.mark.parametrize("stage", ["b1", "reference"])
def test_hint_identity_detects_shared_wrapper_drift_and_keeps_first_input(stage, monkeypatch):
    tokens = torch.tensor([[1, 2, 3]], device="cpu")
    drift = torch.tensor([[1, 2, 4]], device="cpu")
    expected = bench.tensor_identity(tokens)
    monkeypatch.setattr(replay_script, "HINTED_PREFIX", expected)
    identities = {}
    with pytest.raises(ValueError, match="different hinted prefix"):
        replay_script.check_hinted_input(stage, drift, identities)
    assert identities[stage] == bench.tensor_identity(drift)
    identities = {}
    replay_script.check_hinted_input("b0", drift, identities)
    replay_script.check_hinted_input(stage, tokens, identities)
    replay_script.check_hinted_input(stage, torch.cat([tokens, drift], dim=1), identities)
    assert identities == {stage: expected}


def test_offline_replay_is_bound_to_unfinished_case_not_a_replacement():
    root = Path(__file__).resolve().parents[2] / "results"
    source = (root / "structural_rescue_matched_v1_20261213_attempt2/results.json").read_bytes()
    replay = json.loads((root / "structure_b1_cache_replay_20261213/results.json").read_bytes())
    assert hashlib.sha256(source).hexdigest() == replay["source_sha256"]
    original = json.loads(source)
    assert original["checkpoint_sha256_verified"] == replay["checkpoint_sha256_verified"]
    case = next(row for row in original["cases"] if row["case_id"] == replay["case_id"])
    assert case["policies"]["b1"]["status"] == "error"
    assert replay["prefix"] == case["tokens_identity"] and replay["provider_calls"] == 0
    assert replay["restored"] == ["b0", "b1", "reference"] and replay["status"] == "complete"
    assert all(value == case["policies"]["b0"][key] for key, value in replay["b0"].items())
    assert replay["b1"]["baseline_logits_sha256"] == [replay["reference_logits_sha256"]] * 2
    samples = [s for s in replay["samples"] if s["stage"] == "b1"]
    assert all(s["transient"] and not s["cache_elements"] for s in samples)
    reference, = (s for s in replay["samples"] if s["stage"] == "reference")
    assert reference["tokens"] == samples[0]["tokens"] == 139
    assert reference["cache_elements"] > 0 and samples[-1]["tokens"] == 146
    assert all(s["allocated_bytes"] < reference["allocated_bytes"]
               for s in samples if s["tokens"] == reference["tokens"])
