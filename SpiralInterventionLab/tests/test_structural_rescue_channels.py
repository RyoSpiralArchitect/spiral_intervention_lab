from copy import deepcopy
import json
from pathlib import Path

import pytest

from SpiralInterventionLab.examples import compare_structural_rescue_channels as audit
from SpiralInterventionLab.examples import structural_rescue_matched as matched

ROOT = Path(__file__).resolve().parents[2] / "results"


def test_saved_channels_reproduce_and_old_delayed_slots_do_not_claim_first_token_evidence():
    reference = json.loads((ROOT / "structural_rescue_axes_20261212.json").read_bytes())
    for saved in reference["runs"]:
        for row in saved["cases"]:
            row.pop("slot", None)  # No external tokenizer is required by this replay.
        assert audit.summarize(ROOT / saved["run"]) == saved
    selected = {r["case_id"]: r["arms"]["controller"] for r in reference["runs"][1]["cases"]}
    assert selected["gen_039"]["channel"] == "privileged_verb"
    assert selected["gen_039"]["target_reached"] is None
    assert selected["gen_059"]["target_reached"] and selected["gen_059"]["channel"] == "structure_readout"
    assert selected["gen_017"]["actions_covered"] and not selected["gen_017"]["joint_success"]
    assert selected["gen_017"]["clause_joins"] == ["comma_splice"]


def test_independent_control_reproduces_but_is_not_paired_with_stopped_study():
    control = ROOT / "structural_rescue_verb_control_20261212"
    saved, = json.loads((ROOT / "structural_rescue_verb_control_axes_20261212.json").read_bytes())["runs"]
    assert audit.summarize(control) == saved
    with pytest.raises(ValueError, match="completed results"):
        audit.paired_channels(ROOT / "structural_rescue_matched_v1_20261212_continued", control)


@pytest.mark.parametrize("invalid", [
    {"selection": {"status": "error"}}, {"selection": {"status": "pending"}},
    {"state_restored": False}, {"status": "error"},
])
def test_incomplete_arm_is_not_a_successful_noop_or_a_regression(invalid):
    arm = {"status": "ok", "selection": {"status": "selected"}, "joint_success": True, **invalid}
    assert audit.score_arm(None, "b1", arm)["joint_success"] is None


def test_unmatched_tokenizer_fails_even_for_complete_result():
    with pytest.raises(ValueError, match="tokenizer"):
        audit.summarize(ROOT / "structural_rescue_heldout_v1_retry2", tokenizer=object(), tokenizer_sha256="bad")


def cohorts():
    common = dict(checkpoint_sha256={"weights": "same"}, run={"controller_model": None},
                  evaluator="test", boundary_rule="same", forward_caps={}, max_generated_tokens=64,
                  contract={"relative_write_cap": 0.12, "site": "resid_pre", "ttl_steps": 1})
    manifest = dict(common, version="structure_only_matched_v1")
    control = dict(common, version="matched_verb_control_v1")
    header = {"checkpoint_sha256_verified": common["checkpoint_sha256"], "provider_calls_recorded": 0}
    frozen = [{"case_id": str(i)} for i in range(12)]
    b0 = {"status": "ok", "selection": {"status": "noop"},
          "output": "same", "first_token_id": 2, "baseline_logits_sha256": ["same", "same"],
          "continuation_token_ids": [2, 3], "observation_sha256": "same"}
    fields = {"prefix": "p", "tokens_identity": {"sha256": "a"}, "boundary_found": True}
    rows = [dict(fields, policies={k: deepcopy(b0) for k in matched.ARMS}) for _ in frozen]
    other = [dict(fields, policies={"b0": deepcopy(b0), "fixed_verb_slot": dict(b0, reused_baseline=True)},
                  verb_slot_audit={"plan": None}) for _ in frozen]
    other[0]["boundary_found"] = rows[0]["boundary_found"] = False
    other[1]["verb_slot_audit"]["plan"] = {"apply_at_step": 1, "pre_roll_token_ids": [2], "target_token_id": 8}
    other[1]["contract_allowlist"] = {"readout_token_ids": [8], "source_positions": []}
    other[1]["policies"]["fixed_verb_slot"] = {
        "status": "ok", "selection": {"status": "selected"},
        "recipe_kind": "verb_slot", "scheduled_apply_at_step": 1, "continuation_token_ids": [2, 8],
        "command": {"edits": [{"source": {"expr": {"target_token_ids": [8]}}}]},
        "token_id_at_comparison": 8, "readout": {"fixed_baseline_winner": 3}}
    return {1: (None, manifest, header, frozen, rows, list(matched.ARMS)),
            2: (None, control, header, frozen, other, list(matched.CONTROL_ARMS))}


@pytest.mark.parametrize("field", ["prefix", "output", "baseline_logits_sha256", "scheduled_apply_at_step",
                                   "observation_sha256", "recipe_kind", "state_restored"])
def test_pairing_requires_same_context_and_actual_comparison_position(monkeypatch, field):
    runs = cohorts()
    monkeypatch.setattr(audit, "load_run", runs.__getitem__)
    pairs = audit.paired_channels(1, 2)
    assert [p["status"] for p in pairs] == ["no_boundary", "matched_slot"] + ["no_slot"] * 10
    row = runs[2][4][1]
    if field == "prefix":
        row[field] = "other"
    elif field in {"output", "baseline_logits_sha256"}:
        row["policies"]["b0"][field] = "bad"
    elif field == "state_restored":
        row["policies"]["fixed_verb_slot"][field] = False
    elif field in {"observation_sha256", "recipe_kind"}:
        runs[1][4][1]["policies"]["controller"][field] = "verb_slot"
    else:
        row["policies"]["fixed_verb_slot"][field] = 0
    with pytest.raises(ValueError):
        audit.paired_channels(1, 2)
