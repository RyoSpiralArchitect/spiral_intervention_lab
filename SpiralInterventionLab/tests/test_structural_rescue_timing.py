import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import audit_structural_rescue_timing as timing


SOURCE = ("In order to eat before supper, Yusuf should send the ticket to Ugo, "
          "with Lars taking the drawing to Stefan.")
ROOT = Path(__file__).resolve().parents[2] / "results"


def test_locator_uses_only_public_first_delivery_and_exact_predicate_end():
    for prefix in (" Yusuf sends", "Yusuf will send", "Yusuf must send"):
        assert timing.at_first_predicate(SOURCE, prefix) == "Ugo"
    for prefix in (" Yusuf", " Yusuf send", " Lars sends", " Yusuf takes", " Yusuf sends Lars"):
        assert timing.at_first_predicate(SOURCE, prefix) is None
    assert timing.at_first_predicate(SOURCE + " " + SOURCE, "Yusuf sends") is None


def test_do_not_penalize_correct_double_object_or_infer_a_complete_name_from_a_piece():
    names = {"Lars": [1], "Ugo": [2, 3], "Ilse": [4], "Ivo": [4, 5]}
    assert timing.name_signal("Lars", 1, names) == "source_recipient"
    assert timing.name_signal("Ugo", 1, names) == "other_roster_name"
    assert timing.name_signal("Ugo", 2, names) == "ambiguous_or_split"
    assert timing.name_signal("Lars", 4, names) == "ambiguous_or_split"
    assert timing.name_signal("Ugo", 9, names) == "not_roster_initial"


def test_historical_word_check_does_not_treat_later_names_as_first_objects():
    assert timing.word_signal(SOURCE, " Yusuf sends the ticket to Lars.") == "not_roster_name"
    assert timing.word_signal(SOURCE, " Yusuf sends Lars the drawing.") == "other_roster_name"
    assert timing.word_signal(SOURCE, " Yusuf sends Ugo the ticket.") == "source_recipient"
    assert timing.word_signal(SOURCE, " Lars sends Ugo the ticket.") == "unavailable"


def test_advice_marker_must_come_from_generated_ids_not_hint_or_fallback():
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: {1: ".", 2: "[Writing advice: Use."}[ids[0]])
    arm = {"status": "ok", "selection": {"status": "selected"}, "prompt_hint": "Use.",
           "continuation_token_ids": [1], "output": "A.", "joint_success": True}
    assert timing.inspect_advice(tokenizer, "A", arm)["marker_in_generated_tokens"] is None
    arm["output"] = "A[Writing advice: Use."
    with pytest.raises(ValueError, match="generated suffix"):
        timing.inspect_advice(tokenizer, "A", arm)
    arm["continuation_token_ids"] = [2]
    assert timing.inspect_advice(tokenizer, "A", arm)["marker_in_generated_tokens"] == "Writing advice"
    arm["selection"]["status"] = "error"
    assert timing.inspect_advice(tokenizer, "A", arm) == {"status": "error"}
    assert timing.inspect_advice(tokenizer, "A", None) == {"status": "incomplete"}


def test_stopped_study_keeps_incomplete_advice_and_unstarted_cases_separate():
    control = ROOT / "structural_rescue_verb_control_20261212"
    spec = json.loads((control / "manifest.json").read_bytes())
    rows = json.loads((control / "results.json").read_bytes())["cases"]
    study = ROOT / "structural_rescue_matched_v1_20261212_attempt2"
    tokenizer = SimpleNamespace(decode=lambda ids: str(ids))
    report = timing.study_observations(study, spec, rows, tokenizer)
    first, *missing = report["cases"]
    assert report["status"] == "error"
    assert first["advice"] == {"status": "incomplete"}
    assert first["controller"]["target_reached"] is False
    assert first["controller"]["token_evidence"] == "comparison_id_only"
    assert first["fixed_routed"]["output_changed"] is False
    assert first["starter_check"]["offline_only"]["applies"]
    assert len(missing) == 11 and all(r["status"] == "not_started" for r in missing)
    rows[0]["policies"]["b0"]["baseline_logits_sha256"][0] = "drift"
    with pytest.raises(ValueError, match="unmatched B0"):
        timing.study_observations(study, spec, rows, tokenizer)


def test_choice_alone_does_not_certify_a_write():
    study = ROOT / "structural_rescue_matched_v1_20261212_attempt2"
    row = json.loads((study / "results.json").read_bytes())["cases"][0]
    case = json.loads((study / "manifest.json").read_bytes())["cases"][0]
    task = timing.task_from(case)
    arm = row["policies"]["controller"]
    arm["runtime_telemetry"][0]["edit_id"] = "different"
    with pytest.raises(ValueError, match="diagnostic write"):
        timing.inspect_choice(None, task, row, "controller")
    arm["status"] = "error"
    partial = timing.inspect_choice(None, task, row, "controller")
    assert partial["selection"] == "selected" and partial["status"] == "incomplete"
    assert "target_reached" not in partial


def test_dec13_study_reports_legacy_advice_without_inferring_ids_from_text():
    control = ROOT / "structural_rescue_verb_control_20261212"
    spec = json.loads((control / "manifest.json").read_bytes())
    rows = json.loads((control / "results.json").read_bytes())["cases"]
    study = ROOT / "structural_rescue_matched_v1_20261213_attempt2"
    report = timing.study_observations(study, spec, rows, SimpleNamespace(decode=lambda ids: str(ids)))
    first, second, third, *missing = report["cases"]
    assert first["advice"] == {"status": "missing_continuation_ids", "recorded_pass": False}
    assert second["advice"] == {"status": "error"}
    assert third["advice"] == {"status": "incomplete"}
    assert len(missing) == 9 and all(item["status"] == "not_started" for item in missing)


@pytest.mark.parametrize("ids", [[], [2]])
def test_invalid_advice_ids_are_not_legacy_missing_evidence(ids):
    arm = {"status": "ok", "selection": {"status": "selected"}, "prompt_hint": "Use.",
           "continuation_token_ids": ids, "first_token_id": 1}
    with pytest.raises(ValueError, match="invalid advice continuation"):
        timing.inspect_advice(None, "A", arm)


def test_reencoding_same_text_is_not_sufficient_to_identify_next_token():
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens: SimpleNamespace(ids=[1] if text == "Q" else [2]),
        decode=lambda ids: "A",
    )
    row = {"case_id": "unit", "prefix": "A", "policies": {"b0": {"output": "A."}},
           "tokens_identity": {"shape": [1, 2], "dtype": "torch.int64",
                               "sha256": hashlib.sha256(bytes([1] + [0] * 7 + [2] + [0] * 7)).hexdigest()}}
    assert timing.verify_prefix(tokenizer, "Q", row) == [2]
    row["tokens_identity"]["sha256"] = "same decoded text, different split"
    with pytest.raises(ValueError, match="greedy prefix"):
        timing.verify_prefix(tokenizer, "Q", row)
