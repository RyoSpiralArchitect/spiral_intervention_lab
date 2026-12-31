from collections import Counter
from itertools import product
import json

import pytest

from scripts import audit_taking_window as audit
from scripts import run_taking_window as study


DIRECTORY = study.ROOT / "results/taking_window_20261216"


def test_archived_cross_pairs_exact_suffix_free_prefixes():
    plan, old = study.parent()
    rows = study.cohort(plan, old)
    assert len(rows) == len({row["case_id"] for row in rows}) == 24
    expected = product(("to", "dative"), study.nouns.NOUNS, ("send", "give"), (True, False))
    assert Counter((r["prefix_form"], r["second_noun"], r["frames_evaluation_only"][0][1], r["swapped"])
                   for r in rows) == Counter(expected)
    assert Counter(r["prefix_origin"] for r in rows) == {"b0": 11, "counterfactual": 9, "sibling": 4}
    assert {r["parent_id"]: r["prefix_form"] for r in rows if r["primary"]} == study.PRIMARY
    grouped = {}
    for row in rows:
        key = (row["context_id"], row["prefix_form"])
        assert grouped.setdefault(key, row["prefix_ids"]) == row["prefix_ids"]
        assert row["prefix_ids"][-1] == study.TAKING
        assert row["prefix"].endswith(" taking") and "Stefan" not in row["prefix"]
        assert not any(n in row["prefix"] for n in study.nouns.NOUNS)
        assert (row["donor_id"] == row["parent_id"]) == bool(row["anchor_arms"])
        assert not (row["primary"] and "counterfactual" not in row["anchor_arms"])
        assert "suffix_ids" not in row
    assert len(grouped) == 8
    frozen = json.loads((DIRECTORY / "manifest.json").read_bytes())
    assert frozen["cases"] == rows
    assert frozen["operation"]["relative_write_cap"] == 0.12
    assert frozen["production_apply_allowed"] is False


def test_same_prompt_replay_rejects_drift_not_sibling_suffixes():
    plan, old = study.parent()
    rows = study.cohort(plan, old)
    case = next(row for row in rows if row["primary"])
    anchor = next(row for row in old["cases"] if row["case_id"] == case["parent_id"])
    answer = anchor["counterfactual"]
    suffix = answer["continuation_token_ids"][len(case["prefix_ids"]) - len(anchor["prefix_ids"]):]
    b0 = {"output": answer["output"], "continuation_token_ids": suffix}
    assert study.verify_anchor(case, anchor, b0) == "matched"
    with pytest.raises(ValueError, match="baseline drift"):
        study.verify_anchor(case, anchor, dict(b0, continuation_token_ids=suffix[1:]))
    with pytest.raises(ValueError, match="baseline drift"):
        study.verify_anchor(case, anchor, dict(b0, output="other"))
    sibling = next(row for row in rows if row["prefix_origin"] == "sibling")
    assert study.verify_anchor(sibling, {}, {}) == "no_same_prompt_anchor"


def test_malformed_parent_boundary_is_not_repaired_by_matching_text():
    plan, old = study.parent()
    old["cases"][0]["b0"]["continuation_token_ids"].append(study.TAKING)
    with pytest.raises(ValueError, match="ambiguous taking"):
        study.cohort(plan, old)


def test_taking_receipts_reproject_and_separate_switch_from_rescue():
    actual = audit.project(DIRECTORY)
    saved = json.loads((DIRECTORY / "projection.json").read_bytes())
    assert saved.pop("verified_outputs") == 48
    assert actual == saved
    primary = actual["primary"]
    assert primary["possessive_failures"] == 3
    assert primary["rescues"] == ["noun_0_0_send_badge_to", "noun_0_1_send_badge_to"]
    assert actual["overall"]["b0"]["axes_pass"] == 10
    assert actual["overall"]["counterfactual"]["axes_pass"] == 19
    assert actual["overall"]["losses"] == []
    assert len(actual["different_unedited_winners"]) == 10
    assert actual["by_noun"]["badge"]["dative"]["rescues"] == []
    entry = actual["cases"][0]
    edited = dict(entry["counterfactual"], destination=False)
    # A switched token cannot by itself establish second-role delivery.
    missed = dict(entry, counterfactual=edited, rescue=False)
    assert not study.nouns_audit.is_possessive_rescue(missed)
    assert audit.counts([missed])["switch_without_rescue"] == [entry["case_id"]]


@pytest.mark.parametrize("error", ["context", "write", "restoration", "readout", "interrupted"])
def test_reject_tampered_taking_receipt(tmp_path, error):
    data = json.loads((DIRECTORY / "results.json").read_bytes())
    row = data["cases"][0]
    if error == "context":
        row["probe_context"]["raw_sha256"] = "stale"
    elif error == "write":
        row["counterfactual"]["runtime_telemetry"][0]["written_positions"] = 2
    elif error == "restoration":
        row["counterfactual"]["state_restored"] = False
    elif error == "readout":
        row["counterfactual"]["boundary_logits"]["recipient"] -= 1
    else:
        data["status"] = "running"
    (tmp_path / "manifest.json").write_bytes((DIRECTORY / "manifest.json").read_bytes())
    (tmp_path / "results.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        audit.project(tmp_path)


@pytest.mark.parametrize("fault,reason", [
    ("row", "forward totals differ"),
    ("both", "disagree with boundary reads"),
    ("probability", "inconsistent article probability"),
    ("joint", "exceeds the two-token bound"),
    ("delta", "inconsistent article probability"),
    ("nan", "inconsistent article probability"),
    ("boolean", "inconsistent article probability"),
    ("baseline", "different baseline article probability"),
])
def test_taking_audit_reconciles_physical_counts_and_probabilities(tmp_path, fault, reason):
    run = json.loads((DIRECTORY / "results.json").read_bytes())
    row = run["cases"][0]
    edited = row["counterfactual"]
    read = edited["readout"]["rows"][0]
    if fault in ("row", "both"):
        row["forwards"]["diagnostic"] = {"attempted": 8, "completed": 8}
        if fault == "both":
            edited["forwards"]["diagnostic"] = row["forwards"]["diagnostic"]
    elif fault == "delta":
        read["probability_delta"] += 0.1
    else:
        if fault == "baseline":
            read["baseline_probability"] += 0.01
        else:
            read["edited_probability"] = {
                "nan": float("nan"), "boolean": True, "probability": 1.01, "joint": 0.9,
            }[fault]
        read["probability_delta"] = read["edited_probability"] - read["baseline_probability"]
    (tmp_path / "manifest.json").write_bytes((DIRECTORY / "manifest.json").read_bytes())
    (tmp_path / "results.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match=reason):
        audit.project(tmp_path)
