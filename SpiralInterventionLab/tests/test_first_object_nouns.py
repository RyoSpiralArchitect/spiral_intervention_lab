from collections import Counter
from itertools import product
import json
import os
from pathlib import Path

import pytest

from scripts import audit_first_object_nouns as audit
from scripts import run_first_object_nouns as study


def test_exact_cross_and_anchor_identity():
    parent = {c["case_id"]: c for c in study.lengths.cohort() if c["cell"] == "1/1"}
    rows = study.cohort()
    assert len({r["case_id"] for r in rows}) == len({r["prompt_sha256"] for r in rows}) == 24
    assert Counter((r["context_id"], r["second_noun"]) for r in rows) == Counter(product(parent, study.NOUNS))
    assert Counter(r["context_id"] for r in rows if r["anchor"]) == Counter(parent.keys())
    for row in rows:
        old = parent[row["context_id"]]
        first, (agent, action, item, last) = old["frames_evaluation_only"]
        noun = row["second_noun"]
        assert row["frames_evaluation_only"] == (first, (agent, action, noun, last))
        assert row["anchor"] == (item == noun) == (row["prompt_sha256"] == old["prompt_sha256"])
        prompt = study.cross.task_from(row).reset(0)
        assert prompt.count(" " + noun) == 2
        assert prompt.replace(" " + noun, " " + item) == study.cross.task_from(old).reset(0)


def test_frozen_noun_inputs():
    data = (study.ROOT / "results/first_object_nouns_20261216/manifest.json").read_bytes()
    plan = json.loads(data)
    assert study.cross.sha(data) == "79b61353b13ac293202a3309d0b55533c802c7782ec01316c75d3e2c6150c6e0"
    assert plan["cases"] == json.loads(json.dumps(study.cohort()))
    assert plan["protocol_sha256"] == study.cross.sha(study.PROTOCOL.read_bytes())
    assert list(plan["input_check"]["prompt_positions_no_bos"].values()) == [[34, 88]] * 8
    assert plan["anchor_results_sha256"] == study.cross.sha((study.PARENT / "results.json").read_bytes())
    assert plan["production_apply_allowed"] is False
    assert plan["operation"]["relative_write_cap"] == 0.12


@pytest.mark.parametrize("clause,possession,destination", [
    ("taking Stefan's badge", True, False),
    ("taking STEFAN\u2019S badge", True, False),
    ("taking Jonas's badge", False, False),
    ("taking Stefan's ticket", False, False),
    ("taking the badge to Stefan", False, True),
    ("taking the badge to Yusuf", False, False),
    ("taking Stefan's badge to Stefan", True, True),
])
def test_second_delivery_markers_are_independent(clause, possession, destination):
    text = f"Yusuf sends Jonas a ticket before supper, with Lars {clause}."
    frames = study.cohort()[0]["frames_evaluation_only"]
    assert audit.second_form(text, frames) == {"possessive": possession, "destination": destination}


def _row(noun):
    return {"case_id": noun, "second_noun": noun, "context_id": "A",
            "b0": {"axes_pass": False, "possessive": True, "destination": False},
            "counterfactual": {"axes_pass": True, "possessive": False, "destination": True},
            "article_won": True, "winner_changed": True}


def test_require_an_actual_possessive_rescue():
    row = _row("badge")
    assert audit.is_possessive_rescue(row)
    assert not audit.is_possessive_rescue(dict(row, article_won=False))
    assert not audit.is_possessive_rescue(dict(row, winner_changed=False))
    for arm, key, value in (("b0", "axes_pass", True), ("b0", "possessive", False),
                            ("counterfactual", "axes_pass", False), ("counterfactual", "possessive", True),
                            ("counterfactual", "destination", False)):
        changed = _row("badge")
        changed[arm][key] = value
        assert not audit.is_possessive_rescue(changed)


def test_missing_opportunity_is_not_a_negative_and_not_common_support():
    rows = [_row(noun) for noun in study.NOUNS]
    rows[1]["counterfactual"] = None
    rows[2]["b0"]["possessive"] = False
    comparison = audit.matched(rows)
    assert comparison["all_three_probed"] == []
    assert comparison["by_noun"]["voucher"]["possessive_rescue_status"] == "untested"
    assert comparison["by_noun"]["badge"]["possessive_rescues"] == ["badge"]
    assert comparison["b0_possessive_badge_vs"]["permit"]["badge_only"] == ["A"]
    assert comparison["b0_possessive_badge_vs"]["voucher"]["both"] == ["A"]
    with pytest.raises(ValueError, match="incomplete"):
        audit.matched(rows[:2])
    with pytest.raises(ValueError, match="duplicate"):
        audit.matched(rows + rows[:1])


def test_repeat_check_does_not_impute_unobserved_readouts_or_edits():
    ref = {"prefix_ids": [7], "b0": {"continuation_token_ids": [8]}, "write_verified": False}
    current = dict(ref, write_verified=True, counterfactual={"continuation_token_ids": [9]})
    assert audit.compare_anchor(current, ref) == {
        "prefix_equal": True, "raw_readout_equal": None, "b0_equal": True,
        "availability_equal": False, "edited_equal": None,
    }


def test_frozen_noun_study_reprojects_without_a_worker():
    directory = study.ROOT / "results/first_object_nouns_20261216"
    report = audit.project(directory)
    saved = json.loads((directory / "projection.json").read_bytes())
    assert saved.pop("token_check")["verified_outputs"] == 37
    assert report == saved
    assert [report["by_input"][key]["all_names_pass"] for key in ("repeats", "new")] == [5, 16]
    overall = report["overall"]
    assert (overall["b0_pass"], overall["writes"], overall["article_wins"]) == (14, 13, 12)
    assert (overall["eligible_possessive_failures"], len(overall["possessive_rescues"])) == (9, 6)
    assert set(overall["gains"]) - set(overall["possessive_rescues"]) == {"noun_1_0_give_badge"}
    assert not overall["losses"]
    assert len(report["matched"]["all_three_probed"]) == 3
    assert report["by_block"]["1"]["common_support"]["badge"]["inputs"] == 0
    assert len(report["anchors"]) == 8
    assert all(a["raw_readout_equal"] and a["b0_equal"] for a in report["anchors"].values())


def test_frozen_noun_token_audit_and_suffix_corruption(tmp_path):
    local = os.environ.get("SIL_AUDIT_TOKENIZER_JSON")
    if not local:
        pytest.skip("set SIL_AUDIT_TOKENIZER_JSON to verify the local study tokenizer")
    tokenizer = Path(local)
    directory = study.ROOT / "results/first_object_nouns_20261216"
    assert audit.project(directory, tokenizer) == json.loads((directory / "projection.json").read_bytes())

    run = json.loads((directory / "results.json").read_bytes())
    suffix = run["cases"][0]["counterfactual"]["continuation_token_ids"]
    assert len(suffix) > 1 and suffix[-1] != study.cross.trial.ARTICLE_ID
    suffix[-1] = study.cross.trial.ARTICLE_ID
    (tmp_path / "manifest.json").write_bytes((directory / "manifest.json").read_bytes())
    (tmp_path / "results.json").write_text(json.dumps(run))
    with pytest.raises(ValueError, match="different output token IDs"):
        audit.project(tmp_path, tokenizer)


def test_incomplete_or_unverified_study_cannot_be_projected():
    directory = study.ROOT / "results/first_object_nouns_20261216"
    plan = json.loads((directory / "manifest.json").read_bytes())
    run = json.loads((directory / "results.json").read_bytes())
    with pytest.raises(ValueError, match="complete offline run"):
        audit.summarize(plan, dict(run, status="running"), {})
    run["cases"][0]["counterfactual"]["state_restored"] = False
    with pytest.raises(ValueError, match="unverified first-object arm"):
        audit.summarize(plan, run, {})
