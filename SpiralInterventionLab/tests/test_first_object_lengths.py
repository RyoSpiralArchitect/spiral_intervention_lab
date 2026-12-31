from collections import Counter
from itertools import product
import json

import pytest

from scripts import audit_first_object_lengths as audit
from scripts import run_first_object_lengths as study


def test_length_cross_is_balanced_within_each_block_and_action():
    rows = study.cohort()
    assert len(rows) == len({r["case_id"] for r in rows}) == 32
    assert [r["cell"] for r in rows[:8]] == ["1/1"] * 8
    assert [r["cell"] for r in rows[-8:]] == ["2/2"] * 8
    assert study.cross.overlap_check(rows, study.cross.cohort())["source"] == 12
    singles = {"Jonas", "Lars", "Boris", "Felix"}
    cells = Counter()
    pairs = set()
    for row in rows:
        first, second = row["frames_evaluation_only"]
        a, b = first[3], second[0]
        assert (row["recipient_tokens"], row["agent2_tokens"]) == (1 + (a not in singles), 1 + (b not in singles))
        assert row["cell"] == f"{row['recipient_tokens']}/{row['agent2_tokens']}"
        cells[row["block"], first[1], row["cell"], row["swapped"]] += 1
        pairs.add((a, b, first[1]))
    assert cells == Counter(product((0, 1), ("send", "give"), ("1/1", "1/2", "2/1", "2/2"), (True, False)))
    assert len(pairs) == 32 and pairs == {(b, a, v) for a, b, v in pairs}


@pytest.mark.parametrize("signal,recipient,expected", [
    ("other_roster_name", "Jonas", False),
    ("other_roster_name", "Ugo", True),
    ("source_recipient", "Lars", False),
    ("ambiguous_or_split", "Ugo", False),
    ("not_roster_initial", "Ugo", False),
    ("no_window", None, False),
])
def test_length_choice_is_pre_suffix_and_abstains_on_fragments(signal, recipient, expected):
    roster = {"Ugo": [549, 3427], "Jonas": [69186], "Lars": [59276]}
    row = {"observation": {"signal": signal, "source_recipient": recipient}}
    study.record_length_choice(row, roster)
    assert row["split_recipient_only"] is expected
    row["b0"] = {}
    study.record_length_choice(row, roster)
    row["split_recipient_only"] = not expected
    with pytest.raises(ValueError, match="changed"):
        study.record_length_choice(row, roster)
    del row["split_recipient_only"]
    with pytest.raises(ValueError, match="late"):
        study.record_length_choice(row, roster)


RECEIPT = study.ROOT / "results/first_object_lengths_20261215"


def test_frozen_roster_can_distinguish_singleton_roles_without_forcing_a_live_winner():
    plan = json.loads((RECEIPT / "manifest.json").read_bytes())
    ids = plan["roster_ids"]
    roster = tuple((k, tuple(v)) for k, v in ids.items())
    disagreements = Counter()
    for case in plan["cases"]:
        (first, verb, _, recipient), (second, *_) = case["frames_evaluation_only"]
        slot = study.cross.FirstObjectWindow(first, verb, recipient, roster)
        for name in (recipient, second):
            obs = slot.observe(f" {first} {verb}s", ids[name][0])
            row = {"observation": obs}
            study.record_length_choice(row, ids)
            choices = study.cross.audit.project(obs, case["source"])
            kind = audit.classify_winner(case, row, ids)
            if len(ids[name]) > 1:
                assert kind == "ambiguous_or_split" and not choices["all_complete_names"]
            elif name == recipient:
                assert kind == "source_recipient" and not choices["mismatch_only"]
            else:
                assert kind == "wrong_second_agent" and choices["mismatch_only"]
            if choices["mismatch_only"] != row[audit.LENGTH]:
                assert name == second
                disagreements[case["cell"]] += 1
    assert disagreements == {"1/1": 8}


def test_frozen_inputs_but_no_inference_is_not_a_negative_measurement():
    manifest = (RECEIPT / "manifest.json").read_bytes()
    assert study.cross.sha(manifest) == audit.FROZEN_SHA
    assert json.loads(manifest)["cases"] == json.loads(json.dumps(study.cohort()))
    stopped = json.loads((RECEIPT / "results.json").read_bytes())
    assert stopped["manifest_sha256"] == audit.FROZEN_SHA
    assert (stopped["status"], stopped["error_type"], stopped["error"]) == (
        "error", "ForwardLimit", "disk_below_predeclared_10_gib_floor")
    first, = stopped["cases"]
    assert first["forwards"] == {} and first["write_verified"] is False
    assert stopped["provider_calls"] == 0 and not {"b0", "counterfactual"}.intersection(first)
    with pytest.raises(ValueError, match="complete offline run"):
        audit.project(RECEIPT)


def test_completed_length_cross_keeps_downstream_repairs_out_of_primary_endpoint():
    completed = study.ROOT / "results/first_object_lengths_20261216"
    assert (completed / "manifest.json").read_bytes() == (RECEIPT / "manifest.json").read_bytes()
    saved = json.loads((completed / "projection.json").read_bytes())
    token_check = saved.pop("token_check")
    assert audit.project(completed) == saved
    assert token_check["verified_outputs"] == saved["total_cases"] + sum(
        row["counterfactual"] is not None for row in saved["cases"]) == 43
    assert saved["primary"] == {
        "status": "untested", "one_one_inputs": 8, "wrong_second_agent": 0,
        "eligible_failures": 0, "rescues": [], "other_singleton_mismatches": [],
    }
    assert saved["cells"]["1/1"]["article_rescues"] == ["len_0_11_0_give"]
    assert saved["role_vs_length_disagreements"] == []
    rules = saved["projections"]
    assert rules[audit.LENGTH] == rules["mismatch_only"]
    assert rules["mismatch_only"]["rescues"] == ["len_0_21_0_send"]
    assert Counter(row["winner_kind"] for row in saved["cases"] if row["article_rescue"]) == {
        "source_recipient": 3, "wrong_second_agent": 1,
    }


def test_missing_first_continuation_cannot_reduce_the_total_by_25():
    completed = study.ROOT / "results/first_object_lengths_20261216"
    plan, run = [json.loads((completed / name).read_bytes()) for name in ("manifest.json", "results.json")]
    first = run["cases"][0]
    assert first["forwards"].pop("continuation") == {"attempted": 25, "completed": 25}
    with pytest.raises(ValueError, match="forward totals differ from final branch"):
        audit.summarize(plan, run)


def test_discriminating_rescue_requires_an_actual_failure_with_the_second_agent():
    row = {"case_id": "example", "cell": "1/1", "recipient_tokens": 1, "winner_kind": "wrong_second_agent",
           "article_rescue": False, "b0": {"axes_pass": True}}
    assert audit.endpoint([row])["status"] == "untested"
    row["b0"]["axes_pass"] = False
    assert audit.endpoint([row])["status"] == "not_observed"
    row["article_rescue"] = True
    assert audit.endpoint([row])["rescues"] == ["example"]
    row["winner_kind"] = "other_wrong_name"
    assert audit.endpoint([row])["other_singleton_mismatches"] == ["example"]
    assert audit.endpoint([row])["status"] == "untested"


def test_prior_cross_repairs_are_not_one_one_rescues():
    # Retrospective fixture only: the length policy was not frozen for the prior run.
    plan = json.loads(study.PREVIOUS.read_bytes())
    run = json.loads(study.PREVIOUS.with_name("results.json").read_bytes())
    roster = plan["roster_ids"] = json.loads((RECEIPT / "manifest.json").read_bytes())["roster_ids"]
    for case, row in zip(plan["cases"], run["cases"], strict=True):
        first, second = case["frames_evaluation_only"]
        count = len(roster[first[3]])
        case.update(recipient_tokens=count, cell=f"{count}/{len(roster[second[0]])}")
        row[audit.LENGTH] = row["choices"]["all_complete_names"] and count > 1
    checked = audit.summarize(plan, run)
    assert checked["primary"]["status"] == "untested"
    assert checked["cells"]["2/1"]["article_rescues"] == ["cross_0_0_send", "cross_0_0_give"]
    assert checked["role_vs_length_disagreements"] == []
    assert checked["projections"][audit.LENGTH] == checked["projections"]["mismatch_only"]
    run["cases"][0][audit.LENGTH] = False
    with pytest.raises(ValueError, match="length choice"):
        audit.summarize(plan, run)
    run["cases"][0][audit.LENGTH] = True
    roster["Lars"] = [999999]
    with pytest.raises(ValueError, match="roster winner"):
        audit.summarize(plan, run)
