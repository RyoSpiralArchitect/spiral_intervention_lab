import json

import pytest

from SpiralInterventionLab.runtime import reach_datasheet


def push(case_id, token, cap, gap, closure, first, piece=",", kind="readout"):
    return {"recipe_id": f"{case_id}:{kind}:{token}@{cap}", "kind": kind, "component": kind, "cap": cap,
            "status": "ok", "sources": [{"token_id": token, "piece": piece}], "first_token_id": first,
            "readout": {"edited_winner": first, "rows": [{"token_id": token, "baseline_gap_to_fixed_winner": gap,
                                                          "edited_gap_to_fixed_winner": gap - closure}]}}


def errored(case_id, token, cap, piece=","):
    """An errored push as the table runner records it: no first token, readout or top-5."""
    return {"recipe_id": f"{case_id}:readout:{token}@{cap}", "kind": "readout", "component": "readout",
            "sources": [{"token_id": token, "piece": piece}], "cap": cap, "status": "error",
            "error_type": "RuntimeError", "error": "contract_write_outside_tolerance"}


def case(case_id, winner=1603, pushes=(), eligible=(11, 1418, 627)):
    return {"case_id": case_id, "status": "ok", "b0_winner_id": winner, "b0": {"first_token_id": winner},
            "eligible_sources": [{"token_id": t} for t in eligible], "pushes": list(pushes)}


def pool():
    """Six ' before'-top cases where ',' closes 1.6-2.1 logits, and one ','-top case."""
    cases = [case(f"c{i}", pushes=[push(f"c{i}", 11, 0.08, 1.0 + 0.2 * i, 1.6 + 0.1 * i,
                                        11 if 1.6 + 0.1 * i > 1.0 + 0.2 * i else 1603)]) for i in range(6)]
    cases.append(case("top", winner=11, pushes=[push("top", 11, 0.08, 0.0, 0.0, 11),
                                                 push("top", 1418, 0.08, 3.0, 2.5, 11, piece=" while")]))
    return cases


def test_version_and_calibration_constants():
    assert reach_datasheet.VERSION == "structural_reach_datasheet_v3"
    assert reach_datasheet.MIN_N == 5 and reach_datasheet.QUANTUM == 1 / 64


def test_rows_separate_already_top_targets_and_top1_classes():
    rows = reach_datasheet.table_rows(pool())
    top = [r for r in rows if r["case_id"] == "top"]
    assert [r["already_top"] for r in top] == [True, False]
    assert {r["top1_class"] for r in top} == {"source_token"}
    assert {r["top1_class"] for r in rows if r["case_id"] != "top"} == {"other"}
    # The ' while' push left ',' on top: a change to neither B0's token nor its target.
    assert top[1]["third_token"] is False and top[1]["target_became_next"] is False
    assert top[0]["recipe_id"] == "top:readout:11@0.08" and top[0]["first_token_changed"] is False


def test_rows_skip_errored_pushes_and_keep_already_top_first_token_changes():
    cases = [case("e", pushes=[errored("e", 11, 0.08), push("e", 11, 0.12, 1.0, 2.4, 11)]),
             case("t", winner=11, pushes=[push("t", 11, 0.08, 0.0, 0.0, 627, piece=",")])]
    rows = reach_datasheet.table_rows(cases)
    assert [(r["case_id"], r["cap"]) for r in rows] == [("e", 0.12), ("t", 0.08)]
    already = rows[1]
    # The target was already on top, yet the first token moved to a third token.
    assert already["already_top"] and already["first_token_changed"] and already["third_token"]


def test_build_excludes_already_top_rows_and_hashes_the_sheet():
    sheet = reach_datasheet.build(reach_datasheet.table_rows(pool()), cap=0.08, provenance={"pool": "toy"})
    comma = sheet["readout"]["11|other"]
    assert sheet["version"] == "structural_reach_datasheet_v3"
    assert comma["closure_logits"]["n"] == 6 and comma["closure_logits"]["min"] == pytest.approx(1.6)
    assert sheet["readout"]["11|source_token"] == {"token_id": 11, "piece": ",", "top1_class": "source_token",
                                                   "closure_logits": None, "already_top": 1,
                                                   "already_top_first_token_changes": 0,
                                                   "target_became_next": 0, "third_token_changes": 0}
    reach_datasheet.verify(sheet, cap=0.08)
    with pytest.raises(ValueError, match="cap"):
        reach_datasheet.verify(sheet, cap=0.1)
    with pytest.raises(ValueError, match="tampered"):
        reach_datasheet.verify({**sheet, "min_n": 1}, cap=0.08)
    with pytest.raises(ValueError, match="tampered"):
        reach_datasheet.verify({**sheet, "version": "structural_reach_datasheet_v2"}, cap=0.08)
    text = json.dumps({k: v for k, v in sheet.items() if k != "provenance"})
    assert "joint_success" not in text and "output" not in text and '"c1"' not in text


def test_build_counts_already_top_changes_and_third_token_flips_over_every_readout():
    cases = pool() + [
        # ',' already on top, but the push emitted '.': an already-top first-token change and a third token.
        case("top2", winner=11, pushes=[push("top2", 11, 0.08, 0.0, 0.0, 627)]),
        # ',' not on top: the push emitted ' while', neither B0's token nor its target.
        case("third", pushes=[push("third", 11, 0.08, 1.0, 1.5, 1418)])]
    sheet = reach_datasheet.build(reach_datasheet.table_rows(cases), cap=0.08, provenance={})
    top = sheet["readout"]["11|source_token"]
    assert top["already_top"] == 2 and top["already_top_first_token_changes"] == 1
    assert top["third_token_changes"] == 1 and top["closure_logits"] is None
    other = sheet["readout"]["11|other"]
    assert other["third_token_changes"] == 1 and other["closure_logits"]["n"] == 7


def test_leave_one_out_and_patch_cap_are_explicit():
    rows = reach_datasheet.table_rows(pool()) + [
        {"case_id": "c0", "kind": "patch", "cap": 0.12, "first_token_changed": False}]
    sheet = reach_datasheet.build(rows, cap=0.08, provenance={}, patch_rows=rows, patch_cap=0.12, exclude_case="c0")
    assert sheet["readout"]["11|other"]["closure_logits"]["n"] == 5
    assert sheet["patch"] == {"cap_measured": 0.12, "n": 0, "first_token_changes": 0}
    assert sheet["provenance"]["excluded_case"] == "c0"


def test_entries_band_reach_and_the_rule_skips_endings_tops_and_uncalibrated():
    sheet = reach_datasheet.build(reach_datasheet.table_rows(pool()), cap=0.08, provenance={})
    recipes = [{"recipe_id": r, "kind": "readout", "sources": [{"token_id": t, "piece": p}]}
               for r, t, p in (("comma", 11, ","), ("while", 1418, " while"), ("stop", 627, ".\n"))]

    def entries(gaps, top=None):
        rows = [{"token_id": t, "gap_to_top1": g, "is_greedy_token": t == top} for t, g in gaps.items()]
        return [reach_datasheet.recipe_entry(r, rows, sheet, case_top1_class="other") for r in recipes]

    near = entries({11: 1.2, 1418: 3.0, 627: 0.1})
    assert [e["reach"] for e in near] == ["likely", "uncalibrated", "uncalibrated"]
    assert near[2]["ends_output"] and near[0]["closure_logits"]["n"] == 6
    assert reach_datasheet.rule_choice(recipes, near) == "comma"
    assert entries({11: 1.8, 1418: 3.0, 627: 0.1})[0]["reach"] == "borderline"
    far = entries({11: 2.5, 1418: 3.0, 627: 0.1})
    assert far[0]["reach"] == "unlikely" and reach_datasheet.rule_choice(recipes, far) is None
    top = entries({11: 0.0, 1418: 3.0, 627: 0.1}, top=11)
    assert top[0]["reach"] == "already_top" and reach_datasheet.rule_choice(recipes, top) is None
    patch = reach_datasheet.recipe_entry({"kind": "patch", "sources": []}, [], sheet, case_top1_class="other")
    assert patch == {"cap_measured": None, "first_token_changes": 0, "n": 0}
    # What the controller sees is unchanged by the tie bookkeeping.
    assert set(near[0]) == {"cap", "target_gap_to_top1", "target_is_top1", "top1_class", "closure_logits", "reach",
                            "ends_output"}


def test_gate_ties_sit_exactly_on_a_band_edge():
    closure = {"n": 6, "min": 1.6, "median": 1.85, "max": 2.1}
    assert reach_datasheet.gate_tie(1.6, closure) and reach_datasheet.gate_tie(2.1, closure)
    assert not reach_datasheet.gate_tie(1.8, closure) and not reach_datasheet.gate_tie(2.1 + 1 / 128, closure)
    assert not reach_datasheet.gate_tie(1.6, {**closure, "n": 4}) and not reach_datasheet.gate_tie(None, closure)
    assert not reach_datasheet.gate_tie(1.6, None)
    sheet = reach_datasheet.build(reach_datasheet.table_rows(pool()), cap=0.08, provenance={})
    maximum = sheet["readout"]["11|other"]["closure_logits"]["max"]
    comma = {"recipe_id": "comma", "kind": "readout", "sources": [{"token_id": 11, "piece": ","}]}
    rows = [{"token_id": 11, "gap_to_top1": maximum, "is_greedy_token": False}]
    entry = reach_datasheet.recipe_entry(comma, rows, sheet, case_top1_class="other")
    # A gap equal to the max is 'unlikely' (strict '<'); the tie is reported apart from the packet.
    assert entry["reach"] == "unlikely" and "gate_tie" not in entry
    assert reach_datasheet.recipe_gate_tie(comma, rows, sheet, case_top1_class="other")
    top_rows = [{"token_id": 11, "gap_to_top1": maximum, "is_greedy_token": True}]
    assert not reach_datasheet.recipe_gate_tie(comma, top_rows, sheet, case_top1_class="other")
    assert not reach_datasheet.recipe_gate_tie({"kind": "patch", "sources": []}, rows, sheet, case_top1_class="other")
