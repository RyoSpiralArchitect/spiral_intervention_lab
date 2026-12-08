import hashlib
import io
import json
import tarfile
from fractions import Fraction

import pytest

from SpiralInterventionLab.examples import structural_table_io
from SpiralInterventionLab.examples import summarize_structural_table as report
from SpiralInterventionLab.examples.run_hygiene import REPO
from SpiralInterventionLab.runtime import reach_datasheet

B0_TOKEN, COMMA, WHILE, STOP, WHEREAS = 1603, 11, 1418, 627, 20444
CONTROLLERS = ["controller", "controller_mechanics", "controller_datasheet"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- synthetic table rows


def branch(token, ok, ok_v1=None, output=None):
    return {"first_token_id": token, "joint_success": ok, "output": output or f"out{token}", "constraints_ok": ok,
            "role_status": "pass", "evaluation_v1": {"joint_success": ok if ok_v1 is None else ok_v1},
            "baseline_logits_sha256": ["a", "a"], "baseline_repeat_max_abs_logit_delta": 0.0}


def push(case_id, token, cap, gap, closure, first, piece=","):
    return {"recipe_id": f"{case_id}:{token}@{cap}", "kind": "readout", "component": "readout", "cap": cap,
            "status": "ok", "sources": [{"token_id": token, "piece": piece}], "first_token_id": first,
            "edited_winner_matches_first_token": True,
            "readout": {"edited_winner": first, "rows": [{"token_id": token, "baseline_gap_to_fixed_winner": gap,
                                                          "edited_gap_to_fixed_winner": gap - closure}]}}


def patch(case_id, component, cap, first):
    return {"recipe_id": f"{case_id}:{component}@{cap}", "kind": "patch", "component": component, "cap": cap,
            "status": "ok", "sources": [{"token_id": COMMA, "piece": ","}, {"token_id": WHILE, "piece": " while"}],
            "first_token_id": first, "edited_winner_matches_first_token": True,
            "readout": {"edited_winner": first, "rows": []}}


def errored(case_id, token, cap, piece=","):
    """An errored push as the table runner records it: no first token, readout or top-5."""
    return {"recipe_id": f"{case_id}:{token}@{cap}", "kind": "readout", "component": "readout", "cap": cap,
            "sources": [{"token_id": token, "piece": piece}], "status": "error", "error_type": "RuntimeError",
            "error": "push_failed"}


def case(case_id, *, b0_ok, comma_gap, comma_ok, split="rescue", index=0, while_gap=None):
    """B0 emits ' before'; a ',' push closes 20 logits per unit of cap, a ' while' push 50."""
    caps = (0.04, 0.08, 0.12)
    pushes = [push(case_id, COMMA, c, comma_gap, 20 * c, COMMA if 20 * c > comma_gap else B0_TOKEN) for c in caps]
    readout_rows = [{"token_id": COMMA, "gap_to_top1": comma_gap, "is_greedy_token": False}]
    eligible = [{"token_id": COMMA, "piece": ","}]
    outcomes = [{**branch(COMMA, comma_ok), "push_first_token_id": COMMA, "role": "outcome", "cap": 0.08}]
    if while_gap is not None:
        pushes += [push(case_id, WHILE, c, while_gap, 50 * c, WHILE if 50 * c > while_gap else B0_TOKEN, " while")
                   for c in caps]
        readout_rows.append({"token_id": WHILE, "gap_to_top1": while_gap, "is_greedy_token": False})
        eligible.append({"token_id": WHILE, "piece": " while"})
        outcomes.append({**branch(WHILE, True), "push_first_token_id": WHILE, "role": "outcome", "cap": 0.08})
    return {"case_id": case_id, "split": split, "pool_index": index, "status": "ok", "boundary_found": True,
            "b0": branch(B0_TOKEN, b0_ok), "b0_winner_id": B0_TOKEN, "pushes": pushes, "outcomes": outcomes,
            "structure_readout": readout_rows, "eligible_sources": eligible, "decomposition_mismatches": [],
            "state_restored": True, "packets": {}, "source": "In order to finish before dusk, A should x."}


def pool():
    return [case("fail_near", b0_ok=False, comma_gap=1.0, comma_ok=True, index=0),
            case("fail_far", b0_ok=False, comma_gap=2.0, comma_ok=True, index=1),
            case("ok_far", b0_ok=True, comma_gap=2.2, comma_ok=False, index=2),
            case("fail_while", b0_ok=False, comma_gap=3.0, comma_ok=False, index=3, while_gap=3.5)]


def mk(case_id, index=0, *, split="rescue", b0_ok=False, b0_ok_v1=None, winner=B0_TOKEN, readouts=(), caps=(0.08,),
       outcomes=None, patches=(), packet_caps=(), source="Before noon, A x, B y."):
    """Readouts are (token, piece, gap, closure); closure is one number or {cap: closure}. Outcomes map an
    emitted first token to ok or (ok, ok_v1). Packets list patches, then readouts, as the table stores them."""
    pushes, structure, eligible = [], [], []
    for token, piece, gap, closure in readouts:
        structure.append({"token_id": token, "gap_to_top1": gap, "is_greedy_token": token == winner})
        eligible.append({"token_id": token, "piece": piece})
        for cap in caps:
            amount = closure[cap] if isinstance(closure, dict) else closure
            pushes.append(push(case_id, token, cap, gap, amount, token if token == winner or amount > gap else winner,
                               piece))
    pushes += [patch(case_id, component, cap, winner) for component, cap in patches]
    outs = [{**branch(t, *(ok if isinstance(ok, tuple) else (ok,))), "push_first_token_id": t, "role": "outcome",
             "cap": 0.08, "representative_recipe_id": f"{case_id}:{t}"} for t, ok in (outcomes or {}).items()]
    row = {"case_id": case_id, "split": split, "pool_index": index, "status": "ok", "boundary_found": True,
           "b0": branch(winner, b0_ok, b0_ok_v1), "b0_winner_id": winner, "pushes": pushes, "outcomes": outs,
           "structure_readout": structure, "eligible_sources": eligible, "decomposition_mismatches": [],
           "state_restored": True, "packets": {}, "source": source}
    for cap in packet_caps:
        offered = [p for p in pushes if p["kind"] == "patch" and p["cap"] == cap] + [
            p for p in pushes if p["kind"] == "readout" and p["cap"] == cap]
        row["packets"][f"{cap:.2f}"] = {"case_id": case_id, "recipes": [
            {k: p[k] for k in ("recipe_id", "kind", "component", "sources")} for p in offered]}
    return row


def sheet_with(strata, cap=0.08):
    """A sheet from calibration closures: {(token, piece, top1_class): [closure, ...]}."""
    rows = [{"case_id": f"cal{i}", "recipe_id": None, "kind": "readout", "cap": cap, "top1_class": klass,
             "first_token_changed": True, "third_token": False, "token_id": token, "piece": piece,
             "already_top": False, "baseline_gap": 0.0, "edited_gap": -c, "closure": c, "tie": False,
             "target_became_next": True}
            for (token, piece, klass), closures in strata.items() for i, c in enumerate(closures)]
    return reach_datasheet.build(rows, cap=cap, provenance={"calibration": "synthetic"})


def calibrated(cases, cap=0.08):
    rows = reach_datasheet.table_rows(report.measured(cases))
    many = [dict(r, case_id=f"{r['case_id']}#{k}") for k in range(5) for r in rows]
    return reach_datasheet.build(many, cap=cap, provenance={})


def choice(case_id, arm, sample, status, recipe_id=None):
    return {"case_id": case_id, "arm": arm, "sample": sample, "status": status, "recipe_id": recipe_id,
            "packet_sha256": "packet:x"}


# ---------------------------------------------------------------- synthetic run directories


SNAPSHOT = {path: (REPO / path).read_bytes() for path in report.ANALYSIS_SOURCES}


def write_part(root, name, cases, *, evaluator="ev", sources=None, status="complete"):
    part = root / name
    part.mkdir(parents=True)
    files = SNAPSHOT if sources is None else sources
    with tarfile.open(part / "source_snapshot.tgz", "w:gz") as archive:
        for path, data in files.items():
            member = tarfile.TarInfo(path)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    digest = sha((root / "manifest.json").read_bytes())
    (part / "results.json").write_text(json.dumps({
        "manifest_sha256": digest, "status": status, "cases": cases, "checkpoint_sha256_verified": {"m": "1"},
        "imported_repo_modules_sha256": {"SpiralInterventionLab/a.py": "1"}}))
    (part / "execution_plan.json").write_text(json.dumps({
        "manifest_sha256": digest, "code_sha256": {path: sha(data) for path, data in files.items()},
        "device": "mps", "dtype": "float16", "mps_memory_fraction": 0.85, "evaluator_sha256": evaluator,
        "startup": {"user_site": False}}))
    (part / "environment.json").write_text(json.dumps({"torch": "2"}))
    return part


def write_table(root, cases, *, name="known16", caps=(0.08,), patch_caps=(), patch_scope="all", packet_caps=(),
                references=None, plan=None, case_set=None, sources=None):
    manifest = {"version": "structural_first_token_table_v1", "case_set": {"name": name, **(case_set or {})},
                "cases": [{"case_id": c["case_id"], "split": c["split"], "source": c["source"]} for c in cases],
                "caps": list(caps), "patch_caps": list(patch_caps), "patch_scope": patch_scope,
                "packet_caps": list(packet_caps), "references": references or {}, "evaluator_sha256": "ev"}
    if plan is not None:
        manifest["analysis_plan"] = plan
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    write_part(root, f"part_000_{len(cases):03d}_r1", cases, sources=sources)
    return manifest


def old_case(row, recipe_id, *, output=None, recipe_ids=None, extra=None):
    """A PR #39 receipt case whose fixed_readout row matches the table's push ``recipe_id``."""
    mine = next(p for p in row["pushes"] if p["recipe_id"] == recipe_id)
    fixed = {"status": "ok", "recipe_kind": mine["kind"], "recipe_component": mine["component"],
             "first_token_id": mine["first_token_id"], "readout": mine["readout"],
             "output": output if output is not None else report.outcome(row, mine["first_token_id"])["output"],
             "command": {"edits": [{"id": recipe_id, "meta": {"relative_write_cap": mine["cap"]}}]}}
    return {"case_id": row["case_id"], "boundary_found": True, "recipe_ids": recipe_ids, "calibration_matrix": [],
            "policies": {"b0": {"status": "ok", "baseline_logits_sha256": row["b0"]["baseline_logits_sha256"],
                                "output": row["b0"]["output"]}, "fixed_readout": fixed, **(extra or {})}}


def old_row(recipe_id, kind, cap, component=None):
    return {"status": "ok", "recipe_kind": kind, "recipe_component": component or kind, "first_token_id": 1,
            "readout": {"rows": []}, "output": "old", "command": {"edits": [{"id": recipe_id,
                                                                             "meta": {"relative_write_cap": cap}}]}}


def receipt(path, cases=(), rows=()):
    body = {"cases": list(cases)} if cases else {}
    if rows:
        body["rows"] = list(rows)
    path.write_text(json.dumps(body))
    return {str(path): sha(path.read_bytes())}


def table_manifest(cases, references, **settings):
    return {"cases": [{"case_id": c["case_id"]} for c in cases], "references": references,
            "caps": settings.get("caps", [0.08]), "patch_caps": settings.get("patch_caps", []),
            "patch_scope": settings.get("patch_scope", "all"), "packet_caps": settings.get("packet_caps", [0.08])}


# ---------------------------------------------------------------- selector, plan, sources


def test_cases_come_from_the_shared_selector():
    assert report.load_table is structural_table_io.load_table
    assert report.measured is structural_table_io.measured


def test_the_manifest_analysis_plan_must_equal_the_analyzer_constants():
    plan = report.analysis_plan()
    assert plan == {"r_star_candidates": [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10], "r_star_default": 0.08,
                    "r_star_margin": 2, "datasheet_min_n": 5, "quantum": 1 / 64}
    assert report.check_analysis_plan({"analysis_plan": json.loads(json.dumps(plan))})["in_manifest"]
    assert report.check_analysis_plan({})["in_manifest"] is False
    for changed in ({**plan, "r_star_margin": 1}, {**plan, "datasheet_min_n": 4}, {**plan, "extra": 1}):
        with pytest.raises(ValueError, match="analysis_plan"):
            report.check_analysis_plan({"analysis_plan": changed})


def test_analysis_sources_are_compared_with_each_contributing_part_snapshot(tmp_path):
    cases = [mk("a", 0, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True})]
    write_table(tmp_path / "same", cases)
    _manifest, _cases, binding = report.load_table(tmp_path / "same")
    same = report.analysis_sources(tmp_path / "same", binding)
    assert same["all_equal"] and same["equal_to_part_snapshots"] == {"part_000_001_r1": {p: True for p in SNAPSHOT}}
    stale = {**SNAPSHOT, report.ANALYSIS_SOURCES[1]: b"MIN_N = 4\n"}
    write_table(tmp_path / "stale", cases, sources=stale)
    _manifest, _cases, binding = report.load_table(tmp_path / "stale")
    drift = report.analysis_sources(tmp_path / "stale", binding)
    assert not drift["all_equal"] and drift["equal_to_part_snapshots"]["part_000_001_r1"][report.ANALYSIS_SOURCES[1]] is False


# ---------------------------------------------------------------- reproduction gate


def test_reproduction_passes_only_when_every_expected_comparison_matches(tmp_path):
    row = mk("a", 0, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True}, packet_caps=(0.08,))
    ids = [r["recipe_id"] for r in row["packets"]["0.08"]["recipes"]]
    # A patch at 0.08 is not expected: the table pushed no patches. A case the table never listed is ignored.
    references = receipt(tmp_path / "old.json", [
        old_case(row, "a:11@0.08", recipe_ids=ids, extra={"fixed": old_row("a:patch", "patch", 0.08)}),
        {**old_case(row, "a:11@0.08"), "case_id": "not_in_this_table"}])
    checks = report.reproduce(table_manifest([row], references), [row])
    assert checks["go_no_go"] and checks["mismatches"] == [] and checks["reasons"] == []
    assert checks["expected"] == checks["compared"] == {
        "boundary_found": 1, "b0_logits": 1, "b0_output": 1, "recipe_ids": 1, "pushes": 1, "outputs": 1,
        "screen_boundary_found": 0, "screen_b0_output": 0}
    with pytest.raises(ValueError, match="changed"):
        report.reproduce(table_manifest([row], {str(tmp_path / "old.json"): "0" * 64}), [row])


def test_reproduction_reports_missing_recipes_cases_packets_and_errors(tmp_path):
    row = mk("a", 0, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True}, packet_caps=(0.08,))
    absent = mk("z", 1, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True})
    # The PR #39 readout's id drifted, so the table lacks it; nothing is compared, which is not a pass.
    drifted = old_case(row, "a:11@0.08", recipe_ids=["structural-contract:OLD"])
    drifted["policies"]["fixed_readout"]["command"]["edits"][0]["id"] = "structural-contract:OLD"
    references = receipt(tmp_path / "old.json", [drifted, old_case(absent, "z:11@0.08")])
    checks = report.reproduce(table_manifest([row, absent], references), [row])
    assert ["a", "recipe_missing", "structural-contract:OLD"] in checks["mismatches"]
    assert ["a", "recipe_ids", "0.08"] in checks["mismatches"] and ["z", "case_not_measured"] in checks["mismatches"]
    assert checks["compared"]["pushes"] == 0 and checks["expected"]["pushes"] == 2
    assert not checks["go_no_go"] and "no_push_compared" in checks["reasons"]
    assert "not_compared:pushes" in checks["reasons"]
    broken = mk("a", 0, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True})
    broken["pushes"][0] = errored("a", COMMA, 0.08)
    references = receipt(tmp_path / "old2.json", [old_case(row, "a:11@0.08")])
    checks = report.reproduce(table_manifest([broken], references, packet_caps=[]), [broken])
    assert checks["mismatches"] == [["a", "push_error", "a:11@0.08"]] and not checks["go_no_go"]
    nopacket = mk("a", 0, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True})
    references = receipt(tmp_path / "old3.json", [old_case(row, "a:11@0.08", recipe_ids=ids_of(row))])
    checks = report.reproduce(table_manifest([nopacket], references), [nopacket])
    assert checks["mismatches"] == [["a", "packet_missing", "0.08"]]


def ids_of(row):
    return [r["recipe_id"] for r in row["packets"]["0.08"]["recipes"]]


def test_reproduction_expects_patches_by_the_frozen_scope(tmp_path):
    rows = [mk("spot", 0, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True}),
            mk("plain", 1, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True})]
    olds = [old_case(r, f"{r['case_id']}:11@0.08", extra={
        "fixed": old_row(f"{r['case_id']}:orth", "patch", 0.08, "common_orthogonal"),
        "random": old_row(f"{r['case_id']}:common", "patch", 0.08, "common")}) for r in rows]
    references = receipt(tmp_path / "old.json", olds)
    checks = report.reproduce(table_manifest(rows, references, patch_caps=[0.08], patch_scope="orthogonal_plus_spot_checks",
                                             packet_caps=[]), rows)
    missing = sorted(m[2] for m in checks["mismatches"] if m[1] == "recipe_missing")
    # Pool index 0 is a spot-check case (all patches); pool index 1 pushed only the orthogonal patch.
    assert missing == ["plain:orth", "spot:common", "spot:orth"]
    checks = report.reproduce(table_manifest(rows, references, patch_caps=[0.12], packet_caps=[]), rows)
    assert checks["go_no_go"] and checks["expected"]["pushes"] == 2


def test_reproduction_checks_screen_rows_and_invalid_cases(tmp_path):
    a = mk("a", 0, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True})
    b = {**mk("b", 1), "boundary_found": False}
    references = receipt(tmp_path / "screen.json", rows=[
        {"case_id": "a", "boundary_found": True, "output": a["b0"]["output"]},
        {"case_id": "b", "boundary_found": True, "output": "x"}, {"case_id": "other", "boundary_found": True}])
    references.update(receipt(tmp_path / "old.json", [old_case(a, "a:11@0.08")]))
    checks = report.reproduce(table_manifest([a, b], references, packet_caps=[]), [a, b])
    assert checks["mismatches"] == [["b", "screen_boundary_found"]]
    assert checks["expected"]["screen_b0_output"] == 2 and checks["compared"]["screen_b0_output"] == 1
    invalid = {**a, "status": "invalid", "decomposition_mismatches": [COMMA]}
    checks = report.reproduce(table_manifest([invalid, b], references, packet_caps=[]), [invalid, b])
    # Its push is still compared, but its outputs cannot be: an invalid reference case fails the gate.
    assert ["a", "case_invalid"] in checks["mismatches"] and checks["compared"]["pushes"] == 1
    assert checks["compared"]["outputs"] == 0 and not checks["go_no_go"]


# ---------------------------------------------------------------- lookups, invalid cases and errored pushes


def test_outcome_refuses_a_branch_that_began_with_another_token():
    row = case("a", b0_ok=False, comma_gap=1.0, comma_ok=True)
    assert report.outcome(row, B0_TOKEN) is row["b0"] and report.outcome(row, COMMA)["joint_success"]
    with pytest.raises(ValueError, match="no_outcome_branch"):
        report.outcome(row, WHILE)
    row["outcomes"][0]["first_token_id"] = 999
    with pytest.raises(ValueError, match="another_token"):
        report.outcome(row, COMMA)


def test_invalid_cases_are_never_scored():
    cases = pool()
    cases[1].update(status="invalid", decomposition_mismatches=[COMMA])
    assert [c["case_id"] for c in report.measured(cases)] == ["fail_near", "ok_far", "fail_while"]
    assert "fail_far" not in report.arm_table(cases, 0.08, {})
    assert "fail_far" not in {r["case_id"] for r in reach_datasheet.table_rows(cases)}
    with pytest.raises(ValueError, match="does_not_score"):
        report.choice_stats(cases, [choice("fail_far", "controller", 0, "noop")], 0.08, {}, {})


def test_an_unmeasured_choice_is_an_error():
    with pytest.raises(ValueError, match="choice_not_measured"):
        report.judged(pool()[0], "never-pushed")
    rows = [choice("fail_near", "controller", 0, "selected", "never-pushed")]
    with pytest.raises(ValueError, match="choice_not_measured"):
        report.choice_stats(pool(), rows, 0.08, {}, {})


def test_an_errored_push_is_no_flip_at_its_own_cap_only_and_is_listed():
    row = case("a", b0_ok=False, comma_gap=0.5, comma_ok=True)
    row["pushes"][1] = errored("a", COMMA, 0.08)
    at_08, at_12 = report.judged(row, "a:11@0.08"), report.judged(row, "a:11@0.12")
    assert at_08["push_error"] and not at_08["first_token_changed"] and at_08["output"] == row["b0"]["output"]
    assert at_12["first_token_changed"] and at_12["joint_success"] and not at_12["push_error"]
    arms = report.arm_table([row], 0.08, {})
    assert arms["a"]["fixed_readout"]["push_error"] and report.tally([row], arms, "fixed_readout")["push_errors"] == 1
    assert report.push_errors([row]) == [{"case_id": "a", "recipe_id": "a:11@0.08", "kind": "readout", "cap": 0.08,
                                          "error_type": "RuntimeError", "error": "push_failed"}]
    assert not any(report.invariants([row]).values())
    nets = report.sweep_summary({"caps": [0.04, 0.08, 0.12], "patch_caps": []}, [row], {})["per_cap"]
    assert [nets[c]["fixed_readout_v2"]["rescues"] for c in ("0.04", "0.08", "0.12")] == [1, 0, 1]


# ---------------------------------------------------------------- invariants


def test_invariants_flag_drift_third_tokens_and_already_top_changes():
    cases = pool()
    cases[0]["structure_readout"][0]["gap_to_top1"] = 0.5
    cases[0]["b0"]["baseline_repeat_max_abs_logit_delta"] = 0.0078125
    cases[2]["outcomes"][0].update(baseline_repeat_max_abs_logit_delta=0.5, representative_recipe_id="r")
    cases[1]["pushes"][2]["first_token_id"] = WHILE          # ',' at 0.12 emitted ' while'
    top = mk("top", 4, winner=COMMA, readouts=[(COMMA, ",", 0.0, 0.0)])
    top["pushes"][0]["first_token_id"] = STOP                # already on top, yet the first token moved
    issues = report.invariants(cases + [top])
    assert issues["gap_mismatch"] == [["fail_near", COMMA]]
    assert issues["baseline_repeat_drift"] == [["fail_near", "b0", None, 0.0078125], ["ok_far", "outcome", "r", 0.5]]
    assert issues["third_token_flip"] == [["fail_far", "fail_far:11@0.12", 0.12], ["top", "top:11@0.08", 0.08]]
    assert issues["already_top_first_token_change"] == [["top", "top:11@0.08", 0.08]]
    assert report.mechanics(issues, [0.08, 0.12]) == {
        "0.08": {"third_token_flips": 1, "already_top_first_token_changes": 1},
        "0.12": {"third_token_flips": 1, "already_top_first_token_changes": 0}}
    assert set(report.BLOCKING_INVARIANTS) | set(report.MECHANICS_COUNTEREXAMPLES) == set(issues)


# ---------------------------------------------------------------- arms


def test_arms_are_lookups_and_the_rule_reaches_past_an_unreachable_comma():
    sheet = calibrated(pool())
    arms = report.arm_table(pool(), 0.08, {"*": sheet})
    assert arms["fail_near"]["fixed_readout"]["joint_success"] and arms["fail_near"]["datasheet_rule"]["joint_success"]
    # ',' is out of reach at 0.08 (closure 1.6 < gap 3.0) but ' while' (closure 4.0 > 3.5) is not.
    assert not arms["fail_while"]["fixed_readout"]["first_token_changed"]
    assert arms["fail_while"]["datasheet_rule"]["first_token_id"] == WHILE
    assert arms["fail_while"]["oracle"]["joint_success"]
    counts = report.tally(pool(), arms, "datasheet_rule")
    assert counts["rescues"] == 2 and counts["losses"] == 0
    causes = report.discordance_causes(pool(), arms, 0.08, {"*": sheet}, [c["case_id"] for c in pool()])
    assert causes["causes"] == {"gap_gate": 3} and causes["by_case"]["fail_while"]["datasheet_rule"] == "fail_while:1418@0.08"


def test_discordance_is_attributed_to_the_rules_reason_for_skipping_fixed_readout():
    sheet = sheet_with({(COMMA, ",", "other"): [1.5, 1.5, 1.6, 1.6, 1.6]})
    cases = [mk("top", 0, winner=COMMA, readouts=[(COMMA, ",", 0.0, 0.0), (WHILE, " while", 2.0, 4.0)],
                outcomes={WHILE: True}),
             mk("far", 1, readouts=[(COMMA, ",", 1.6, 1.6)]),
             mk("unc", 2, readouts=[(WHEREAS, " whereas", 1.0, 2.0), (COMMA, ",", 1.0, 1.6)],
                outcomes={WHEREAS: True, COMMA: True}),
             mk("end", 3, readouts=[(STOP, ".\n", 0.5, 2.0), (COMMA, ",", 1.0, 1.6)],
                outcomes={STOP: False, COMMA: True})]
    determined = report.arm_table(cases, 0.08, {"*": sheet})
    attribution = report.discordance_causes(cases, determined, 0.08, {"*": sheet}, [c["case_id"] for c in cases])
    assert attribution["causes"] == {"already_top": 1, "gap_gate": 1, "uncalibrated": 1, "ends_output": 1}
    # The gap 1.6 equals the stratum's max closure: 'unlikely' under strict '<', and logged as a gate tie.
    assert attribution["by_case"]["far"]["gate_tie"] and determined["far"]["datasheet_rule"]["gate_ties"] == ["far:11@0.08"]
    assert report.tally(cases, determined, "datasheet_rule")["gate_tie_cases"] == 1
    values = report.case_values(cases, {cid: {arm: [r] for arm, r in row.items()} for cid, row in determined.items()})
    compared = report.comparison(values, determined, "datasheet_rule", "fixed_readout", [c["case_id"] for c in cases])
    report._attribute(compared, attribution)
    assert compared["left_higher"] == 1 and compared["discordant"][0]["case_id"] == "end"
    assert compared["discordant"][0]["cause"] == "ends_output" and compared["choice_discordance"]["cases"] == 4


def test_choice_stats_count_reach_agreement_oracle_and_noop_when_nothing_could_change():
    cases = [c for c in pool() if c["case_id"] != "ok_far"]
    sheet = calibrated(pool())
    determined = report.arm_table(cases, 0.08, {"*": sheet})
    rows = [choice("fail_near", "controller", 0, "selected", f"fail_near:{COMMA}@0.08"),
            choice("fail_near", "controller", 1, "error"),
            choice("fail_far", "controller", 0, "noop"),
            choice("fail_far", "controller", 1, "selected", f"fail_far:{COMMA}@0.08"),
            choice("fail_while", "controller", 0, "selected", f"fail_while:{COMMA}@0.08"),
            choice("fail_while", "controller", 1, "selected", f"fail_while:{WHILE}@0.08")]
    choices, values = report.scored_arms(cases, 0.08, {"*": sheet}, determined, rows, report.DETERMINISTIC_ARMS)
    stats = choices["controller"]["rescue"]
    assert (stats["samples"], stats["selected"], stats["noop"], stats["errors"]) == (6, 4, 2, 1)
    assert stats["first_token_changing"] == 2 and stats["unchanged_push"] == 2
    assert stats["reach"] == {"likely": 2, "borderline": 0, "unlikely": 2, "already_top": 0, "uncalibrated": 0}
    assert stats["unreachable"] == 2 and stats["ends_output"] == 0 and stats["targets"] == {",": 3, " while": 1}
    assert (stats["rescues"], stats["losses"], stats["joint_successes"]) == (2, 0, 2)
    # fail_far: no push at 0.08 changes the first token; one of its two samples was a noop.
    assert stats["nothing_could_change"] == 2 and stats["noop_when_nothing_could_change"] == 1
    assert stats["agrees_with_datasheet_rule"] == 3
    assert (stats["oracle_helps"], stats["agrees_with_oracle_recipe"], stats["agrees_with_oracle_first_token"],
            stats["helpful_chosen"]) == (4, 2, 2, 2)
    assert choices["fixed_readout"]["rescue"]["samples"] == 3 and choices["oracle"]["rescue"]["rescues"] == 2
    assert values["fail_near"]["controller"]["rescue"] == Fraction(1, 2)
    means = report.per_case_mean(values, report.split_ids(cases))
    assert means["controller"]["rescue"]["cases"] == 3 and means["controller"]["rescue"]["rescue"] == 1
    assert means["controller"]["rescue"]["first_token_changed"] == 1
    with pytest.raises(ValueError, match="status"):
        report.choice_stats(cases, [choice("fail_near", "controller", 0, "maybe")], 0.08, {}, determined)


def test_support_is_choice_level_first_and_outcome_level_second():
    values = {
        "r1": {"a": {"first_token_changed": Fraction(1), "rescue": Fraction(1), "loss": Fraction(0)},
               "b": {"first_token_changed": Fraction(1), "rescue": Fraction(1), "loss": Fraction(0)}},
        "r2": {"a": {"first_token_changed": Fraction(2, 3), "rescue": Fraction(0), "loss": Fraction(0)},
               "b": {"first_token_changed": Fraction(0), "rescue": Fraction(0), "loss": Fraction(0)}},
        "h1": {"a": {"first_token_changed": Fraction(0), "rescue": Fraction(0), "loss": Fraction(0)},
               "b": {"first_token_changed": Fraction(1), "rescue": Fraction(0), "loss": Fraction(1)}}}
    splits = {"rescue": ["r1", "r2"], "harm": ["h1"]}
    verdict = report.support(values, "a", "b", splits)
    # More first-token-changing choices on the rescue split and no more harm losses: helps at choice level,
    # but the same number of rescues: does not help at outcome level.
    assert verdict["choice_level"]["helps"] is True and verdict["outcome_level"]["helps"] is False
    assert verdict["choice_level"]["first_token_changing_choices_rescue_split"] == {"left": Fraction(5, 3),
                                                                                   "right": Fraction(1)}
    values["h1"]["a"]["loss"] = Fraction(2, 1)
    assert report.support(values, "a", "b", splits)["choice_level"]["helps"] is False
    del values["r2"]["b"]
    assert report.support(values, "a", "b", splits)["choice_level"]["helps"] is None


# ---------------------------------------------------------------- sweep


def test_sweep_counts_rescues_and_losses_per_cap_under_both_evaluators():
    built = {"table_manifest_sha256": "m", "table_parts": {"part_000_004_r1": "p"}, "cases": []}
    summary = report.sweep_summary({"caps": [0.04, 0.08, 0.12], "patch_caps": []}, pool(), built)
    nets = {cap: counts["fixed_readout_v2"]["net"] for cap, counts in summary["per_cap"].items()}
    assert nets == {"0.04": 0, "0.08": 1, "0.12": 1}
    assert summary["r_star"]["r_star"] == 0.08
    assert summary["cap_rule"] == {"candidates": list(report.R_STAR_CANDIDATES), "default": 0.08, "margin": 2}
    assert summary["reach"][",|other"]["0.12"]["closure"]["n"] == 4
    assert summary["_sheets"][0.12]["provenance"] == {**built, "excluded_case": None}
    assert set(summary["loo_flip_prediction"]) == {"0.04", "0.08", "0.12"}
    failed = summary["strata"]["0.12"]["b0_failure"]["constraint"]
    assert failed["cases"] == 3 and failed["fixed_readout_v2_rescues"] == 2 and failed["fixed_readout_v1_rescues"] == 2
    assert {"datasheet_rule_v2_rescues", "datasheet_rule_v1_losses", "oracle_v1_successes"} <= set(failed)
    assert summary["strata"]["0.12"]["b0_failure"]["success"]["fixed_readout_v2_losses"] == 1
    assert summary["closure_vs_gap"]["0.12"][",|other"][0] == ["fail_near", 1.0, pytest.approx(2.4), True]


def test_the_sweep_scores_the_datasheet_rule_with_leave_one_out_sheets():
    cases = [mk(f"c{i}", i, readouts=[(COMMA, ",", 2.5, c)]) for i, c in enumerate((1.5, 1.6, 1.7, 1.8, 1.9))]
    cases += [mk("x", 5, readouts=[(COMMA, ",", 2.0, 2.1)], outcomes={COMMA: True}),
              mk("tie", 6, readouts=[(COMMA, ",", 1.5, 1.4)])]
    in_sample = reach_datasheet.build(reach_datasheet.table_rows(cases), cap=0.08, provenance={})
    # In-sample, x's own closure (2.1) sets the max, so the rule pushes and rescues it.
    assert report.tally(cases, report.arm_table(cases, 0.08, {"*": in_sample}), "datasheet_rule")["rescues"] == 1
    per_cap = report.sweep_summary({"caps": [0.08], "patch_caps": []}, cases, {})
    rule = per_cap["per_cap"]["0.08"]["datasheet_rule_v2"]
    assert rule["rescues"] == 0 and rule["gate_tie_cases"] == 1
    assert per_cap["per_cap"]["0.08"]["fixed_readout_v2"]["rescues"] == 1
    bucket = per_cap["loo_flip_prediction"]["0.08"][",|other"]
    assert bucket["n"] == 7 and bucket["gate_ties"] == 1
    assert bucket["predicted_no_flip_flipped"] == 1 and bucket["hits"] + bucket["misses"] == 7


def test_the_v1_oracle_is_chosen_under_v1():
    # B0 passes v2 (a dative) but fails v1; the ',' push passes v1 and fails v2.
    row = mk("d", 0, b0_ok=True, b0_ok_v1=False, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: (False, True)})
    arms = report.arm_table([row], 0.08, {})
    assert arms["d"]["oracle"]["recipe_id"] is None and arms["d"]["oracle_v1"]["recipe_id"] == "d:11@0.08"
    per_cap = report.sweep_summary({"caps": [0.08], "patch_caps": []}, [row], {})["per_cap"]["0.08"]
    assert per_cap["fixed_readout_v1"]["rescues"] == per_cap["oracle_v1"]["rescues"] == 1
    assert per_cap["oracle_v2"]["losses"] == 0


# ---------------------------------------------------------------- controller samples


PINNED_CODE = {"SpiralInterventionLab/runtime/reach_datasheet.py": "c1", "SpiralInterventionLab/controllers/base.py": "c2"}
RULES = {"retry_rule": report.RETRY_RULE, "missing_data_rule": report.MISSING_DATA_RULE,
         "replay_rule": report.REPLAY_RULE}


def sampling_run(root, *, table_dir, rows, cap=0.08, k=3, arms=None, opaque=False, sheet_sha="s", model="m",
                 prompts=None, status="complete", resolved=("snap-1",), extra=None, parts=None, code=None):
    """A sampling run directory shaped like structural_controller_sampling v2 writes it."""
    root.mkdir(parents=True)
    table_digest = sha((table_dir / "manifest.json").read_bytes())
    if parts is None:
        parts = {p.name: sha((p / "results.json").read_bytes()) for p in table_dir.iterdir() if p.name.startswith("part_")}
    from SpiralInterventionLab.examples.structural_table_io import load_table
    chosen = load_table(table_dir)[2]["chosen_parts"]
    manifest = {"version": "structural_controller_sampling_v2",
                "table": {"table_manifest_sha256": table_digest, "table_parts": parts, "chosen_parts": chosen},
                "cap": cap,
                "samples_per_arm": k, "arms": arms or CONTROLLERS, "provider": "openai", "model": model,
                "opaque_case_ids": opaque, "datasheet_file_sha256": sheet_sha, "code_sha256": code or PINNED_CODE,
                "system_prompt_sha256": prompts or {arm: f"p-{arm}" for arm in arms or CONTROLLERS}, **RULES}
    data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (root / "manifest.json").write_bytes(data)
    (root / "results.json").write_text(json.dumps({"manifest_sha256": sha(data), "status": status, "choices": rows,
                                                   "resolved_models": list(resolved),
                                                   "provenance": {"git_clean_tracked": True}, **(extra or {})}))
    return root


def all_noop(case_ids, arms=None, k=3):
    return [choice(cid, arm, s, "noop") for cid in case_ids for arm in arms or CONTROLLERS for s in range(k)]


def test_sampling_must_cover_each_scored_case_k_times_per_arm(tmp_path):
    cases = [mk(c, i, readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True}, packet_caps=(0.08,))
             for i, c in enumerate(("a", "b"))]
    write_table(tmp_path / "t", cases)
    _manifest, loaded, binding = report.load_table(tmp_path / "t")
    digest = binding["manifest_sha256"]

    def load(rows, **settings):
        run = sampling_run(tmp_path / f"s{len(list(tmp_path.iterdir()))}", table_dir=tmp_path / "t", rows=rows,
                           **settings)
        return report.load_sampling(run, table_digest=digest, binding=binding, cases=loaded, cap=0.08, samples=3,
                                    arms=CONTROLLERS, opaque=False, datasheet_file_sha256="s")

    _sampling, rows, record = load(all_noop(["a", "b"]))
    assert len(rows) == 18 and record["resolved_models"] == ["snap-1"]
    with pytest.raises(ValueError, match="repeat"):
        load(all_noop(["a", "b"]) + [choice("a", "controller", 0, "noop")])
    with pytest.raises(ValueError, match="missing=1"):
        load(all_noop(["a", "b"])[1:])
    with pytest.raises(ValueError, match="extra=3"):
        load(all_noop(["a", "b"]) + [choice("a", "controller", 3, "noop") for _ in range(1)] + [
            choice("zz", "controller", s, "noop") for s in range(2)])
    with pytest.raises(ValueError, match="cap"):
        load(all_noop(["a", "b"]), cap=0.06)
    with pytest.raises(ValueError, match="samples_per_arm"):
        load(all_noop(["a", "b"], k=1), k=1)
    with pytest.raises(ValueError, match="opaque"):
        load(all_noop(["a", "b"]), opaque=True)
    with pytest.raises(ValueError, match="datasheet_file_sha256"):
        load(all_noop(["a", "b"]), sheet_sha="other")
    with pytest.raises(ValueError, match="other_table_parts"):
        load(all_noop(["a", "b"]), parts={"part_000_002_r2": "x"})
    with pytest.raises(ValueError, match="incomplete"):
        load(all_noop(["a", "b"]), status="error")
    with pytest.raises(ValueError, match="model_changed"):
        load(all_noop(["a", "b"]), resolved=("snap-1", "snap-2"))


def test_retest_is_labelled_test_retest_only_on_the_same_resolved_model(tmp_path):
    reference = tmp_path / "pr39.json"
    reference.write_text(json.dumps({"cases": [{"case_id": "a", "policies": {"controller": {"selection": {
        "packet_sha256": "packet:x", "response": '{"decision":"probe","recipe_id":"r1"}', "system_prompt_sha256": "p",
        "response_metadata": {"response_id": "resp_1"}}}}}]}))
    rows = [choice("a", "controller", 0, "selected", "r1"), choice("a", "controller", 1, "noop")]
    checked = {"compared": 1, "matched": 1}
    unknown = report.retest(rows, [str(reference)], ["snap-1"], prompt_sha256="p", packet_check=checked)
    assert unknown["label"] != "test_retest" and unknown["pr39_snapshot_unknown"]
    assert (unknown["samples"], unknown["byte_identical_packets"], unknown["same_choice"]) == (2, 2, 1)
    same = report.retest(rows, [str(reference)], ["snap-1"], {"resp_1": "snap-1"}, prompt_sha256="p",
                         packet_check=checked)
    assert same["label"] == "test_retest" and same["pr39_resolved_models"] == ["snap-1"]
    assert report.retest(rows, [str(reference)], ["snap-2"], {"resp_1": "snap-1"}, prompt_sha256="p",
                         packet_check=checked)["label"] != "test_retest"
    # Another prompt, or packets never compared before the calls, is no test-retest either.
    assert report.retest(rows, [str(reference)], ["snap-1"], {"resp_1": "snap-1"}, prompt_sha256="q",
                         packet_check=checked)["label"] != "test_retest"
    assert report.retest(rows, [str(reference)], ["snap-1"], {"resp_1": "snap-1"}, prompt_sha256="p",
                         packet_check={"compared": 0, "matched": 0})["label"] != "test_retest"
    # The sampler's best-effort lookup records a failure as 'error:<type>': the snapshot stays unknown.
    failed = report.retest(rows, [str(reference)], ["snap-1"], {"resp_1": "error:NotFoundError"},
                           prompt_sha256="p", packet_check=checked)
    assert failed["label"] != "test_retest" and failed["pr39_snapshot_unknown"]


# ---------------------------------------------------------------- CLI: known16


def known16_table(root, tmp_path, *, output=None):
    cases = [mk("a", 0, split="calibration", readouts=[(COMMA, ",", 1.0, 1.6)], outcomes={COMMA: True},
                packet_caps=(0.08,)),
             mk("b", 1, split="rescue", readouts=[(COMMA, ",", 3.0, 1.6)], packet_caps=(0.08,))]
    references = receipt(tmp_path / f"{root.name}_pr39.json", [old_case(cases[0], "a:11@0.08", output=output)])
    write_table(root, cases, caps=(0.08,), patch_caps=(0.08,), packet_caps=(0.08,), references=references,
                plan=report.analysis_plan())
    return cases


def test_known16_writes_the_analysis_first_and_sheets_only_on_a_go(tmp_path, capsys):
    known16_table(tmp_path / "t", tmp_path)
    loo = tmp_path / "loo.json"
    assert report.main([str(tmp_path / "t"), "--mode", "known16", "--write-loo-datasheets", str(loo)]) == 0
    analysis = json.loads((tmp_path / "t" / "analysis_known16.json").read_text())
    assert analysis["reproduction"]["go_no_go"] and analysis["datasheets_written"] and analysis["cap"] == 0.08
    assert analysis["datasheets"]["file_sha256"] == sha(loo.read_bytes())
    assert analysis["analysis_plan"]["in_manifest"] and analysis["analysis_sources"]["all_equal"]
    sheets = json.loads(loo.read_text())
    assert set(sheets) == {"a", "b"} and sheets["a"]["provenance"]["excluded_case"] == "a"
    assert sheets["a"]["provenance"]["table_parts"] == {
        "part_000_002_r1": sha((tmp_path / "t" / "part_000_002_r1" / "results.json").read_bytes())}
    assert analysis["choices"]["datasheet_rule"]["calibration"]["samples"] == 1
    assert set(analysis["comparisons"]["datasheet_rule_vs_fixed_readout"]) == {"calibration", "rescue", "all"}
    # Never overwrite: neither the analysis nor the sheets.
    with pytest.raises(FileExistsError):
        report.main([str(tmp_path / "t"), "--mode", "known16", "--write-loo-datasheets", str(tmp_path / "new.json")])
    with pytest.raises(FileExistsError):
        report.main([str(tmp_path / "t"), "--mode", "known16", "--write-loo-datasheets", str(loo),
                     "--output", str(tmp_path / "other.json")])
    with pytest.raises(ValueError, match="case_set"):
        report.main([str(tmp_path / "t"), "--mode", "sweep"])
    for argv in (["--mode", "rescue2", "--write-loo-datasheets", "x.json"],
                 ["--mode", "known16", "--write-loo-datasheets", "x.json", "--sampling-dir", "s"],
                 ["--mode", "sweep", "--sampling-dir", "s"]):
        with pytest.raises(SystemExit):
            report.main([str(tmp_path / "t"), *argv])
    capsys.readouterr()


def test_known16_refuses_sheets_and_exits_nonzero_when_reproduction_fails(tmp_path, capsys):
    known16_table(tmp_path / "t", tmp_path, output="a different PR #39 output")
    loo = tmp_path / "loo.json"
    assert report.main([str(tmp_path / "t"), "--mode", "known16", "--write-loo-datasheets", str(loo)]) == 1
    analysis = json.loads((tmp_path / "t" / "analysis_known16.json").read_text())
    assert not analysis["reproduction"]["go_no_go"] and analysis["datasheets_written"] is False
    assert analysis["reproduction"]["mismatches"] == [["a", "output", "a:11@0.08"]] and not loo.exists()
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["go_no_go"] is False


def test_known16_sampling_must_have_seen_the_leave_one_out_sheets(tmp_path, capsys):
    known16_table(tmp_path / "t", tmp_path)
    loo = tmp_path / "loo.json"
    assert report.main([str(tmp_path / "t"), "--mode", "known16", "--write-loo-datasheets", str(loo)]) == 0
    rows = all_noop(["a", "b"])
    rows[0] = choice("a", "controller", 0, "selected", "a:11@0.08")
    wrong = sampling_run(tmp_path / "wrong", table_dir=tmp_path / "t", rows=rows, sheet_sha="other")
    with pytest.raises(ValueError, match="datasheet_file_sha256"):
        report.main([str(tmp_path / "t"), "--mode", "known16", "--sampling-dir", str(wrong)])
    run = sampling_run(tmp_path / "run", table_dir=tmp_path / "t", rows=rows, sheet_sha=sha(loo.read_bytes()))
    assert report.main([str(tmp_path / "t"), "--mode", "known16", "--sampling-dir", str(run)]) == 0
    analysis = json.loads((tmp_path / "t" / "analysis_known16_sampling.json").read_text())
    controller = analysis["choices"]["controller"]["calibration"]
    assert controller["samples"] == 3 and controller["rescues"] == 1 and controller["first_token_changing"] == 1
    assert analysis["per_case_mean"]["controller"]["all"]["rescue"] == pytest.approx(1 / 3, abs=1e-6)
    assert analysis["sampling"]["results_sha256"] == sha((run / "results.json").read_bytes())
    assert analysis["retest"]["label"] != "test_retest"
    assert analysis["comparisons"]["controller_vs_fixed_readout"]["calibration"]["right_higher"] == 1
    capsys.readouterr()


# ---------------------------------------------------------------- CLI: sweep


def test_the_sweep_writes_provenanced_sheets_only_on_a_go(tmp_path, capsys):
    cases = [{**c, "split": "screen1_other"} for c in pool()]
    references = receipt(tmp_path / "pr39.json", [old_case(cases[0], "fail_near:11@0.08")])
    write_table(tmp_path / "t", cases, name="pool62", caps=(0.04, 0.08, 0.12), references=references, packet_caps=(),
                plan=report.analysis_plan())
    assert report.main([str(tmp_path / "t"), "--mode", "sweep"]) == 0
    analysis = json.loads((tmp_path / "t" / "analysis_sweep.json").read_text())
    digest = sha((tmp_path / "t" / "manifest.json").read_bytes())
    for cap in ("0.04", "0.08", "0.12"):
        raw = (tmp_path / "t" / f"datasheet_cap_{cap}.json").read_bytes()
        sheet = json.loads(raw)
        assert analysis["datasheet_files"][cap] == sha(raw) and analysis["datasheets"][cap] == sheet["datasheet_sha256"]
        assert sheet["provenance"]["table_manifest_sha256"] == digest
        assert sheet["provenance"]["table_parts"] == {
            "part_000_004_r1": sha((tmp_path / "t" / "part_000_004_r1" / "results.json").read_bytes())}
    assert analysis["r_star"]["r_star"] == 0.08 and analysis["cap_rule"]["margin"] == 2
    assert analysis["mechanics"]["0.08"] == {"third_token_flips": 0, "already_top_first_token_changes": 0}
    assert analysis["analysis_sources"]["all_equal"] and analysis["datasheets_written"]
    with pytest.raises(FileExistsError):
        report.main([str(tmp_path / "t"), "--mode", "sweep", "--output", str(tmp_path / "fresh.json")])
    # A failing reproduction writes the analysis but no sheet, and exits nonzero.
    references = receipt(tmp_path / "bad.json", [old_case(cases[0], "fail_near:11@0.08", output="other")])
    write_table(tmp_path / "u", cases, name="pool62", caps=(0.04, 0.08, 0.12), references=references, packet_caps=())
    assert report.main([str(tmp_path / "u"), "--mode", "sweep"]) == 1
    assert (tmp_path / "u" / "analysis_sweep.json").exists() and not list((tmp_path / "u").glob("datasheet_cap_*"))
    capsys.readouterr()


# ---------------------------------------------------------------- CLI: rescue2


def rescue2_setup(tmp_path, *, treatment_overrides=None):
    """r* = 0.10, control cap 0.08; ',' rescues s2_000 and breaks both harm cases; ' while' moves s2_001."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    closure = {0.08: 1.6, 0.10: 2.0}
    common = {"caps": (0.08, 0.10), "patches": [("common_orthogonal", 0.10)], "packet_caps": (0.10,)}
    cases = [mk("s2_000", 0, split="rescue", readouts=[(COMMA, ",", 1.0, closure)], outcomes={COMMA: True}, **common),
             mk("s2_001", 1, split="rescue", readouts=[(COMMA, ",", 3.0, closure), (WHILE, " while", 3.5, 5.0)],
                outcomes={WHILE: False}, **common),
             mk("s2_002", 2, split="harm", b0_ok=True, readouts=[(COMMA, ",", 1.0, closure)], outcomes={COMMA: False},
                **common),
             mk("s2_003", 3, split="harm", b0_ok=True, readouts=[(COMMA, ",", 1.0, closure)], outcomes={COMMA: False},
                **common),
             mk("confirm_names_a", 4, split="confirmation", b0_ok=True, readouts=[(COMMA, ",", 3.0, closure)],
                **common)]
    references = receipt(tmp_path / "pilot.json", [old_case(cases[4], "confirm_names_a:11@0.08")])
    sheets = {}
    for label, cap in (("r_star", 0.10), ("control", 0.08)):
        sheet = reach_datasheet.build([], cap=cap, provenance={"table_manifest_sha256": "sweep"})
        path = tmp_path / f"datasheet_cap_{cap:.2f}.json"
        path.write_bytes(report.sheet_bytes(sheet))
        sheets[label] = {"path": path, "cap": cap, "file_sha256": sha(path.read_bytes()),
                         "datasheet_sha256": sheet["datasheet_sha256"]}
    treatment = {"version": "structural_rescue2_treatment_v2", "evaluator_sha256": "ev", "r_star": 0.10,
                 "control_cap": 0.08,
                 "datasheets": {k: {kk: v for kk, v in s.items() if kk != "path"} for k, s in sheets.items()},
                 "table": {"caps": [0.08, 0.10], "patch_caps": [0.10], "patch_scope": "all", "packet_caps": [0.10],
                           "references": list(references)},
                 "comparisons": [f"{a}_vs_{b}" for a, b in report.RESCUE2_COMPARISONS],
                 "support_criteria": dict(report.SUPPORT_CRITERIA), "samples_per_arm": 3,
                 "controller_arms": CONTROLLERS, "provider": "openai", "model": "gpt-5.6-luna", "opaque_case_ids": True,
                 "system_prompt_sha256": {arm: f"p-{arm}" for arm in CONTROLLERS},
                 "controller_code_sha256": dict(PINNED_CODE), **RULES, **(treatment_overrides or {})}
    screen = tmp_path / "screen2"
    screen.mkdir()
    (screen / "manifest.json").write_text(json.dumps({"version": "structural_rescue_screen_v2",
                                                      "treatment": treatment}, indent=2, sort_keys=True) + "\n")
    write_table(tmp_path / "t", cases, name="rescue2", caps=(0.08, 0.10), patch_caps=(0.10,), packet_caps=(0.10,),
                references=references, plan=report.analysis_plan(),
                case_set={"screen2": {"screen2_manifest_sha256": sha((screen / "manifest.json").read_bytes())}})
    return cases, treatment, sheets, screen


def rescue2_choices():
    """controller pushes ',' everywhere; controller_datasheet pushes ',' or ' while' on rescue cases and noops
    elsewhere; controller_mechanics always noops."""
    rows = []
    for case_id in ("s2_000", "s2_001", "s2_002", "s2_003", "confirm_names_a"):
        for sample in range(3):
            rows.append(choice(case_id, "controller", sample, "selected", f"{case_id}:11@0.1"))
            rows.append(choice(case_id, "controller_mechanics", sample, "noop"))
            picked = {"s2_000": f"s2_000:{COMMA}@0.1", "s2_001": f"s2_001:{WHILE}@0.1"}.get(case_id)
            rows.append(choice(case_id, "controller_datasheet", sample, "selected" if picked else "noop", picked))
    return rows


def rescue2_args(tmp_path, sheets, screen, *extra):
    return [str(tmp_path / "t"), "--mode", "rescue2", "--screen2-dir", str(screen),
            "--datasheet", str(sheets["r_star"]["path"]), "--control-datasheet", str(sheets["control"]["path"]), *extra]


def test_rescue2_is_bound_to_the_treatment_and_reports_every_split(tmp_path, capsys):
    _cases, treatment, sheets, screen = rescue2_setup(tmp_path)
    run = sampling_run(tmp_path / "sampling", table_dir=tmp_path / "t", rows=rescue2_choices(), cap=0.10,
                       opaque=True, sheet_sha=sheets["r_star"]["file_sha256"], model="gpt-5.6-luna")
    assert report.main(rescue2_args(tmp_path, sheets, screen, "--sampling-dir", str(run))) == 0
    analysis = json.loads((tmp_path / "t" / "analysis_rescue2_sampling.json").read_text())
    bound = analysis["treatment"]
    assert bound["screen2_manifest_sha256"] == sha((screen / "manifest.json").read_bytes())
    assert bound["treatment_sha256"] == sha(report.sheet_bytes(treatment))
    assert bound["r_star"] == 0.10 and bound["control_cap"] == 0.08 and analysis["cap"] == 0.10
    assert bound["datasheets"]["r_star"]["file_sha256"] == sheets["r_star"]["file_sha256"]
    assert analysis["sampling"]["manifest_sha256"] == sha((run / "manifest.json").read_bytes())
    # Comparisons are per split: the rule (empty sheet: noop) avoids two harm losses and misses one rescue.
    pair = analysis["comparisons"]["datasheet_rule_vs_fixed_readout"]
    assert set(pair) == {"rescue", "harm", "confirmation"}
    assert (pair["rescue"]["left_higher"], pair["rescue"]["right_higher"]) == (0, 1)
    assert (pair["harm"]["left_higher"], pair["harm"]["right_higher"]) == (2, 0)
    assert pair["rescue"]["choice_discordance"]["causes"] == {"uncalibrated": 2}
    assert pair["rescue"]["discordant"][0]["cause"] == "uncalibrated"
    assert analysis["harm_losses"]["fixed_readout"]["losses"] == 2 and analysis["harm_losses"]["datasheet_rule"]["losses"] == 0
    assert analysis["harm_losses"]["controller"]["losses"] == 2 and analysis["harm_losses"]["controller_datasheet"]["losses"] == 0
    assert analysis["choices"]["controller"]["harm"]["losses"] == 6
    assert analysis["per_case_mean"]["controller_datasheet"]["rescue"]["first_token_changed"] == 2
    verdict = analysis["support"]["controller_datasheet_vs_controller"]
    assert verdict["choice_level"]["helps"] is True and verdict["outcome_level"]["helps"] is False
    assert verdict["choice_level"]["harm_split_losses"] == {"left": 0, "right": 2}
    assert analysis["support"]["controller_mechanics_vs_controller"]["choice_level"]["helps"] is False
    assert set(analysis["support"]) == {f"{a}_vs_{b}" for a, b in report.RESCUE2_COMPARISONS}
    control = analysis["comparisons"]["fixed_readout_vs_fixed_readout_at_control_cap"]["rescue"]
    assert control["cases"] == 2 and control["missing"] == []
    assert analysis["choices"]["fixed_readout_at_control_cap"]["rescue"]["rescues"] == 1
    assert analysis["strata"]["harm"]["controller"]["b0_failure"]["success"]["loss"] == 2
    assert set(analysis["fresh_datasheet_check"]) == {"all", "rescue", "harm", "confirmation"}
    fresh = analysis["fresh_datasheet_check"]["all"]
    assert fresh["readout_pushes"] == 6 and fresh["uncalibrated"] == 6
    assert set(report.FRESH_CELLS) <= set(fresh) and "gate_ties" in fresh
    nothing = analysis["choices"]["controller_mechanics"]["confirmation"]
    assert nothing["nothing_could_change"] == 3 and nothing["noop_when_nothing_could_change"] == 3
    capsys.readouterr()


def test_rescue2_refuses_settings_the_treatment_did_not_freeze(tmp_path, capsys):
    _cases, treatment, sheets, screen = rescue2_setup(tmp_path)
    with pytest.raises(ValueError, match="screen2-dir"):
        report.main([str(tmp_path / "t"), "--mode", "rescue2"])
    with pytest.raises(ValueError, match="cap_differs"):
        report.main(rescue2_args(tmp_path, sheets, screen, "--cap", "0.08"))
    swapped = rescue2_args(tmp_path, sheets, screen)
    swapped[swapped.index("--datasheet") + 1] = str(sheets["control"]["path"])
    with pytest.raises(ValueError, match="r_star_datasheet_file_differs"):
        report.main(swapped)
    for sampling, message in ((dict(model="gpt-5.6-luna-mini"), "model"), (dict(opaque=False), "opaque"),
                              (dict(prompts={"controller": "x"}), "system_prompt"), (dict(cap=0.08), "cap"),
                              (dict(code={**PINNED_CODE, "SpiralInterventionLab/controllers/base.py": "edited"}),
                               "code_sha256")):
        settings = {"opaque": True, "sheet_sha": sheets["r_star"]["file_sha256"], "model": "gpt-5.6-luna",
                    "cap": 0.10, **sampling}
        run = sampling_run(tmp_path / f"s_{message}", table_dir=tmp_path / "t", rows=rescue2_choices(), **settings)
        with pytest.raises(ValueError, match=message):
            report.main(rescue2_args(tmp_path, sheets, screen, "--sampling-dir", str(run)))
    (screen / "manifest.json").write_text((screen / "manifest.json").read_text() + " ")
    with pytest.raises(ValueError, match="bound"):
        report.main(rescue2_args(tmp_path, sheets, screen))
    capsys.readouterr()


def test_rescue2_refuses_an_old_treatment_or_another_table_configuration(tmp_path, capsys):
    _cases, _treatment, sheets, screen = rescue2_setup(tmp_path / "old", treatment_overrides={
        "version": "structural_rescue2_treatment_v1"})
    with pytest.raises(ValueError, match="treatment_version"):
        report.main(rescue2_args(tmp_path / "old", sheets, screen))
    _cases, _treatment, sheets, screen = rescue2_setup(tmp_path / "cfg", treatment_overrides={
        "table": {"caps": [0.08, 0.10], "patch_caps": [0.08], "patch_scope": "all", "packet_caps": [0.10],
                  "references": []}})
    with pytest.raises(ValueError, match="table_configuration"):
        report.main(rescue2_args(tmp_path / "cfg", sheets, screen))
    # Without sampling, the deterministic analysis is written to its own file.
    _cases, _treatment, sheets, screen = rescue2_setup(tmp_path / "det")
    assert report.main(rescue2_args(tmp_path / "det", sheets, screen)) == 0
    analysis = json.loads((tmp_path / "det" / "t" / "analysis_rescue2.json").read_text())
    assert "sampling" not in analysis and analysis["support"]["datasheet_rule_vs_fixed_readout"]["complete"]
    assert analysis["support"]["controller_vs_fixed_readout"]["choice_level"]["helps"] is None
    capsys.readouterr()


def test_r_star_keeps_0_08_unless_another_cap_wins_by_the_margin():
    assert report.r_star({0.04: 0, 0.08: 1, 0.10: 2})["r_star"] == 0.08
    assert report.r_star({0.04: 0, 0.08: 1, 0.10: 3}) == {"r_star": 0.10, "reason": "net_beats_0.08_by_at_least_2",
                                                         "best_net": 3}
    assert report.r_star({0.04: -1, 0.08: 0, 0.10: 0})["reason"] == "fallback_max_net_not_positive"
    # 0.11 and 0.12 are measured but never chosen.
    assert report.r_star({0.04: 0, 0.08: 1, 0.10: 1, 0.12: 9})["r_star"] == 0.08
