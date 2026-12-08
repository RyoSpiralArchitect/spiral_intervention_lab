import hashlib
import json

import pytest

from SpiralInterventionLab.examples import run_hygiene
from SpiralInterventionLab.examples import structural_rescue2_treatment as treat
from SpiralInterventionLab.examples import structural_rescue_screen_v2 as screen2
from SpiralInterventionLab.examples import summarize_structural_table as report
from SpiralInterventionLab.examples.structural_first_token_table import SWEEP_CAPS
from SpiralInterventionLab.runtime import reach_datasheet


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_sweep(tmp_path, *, r_star=0.08, manifest_changes=None, edit=None, sheet_table=None):
    """A pool62 sweep directory as the analyzer leaves it: manifest, analysis and one sheet per cap."""
    manifest = {"version": "structural_first_token_table_v1", "case_set": {"name": "pool62"}, "caps": list(SWEEP_CAPS),
                "patch_caps": [0.12], "patch_scope": "orthogonal_plus_spot_checks", "packet_caps": [], "cases": [],
                "analysis_plan": report.analysis_plan(), "evaluator_sha256": run_hygiene.evaluator_sha256()}
    manifest.update(manifest_changes or {})
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    digest, sheets, files = sha(raw), {}, {}
    for cap in SWEEP_CAPS:
        sheet = reach_datasheet.build([], cap=cap, provenance={"table_manifest_sha256": sheet_table or digest,
                                                               "table_parts": {"part_000_062_r1": "p"}, "cases": []})
        data = report.sheet_bytes(sheet)
        (tmp_path / f"datasheet_cap_{cap:.2f}.json").write_bytes(data)
        sheets[f"{cap:.2f}"], files[f"{cap:.2f}"] = sheet["datasheet_sha256"], sha(data)
    analysis = {"mode": "sweep", "manifest_sha256": digest, "missing_pool_indices": [], "invalid_cases": ["gen_031"],
                "push_errors": [{"case_id": "gen_040", "recipe_id": "r", "kind": "readout", "cap": 0.11}],
                "reproduction": {"go_no_go": True, "expected": {"pushes": 3}, "compared": {"pushes": 3},
                                 "mismatches": [], "reasons": []},
                "invariants": {name: [] for name in report.BLOCKING_INVARIANTS + report.MECHANICS_COUNTEREXAMPLES},
                "mechanics": {f"{c:.2f}": {"third_token_flips": 0, "already_top_first_token_changes": 0}
                              for c in SWEEP_CAPS},
                "analysis_sources": {"all_equal": True, "sha256": {"SpiralInterventionLab/x.py": "s"}},
                "cap_rule": {"candidates": list(report.R_STAR_CANDIDATES), "default": 0.08, "margin": 2},
                "r_star": {"r_star": r_star, "reason": "x"}, "datasheets": sheets, "datasheet_files": files}
    if edit:
        edit(analysis)
    (tmp_path / "analysis_sweep.json").write_text(json.dumps(analysis))
    return analysis


def test_treatment_binds_r_star_both_datasheets_every_prompt_and_the_controller_code(tmp_path):
    analysis = write_sweep(tmp_path, r_star=0.10)
    frozen = treat.treatment(tmp_path)
    assert frozen["version"] == "structural_rescue2_treatment_v2" and set(frozen) == set(treat.REQUIRED_KEYS)
    assert frozen["r_star"] == 0.10 and frozen["table"]["caps"] == [0.08, 0.10]
    assert frozen["table"]["references"] == ["results/structural_rescue_contract_20261103/pilot/results.json"]
    assert (run_hygiene.REPO / frozen["table"]["references"][0]).exists()
    assert frozen["datasheets"]["control"]["cap"] == 0.08
    assert frozen["datasheets"]["r_star"]["file_sha256"] == sha((tmp_path / "datasheet_cap_0.10.json").read_bytes())
    assert frozen["sweep_analysis_sha256"] == sha((tmp_path / "analysis_sweep.json").read_bytes())
    assert frozen["sweep_manifest_sha256"] == sha((tmp_path / "manifest.json").read_bytes())
    # The cap rule is the one the analysis used, with its result.
    assert frozen["cap_rule"] == {**analysis["cap_rule"], "result": analysis["r_star"]}
    assert set(frozen["system_prompt_sha256"]) == {"controller", "controller_mechanics", "controller_datasheet"}
    assert frozen["controller_code_sha256"] == {path: sha((run_hygiene.REPO / path).read_bytes())
                                                for path in treat.CONTROLLER_CODE}
    assert set(treat.CONTROLLER_CODE) == {"SpiralInterventionLab/examples/structural_controller_sampling.py",
                                          "SpiralInterventionLab/runtime/reach_datasheet.py",
                                          "SpiralInterventionLab/controllers/base.py",
                                          "SpiralInterventionLab/controllers/providers.py"}
    # Support is choice level first; the outcome-level rule is secondary.
    assert frozen["support_criteria"] == report.SUPPORT_CRITERIA
    assert frozen["support_criteria"]["primary"].startswith("choice_level")
    assert frozen["support_criteria"]["secondary"].startswith("outcome_level")
    assert frozen["primary"].startswith("choice_level") and frozen["secondary"][0].startswith("outcome_level")
    assert frozen["comparisons"] == [f"{a}_vs_{b}" for a, b in report.RESCUE2_COMPARISONS]
    # Invalid cases and errored pushes are recorded, not refused.
    assert frozen["sweep_checks"]["invalid_cases"] == ["gen_031"] and frozen["sweep_checks"]["push_errors"] == 1
    assert frozen["sweep_checks"]["mechanics_at_r_star"] == {"third_token_flips": 0,
                                                             "already_top_first_token_changes": 0}
    # The screen-2 runner accepts exactly this.
    screen2.check_treatment(frozen)


def test_mechanics_counterexamples_block_only_at_r_star(tmp_path):
    def flips_at(cap):
        def edit(analysis):
            analysis["mechanics"][cap]["third_token_flips"] = 2
            analysis["invariants"]["third_token_flip"] = [["gen_005", "r", float(cap)]] * 2
        return edit
    write_sweep(tmp_path, r_star=0.10, edit=flips_at("0.12"))
    assert treat.treatment(tmp_path)["sweep_checks"]["mechanics_at_r_star"]["third_token_flips"] == 0
    write_sweep(tmp_path, r_star=0.10, edit=flips_at("0.10"))
    with pytest.raises(ValueError, match="at_r_star"):
        treat.treatment(tmp_path)

    def already_top(analysis):
        analysis["mechanics"]["0.10"]["already_top_first_token_changes"] = 1
    write_sweep(tmp_path, r_star=0.10, edit=already_top)
    with pytest.raises(ValueError, match="at_r_star"):
        treat.treatment(tmp_path)


def _set(path, value):
    def edit(analysis):
        node = analysis
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return edit


@pytest.mark.parametrize("settings, message", [
    ({"edit": _set(("manifest_sha256",), "0" * 64)}, "not_of_this_sweep_manifest"),
    ({"edit": _set(("mode",), "known16")}, "not_of_this_sweep_manifest"),
    ({"manifest_changes": {"case_set": {"name": "known16"}}}, "pool62"),
    ({"manifest_changes": {"caps": [0.08]}}, "pool62"),
    ({"manifest_changes": {"analysis_plan": None}}, "froze_no_analysis_plan"),
    ({"edit": _set(("cap_rule", "margin"), 1)}, "cap_rule_differs"),
    ({"manifest_changes": {"evaluator_sha256": "0" * 64}}, "evaluator_changed"),
    ({"edit": _set(("reproduction", "go_no_go"), False)}, "reproduction_did_not_pass"),
    ({"edit": _set(("reproduction", "compared", "pushes"), 0)}, "reproduction_did_not_pass"),
    ({"edit": _set(("invariants", "gap_mismatch"), [["gen_001", 11]])}, "not_clean"),
    ({"edit": _set(("invariants", "baseline_repeat_drift"), [["gen_001", "b0", None, 0.01]])}, "not_clean"),
    ({"edit": _set(("missing_pool_indices",), [7])}, "not_clean"),
    ({"edit": lambda a: a["invariants"].pop("baseline_repeat_drift")}, "lacks_invariants"),
    ({"edit": _set(("analysis_sources", "all_equal"), False)}, "analysis_code_differs"),
    ({"edit": _set(("datasheet_files", "0.08"), "0" * 64)}, "datasheet_differs"),
    ({"sheet_table": "f" * 64}, "another_table"),
])
def test_treatment_refuses_a_sweep_it_cannot_bind(tmp_path, settings, message):
    write_sweep(tmp_path, **settings)
    with pytest.raises(ValueError, match=message):
        treat.treatment(tmp_path)


def test_main_never_overwrites_a_frozen_treatment(tmp_path, capsys):
    write_sweep(tmp_path)
    output = tmp_path / "treatment.json"
    assert treat.main([str(tmp_path), "--output", str(output)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["treatment_sha256"] == sha(output.read_bytes())
    assert json.loads(output.read_text())["version"] == treat.VERSION
    with pytest.raises(FileExistsError):
        treat.main([str(tmp_path), "--output", str(output)])
