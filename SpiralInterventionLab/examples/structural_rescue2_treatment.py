"""Freeze the whole rescue-2 treatment from the verified cap sweep, before screen 2 runs.

Reads the sweep's analysis and binds it, by hash, to the pool62 sweep manifest
it analysed. Refuses unless that manifest froze the analysis plan the analysis
used, the evaluator is unchanged since the sweep, reproduction passed with
pushes compared, no pool case is missing, the measurement invariants are clean,
and the analysis code equals the code every contributing part snapshotted.
Third-token flips and already-top first-token changes at r* are recorded: no
controller prompt states anything they could contradict. Invalid pool cases and
errored pushes are recorded, not refused, because the analysis already
excluded or scored them by the pre-declared rules; on a PR #39 reference case
they fail the bitwise reproduction gate instead. Then it copies the cap rule
and r* from the analysis, binds the datasheets at r* and at 0.08, renders every
controller prompt at r*, records the code that builds what the controller sees,
and writes one JSON file that the screen-2 manifest embeds. After that file
exists nothing about the treatment may change.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from ..runtime import reach_datasheet
from . import run_hygiene
from .structural_controller_sampling import (
    ARMS, MISSING_DATA_RULE, PINNED_SOURCES, REPLAY_RULE, RETRY_RULE, SAMPLES_PER_ARM, prompt,
)
from .structural_first_token_table import SWEEP_CAPS
from .summarize_structural_table import BLOCKING_INVARIANTS, RESCUE2_COMPARISONS, SUPPORT_CRITERIA

VERSION = "structural_rescue2_treatment_v2"
CONTROL_CAP = 0.08
# The v1 confirmation cases are replayed in the rescue-2 table; their PR #39 receipt must be reproduced.
CONFIRMATION_REFERENCE = "results/structural_rescue_contract_20261103/pilot/results.json"
DETERMINISTIC_ARMS = ("b0", "fixed", "fixed_readout", "random", "random_readout", "datasheet_rule",
                      "fixed_readout_at_control_cap", "datasheet_rule_at_control_cap")
REQUIRED_KEYS = ("version", "sweep_analysis_sha256", "sweep_manifest_sha256", "sweep_checks", "cap_rule", "r_star",
                 "control_cap", "datasheets", "evaluator_sha256", "table", "deterministic_arms", "datasheet_rule",
                 "controller_arms", "samples_per_arm", "provider", "model", "opaque_case_ids", "system_prompt_sha256",
                 "controller_code_sha256", "retry_rule", "missing_data_rule", "replay_rule", "errored_push_rule",
                 "invalid_case_rule", "case_error_rule", "primary",
                 "comparisons", "comparison_scope", "harm", "strata", "secondary", "support_criteria", "inference")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def treatment(sweep_dir: Path) -> dict[str, Any]:
    analysis_bytes = (sweep_dir / "analysis_sweep.json").read_bytes()
    analysis = json.loads(analysis_bytes)
    manifest_bytes = (sweep_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if analysis.get("mode") != "sweep" or analysis.get("manifest_sha256") != _sha256(manifest_bytes):
        raise ValueError("analysis_is_not_of_this_sweep_manifest")
    if manifest["case_set"]["name"] != "pool62" or [float(c) for c in manifest["caps"]] != list(SWEEP_CAPS):
        raise ValueError("not_the_pool62_cap_sweep")
    plan = manifest.get("analysis_plan")
    if plan is None:
        raise ValueError("sweep_manifest_froze_no_analysis_plan")
    rule = analysis["cap_rule"]
    if (rule["candidates"], rule["default"], rule["margin"]) != (
            plan["r_star_candidates"], plan["r_star_default"], plan["r_star_margin"]):
        raise ValueError("cap_rule_differs_from_the_frozen_analysis_plan")
    if manifest["evaluator_sha256"] != run_hygiene.evaluator_sha256():
        raise ValueError("evaluator_changed_since_the_sweep")
    reproduction = analysis["reproduction"]
    if not reproduction.get("go_no_go") or not reproduction["compared"].get("pushes"):
        raise ValueError("sweep_reproduction_did_not_pass")
    issues = analysis["invariants"]
    absent = [name for name in BLOCKING_INVARIANTS if name not in issues]
    if absent:
        raise ValueError("sweep_analysis_lacks_invariants:" + ",".join(absent))
    if analysis["missing_pool_indices"] or any(issues[name] for name in BLOCKING_INVARIANTS):
        raise ValueError("sweep_not_clean_enough_to_bind")
    if not analysis["analysis_sources"]["all_equal"]:
        raise ValueError("analysis_code_differs_from_what_the_sweep_parts_ran")
    cap = float(analysis["r_star"]["r_star"])
    # Recorded, not gating: no controller prompt states anything these counts could contradict.
    at_r_star = analysis["mechanics"][f"{cap:.2f}"]
    sheets = {}
    for label, value in (("r_star", cap), ("control", CONTROL_CAP)):
        key = f"{value:.2f}"
        raw = (sweep_dir / f"datasheet_cap_{key}.json").read_bytes()
        sheet = json.loads(raw)
        reach_datasheet.verify(sheet, cap=value)
        if sheet["datasheet_sha256"] != analysis["datasheets"][key] or _sha256(raw) != analysis["datasheet_files"][key]:
            raise ValueError("datasheet_differs_from_the_sweep_analysis")
        if sheet["provenance"].get("table_manifest_sha256") != analysis["manifest_sha256"]:
            raise ValueError("datasheet_built_from_another_table")
        sheets[label] = {"cap": value, "file_sha256": _sha256(raw), "datasheet_sha256": sheet["datasheet_sha256"]}
    return {"version": VERSION,
            "sweep_analysis_sha256": _sha256(analysis_bytes), "sweep_manifest_sha256": analysis["manifest_sha256"],
            "sweep_checks": {"reproduction_expected": reproduction["expected"],
                             "reproduction_compared": reproduction["compared"],
                             "invalid_cases": analysis.get("invalid_cases", []),
                             "push_errors": len(analysis.get("push_errors", [])),
                             "mechanics_at_r_star": at_r_star,
                             "mechanics_at_control_cap": analysis["mechanics"].get(f"{CONTROL_CAP:.2f}"),
                             "analysis_sources_sha256": analysis["analysis_sources"]["sha256"]},
            "cap_rule": {"candidates": rule["candidates"], "default": rule["default"], "margin": rule["margin"],
                         "result": analysis["r_star"]},
            "r_star": cap, "control_cap": CONTROL_CAP, "datasheets": sheets,
            "evaluator_sha256": run_hygiene.evaluator_sha256(),
            "table": {"caps": sorted({cap, CONTROL_CAP}), "patch_caps": [cap], "patch_scope": "all",
                      "packet_caps": [cap], "references": [CONFIRMATION_REFERENCE]},
            "deterministic_arms": list(DETERMINISTIC_ARMS),
            "datasheet_rule": "readouts_in_source_order_skip_ends_output_and_already_top_push_first_gap_below_"
                              "stratum_max_closure_n_ge_5_else_noop",
            "controller_arms": list(ARMS), "samples_per_arm": SAMPLES_PER_ARM, "provider": "openai",
            "model": "gpt-5.6-luna",
            "opaque_case_ids": True,
            "system_prompt_sha256": {arm: _sha256(prompt(arm, cap).encode()) for arm in ARMS},
            "controller_code_sha256": {path: _sha256((run_hygiene.REPO / path).read_bytes()) for path in PINNED_SOURCES},
            "retry_rule": RETRY_RULE, "missing_data_rule": MISSING_DATA_RULE, "replay_rule": REPLAY_RULE,
            "errored_push_rule": "an_errored_push_counts_as_no_flip_the_b0_outcome_at_its_own_cap_and_is_listed",
            "invalid_case_rule": "a_case_whose_first_token_decomposition_failed_is_listed_and_never_scored",
            "case_error_rule": "a_case_that_errors_is_rerun_once_as_a_new_part_attempt_if_it_errors_again_it_is_"
                               "excluded_from_every_arm_and_listed",
            "primary": "choice_level_first_token_changing_choices_per_arm_on_the_rescue_split_and_harm_split_"
                       "losses_vs_b0_decided_by_support_criteria",
            "comparisons": [f"{left}_vs_{right}" for left, right in RESCUE2_COMPARISONS],
            "comparison_scope": "every_comparison_reported_separately_on_the_rescue_harm_and_confirmation_splits",
            "harm": "losses_vs_b0_on_the_harm_split_reported_separately_per_arm; "
                    "v1_confirmation_cases_reported_as_replay",
            "strata": ["b0_failure", "top1_class", "family"],
            "secondary": ["outcome_level_joint_success_rescue_and_loss_counts_per_arm_and_split_evaluator_v2_and_v1",
                          "oracle_ceiling_per_evaluator",
                          "fresh_datasheet_coverage_and_rule_flip_prediction_all_four_cells_and_gate_ties",
                          "choice_agreement_with_oracle_and_datasheet_rule",
                          "noop_when_nothing_could_change_unreachable_and_ends_output_choices",
                          "datasheet_rule_vs_fixed_readout_discordance_by_already_top_gap_gate_uncalibrated_ends_output",
                          "blind_audit_of_every_distinct_b0_and_changed_output_by_a_fresh_subagent"],
            "support_criteria": dict(SUPPORT_CRITERIA),
            "inference": "descriptive_counts_only_no_significance_claims"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    frozen = json.dumps(treatment(args.sweep_dir), indent=2, sort_keys=True) + "\n"
    with args.output.open("x") as handle:
        handle.write(frozen)
    print(json.dumps({"treatment_sha256": hashlib.sha256(frozen.encode()).hexdigest(), "path": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
