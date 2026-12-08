"""Read-only analysis of first-token tables and controller samples.

Cases come from the shared selector (structural_table_io), so the controller
sampler and the analyzer always see the same cases. The analysis checks the
table's invariants and its bitwise reproduction of earlier receipts. That
reproduction is the go/no-go gate: when it fails the CLI still writes the
analysis, writes no datasheet and exits nonzero. Every arm is then scored by
lookup: deterministic rules, controller samples and the oracle. A case whose
first-token decomposition failed is invalid: it is listed and never scored. A
push that errored counts as no flip (the B0 outcome) at its own cap and is
listed. No model or provider calls, and no output file is ever overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from typing import Any

from ..runtime import reach_datasheet
from .run_hygiene import REPO
from .structural_controller_sampling import (
    ARMS, MISSING_DATA_RULE, REPLAY_RULE, RETRY_RULE, SAMPLES_PER_ARM, VERSION as SAMPLING_VERSION,
)
from .structural_table_io import load_table, measured
from .summarize_structural_rescue import failure_type


R_STAR_CANDIDATES = (0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10)
R_STAR_DEFAULT = 0.08
R_STAR_MARGIN = 2
MODE_CASE_SET = {"known16": "known16", "sweep": "pool62", "rescue2": "rescue2"}
# Step 1 (design r2): three controller arms, three calls each, real case IDs for test-retest with PR #39.
STEP1_CONTROLLER_ARMS = ARMS
STEP1_SAMPLES = SAMPLES_PER_ARM
DETERMINISTIC_ARMS = ("b0", "fixed", "fixed_readout", "random", "random_readout", "datasheet_rule")
CONTROL_CAP_ARMS = {"fixed_readout": "fixed_readout_at_control_cap", "datasheet_rule": "datasheet_rule_at_control_cap"}
# The code that decides what a table means; each contributing part snapshotted it before it ran.
ANALYSIS_SOURCES = ("SpiralInterventionLab/examples/summarize_structural_table.py",
                    "SpiralInterventionLab/runtime/reach_datasheet.py",
                    "SpiralInterventionLab/examples/summarize_structural_rescue.py",
                    "SpiralInterventionLab/examples/structural_table_io.py")
BLOCKING_INVARIANTS = ("gap_mismatch", "edited_winner_not_first_token", "decomposition_mismatch",
                       "state_not_restored", "baseline_repeat_drift")
# Not errors of the measurement; counted per cap and reported (no controller prompt states anything about them).
MECHANICS_COUNTEREXAMPLES = ("third_token_flip", "already_top_first_token_change")
REPRODUCTION_CHECKS = ("boundary_found", "b0_logits", "b0_output", "recipe_ids", "pushes", "outputs",
                       "screen_boundary_found", "screen_b0_output")
RESCUE2_COMPARISONS = (("controller_datasheet", "controller"), ("controller_datasheet", "datasheet_rule"),
                       ("controller", "fixed_readout"), ("controller_datasheet", "fixed_readout"),
                       ("controller_mechanics", "controller"), ("datasheet_rule", "fixed_readout"),
                       ("fixed_readout", "fixed_readout_at_control_cap"),
                       ("datasheet_rule", "datasheet_rule_at_control_cap"))
STEP1_COMPARISONS = RESCUE2_COMPARISONS[:6]
SUPPORT_CRITERIA = {
    "primary": "choice_level_an_arm_helps_only_if_it_makes_more_first_token_changing_choices_on_the_rescue_split_"
               "than_its_comparator_and_has_no_more_harm_split_losses_vs_b0",
    "secondary": "outcome_level_an_arm_helps_only_if_it_has_more_rescue_split_rescues_vs_b0_than_its_comparator_"
                 "and_no_more_harm_split_losses_vs_b0",
    "first_token_changing_choice": "a_choice_whose_push_changes_the_first_token_in_the_table_"
                                   "noop_error_invalid_and_errored_pushes_never_do",
    "controller_arm_counts": "sum_over_cases_of_the_mean_over_its_k_samples_intention_to_treat",
    "evaluator": "v2"}
REACH_BANDS = ("likely", "borderline", "unlikely", "already_top", "uncalibrated")
# Per case and arm: 0/1 for a deterministic arm, the mean over k samples for a controller arm.
POINT_KEYS = ("joint_success", "rescue", "loss", "joint_success_v1", "rescue_v1", "loss_v1", "first_token_changed")
FRESH_CELLS = ("predicted_flip_flipped", "predicted_flip_not_flipped", "predicted_no_flip_flipped",
               "predicted_no_flip_not_flipped")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sheet_bytes(sheets: Any) -> bytes:
    """How a datasheet file (one sheet, or a map of leave-one-out sheets) is written and hashed."""
    return (json.dumps(sheets, indent=2, sort_keys=True) + "\n").encode()


def plain(value: Any) -> Any:
    """Exact fractions (per-case means) as JSON numbers."""
    if isinstance(value, Fraction):
        return int(value) if value.denominator == 1 else round(float(value), 6)
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def _near(value: float, caps: Any) -> bool:
    return any(abs(float(c) - float(value)) < 1e-9 for c in caps)


# ---------------------------------------------------------------- plan, sources, provenance


def analysis_plan() -> dict[str, Any]:
    """The constants a table manifest freezes as its analysis_plan before any part runs."""
    return {"r_star_candidates": list(R_STAR_CANDIDATES), "r_star_default": R_STAR_DEFAULT,
            "r_star_margin": R_STAR_MARGIN, "datasheet_min_n": reach_datasheet.MIN_N,
            "quantum": reach_datasheet.QUANTUM}


def check_analysis_plan(manifest: dict) -> dict[str, Any]:
    plan = manifest.get("analysis_plan")
    if plan is not None and plan != analysis_plan():
        raise ValueError("analysis_plan_in_the_manifest_differs_from_the_analyzer_constants")
    return {"in_manifest": plan is not None, "constants": analysis_plan()}


def chosen_part_hashes(binding: dict) -> dict[str, str]:
    """results.json sha256 of every part that supplied a scored case."""
    chosen = set(binding["chosen_parts"].values())
    return {a["part"]: a["results_sha256"] for a in binding["attempts"] if a["part"] in chosen}


def analysis_sources(table_dir: Path, binding: dict) -> dict[str, Any]:
    """Whether the analysis code now equals the snapshot each contributing part took before it ran."""
    current = {path: sha256((REPO / path).read_bytes()) for path in ANALYSIS_SOURCES}
    per_part = {}
    for part in sorted(set(binding["chosen_parts"].values())):
        snapshot = json.loads((table_dir / part / "execution_plan.json").read_text()).get("code_sha256", {})
        per_part[part] = {path: snapshot.get(path) == digest for path, digest in current.items()}
    return {"sha256": current, "equal_to_part_snapshots": per_part,
            "all_equal": bool(per_part) and all(all(row.values()) for row in per_part.values())}


def provenance(binding: dict, cases: list[dict]) -> dict[str, Any]:
    """What a datasheet built from this table names: the frozen manifest, the chosen parts and the cases."""
    return {"table_manifest_sha256": binding["manifest_sha256"], "table_parts": chosen_part_hashes(binding),
            "cases": [c["case_id"] for c in measured(cases)]}


def split_ids(cases: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for case in measured(cases):
        out.setdefault(case["split"], []).append(case["case_id"])
    return out


# ---------------------------------------------------------------- invariants and reproduction


def invariants(cases: list[dict]) -> dict[str, list]:
    issues: dict[str, list] = {name: [] for name in BLOCKING_INVARIANTS + MECHANICS_COUNTEREXAMPLES}
    for case in measured(cases):
        case_id, b0_rows = case["case_id"], {}
        for push in case["pushes"]:
            if push.get("status") == "error":
                continue
            for row in push["readout"]["rows"]:
                b0_rows[row["token_id"]] = row["baseline_gap_to_fixed_winner"]
            if not push["edited_winner_matches_first_token"]:
                issues["edited_winner_not_first_token"].append([case_id, push["recipe_id"]])
        for row in case["structure_readout"]:
            if row["token_id"] in b0_rows and row.get("gap_to_top1") != b0_rows[row["token_id"]]:
                issues["gap_mismatch"].append([case_id, row["token_id"]])
        if case.get("decomposition_mismatches"):
            issues["decomposition_mismatch"].append([case_id, case["decomposition_mismatches"]])
        if not case.get("state_restored"):
            issues["state_not_restored"].append(case_id)
        for branch in [case["b0"], *case.get("outcomes", [])]:
            drift = branch.get("baseline_repeat_max_abs_logit_delta")
            if drift:
                issues["baseline_repeat_drift"].append([case_id, branch.get("role", "b0"),
                                                        branch.get("representative_recipe_id"), drift])
    for row in reach_datasheet.table_rows(measured(cases)):
        if row["kind"] != "readout":
            continue
        if row["third_token"]:
            issues["third_token_flip"].append([row["case_id"], row["recipe_id"], row["cap"]])
        if row["already_top"] and row["first_token_changed"]:
            issues["already_top_first_token_change"].append([row["case_id"], row["recipe_id"], row["cap"]])
    return issues


def mechanics(issues: dict[str, list], caps: Any) -> dict[str, dict[str, int]]:
    """Third-token flips and already-top first-token changes at each cap."""
    return {f"{float(cap):.2f}": {
        "third_token_flips": sum(abs(e[2] - float(cap)) < 1e-12 for e in issues["third_token_flip"]),
        "already_top_first_token_changes": sum(abs(e[2] - float(cap)) < 1e-12
                                               for e in issues["already_top_first_token_change"])}
        for cap in caps}


def push_errors(cases: list[dict]) -> list[dict]:
    """Errored pushes of scored cases; each counts as no flip (the B0 outcome) at its own cap only."""
    return [{"case_id": c["case_id"], "recipe_id": p["recipe_id"], "kind": p["kind"], "cap": p["cap"],
             "error_type": p.get("error_type"), "error": p.get("error")}
            for c in measured(cases) for p in c["pushes"] if p.get("status") == "error"]


def table_pushed(manifest: dict, kind: str | None, cap: float, component: str | None, pool_index: int) -> bool:
    """Whether the frozen table configuration pushed this recipe kind at this cap for this case."""
    from .structural_first_token_table import SPOT_CHECK_EVERY  # lazy: the table runner imports this module
    if kind == "readout":
        return _near(cap, manifest["caps"])
    if kind == "patch":
        return _near(cap, manifest["patch_caps"]) and (
            manifest["patch_scope"] == "all" or component == "common_orthogonal" or pool_index % SPOT_CHECK_EVERY == 0)
    return False


def reproduce(manifest: dict, cases: list[dict]) -> dict[str, Any]:
    """Bitwise agreement with the manifest's reference receipts, on everything the table was set up to measure.

    Counts what each reference lets us expect and what was actually compared. A
    reference case the table did not measure, a recipe it should have pushed but
    lacks, an errored push and a packet whose recipe IDs differ are mismatches.
    The go/no-go passes only with no mismatch, every expected comparison made
    and at least one push compared.
    """
    listed = {c["case_id"]: index for index, c in enumerate(manifest["cases"])}
    by_id = {c["case_id"]: c for c in cases}
    expected: Counter = Counter()
    compared: Counter = Counter()
    mismatches: list[list] = []

    def flag(*entry: Any) -> None:
        if list(entry) not in mismatches:
            mismatches.append(list(entry))

    for path, digest in manifest["references"].items():
        raw = (REPO / path).read_bytes()
        if sha256(raw) != digest:
            raise ValueError("reference_receipt_changed:" + path)
        report = json.loads(raw)
        for old in report.get("cases", []):
            case_id = old["case_id"]
            if case_id not in listed:
                continue
            case = by_id.get(case_id)
            usable = case is not None and bool(case.get("boundary_found")) and "b0" in case
            valid = usable and case.get("status") == "ok"
            expected["boundary_found"] += 1
            if case is None:
                flag(case_id, "case_not_measured")
            else:
                compared["boundary_found"] += 1
                if bool(case.get("boundary_found")) != bool(old.get("boundary_found")):
                    flag(case_id, "boundary_found")
            b0 = old["policies"].get("b0", {})
            if b0.get("status") == "ok":
                for check, key in (("b0_logits", "baseline_logits_sha256"), ("b0_output", "output")):
                    expected[check] += 1
                    if usable:
                        compared[check] += 1
                        if case["b0"].get(key) != b0.get(key):
                            flag(case_id, check)
            rows_by_id: dict[str, list[dict]] = {}
            old_caps = set()
            for row in [*old["policies"].values(), *old.get("calibration_matrix", [])]:
                command = row.get("command")
                if not command:
                    continue
                edit = command["edits"][0]
                cap = float(edit["meta"]["relative_write_cap"])
                old_caps.add(cap)
                kind = row.get("recipe_kind") or row.get("kind")
                component = row.get("recipe_component") or row.get("component")
                if row.get("status") == "ok" and table_pushed(manifest, kind, cap, component, listed[case_id]):
                    rows_by_id.setdefault(edit["id"], []).append(row)
            if old.get("recipe_ids") is not None and len(old_caps) == 1:
                (old_cap,) = old_caps
                if _near(old_cap, manifest.get("packet_caps", [])):
                    expected["recipe_ids"] += 1
                    if usable:
                        packet = case.get("packets", {}).get(f"{old_cap:.2f}")
                        if packet is None:
                            flag(case_id, "packet_missing", f"{old_cap:.2f}")
                        else:
                            compared["recipe_ids"] += 1
                            if [r["recipe_id"] for r in packet["recipes"]] != list(old["recipe_ids"]):
                                flag(case_id, "recipe_ids", f"{old_cap:.2f}")
            pushes = {p["recipe_id"]: p for p in case["pushes"]} if usable else {}
            for recipe_id, rows in rows_by_id.items():
                expected["pushes"] += len(rows)
                expected["outputs"] += len(rows)
                if not usable:
                    continue
                mine = pushes.get(recipe_id)
                if mine is None:
                    flag(case_id, "recipe_missing", recipe_id)
                    continue
                if mine.get("status") == "error":
                    flag(case_id, "push_error", recipe_id)
                    continue
                for row in rows:
                    compared["pushes"] += 1
                    if mine["first_token_id"] != row["first_token_id"] or mine["readout"]["rows"] != row["readout"]["rows"]:
                        flag(case_id, "push", recipe_id)
                    if valid:
                        compared["outputs"] += 1
                        if outcome(case, mine["first_token_id"])["output"] != row["output"]:
                            flag(case_id, "output", recipe_id)
            if usable and not valid and rows_by_id:
                flag(case_id, "case_invalid")
        for old in report.get("rows", []):
            case_id = old["case_id"]
            if case_id not in listed:
                continue
            case = by_id.get(case_id)
            expected["screen_boundary_found"] += 1
            expected["screen_b0_output"] += bool(old.get("boundary_found"))
            if case is None:
                flag(case_id, "case_not_measured")
                continue
            compared["screen_boundary_found"] += 1
            if bool(case.get("boundary_found")) != bool(old.get("boundary_found")):
                flag(case_id, "screen_boundary_found")
                continue
            if old.get("boundary_found") and "b0" in case:
                compared["screen_b0_output"] += 1
                if case["b0"]["output"] != old["output"]:
                    flag(case_id, "screen_b0_output")
    reasons = (["mismatches"] if mismatches else []) + [
        f"not_compared:{k}" for k in REPRODUCTION_CHECKS if compared[k] != expected[k]] + (
        [] if compared["pushes"] else ["no_push_compared"])
    return {"expected": {k: expected[k] for k in REPRODUCTION_CHECKS},
            "compared": {k: compared[k] for k in REPRODUCTION_CHECKS},
            "mismatches": mismatches, "go_no_go": not reasons, "reasons": reasons}


# ---------------------------------------------------------------- lookups


def outcome(case: dict, token: int) -> dict:
    """The decoded branch for a first token. Raises if the table has none, or if it began with another token."""
    if token == case["b0"]["first_token_id"]:
        return case["b0"]
    row = next((o for o in case["outcomes"] if o["push_first_token_id"] == token and o["role"] == "outcome"), None)
    if row is None:
        raise ValueError(f"no_outcome_branch_for_first_token:{case['case_id']}:{token}")
    if row["first_token_id"] != row["push_first_token_id"]:
        raise ValueError(f"outcome_branch_began_with_another_token:{case['case_id']}:{token}")
    return row


def push_of(case: dict, recipe_id: str) -> dict:
    push = next((p for p in case["pushes"] if p["recipe_id"] == recipe_id), None)
    if push is None:
        # Packets offer only pushed recipes, so an unmeasured choice means the inputs are inconsistent.
        raise ValueError(f"choice_not_measured:{case['case_id']}:{recipe_id}")
    return push


def judged(case: dict, recipe_id: str | None) -> dict[str, Any]:
    """The table's outcome for one choice; None is noop. An errored push is no flip (B0) at its cap."""
    b0 = case["b0"]
    push = None if recipe_id is None else push_of(case, recipe_id)
    errored = push is not None and push.get("status") == "error"
    token = b0["first_token_id"] if push is None or errored else push["first_token_id"]
    branch = outcome(case, token)
    return {"recipe_id": recipe_id, "kind": push["kind"] if push else None, "push_error": errored,
            "first_token_id": token, "first_token_changed": token != b0["first_token_id"],
            "joint_success": bool(branch["joint_success"]),
            "joint_success_v1": bool(branch["evaluation_v1"]["joint_success"]), "output": branch["output"]}


def family(source: str) -> str:
    if source.startswith("In order to"):
        return "purpose_first"
    return "purpose_last" if ", in order to" in source else "deadline_first"


def strata(case: dict) -> dict[str, str]:
    return {"b0_failure": failure_type(case["b0"]) or "success", "top1_class": reach_datasheet.top1_class(case),
            "family": family(case.get("source", ""))}


def catalog(case: dict, cap: float) -> list[dict]:
    """The v2 catalog order at ``cap`` when the table stored its packet; else the measured readouts."""
    packet = case.get("packets", {}).get(f"{cap:.2f}")
    if packet is not None:
        return packet["recipes"]
    return [{"recipe_id": p["recipe_id"], "kind": p["kind"], "component": p["component"], "sources": p["sources"]}
            for p in case["pushes"] if p["kind"] == "readout" and abs(p["cap"] - cap) < 1e-12]


def rule_trace(case: dict, recipes: list[dict], sheet: dict) -> list[dict[str, Any]]:
    """The datasheet rule's view of each readout in catalog order: its band, a gate tie, and why it is skipped."""
    klass = reach_datasheet.top1_class(case)
    trace = []
    for recipe in recipes:
        if recipe["kind"] != "readout":
            continue
        entry = reach_datasheet.recipe_entry(recipe, case["structure_readout"], sheet, case_top1_class=klass)
        skip = ("ends_output" if entry["ends_output"] else "already_top" if entry["reach"] == "already_top"
                else "gap_gate" if entry["reach"] == "unlikely" else "uncalibrated" if entry["reach"] == "uncalibrated"
                else None)
        trace.append({"recipe_id": recipe["recipe_id"], "reach": entry["reach"], "ends_output": entry["ends_output"],
                      "gate_tie": reach_datasheet.recipe_gate_tie(recipe, case["structure_readout"], sheet,
                                                                  case_top1_class=klass), "skip": skip})
    return trace


def deterministic_choices(case: dict, cap: float, sheet: dict | None) -> dict[str, str | None]:
    recipes = catalog(case, cap)
    readouts = [r for r in recipes if r["kind"] == "readout"]
    patches = [r for r in recipes if r["kind"] == "patch"]
    digest = int.from_bytes(hashlib.sha256((case["case_id"] + ":17").encode()).digest(), "big")
    choices = {"b0": None, "fixed_readout": readouts[0]["recipe_id"] if readouts else None,
               "random_readout": readouts[digest % len(readouts)]["recipe_id"] if readouts else None}
    if patches:
        orthogonal = next((r for r in patches if r["component"] == "common_orthogonal"), None)
        choices.update(fixed=orthogonal and orthogonal["recipe_id"], random=recipes[digest % len(recipes)]["recipe_id"])
    if sheet is not None:
        klass = reach_datasheet.top1_class(case)
        entries = [reach_datasheet.recipe_entry(r, case["structure_readout"], sheet, case_top1_class=klass)
                   for r in readouts]
        choices["datasheet_rule"] = reach_datasheet.rule_choice(readouts, entries)
    return choices


def oracle(case: dict, cap: float, key: str = "joint_success") -> dict[str, Any]:
    """Best single push at ``cap`` under one evaluator (B0 when B0 passes or nothing rescues); headroom only."""
    base = judged(case, None)
    if base[key]:
        return base
    for recipe in catalog(case, cap):
        result = judged(case, recipe["recipe_id"])
        if result[key]:
            return result
    return base


def could_change(case: dict, cap: float) -> bool:
    """Whether any recipe offered at ``cap`` changes the first token (an errored push never does)."""
    return any(judged(case, r["recipe_id"])["first_token_changed"] for r in catalog(case, cap))


# ---------------------------------------------------------------- datasheets


def pool_sheets(manifest: dict, cases: list[dict], *, provenance: dict, patch_cap: float | None,
                exclude_case: str | None = None) -> dict[float, dict]:
    rows = reach_datasheet.table_rows(measured(cases))
    return {cap: reach_datasheet.build(rows, cap=cap, provenance=provenance, patch_rows=rows, patch_cap=patch_cap,
                                       exclude_case=exclude_case) for cap in manifest["caps"]}


def loo_sheets(cases: list[dict], cap: float, provenance: dict, *, patch_cap: float | None = None,
               rows: list[dict] | None = None) -> dict[str, dict]:
    """One sheet per scored case, built without that case (patch stats at ``patch_cap``, default ``cap``)."""
    rows = reach_datasheet.table_rows(measured(cases)) if rows is None else rows
    patch_cap = cap if patch_cap is None else patch_cap
    return {c["case_id"]: reach_datasheet.build(rows, cap=cap, provenance=provenance, patch_rows=rows,
                                                patch_cap=patch_cap, exclude_case=c["case_id"]) for c in measured(cases)}


# ---------------------------------------------------------------- arms


def arm_table(cases: list[dict], cap: float, sheets: dict) -> dict[str, dict[str, dict]]:
    """Per case: every deterministic arm's choice and outcome, plus the oracle under each evaluator."""
    table = {}
    for case in measured(cases):
        sheet = sheets.get(case["case_id"], sheets.get("*"))
        choices = deterministic_choices(case, cap, sheet)
        row = {arm: judged(case, recipe) for arm, recipe in choices.items()}
        if "datasheet_rule" in choices:
            examined = []
            for item in rule_trace(case, catalog(case, cap), sheet):
                examined.append(item)
                if item["recipe_id"] == choices["datasheet_rule"]:
                    break
            row["datasheet_rule"]["gate_ties"] = [i["recipe_id"] for i in examined if i["gate_tie"]]
        row["oracle"] = oracle(case, cap)
        row["oracle_v1"] = oracle(case, cap, "joint_success_v1")
        table[case["case_id"]] = row
    return table


def tally(cases: list[dict], per_case: dict[str, dict[str, dict]], arm: str, key: str = "joint_success") -> dict:
    by_id = {c["case_id"]: c for c in measured(cases)}
    out = {"cases": 0, "joint_successes": 0, "rescues": 0, "losses": 0, "edits": 0, "first_token_changes": 0,
           "push_errors": 0, "gate_tie_cases": 0}
    for case_id, arms in per_case.items():
        if arm not in arms or case_id not in by_id:
            continue
        result = arms[arm]
        b0 = by_id[case_id]["b0"]
        base = b0["joint_success"] if key == "joint_success" else b0["evaluation_v1"]["joint_success"]
        out["cases"] += 1
        out["joint_successes"] += bool(result[key])
        out["rescues"] += bool(result[key] and not base)
        out["losses"] += bool(base and not result[key])
        out["edits"] += result["recipe_id"] is not None
        out["first_token_changes"] += bool(result["first_token_changed"])
        out["push_errors"] += bool(result.get("push_error"))
        out["gate_tie_cases"] += bool(result.get("gate_ties"))
    out["net"] = out["rescues"] - out["losses"]
    return out


def tallies(cases: list[dict], determined: dict[str, dict[str, dict]], arms: tuple[str, ...]) -> dict[str, dict]:
    """v2 and v1 tallies per arm; the v1 ceiling is the oracle chosen under v1."""
    out = {}
    for arm in arms:
        if any(arm in row for row in determined.values()):
            out[arm] = {"v2": tally(cases, determined, arm),
                        "v1": tally(cases, determined, "oracle_v1" if arm == "oracle" else arm, "joint_success_v1")}
    return out


# ---------------------------------------------------------------- choices (deterministic and controller)


def chosen_recipe(row: dict) -> str | None:
    """Intention to treat: an error or an invalid answer is a noop."""
    if row["status"] == "selected":
        if not row.get("recipe_id"):
            raise ValueError("selected_choice_without_a_recipe")
        return row["recipe_id"]
    if row["status"] not in ("noop", "error", "invalid"):
        raise ValueError("unknown_choice_status:" + str(row["status"]))
    return None


def determined_rows(determined: dict[str, dict[str, dict]], arms: tuple[str, ...],
                    rename: dict[str, str] | None = None) -> list[dict]:
    """Deterministic arms as choice rows (one sample per case)."""
    return [{"case_id": case_id, "arm": (rename or {}).get(arm, arm), "sample": 0,
             "status": "noop" if row[arm]["recipe_id"] is None else "selected", "recipe_id": row[arm]["recipe_id"]}
            for case_id, row in determined.items() for arm in arms if arm in row]


def choice_results(cases: list[dict], rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    by_id = {c["case_id"]: c for c in measured(cases)}
    out: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        case = by_id.get(row["case_id"])
        if case is None:
            raise ValueError("choice_for_a_case_the_analysis_does_not_score:" + str(row["case_id"]))
        out.setdefault(row["case_id"], {}).setdefault(row["arm"], []).append(judged(case, chosen_recipe(row)))
    return out


def _new_stats() -> dict[str, Any]:
    return {"samples": 0, "selected": 0, "noop": 0, "errors": 0, "invalid": 0, "patch": 0, "readout": 0,
            "push_errors": 0, "first_token_changing": 0, "unchanged_push": 0, "ends_output": 0, "unreachable": 0,
            "reach": {band: 0 for band in REACH_BANDS}, "gate_ties": 0,
            "joint_successes": 0, "rescues": 0, "losses": 0, "joint_successes_v1": 0, "rescues_v1": 0,
            "losses_v1": 0, "nothing_could_change": 0, "noop_when_nothing_could_change": 0,
            "agrees_with_datasheet_rule": 0, "oracle_helps": 0, "agrees_with_oracle_recipe": 0,
            "agrees_with_oracle_first_token": 0, "helpful_chosen": 0, "targets": {}}


def choice_stats(cases: list[dict], rows: list[dict], cap: float, sheets: dict,
                 determined: dict[str, dict[str, dict]]) -> dict[str, dict[str, dict]]:
    """Choice-level measures per arm and split, counted per sample (one per case for a deterministic arm).

    first_token_changing: the push changes the first token in the table. unreachable:
    a readout whose reach is 'unlikely' on the case's sheet. nothing_could_change:
    no recipe offered at the cap changes the first token. Agreement with the
    oracle is counted on samples where the oracle rescues a B0 failure.
    """
    by_id = {c["case_id"]: c for c in measured(cases)}
    changeable: dict[str, bool] = {}
    out: dict[str, dict[str, dict]] = {}
    for row in rows:
        case = by_id.get(row["case_id"])
        if case is None:
            raise ValueError("choice_for_a_case_the_analysis_does_not_score:" + str(row["case_id"]))
        case_id, b0 = case["case_id"], case["b0"]
        recipe = chosen_recipe(row)
        result = judged(case, recipe)
        stats = out.setdefault(row["arm"], {}).setdefault(case["split"], _new_stats())
        stats["samples"] += 1
        stats["selected"] += recipe is not None
        stats["noop"] += recipe is None
        stats["errors"] += row["status"] == "error"
        stats["invalid"] += row["status"] == "invalid"
        if recipe is not None:
            push = push_of(case, recipe)
            stats[push["kind"]] += 1
            stats["push_errors"] += result["push_error"]
            if push["kind"] == "readout":
                piece = push["sources"][0]["piece"]
                stats["targets"][piece] = stats["targets"].get(piece, 0) + 1
                stats["ends_output"] += str(piece).strip() in reach_datasheet.ENDS_OUTPUT
                sheet = sheets.get(case_id, sheets.get("*"))
                if sheet is not None:
                    klass = reach_datasheet.top1_class(case)
                    band = reach_datasheet.recipe_entry(push, case["structure_readout"], sheet,
                                                        case_top1_class=klass)["reach"]
                    stats["reach"][band] += 1
                    stats["unreachable"] += band == "unlikely"
                    stats["gate_ties"] += reach_datasheet.recipe_gate_tie(push, case["structure_readout"], sheet,
                                                                          case_top1_class=klass)
        changed = bool(result["first_token_changed"])
        stats["first_token_changing"] += changed
        stats["unchanged_push"] += recipe is not None and not changed
        for suffix, key, base in (("", "joint_success", b0["joint_success"]),
                                  ("_v1", "joint_success_v1", b0["evaluation_v1"]["joint_success"])):
            stats["joint_successes" + suffix] += result[key]
            stats["rescues" + suffix] += result[key] and not base
            stats["losses" + suffix] += bool(base) and not result[key]
        if case_id not in changeable:
            changeable[case_id] = could_change(case, cap)
        if not changeable[case_id]:
            stats["nothing_could_change"] += 1
            stats["noop_when_nothing_could_change"] += recipe is None
        arms = determined.get(case_id, {})
        if "datasheet_rule" in arms:
            stats["agrees_with_datasheet_rule"] += recipe == arms["datasheet_rule"]["recipe_id"]
        best = arms.get("oracle")
        if best is not None and best["joint_success"] and not b0["joint_success"]:
            stats["oracle_helps"] += 1
            stats["agrees_with_oracle_recipe"] += recipe == best["recipe_id"]
            stats["agrees_with_oracle_first_token"] += result["first_token_id"] == best["first_token_id"]
            stats["helpful_chosen"] += result["joint_success"]
    return out


def point(result: dict, b0: dict) -> dict[str, Fraction]:
    base, base_v1 = bool(b0["joint_success"]), bool(b0["evaluation_v1"]["joint_success"])
    ok, ok_v1 = bool(result["joint_success"]), bool(result["joint_success_v1"])
    return {"joint_success": Fraction(ok), "rescue": Fraction(ok and not base), "loss": Fraction(base and not ok),
            "joint_success_v1": Fraction(ok_v1), "rescue_v1": Fraction(ok_v1 and not base_v1),
            "loss_v1": Fraction(base_v1 and not ok_v1), "first_token_changed": Fraction(bool(result["first_token_changed"]))}


def case_values(cases: list[dict], results: dict[str, dict[str, list[dict]]]) -> dict[str, dict[str, dict]]:
    """Per case and arm, exact: 0/1 for one choice, the mean over k samples for a controller arm."""
    by_id = {c["case_id"]: c for c in measured(cases)}
    values: dict[str, dict[str, dict]] = {}
    for case_id, arms in results.items():
        b0 = by_id[case_id]["b0"]
        for arm, items in arms.items():
            points = [point(r, b0) for r in items]
            values.setdefault(case_id, {})[arm] = {k: sum((p[k] for p in points), Fraction(0)) / len(points)
                                                   for k in POINT_KEYS}
    return values


def per_case_mean(values: dict[str, dict[str, dict]], splits: dict[str, list[str]]) -> dict[str, dict[str, dict]]:
    """Per arm and split: the number of cases and the sum over cases of each per-case mean."""
    out: dict[str, dict[str, dict]] = {}
    for split, ids in splits.items():
        for case_id in ids:
            for arm, value in values.get(case_id, {}).items():
                cell = out.setdefault(arm, {}).setdefault(split, {"cases": 0, **{k: Fraction(0) for k in POINT_KEYS}})
                cell["cases"] += 1
                for key in POINT_KEYS:
                    cell[key] += value[key]
    return out


def comparison(values: dict[str, dict[str, dict]], determined: dict[str, dict[str, dict]], left: str, right: str,
               case_ids: list[str]) -> dict[str, Any]:
    """Paired comparison on per-case values (joint success, rescues, losses, first-token changes)."""
    rows, missing = [], []
    for case_id in case_ids:
        arms = values.get(case_id, {})
        if left in arms and right in arms:
            rows.append((case_id, arms[left], arms[right]))
        else:
            missing.append(case_id)

    def side(case_id: str, arm: str, value: dict) -> dict:
        shown = {"joint_success": value["joint_success"], "first_token_changed": value["first_token_changed"]}
        result = determined.get(case_id, {}).get(arm)
        if result is not None:
            shown.update(recipe_id=result["recipe_id"], first_token_id=result["first_token_id"])
        return shown

    return {"cases": len(rows), "missing": missing,
            "left_higher": sum(a["joint_success"] > b["joint_success"] for _, a, b in rows),
            "right_higher": sum(b["joint_success"] > a["joint_success"] for _, a, b in rows),
            "left": {k: sum((a[k] for _, a, _ in rows), Fraction(0)) for k in POINT_KEYS},
            "right": {k: sum((b[k] for _, _, b in rows), Fraction(0)) for k in POINT_KEYS},
            "discordant": [{"case_id": case_id, "left": side(case_id, left, a), "right": side(case_id, right, b)}
                           for case_id, a, b in rows if a["joint_success"] != b["joint_success"]]}


def discordance_causes(cases: list[dict], determined: dict[str, dict[str, dict]], cap: float, sheets: dict,
                       case_ids: list[str]) -> dict[str, Any]:
    """Why the datasheet rule chose differently from fixed readout: its reason to skip fixed readout's target.

    already_top (skip greedy), gap_gate (reach unlikely), uncalibrated, or ends_output.
    """
    by_id = {c["case_id"]: c for c in measured(cases)}
    by_case, causes = {}, Counter()
    for case_id in case_ids:
        arms = determined.get(case_id, {})
        if "datasheet_rule" not in arms or "fixed_readout" not in arms:
            continue
        fixed, rule = arms["fixed_readout"]["recipe_id"], arms["datasheet_rule"]["recipe_id"]
        if fixed == rule:
            continue
        case = by_id[case_id]
        sheet = sheets.get(case_id, sheets.get("*"))
        item = next((t for t in rule_trace(case, catalog(case, cap), sheet) if t["recipe_id"] == fixed), None)
        cause = (item and item["skip"]) or "unexplained"
        by_case[case_id] = {"cause": cause, "gate_tie": bool(item and item["gate_tie"]), "fixed_readout": fixed,
                            "datasheet_rule": rule}
        causes[cause] += 1
    return {"cases": len(by_case), "causes": dict(causes), "by_case": by_case}


def support(values: dict[str, dict[str, dict]], left: str, right: str, splits: dict[str, list[str]]) -> dict:
    """The pre-registered support verdicts for one comparison (SUPPORT_CRITERIA): choice level, then outcome level."""
    rescue, harm = splits.get("rescue", []), splits.get("harm", [])
    complete = all(arm in values.get(case_id, {}) for case_id in rescue + harm for arm in (left, right))

    def total(arm: str, ids: list[str], key: str) -> Fraction:
        return sum((values[i][arm][key] for i in ids if arm in values.get(i, {})), Fraction(0))

    changes = {side: total(arm, rescue, "first_token_changed") for side, arm in (("left", left), ("right", right))}
    rescues = {side: total(arm, rescue, "rescue") for side, arm in (("left", left), ("right", right))}
    losses = {side: total(arm, harm, "loss") for side, arm in (("left", left), ("right", right))}
    no_more_losses = losses["left"] <= losses["right"]
    return {"complete": complete,
            "choice_level": {"first_token_changing_choices_rescue_split": changes, "harm_split_losses": losses,
                             "helps": (changes["left"] > changes["right"] and no_more_losses) if complete else None},
            "outcome_level": {"rescues_rescue_split": rescues, "harm_split_losses": losses,
                              "helps": (rescues["left"] > rescues["right"] and no_more_losses) if complete else None}}


def strata_table(cases: list[dict], values: dict[str, dict[str, dict]]) -> dict[str, dict]:
    """Per split, arm and stratum (B0 failure type, top-1 class, family): sums of per-case values."""
    out: dict[str, dict] = {}
    for case in measured(cases):
        labels = strata(case)
        for arm, value in values.get(case["case_id"], {}).items():
            for name in ("b0_failure", "top1_class", "family"):
                cell = out.setdefault(case["split"], {}).setdefault(arm, {}).setdefault(name, {}).setdefault(
                    labels[name], {"cases": 0, **{k: Fraction(0) for k in POINT_KEYS}})
                cell["cases"] += 1
                for key in POINT_KEYS:
                    cell[key] += value[key]
    return out


def scored_arms(cases: list[dict], cap: float, sheets: dict, determined: dict[str, dict[str, dict]],
                controller_rows: list[dict], arms: tuple[str, ...]) -> tuple[dict, dict]:
    """Choice-level stats at ``cap`` for ``arms``, the oracle and controller arms; exact per-case values for
    every arm in ``determined`` (cap-control arms included) and every controller arm."""
    rows = determined_rows(determined, arms + ("oracle",)) + list(controller_rows)
    results = {case_id: {arm: [result] for arm, result in row.items()} for case_id, row in determined.items()}
    for case_id, by_arm in choice_results(cases, controller_rows).items():
        results.setdefault(case_id, {}).update(by_arm)
    return choice_stats(cases, rows, cap, sheets, determined), case_values(cases, results)


# ---------------------------------------------------------------- sweep (step 2)


def r_star(per_cap_net: dict[float, int]) -> dict[str, Any]:
    candidates = {c: per_cap_net[c] for c in R_STAR_CANDIDATES if c in per_cap_net}
    best = max(candidates.values())
    if best <= 0:
        return {"r_star": R_STAR_DEFAULT, "reason": "fallback_max_net_not_positive", "best_net": best}
    c_best = min(c for c, net in candidates.items() if net == best)
    if c_best != R_STAR_DEFAULT and best - candidates[R_STAR_DEFAULT] >= R_STAR_MARGIN:
        return {"r_star": c_best, "reason": f"net_beats_0.08_by_at_least_{R_STAR_MARGIN}", "best_net": best}
    return {"r_star": R_STAR_DEFAULT, "reason": "0.08_kept_margin_below_threshold_or_best", "best_net": best,
            "best_cap": c_best}


def loo_flip_prediction(cases: list[dict]) -> dict[str, dict[str, dict]]:
    """Per cap and (piece, class): would the leave-one-out max closure have predicted each flip? All four cells."""
    rows = [r for r in reach_datasheet.table_rows(measured(cases)) if r["kind"] == "readout" and not r["already_top"]]
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((f"{row['cap']:.2f}", row["token_id"], row["top1_class"]), []).append(row)
    out: dict[str, dict[str, dict]] = {}
    for (cap, _token, _klass), group in sorted(groups.items()):
        for row in group:
            others = [o["closure"] for o in group if o["case_id"] != row["case_id"]]
            bucket = out.setdefault(cap, {}).setdefault(f"{row['piece']}|{row['top1_class']}", {
                "n": 0, "uncalibrated": 0, **{c: 0 for c in FRESH_CELLS}, "hits": 0, "misses": 0, "gate_ties": 0,
                "flip_ties": 0, "third_token": 0})
            bucket["n"] += 1
            bucket["flip_ties"] += row["tie"]
            bucket["third_token"] += bool(row["third_token"])
            if len(others) < reach_datasheet.MIN_N:
                bucket["uncalibrated"] += 1
                continue
            closure = {"n": len(others), "min": min(others), "max": max(others)}
            predicted = row["baseline_gap"] < closure["max"]
            flipped = row["target_became_next"]
            bucket[f"predicted_{'flip' if predicted else 'no_flip'}_{'flipped' if flipped else 'not_flipped'}"] += 1
            bucket["hits" if predicted == flipped else "misses"] += 1
            bucket["gate_ties"] += reach_datasheet.gate_tie(row["baseline_gap"], closure)
    return out


def closure_vs_gap(cases: list[dict]) -> dict[str, dict[str, list]]:
    """Per cap and (piece, class): every non-top readout as [case, B0 gap, closure, target became next]."""
    out: dict[str, dict[str, list]] = {}
    for row in reach_datasheet.table_rows(measured(cases)):
        if row["kind"] == "readout" and not row["already_top"]:
            out.setdefault(f"{row['cap']:.2f}", {}).setdefault(f"{row['piece']}|{row['top1_class']}", []).append(
                [row["case_id"], row["baseline_gap"], row["closure"], row["target_became_next"]])
    for by_piece in out.values():
        for items in by_piece.values():
            items.sort(key=lambda item: (item[1], item[0]))
    return out


SWEEP_ARMS = (("fixed_readout", "fixed_readout", "fixed_readout"), ("datasheet_rule", "datasheet_rule", "datasheet_rule"),
              ("oracle", "oracle", "oracle_v1"))  # (label, arm scored under v2, arm scored under v1)


def sweep_summary(manifest: dict, cases: list[dict], built: dict) -> dict[str, Any]:
    """Per cap: fixed readout, the datasheet rule (leave-one-out sheets) and the oracle under v2 and v1; r*."""
    caps = manifest["caps"]
    patch_cap = (manifest["patch_caps"] or [None])[0]
    rows = reach_datasheet.table_rows(measured(cases))
    sheets = {cap: reach_datasheet.build(rows, cap=cap, provenance=built, patch_rows=rows, patch_cap=patch_cap)
              for cap in caps}
    per_cap, by_stratum = {}, {}
    for cap in caps:
        label_cap = f"{cap:.2f}"
        # Each case is scored with a sheet built without it, so its own closure cannot set its stratum's max.
        arms = arm_table(cases, cap, loo_sheets(cases, cap, built, patch_cap=patch_cap, rows=rows))
        per_cap[label_cap] = {}
        for label, v2_arm, v1_arm in SWEEP_ARMS:
            per_cap[label_cap][f"{label}_v2"] = tally(cases, arms, v2_arm)
            per_cap[label_cap][f"{label}_v1"] = tally(cases, arms, v1_arm, "joint_success_v1")
        for case in measured(cases):
            labels, row, b0 = strata(case), arms[case["case_id"]], case["b0"]
            for name in ("b0_failure", "top1_class", "family"):
                cell = by_stratum.setdefault(label_cap, {}).setdefault(name, {}).setdefault(labels[name], {"cases": 0})
                cell["cases"] += 1
                for label, v2_arm, v1_arm in SWEEP_ARMS:
                    for ev, arm, key, base in (("v2", v2_arm, "joint_success", b0["joint_success"]),
                                               ("v1", v1_arm, "joint_success_v1", b0["evaluation_v1"]["joint_success"])):
                        ok = bool(row[arm][key])
                        for stat, hit in (("successes", ok), ("rescues", ok and not base), ("losses", bool(base) and not ok)):
                            cell[f"{label}_{ev}_{stat}"] = cell.get(f"{label}_{ev}_{stat}", 0) + hit
    rule = r_star({cap: per_cap[f"{cap:.2f}"]["fixed_readout_v2"]["net"] for cap in caps})
    reach = {}
    for cap, sheet in sheets.items():
        for entry in sheet["readout"].values():
            reach.setdefault(f"{entry['piece']}|{entry['top1_class']}", {})[f"{cap:.2f}"] = {
                "closure": entry["closure_logits"], "already_top": entry["already_top"],
                "already_top_first_token_changes": entry["already_top_first_token_changes"],
                "target_became_next": entry["target_became_next"], "third_token": entry["third_token_changes"]}
    return {"cap_rule": {"candidates": list(R_STAR_CANDIDATES), "default": R_STAR_DEFAULT, "margin": R_STAR_MARGIN},
            "per_cap": per_cap, "strata": by_stratum, "r_star": rule, "reach": reach,
            "closure_vs_gap": closure_vs_gap(cases), "loo_flip_prediction": loo_flip_prediction(cases),
            "patch_control": sheets[caps[0]]["patch"], "datasheet_provenance": built, "_sheets": sheets}


# ---------------------------------------------------------------- controller samples


def load_sampling(sampling_dir: Path, *, table_digest: str, binding: dict, cases: list[dict], cap: float,
                  samples: int | None = None, arms: list[str] | None = None, opaque: bool | None = None,
                  datasheet_file_sha256: str | None = None) -> tuple[dict, list[dict], dict]:
    """A complete sampling run on this table, at this cap, with exactly k rows per scored case and arm."""
    manifest_bytes = (sampling_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    raw = (sampling_dir / "results.json").read_bytes()
    report = json.loads(raw)
    if report.get("manifest_sha256") != sha256(manifest_bytes) or report.get("status") != "complete":
        raise ValueError("sampling_incomplete_or_unbound")
    if manifest.get("version") != SAMPLING_VERSION:
        raise ValueError("sampling_made_by_another_sampler_version")
    if not (report.get("provenance") or {}).get("git_clean_tracked"):
        raise ValueError("sampling_ran_from_a_modified_tree")
    table = manifest["table"]
    if table["table_manifest_sha256"] != table_digest:
        raise ValueError("sampling_ran_on_another_table")
    if table.get("chosen_parts") != binding["chosen_parts"]:
        raise ValueError("sampling_chose_other_table_parts")
    recorded = table.get("table_parts", {})
    if any(recorded.get(part) != digest for part, digest in chosen_part_hashes(binding).items()):
        raise ValueError("sampling_read_other_table_parts")
    resolved = report.get("resolved_models", [])
    if len(resolved) > 1:
        raise ValueError("resolved_controller_model_changed")
    if abs(float(manifest["cap"]) - float(cap)) > 1e-12:
        raise ValueError("sampling_cap_differs_from_the_analysis_cap")
    for key, value in (("samples_per_arm", samples), ("arms", arms), ("opaque_case_ids", opaque),
                       ("datasheet_file_sha256", datasheet_file_sha256)):
        if value is not None and manifest.get(key) != value:
            raise ValueError(f"sampling_{key}_differs_from_the_design")
    keys = Counter((r["case_id"], r["arm"], r["sample"]) for r in report["choices"])
    repeated = sorted(key for key, n in keys.items() if n > 1)
    if repeated:
        raise ValueError(f"sampling_rows_repeat:{repeated[0]}")
    expected_cases = [c["case_id"] for c in measured(cases) if f"{cap:.2f}" in c.get("packets", {})]
    expected = {(case_id, arm, sample) for case_id in expected_cases for arm in manifest["arms"]
                for sample in range(manifest["samples_per_arm"])}
    if set(keys) != expected:
        raise ValueError(f"sampling_rows_not_k_per_case_and_arm:missing={len(expected - set(keys))}:"
                         f"extra={len(set(keys) - expected)}")
    return manifest, report["choices"], {
        "manifest_sha256": sha256(manifest_bytes), "results_sha256": sha256(raw), "version": manifest.get("version"),
        "cap": manifest["cap"], "samples_per_arm": manifest["samples_per_arm"], "arms": manifest["arms"],
        "provider": manifest.get("provider"), "model": manifest.get("model"),
        "opaque_case_ids": manifest.get("opaque_case_ids"), "datasheet_file_sha256": manifest.get("datasheet_file_sha256"),
        "system_prompt_sha256": manifest.get("system_prompt_sha256"), "code_sha256": manifest.get("code_sha256"),
        "pr39_packet_check": manifest.get("pr39_packet_check"), "rows": len(report["choices"]),
        "replayed_rows": sum(bool(r.get("replayed")) for r in report["choices"]), "replay_from": report.get("replay_from"),
        "resolved_models": resolved, "pr39_resolved_models": report.get("pr39_resolved_models")}


def check_sampling_against_treatment(sampling: dict, treatment: dict, cap: float) -> None:
    """The sampling manifest must carry every setting the treatment froze, including the pinned packet code."""
    frozen = {"samples_per_arm": treatment["samples_per_arm"], "arms": treatment["controller_arms"],
              "provider": treatment["provider"], "model": treatment["model"],
              "opaque_case_ids": treatment["opaque_case_ids"], "system_prompt_sha256": treatment["system_prompt_sha256"],
              "datasheet_file_sha256": treatment["datasheets"]["r_star"]["file_sha256"],
              "code_sha256": treatment["controller_code_sha256"], "retry_rule": treatment["retry_rule"],
              "missing_data_rule": treatment["missing_data_rule"], "replay_rule": treatment["replay_rule"]}
    differs = [key for key, value in frozen.items() if sampling.get(key) != value]
    if abs(float(sampling["cap"]) - float(cap)) > 1e-12:
        differs.insert(0, "cap")
    if differs:
        raise ValueError("sampling_differs_from_the_treatment:" + ",".join(differs))


def retest(choices: list[dict], reference_paths: list[str], resolved_models: list[str],
           reference_resolved: dict[str, str] | None = None, *, prompt_sha256: str | None = None,
           packet_check: dict | None = None) -> dict[str, Any]:
    """Agreement of the v2 arm with the PR #39 choice on a byte-identical packet.

    Labelled test-retest only when the controller prompt is PR #39's, every
    compared packet matched before any call (compared == matched > 0), and PR
    #39's resolved model snapshot is known for every traced case (in its trace,
    or as the sampling run's pr39_resolved_models lookup by response id, where
    'error:<type>' means unknown) and equals this run's single resolved model.
    """
    earlier, snapshots, prompts = {}, set(), set()
    for path in reference_paths:
        report = json.loads((REPO / path).read_text())
        for case in report.get("cases", []):
            trace = case["policies"].get("controller", {}).get("selection", {})
            if trace.get("packet_sha256"):
                prompts.add(trace.get("system_prompt_sha256"))
                chosen = json.loads(trace["response"]).get("recipe_id") if trace.get("response") else None
                earlier[case["case_id"]] = (trace["packet_sha256"], chosen)
                response_id = (trace.get("response_metadata") or {}).get("response_id")
                found = trace.get("resolved_model") or (reference_resolved or {}).get(response_id)
                snapshots.add(None if not found or str(found).startswith("error:") else found)
    rows = [r for r in choices if r["arm"] == "controller" and r["case_id"] in earlier]
    same_packet = [r for r in rows if r["packet_sha256"] == earlier[r["case_id"]][0]]
    known = sorted(s for s in snapshots if s)
    same_model = bool(snapshots) and None not in snapshots and len(known) == 1 and known == sorted(resolved_models)
    same_prompt = prompt_sha256 is not None and prompts == {prompt_sha256}
    packets_checked = bool(packet_check) and 0 < packet_check.get("compared", 0) == packet_check.get("matched", -1)
    label = ("test_retest" if same_model and same_prompt and packets_checked
             else "replicate_on_an_unknown_or_different_model_snapshot" if not same_model
             else "replicate_with_another_prompt_or_unchecked_packets")
    return {"label": label, "same_prompt": same_prompt, "packets_checked": packets_checked,
            "pr39_resolved_models": known, "pr39_snapshot_unknown": None in snapshots,
            "resolved_models": sorted(resolved_models), "samples": len(rows),
            "byte_identical_packets": len(same_packet),
            "same_choice": sum(chosen_recipe(r) == earlier[r["case_id"]][1] for r in same_packet)}


# ---------------------------------------------------------------- modes


def step_cap(manifest: dict, requested: float | None) -> float:
    caps = [float(c) for c in manifest["caps"]]
    if requested is None:
        if len(caps) != 1:
            raise ValueError("known16_needs_--cap_when_the_table_has_several_caps")
        return caps[0]
    if not _near(requested, caps):
        raise ValueError("cap_not_measured_by_the_table")
    return float(requested)


def known16_summary(manifest: dict, cases: list[dict], binding: dict, cap: float, built: dict,
                    sampling_dir: Path | None) -> tuple[dict[str, Any], bytes]:
    loo = loo_sheets(cases, cap, built)
    loo_file = sheet_bytes(loo)
    determined = arm_table(cases, cap, loo)
    splits = split_ids(cases)
    arms = DETERMINISTIC_ARMS + ("oracle",)
    out: dict[str, Any] = {
        "cap": cap, "datasheets": {"kind": "leave_one_out", "n": len(loo), "file_sha256": sha256(loo_file),
                                   "provenance": built},
        "arms": tallies(cases, determined, arms),
        "splits": {split: tallies(cases, {i: determined[i] for i in ids}, arms) for split, ids in splits.items()}}
    controller_rows: list[dict] = []
    if sampling_dir is not None:
        _manifest, controller_rows, record = load_sampling(
            sampling_dir, table_digest=binding["manifest_sha256"], binding=binding, cases=cases, cap=cap,
            samples=STEP1_SAMPLES, arms=list(STEP1_CONTROLLER_ARMS), opaque=False,
            datasheet_file_sha256=sha256(loo_file))
        out["sampling"] = record
        out["retest"] = retest(controller_rows, list(manifest["references"]), record["resolved_models"],
                               record["pr39_resolved_models"],
                               prompt_sha256=(record.get("system_prompt_sha256") or {}).get("controller"),
                               packet_check=record.get("pr39_packet_check"))
    choices, values = scored_arms(cases, cap, loo, determined, controller_rows, DETERMINISTIC_ARMS)
    groups = {**splits, "all": [i for ids in splits.values() for i in ids]}
    out.update(choices=choices, per_case_mean=per_case_mean(values, groups), comparisons={
        f"{left}_vs_{right}": {split: comparison(values, determined, left, right, ids) for split, ids in groups.items()}
        for left, right in STEP1_COMPARISONS})
    for split, ids in groups.items():
        attribution = discordance_causes(cases, determined, cap, loo, ids)
        _attribute(out["comparisons"]["datasheet_rule_vs_fixed_readout"][split], attribution)
    return out, loo_file


def _attribute(compared: dict, attribution: dict) -> None:
    compared["choice_discordance"] = attribution
    for entry in compared["discordant"]:
        entry["cause"] = attribution["by_case"].get(entry["case_id"], {}).get("cause")


def rescue2_treatment(manifest: dict, *, screen2_dir: Path | None, cap: float | None, control_cap: float | None,
                      datasheet: Path | None, control_datasheet: Path | None) -> tuple[dict, dict, dict]:
    """The frozen treatment, reached through the screen-2 manifest the table bound, and the files it names."""
    from .structural_rescue2_treatment import VERSION as TREATMENT_VERSION  # lazy: the freezer imports this module
    if screen2_dir is None:
        raise ValueError("rescue2_requires_--screen2-dir")
    screen_bytes = (screen2_dir / "manifest.json").read_bytes()
    if sha256(screen_bytes) != manifest["case_set"].get("screen2", {}).get("screen2_manifest_sha256"):
        raise ValueError("screen2_manifest_is_not_the_one_the_table_bound")
    treatment = json.loads(screen_bytes)["treatment"]
    if treatment.get("version") != TREATMENT_VERSION:
        raise ValueError("treatment_version_is_not_" + TREATMENT_VERSION)
    if treatment["evaluator_sha256"] != manifest["evaluator_sha256"]:
        raise ValueError("treatment_evaluator_differs_from_the_table_evaluator")
    spec = treatment["table"]
    floats = lambda values: sorted(float(v) for v in values)  # noqa: E731
    if (floats(manifest["caps"]) != floats(spec["caps"]) or floats(manifest["patch_caps"]) != floats(spec["patch_caps"])
            or manifest["patch_scope"] != spec["patch_scope"]
            or floats(manifest["packet_caps"]) != floats(spec["packet_caps"])
            or not set(spec["references"]) <= set(manifest["references"])):
        raise ValueError("table_configuration_differs_from_the_treatment")
    if (list(treatment["comparisons"]) != [f"{a}_vs_{b}" for a, b in RESCUE2_COMPARISONS]
            or treatment["support_criteria"] != SUPPORT_CRITERIA):
        raise ValueError("treatment_comparisons_or_support_criteria_differ_from_the_analyzer")
    r_star_cap, control = float(treatment["r_star"]), float(treatment["control_cap"])
    for given, frozen, name in ((cap, r_star_cap, "cap"), (control_cap, control, "control_cap")):
        if given is not None and abs(float(given) - frozen) > 1e-12:
            raise ValueError(f"{name}_differs_from_the_treatment")
    sheets, files = {}, {}
    for label, path, value in (("r_star", datasheet, r_star_cap), ("control", control_datasheet, control)):
        if path is None:
            raise ValueError(f"rescue2_requires_the_{label}_datasheet_file")
        raw = path.read_bytes()
        frozen = treatment["datasheets"][label]
        if sha256(raw) != frozen["file_sha256"]:
            raise ValueError(f"{label}_datasheet_file_differs_from_the_treatment")
        sheet = json.loads(raw)
        reach_datasheet.verify(sheet, cap=value)
        if sheet["datasheet_sha256"] != frozen["datasheet_sha256"] or abs(float(frozen["cap"]) - value) > 1e-12:
            raise ValueError(f"{label}_datasheet_differs_from_the_treatment")
        sheets[label] = sheet
        files[label] = {"path": str(path), "cap": value, "file_sha256": frozen["file_sha256"],
                        "datasheet_sha256": frozen["datasheet_sha256"]}
    record = {"screen2_dir": str(screen2_dir), "screen2_manifest_sha256": sha256(screen_bytes),
              "treatment_sha256": sha256(sheet_bytes(treatment)), "version": treatment["version"],
              "r_star": r_star_cap, "control_cap": control, "datasheets": files,
              "samples_per_arm": treatment["samples_per_arm"], "controller_arms": treatment["controller_arms"],
              "model": treatment["model"], "opaque_case_ids": treatment["opaque_case_ids"]}
    return treatment, record, sheets


def rescue2_summary(manifest: dict, cases: list[dict], binding: dict, *, screen2_dir: Path | None,
                    cap: float | None, control_cap: float | None, datasheet: Path | None,
                    control_datasheet: Path | None, sampling_dir: Path | None) -> dict[str, Any]:
    treatment, record, sheets = rescue2_treatment(manifest, screen2_dir=screen2_dir, cap=cap, control_cap=control_cap,
                                                  datasheet=datasheet, control_datasheet=control_datasheet)
    cap, control_cap = record["r_star"], record["control_cap"]
    sheet, control = {"*": sheets["r_star"]}, {"*": sheets["control"]}
    determined = arm_table(cases, cap, sheet)
    controls = arm_table(cases, control_cap, control)
    for case_id, arms in controls.items():
        for arm, renamed in CONTROL_CAP_ARMS.items():
            determined[case_id][renamed] = arms[arm]
    splits = split_ids(cases)
    arms = DETERMINISTIC_ARMS + tuple(CONTROL_CAP_ARMS.values()) + ("oracle",)
    out: dict[str, Any] = {"treatment": record, "cap": cap, "control_cap": control_cap,
                           "splits": {split: tallies(cases, {i: determined[i] for i in ids}, arms)
                                      for split, ids in splits.items()}}
    controller_rows: list[dict] = []
    if sampling_dir is not None:
        sampling, controller_rows, sampled = load_sampling(
            sampling_dir, table_digest=binding["manifest_sha256"], binding=binding, cases=cases, cap=cap,
            samples=treatment["samples_per_arm"], arms=list(treatment["controller_arms"]),
            opaque=treatment["opaque_case_ids"], datasheet_file_sha256=treatment["datasheets"]["r_star"]["file_sha256"])
        check_sampling_against_treatment(sampling, treatment, cap)
        out["sampling"] = sampled
    choices, values = scored_arms(cases, cap, sheet, determined, controller_rows, DETERMINISTIC_ARMS)
    # The cap-control arms are judged at the control cap, against that cap's rule and oracle.
    control_rows = determined_rows(controls, tuple(CONTROL_CAP_ARMS), rename=CONTROL_CAP_ARMS)
    choices.update(choice_stats(cases, control_rows, control_cap, control, controls))
    means = per_case_mean(values, splits)
    out.update(choices=choices, per_case_mean=means,
               harm_losses={arm: {"cases": by_split["harm"]["cases"], "losses": by_split["harm"]["loss"],
                                  "losses_v1": by_split["harm"]["loss_v1"]}
                            for arm, by_split in means.items() if "harm" in by_split},
               comparisons={f"{left}_vs_{right}": {split: comparison(values, determined, left, right, ids)
                                                   for split, ids in splits.items()}
                            for left, right in RESCUE2_COMPARISONS},
               support={f"{left}_vs_{right}": support(values, left, right, splits)
                        for left, right in RESCUE2_COMPARISONS},
               strata=strata_table(cases, values),
               fresh_datasheet_check={"all": fresh_check(cases, cap, sheets["r_star"]),
                                      **{split: fresh_check([c for c in cases if c.get("split") == split], cap,
                                                            sheets["r_star"]) for split in splits}})
    for split, ids in splits.items():
        _attribute(out["comparisons"]["datasheet_rule_vs_fixed_readout"][split],
                   discordance_causes(cases, determined, cap, sheet, ids))
    return out


def fresh_check(cases: list[dict], cap: float, sheet: dict) -> dict[str, Any]:
    """Out-of-sample: fresh closures inside the sheet's [min, max], and the rule's flip predictions (four cells)."""
    out = {"readout_pushes": 0, "already_top": 0, "already_top_first_token_changes": 0, "third_token": 0,
           "uncalibrated": 0, "inside": 0, "outside": 0, **{c: 0 for c in FRESH_CELLS}, "gate_ties": 0}
    for row in reach_datasheet.table_rows(measured(cases)):
        if row["kind"] != "readout" or abs(row["cap"] - cap) > 1e-12:
            continue
        out["readout_pushes"] += 1
        out["third_token"] += bool(row["third_token"])
        if row["already_top"]:
            out["already_top"] += 1
            out["already_top_first_token_changes"] += bool(row["first_token_changed"])
            continue
        entry = sheet["readout"].get(f"{row['token_id']}|{row['top1_class']}")
        closure = entry and entry["closure_logits"]
        if not closure or closure["n"] < reach_datasheet.MIN_N:
            out["uncalibrated"] += 1
            continue
        out["inside" if closure["min"] <= row["closure"] <= closure["max"] else "outside"] += 1
        predicted = row["baseline_gap"] < closure["max"]
        flipped = row["target_became_next"]
        out[f"predicted_{'flip' if predicted else 'no_flip'}_{'flipped' if flipped else 'not_flipped'}"] += 1
        out["gate_ties"] += reach_datasheet.gate_tie(row["baseline_gap"], closure)
    return out


# ---------------------------------------------------------------- CLI


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table_dir", type=Path)
    parser.add_argument("--mode", choices=tuple(MODE_CASE_SET), required=True)
    parser.add_argument("--cap", type=float,
                        help="known16: defaults to the table's single cap; rescue2: must equal the treatment's r*")
    parser.add_argument("--control-cap", type=float, help="rescue2: must equal the treatment's control cap")
    parser.add_argument("--screen2-dir", type=Path,
                        help="rescue2 (required): the screen-2 run whose manifest the table bound; it holds the treatment")
    parser.add_argument("--datasheet", type=Path, help="rescue2: the r* datasheet file the treatment froze")
    parser.add_argument("--control-datasheet", type=Path, help="rescue2: the control-cap datasheet file the treatment froze")
    parser.add_argument("--sampling-dir", type=Path)
    parser.add_argument("--write-loo-datasheets", type=Path,
                        help="known16: write the analysis, then the leave-one-out sheets if reproduction passed")
    parser.add_argument("--output", type=Path,
                        help="analysis path; default table_dir/analysis_<mode>[_sampling].json; never overwritten")
    args = parser.parse_args(argv)
    if args.write_loo_datasheets and (args.mode != "known16" or args.sampling_dir):
        parser.error("--write-loo-datasheets is for known16 before sampling")
    if args.sampling_dir and args.mode == "sweep":
        parser.error("the sweep has no controller samples")
    manifest, cases, binding = load_table(args.table_dir)
    if manifest["case_set"]["name"] != MODE_CASE_SET[args.mode]:
        raise ValueError(f"mode_{args.mode}_reads_case_set_{MODE_CASE_SET[args.mode]}_not_{manifest['case_set']['name']}")
    output = args.output or args.table_dir / f"analysis_{args.mode}{'_sampling' if args.sampling_dir else ''}.json"
    sheet_paths = ([args.table_dir / f"datasheet_cap_{float(c):.2f}.json" for c in manifest["caps"]]
                   if args.mode == "sweep" else [args.write_loo_datasheets] if args.write_loo_datasheets else [])
    for path in [output, *sheet_paths]:
        if path.exists():
            raise FileExistsError(path)
    sources = {c["case_id"]: c["source"] for c in manifest["cases"]}
    for case in cases:
        case["source"] = sources[case["case_id"]]
    issues = invariants(cases)
    summary: dict[str, Any] = {"mode": args.mode, **binding, "analysis_plan": check_analysis_plan(manifest),
                               "analysis_sources": analysis_sources(args.table_dir, binding), "invariants": issues,
                               "mechanics": mechanics(issues, manifest["caps"]), "push_errors": push_errors(cases),
                               "reproduction": reproduce(manifest, cases)}
    built = provenance(binding, cases)
    writes: dict[Path, bytes] = {}
    if args.mode == "known16":
        part, loo_file = known16_summary(manifest, cases, binding, step_cap(manifest, args.cap), built,
                                         args.sampling_dir)
        summary.update(part)
        if args.write_loo_datasheets:
            writes[args.write_loo_datasheets] = loo_file
    elif args.mode == "sweep":
        result = sweep_summary(manifest, cases, built)
        for cap, sheet in result.pop("_sheets").items():
            data = sheet_bytes(sheet)
            writes[args.table_dir / f"datasheet_cap_{cap:.2f}.json"] = data
            result.setdefault("datasheets", {})[f"{cap:.2f}"] = sheet["datasheet_sha256"]
            result.setdefault("datasheet_files", {})[f"{cap:.2f}"] = sha256(data)
        summary.update(result)
    else:
        summary.update(rescue2_summary(manifest, cases, binding, screen2_dir=args.screen2_dir, cap=args.cap,
                                       control_cap=args.control_cap, datasheet=args.datasheet,
                                       control_datasheet=args.control_datasheet, sampling_dir=args.sampling_dir))
    go = summary["reproduction"]["go_no_go"]
    if writes:
        summary["datasheets_written"] = go
    with output.open("x") as handle:
        handle.write(json.dumps(plain(summary), indent=2, default=str) + "\n")
    if go:
        for path, data in writes.items():
            with path.open("xb") as handle:
                handle.write(data)
    reproduction = summary["reproduction"]
    print(json.dumps({"mode": args.mode, "go_no_go": go, "reasons": reproduction["reasons"],
                      "mismatches": len(reproduction["mismatches"]), "expected": reproduction["expected"],
                      "compared": reproduction["compared"], "missing": binding["missing_pool_indices"],
                      "invalid": binding["invalid_cases"], "analysis": str(output),
                      "datasheets_written": [str(p) for p in writes] if go else [],
                      **({"r_star": summary["r_star"]} if "r_star" in summary else {})}))
    return 0 if go else 1


if __name__ == "__main__":
    raise SystemExit(main())
