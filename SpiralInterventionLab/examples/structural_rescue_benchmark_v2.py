"""Norm-relative contract rerun of the one-boundary structural rescue pilot.

Same cases, boundary rule and restored diagnostic branches as v1. Absolute caps
are replaced, for declared edits only, by the opt-in contract: one edit, one
token, at most r of the edited residual norm. The matched structure-only
catalog never includes the privileged verb-slot positive control.
Freeze with --prepare, then execute with --run and the printed manifest hash.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any

from ..controllers.factory import create_controller_provider
from ..runtime import clause_form_gate as syntax_gate, clause_specificity, clause_structure, structural_contract
from ..runtime.compiler import StepContext, compile_expr
from ..runtime.policy import HarnessPolicy, WriteContract, validate_command_against_packet
from ..runtime.response_probe import state_identity, tensor_identity
from ..tasks.structural_rescue import (
    CASES, StructuralRescueEnv, _COMMON_ENGLISH_VERBS, benchmark_manifest)
from ..tasks.structural_rescue_eval import SurfaceV2Env
from . import structural_rescue_matched as matched
from ..tasks.structural_rescue_generator import (
    FAMILIES_V3, GENERATOR_VERSION_V3, VERBS_V3, candidate_rows, generate,
)
from .digit_transform_e2e import (
    build_default_activation_surface_catalog, build_hooked_transformer_worker_runtime, load_worker_model,
)
from .replay_orphan_blueprint_ceiling import _release_memory, verify_checkpoint
from .structural_rescue_benchmark import (
    Meter, aggregate, capture_sources, choose, prepare_unembed_storage, readout, unavailable_policies,
)
from .structural_rescue_screen import DISK_FLOOR_GIB, load_selected_cases, select as select_screen_failures
from .structural_rescue_selection import (
    B0_LOOKAHEAD_MAX_TOKENS, B0_PREVIEW_POLICY, B0_PREVIEW_PROMPT_ADD, b0_preview, compare_selectors,
)


POLICIES = ("b0", "fixed", "fixed_readout", "random", "controller")
CLAUSE_FORM_POLICIES = ("b0", "fixed", "fixed_readout", "fixed_clause_form", "random", "controller")
VERB_SLOT_POLICIES = ("b0", "fixed", "fixed_readout", "fixed_clause_form",
                      "fixed_verb_slot", "random", "controller")
HOLDOUT_POLICIES = ("b0", "fixed_routed", "controller")
B0_PREVIEW_POLICIES = (*HOLDOUT_POLICIES, B0_PREVIEW_POLICY)
HOLDOUT_SEED = 20261111
HOLDOUT_COUNT = 10
HOLDOUT_CAP = 0.12
HOLDOUT_DISK_FLOOR_GIB = 10
HOLDOUT_RUN = {
    "worker_model": "meta-llama/Llama-3.2-3B-Instruct", "device": "mps", "dtype": "float16",
    "controller_model": "gpt-5.6-luna", "wall_seconds": 3600, "mps_memory_fraction": 0.7,
}
FIXED_ROUTED_RULE = "first_offered_applicable_verb_slot_then_clause_form_then_readout_else_noop"
READOUT_COMPARISON = "same_token_prefix_unedited_at_scheduled_decode_step"
RELATIVE_WRITE_CAP = structural_contract.DEFAULT_RELATIVE_WRITE_CAP
# Half-precision rounding of the clipped write; telemetry reports the realized norm.
CAST_TOLERANCE = 2e-3
BASE_PROMPT = """Select at most one bounded internal intervention recipe at this current worker prefix.
Return strict JSON only: {{"decision":"noop"}} or {{"decision":"probe","recipe_id":"<offered ID>"}}.
You receive generated text, next-token readout, and a catalog of source-bound recipes. Each recipe is
one edit for one token: a readout push toward one source punctuation or connective token, or a blend
toward the states of two source structural tokens. Every write is clipped to {cap:g} of the
edited residual norm, and names and required terms are never targets.
Choose a recipe only if it plausibly helps the worker preserve independent clauses. You may choose noop.
Do not output an answer, a token to force, new expressions, or any other fields.
This selects one restored diagnostic continuation, not production permission.
Role annotations, reference continuations and candidate outcomes are unavailable.
"""
SYSTEM_PROMPT = BASE_PROMPT.format(cap=RELATIVE_WRITE_CAP)
DATASHEET_PROMPT_ADD = """Readout recipes whose target was measured in a calibration cap sweep also carry a
reach_estimate: the measured winner-gap closure per unit of relative write, and its
estimated logit closure at this cap. Recipes without a reach_estimate were not covered
by that sweep. A recipe whose estimate range tops out below its target token's
gap_to_top1 cannot flip the first token; prefer a reachable recipe over an unreachable one.
"""


# Gate for clause_form starters: true only when the source's second clause is
# the generator's participial template ("with X -ing"). A word match, not a
# grammar check - prepositional "with" or bare participles would mislabel.
CLAUSE_FORM_APPLICABILITY_RULE = r"regex:\bwith\b"


def clause_form_applies(source: str) -> bool:
    return bool(re.search(CLAUSE_FORM_APPLICABILITY_RULE.removeprefix("regex:"), source))
CLAUSE_FORM_PROMPT_ADD = """The catalog may also offer clause_form recipes: a readout push toward a
finite-clause starter token that is not required to appear in the source.
A clause_form starter biases the continuation toward a finite clause ("while X
verbs") where a plain comma invites a participle ("with X -ing"); it carries
applies_to_this_case=true only when the source's second clause is participial
("with X -ing"). Prefer it only when applies_to_this_case is true and a comma
push would leave the next clause non-finite.
"""
CLAUSE_FORM_SYNTAX_PROMPT_ADD = """The catalog may also offer clause_form recipes: a bounded readout push
toward a finite-clause starter. The syntax_v1 controller gate admits these only
at a complete, source-aligned first delivery clause with a recognized direct
finite or participial second source clause. Embedded-relative actions with a
competing matrix predicate and unknown constructions are outside this policy.
Their starter and equivalent source-readout recipes have been excluded from
recipes. Choose only an ID in recipes. Applicability describes supported source
syntax, not a predicted comma continuation, target reach, or content success.
If the starter target has no measured current gap, its reach is unknown even
when a calibration reach_estimate is present. You may choose noop.
"""
VERB_SLOT_PROMPT_ADD = """The catalog may also offer verb_slot recipes: a readout push toward the
inflected required-action token, applied not at the boundary but at the b0
continuation's substituted-verb slot (the recipe replays the observed b0
prefix first, then pushes one token). It is offered only where the b0
continuation already shows a generic verb occupying the required-action
slot; prefer it there over a boundary push, which cannot reach the slot.
"""


def check_gate_mode(clause_form: bool, clause_form_gate: str) -> None:
    if clause_form_gate not in ("legacy", syntax_gate.RULE):
        raise ValueError("unknown_clause_form_gate")
    if clause_form_gate != "legacy" and not clause_form:
        raise ValueError("clause_form_gate_requires_clause_form")


def system_prompt(datasheet: bool = False, cap: float = RELATIVE_WRITE_CAP,
                  clause_form: bool = False, verb_slot: bool = False,
                  clause_form_gate: str = "legacy", *,
                  b0_preview_study: bool = False) -> str:
    check_gate_mode(clause_form, clause_form_gate)
    addendum = (CLAUSE_FORM_SYNTAX_PROMPT_ADD if clause_form_gate == syntax_gate.RULE
                else CLAUSE_FORM_PROMPT_ADD)
    return (BASE_PROMPT.format(cap=cap) + (DATASHEET_PROMPT_ADD if datasheet else "")
            + (addendum if clause_form else "")
            + (VERB_SLOT_PROMPT_ADD if verb_slot else "")
            + (B0_PREVIEW_PROMPT_ADD if b0_preview_study else ""))


# How a verb_slot recipe is located: simulate the b0 continuation, find the
# first generic verb token after the second frame's agent, replay the b0
# prefix up to it, and push the inflected required action for one token.
VERB_SLOT_RULE = ("simulate_b0_continuation__first_common_verb_after_frame2_agent__"
                  "pre_roll_b0_prefix__push_<action>s_single_token_ttl1")
VERB_SLOT_ACTION_FORMS = ("action_forms_lemma_plus_s_inflection_only")
SPAN_LOCATOR = "whole_agent_adjacent_single_verb_v2"


def manifest(case_set: dict[str, Any] | None = None, datasheet: bool = False,
             cap: float = RELATIVE_WRITE_CAP, clause_form: bool = False,
             verb_slot: bool = False, clause_form_gate: str = "legacy", *,
             legacy_verb_slot: bool = False) -> dict[str, Any]:
    """The frozen v1 cases by default; screen-selected cases carry their binding."""
    clause_form = clause_form or verb_slot
    v1 = benchmark_manifest()
    cases = v1["cases"] if case_set is None else candidate_rows(case_set["cases"])
    selection = {} if case_set is None else {"case_set": case_set["binding"]}
    sheet = ({"controller_datasheet": {"readout_closure_slope": dict(structural_contract.READOUT_CLOSURE_SLOPE),
                                       "reach_basis": structural_contract.REACH_BASIS,
                                       "unknown_pieces": "no_estimate"}}
             if datasheet else {})
    check_gate_mode(clause_form, clause_form_gate)
    syntax = clause_form_gate == syntax_gate.RULE
    cf = {"clause_form_starters": [" while_finite_clause_starter"],
          "clause_form_applicability_rule": syntax_gate.RULE if syntax else CLAUSE_FORM_APPLICABILITY_RULE,
          } if clause_form else {}
    vs = ({"verb_slot_rule": VERB_SLOT_RULE,
          "verb_slot_action_forms": list(VERB_SLOT_ACTION_FORMS),
          "verb_slot_allowlist": "inflected_required_action_token_ids_added_to_readout_token_ids"}
          if verb_slot else {})
    if verb_slot and not legacy_verb_slot:
        vs.update(verb_slot_locator=SPAN_LOCATOR,
                  verb_slot_action_forms=[VERB_SLOT_ACTION_FORMS])
    gate = ({"controller_clause_form_gate": {
        "rule": syntax_gate.RULE, "inputs": ["source_text", "current_generated_tail"],
        "unknown": "exclude", "scope": "controller_only_including_equivalent_readout_aliases",
        "control_catalog": "unchanged", "efficacy": "unvalidated_development_policy"}}
        if syntax else {})
    return {"version": "structural_rescue_v2_norm_relative_contract" + ("_datasheet" if datasheet else "")
                       + ("_clauseform" if clause_form else "") + ("_verbslot" if verb_slot else "")
                       + ("_" + syntax_gate.RULE if gate else "")
                       + (f"_cap{cap:g}" if cap != RELATIVE_WRITE_CAP else ""), **cf, **vs,
            "cases": cases, **sheet, **gate,
            "confirmation_status": (v1["confirmation_status"] if case_set is None
                                    else "selected_by_preregistered_b0_screen"), **selection,
            "relation_to_v1": "same_cases_boundary_and_patch_directions; doses_replaced_by_contract; "
                              "readout_recipes_added; pairs_with_protected_lexemes_dropped",
            "contract": {"id": structural_contract.CONTRACT, "relative_write_cap": cap,
                         "ttl_steps": 1, "edits_per_branch": 1, "site": "resid_pre", "token": "last",
                         "guard": "per_position_hook_output_minus_input_vs_input_norm",
                         "cast_tolerance": CAST_TOLERANCE,
                         "structural_lexemes": sorted(clause_structure.SOURCE_LEXEMES),
                         "protected_rule": "structural_lexemes_inside_required_terms",
                         "source_rule": "first_three_eligible_source_tokens_in_source_order"
                           + ("_plus_clause_form_starters" if clause_form else ""),
                         "patch_layer_rule": "n_layers//2", "patch_components": list(structural_contract.PATCH_COMPONENTS),
                         "patch_alpha": structural_contract.PATCH_ALPHA,
                         "readout_layer_rule": "n_layers-1", "readout_alpha_rule": "cap*||h_boundary||"},
            "max_words": v1["max_words"], "max_generated_tokens": v1["max_generated_tokens"],
            "boundary_rule": v1["boundary_rule"],
            "policies": list(VERB_SLOT_POLICIES if verb_slot
                             else CLAUSE_FORM_POLICIES if clause_form else POLICIES), "policy_seeds": [17],
            "evaluator": {"role_check_scope":
                          "surface_heuristic_nearest_agent_to_or_double_object_recipient_not_grammar",
                          "note": "double_object_binding_added_2026_11_06_alters_unknowns_vs_violations"},
            "fixed_rule": "common_orthogonal_of_first_eligible_pair",
            "fixed_readout_rule": "readout_of_first_eligible_source_token",
            "random_rule": "sha256(case_id,seed)_mod_catalog_size",
            "calibration_matrix": "every_catalog_recipe_on_calibration_cases",
            "diagnostic_forward_cap_per_policy": 24, "continuation_forward_cap_per_policy": 64,
            "max_controller_calls_per_case": 1, "max_controller_output_tokens": 1600,
            "controller_system_prompt_sha256": hashlib.sha256(
                system_prompt(datasheet, cap, clause_form, verb_slot, clause_form_gate).encode()).hexdigest(),
            "baseline_repeats_before_each_branch": 2, "disk_floor_gib": DISK_FLOOR_GIB,
            "protocol_deviations": ["disk_floor_6_gib_not_v1_10_gib_user_directed_2026_11_03_swap_headroom"],
            "apply_scope": "restored_contract_diagnostic_branch_only", "production_apply_allowed": False}


def manifest_bytes(case_set: dict[str, Any] | None = None, datasheet: bool = False,
                   cap: float = RELATIVE_WRITE_CAP, clause_form: bool = False,
                   verb_slot: bool = False, clause_form_gate: str = "legacy", *,
                   legacy_verb_slot: bool = False) -> bytes:
    return (json.dumps(manifest(case_set, datasheet, cap, clause_form, verb_slot, clause_form_gate,
                                legacy_verb_slot=legacy_verb_slot),
                       indent=2, sort_keys=True) + "\n").encode()


def heldout_cases():
    return tuple(replace(case, case_id=f"heldout_{i:03d}", split="heldout_v1")
                 for i, case in enumerate(generate(HOLDOUT_SEED, HOLDOUT_COUNT, VERBS_V3, FAMILIES_V3)))


def heldout_manifest(cases, checkpoint: dict[str, str], *, legacy_verb_slot: bool = False) -> dict:
    binding = {"generator": GENERATOR_VERSION_V3, "seed": HOLDOUT_SEED, "count": HOLDOUT_COUNT,
               "families": list(FAMILIES_V3), "verbs": list(VERBS_V3),
               "selection_rule": "all_generated_in_order_no_b0_screen"}
    frozen = manifest({"cases": cases, "binding": binding}, datasheet=True,
                      cap=HOLDOUT_CAP, verb_slot=True, legacy_verb_slot=legacy_verb_slot)
    return {**frozen, "version": frozen["version"] + "_heldout_v1",
            "confirmation_status": "unseen_cases_frozen_before_any_model_call",
            "policies": list(HOLDOUT_POLICIES), "fixed_routed_rule": FIXED_ROUTED_RULE,
            "disk_floor_gib": HOLDOUT_DISK_FLOOR_GIB, "protocol_deviations": [],
            "run": HOLDOUT_RUN, "checkpoint_sha256": checkpoint,
            "readout_comparison": READOUT_COMPARISON,
            "setup_forward_cap_per_policy": Meter.FORWARD_CAPS["setup"],
            "forward_accounting": "shared_setup_including_b0_slot_lookahead_plus_branch_per_arm",
            "analysis_plan": "paired_controller_vs_fixed_routed_joint_success_and_losses_vs_b0"}


def b0_preview_manifest(case_set: dict[str, Any], checkpoint: dict[str, str], *,
                        legacy_verb_slot: bool = False) -> dict:
    frozen = manifest(case_set, datasheet=True, cap=HOLDOUT_CAP, verb_slot=True,
                      legacy_verb_slot=legacy_verb_slot)
    prompt = system_prompt(True, HOLDOUT_CAP, True, True, b0_preview_study=True)
    return {**frozen, "version": frozen["version"] + "_b0_preview_study_v1",
            "policies": list(B0_PREVIEW_POLICIES), "fixed_routed_rule": FIXED_ROUTED_RULE,
            "disk_floor_gib": HOLDOUT_DISK_FLOOR_GIB, "protocol_deviations": [],
            "run": HOLDOUT_RUN, "checkpoint_sha256": checkpoint,
            "readout_comparison": READOUT_COMPARISON,
            "setup_forward_cap_per_policy": Meter.FORWARD_CAPS["setup"],
            "max_controller_calls_per_case": 2, "max_controller_calls_per_policy_per_case": 1,
            "controller_system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "b0_preview": {"field": "b0_preview", "exposure_policy": B0_PREVIEW_POLICY,
                           "source": "existing_verb_slot_unedited_lookahead",
                           "max_tokens": B0_LOOKAHEAD_MAX_TOKENS, "additional_worker_forwards": 0},
            "analysis_plan": "paired_preview_vs_plain_stratified_by_reproduced_b0_on_eligible_boundaries"}


def paired_heldout(rows: list[dict]) -> dict[str, int]:
    counts = dict(expected=HOLDOUT_COUNT, paired=0, both_pass=0, both_fail=0,
                  controller_only=0, fixed_routed_only=0)
    for row in rows:
        fixed, controller = (row["policies"].get(name, {}) for name in HOLDOUT_POLICIES[1:])
        if any(arm.get("status") != "ok" or arm.get("selection", {}).get("status") == "error"
               for arm in (fixed, controller)):
            continue
        counts["paired"] += 1
        a, b = fixed["joint_success"], controller["joint_success"]
        counts[("both_pass" if a else "controller_only") if b
               else ("fixed_routed_only" if a else "both_fail")] += 1
    return counts


def required_terms(task: StructuralRescueEnv) -> tuple[str, ...]:
    return tuple(task._SCENARIOS[0]["required_terms"])


def locate_verb_slot(codec, cont_ids, agent: str, *, legacy: bool = False) -> int | None:
    """Locate in decoded text, then map back to the original pre-roll, never a retokenization."""
    if legacy:
        idx = next((i for i, t in enumerate(cont_ids) if agent in codec.decode([t])), None)
        if idx is None:
            return None
        return next((i for i in range(idx + 1, len(cont_ids))
                     if codec.decode([cont_ids[i]]).strip().casefold() in _COMMON_ENGLISH_VERBS), None)

    text = codec.decode(cont_ids)
    names = list(re.finditer(r"(?<![\w'\u2019-])" + re.escape(agent) + r"(?![\w'\u2019-])", text))
    if len(names) != 1:
        return None
    # A generic verb elsewhere in the sentence is not a substitution by this agent.
    end = names[0].end()
    verb = re.match(r"\s+([A-Za-z]+)(?![\w'\u2019-])", text[end:])
    if not verb or verb[1].casefold() not in _COMMON_ENGLISH_VERBS:
        return None
    for i, tid in enumerate(cont_ids):
        if codec.decode([tid]).strip() != verb[1]:
            continue
        left, right = codec.decode(cont_ids[:i]), codec.decode(cont_ids[:i + 1])
        if (end <= len(left) <= end + verb.start(1) and text.startswith(left)
                and right == text[:end + verb.end(1)]):
            return i
    return None


def verb_slot_plan(worker: Any, task: StructuralRescueEnv,
                   max_new_tokens: int = B0_LOOKAHEAD_MAX_TOKENS, *,
                   preview: dict | None = None, legacy_verb_slot: bool = False) -> dict[str, Any] | None:
    """Simulate the free (b0) continuation and locate the substituted verb.

    Returns the slot index inside the continuation, the b0 prefix token ids up
    to it, the substituted piece, and the required-action target token, or None
    when the continuation shows no generic verb after the second frame's agent.
    """
    sim = worker._simulate_decode(max_new_tokens=max_new_tokens, top_k=6,
                                  score_candidate_text=False, score_observer_check=False)
    if sim is None:
        raise RuntimeError(f"verb_slot_lookahead_failed: {worker._last_simulate_decode_error}")
    cont_ids = sim["continuation_token_ids"]
    if preview is not None:
        preview.update(b0_preview(worker.codec, cont_ids, max_tokens=max_new_tokens))
    return plan_from_ids(worker.codec, cont_ids, task.case.frames[1], legacy=legacy_verb_slot)


def plan_from_ids(codec, cont_ids, frame, *, legacy=False):
    slot = locate_verb_slot(codec, cont_ids, str(frame[0]), legacy=legacy)
    if slot is None:
        return None
    piece = " " + str(frame[1]) + "s"
    target_ids = codec.encode(piece).detach().reshape(-1).tolist()
    if len(target_ids) != 1:
        return None
    return {"apply_at_step": slot, "pre_roll_token_ids": cont_ids[:slot],
            "substituted_piece": codec.decode([cont_ids[slot]]),
            "target_piece": piece, "target_token_id": int(target_ids[0])}


def verb_recipes_for(worker, last, cap, plan):
    if plan is None:
        return []
    recipes = structural_contract.verb_slot_recipe(
        worker, last, cap=cap, token_id=plan["target_token_id"], piece=plan["target_piece"],
        apply_at_step=plan["apply_at_step"], pre_roll_token_ids=plan["pre_roll_token_ids"],
        substituted_piece=plan["substituted_piece"])
    for recipe in recipes:
        recipe["verb_slot"].update(target_piece=plan["target_piece"])
    return recipes


def catalog_for(worker: Any, task: StructuralRescueEnv, n_layers: int,
                cap: float = RELATIVE_WRITE_CAP, clause_form: bool = False,
                verb_slot: bool = False, clause_form_gate: str = "legacy", *,
                preview: dict | None = None, legacy_verb_slot: bool = False,
                structure_only: bool = False) -> tuple[list[dict], Any, list[dict]]:
    check_gate_mode(clause_form, clause_form_gate)
    if structure_only and (verb_slot or preview is not None):
        raise ValueError("structure_only_excludes_verb_slot_and_future_preview")
    protected = ("before",) if structure_only else required_terms(task)
    sources = structural_contract.eligible_sources(worker, protected)
    last = structural_contract.surface(worker, n_layers - 1)
    starters = (structural_contract.clause_form_recipes(worker, last, cap=cap)
                if clause_form else [])
    verb_recipes = []
    if verb_slot:
        plan = verb_slot_plan(worker, task, preview=preview, legacy_verb_slot=legacy_verb_slot)
        verb_recipes = verb_recipes_for(worker, last, cap, plan)
    policy = structural_contract.policy_for(
        worker, protected, cap=cap,
        extra_readout_token_ids=([r["sources"][0]["token_id"] for r in starters]
                                 + [r["sources"][0]["token_id"] for r in verb_recipes]))
    middle = structural_contract.surface(worker, n_layers // 2)
    if clause_form_gate == syntax_gate.RULE:
        applicability = syntax_gate.assess(task.case.source, worker.final_text())
        for r in starters:
            r.update(applies_to_this_case=applicability["applies"], applicability=deepcopy(applicability))
    else:
        # Default (#52) advisory flag: the generator's participial "with" template.
        participial = clause_form_applies(task.case.source)
        for r in starters:
            r["applies_to_this_case"] = participial
    recipes = (structural_contract.patch_recipes(worker, sources, middle, cap=cap)
               + structural_contract.readout_recipes(worker, sources, last, cap=cap)
               + starters + verb_recipes)
    return recipes, policy, sources


def fixed_ids(recipes: list[dict]) -> dict[str, str | None]:
    patch = next((r for r in recipes if r["kind"] == "patch" and r["component"] == "common_orthogonal"), None)
    push = next((r for r in recipes if r["kind"] == "readout"), None)
    starter = next((r for r in recipes if r["kind"] == "clause_form"), None)
    verb = next((r for r in recipes if r["kind"] == "verb_slot"), None)
    return {"fixed": patch and patch["recipe_id"], "fixed_readout": push and push["recipe_id"],
            "fixed_clause_form": starter and starter["recipe_id"],
            "fixed_verb_slot": verb and verb["recipe_id"]}


def reach_estimate(recipe: dict) -> dict | None:
    """Calibration-measured gap closure for a readout target, or None if unmeasured."""
    if recipe["kind"] not in ("readout", "clause_form"):
        return None
    slope = structural_contract.READOUT_CLOSURE_SLOPE.get(recipe["sources"][0]["piece"])
    if slope is None:
        return None
    cap = recipe["relative_write_cap"]
    return {"slope_logits_per_unit_cap": dict(slope),
            "estimated_gap_closure": {"mean": slope["mean"] * cap,
                                      "min": slope["min"] * cap, "max": slope["max"] * cap},
            "extrapolated": cap > 0.12,
            "basis": structural_contract.REACH_BASIS}


def compact_packet(worker: Any, recipes: list[dict], case_id: str, observation: dict,
                   datasheet: bool = False, cap: float = RELATIVE_WRITE_CAP,
                   clause_form: bool = False, verb_slot: bool = False,
                   clause_form_gate: str = "legacy") -> dict:
    check_gate_mode(clause_form, clause_form_gate)
    keys = ("recipe_id", "kind", "component", "sources", "surface", "relative_write_cap",
            "requested_relative_write", "expected_relative_write")
    offered = []
    for r in recipes:
        row = {**{k: r[k] for k in keys}, **({"dsl_formula": r["dsl_formula"], "geometry": r["geometry"]}
                                             if r["kind"] == "patch" else {})}
        estimate = reach_estimate(r) if datasheet else None
        if estimate is not None:
            row["reach_estimate"] = estimate
        if r["kind"] == "clause_form":
            row["form_hint"] = ("finite_clause_starter: biases the continuation toward a "
                                "finite verb clause where a comma push leaves 'with <name> -ing'")
            row["applies_to_this_case"] = r.get("applies_to_this_case", False)
            if clause_form_gate == syntax_gate.RULE:
                row["applicability"] = deepcopy(r.get("applicability"))
                row["form_hint"] = "finite_clause_starter: syntax eligibility does not predict reach or success"
        if r["kind"] == "verb_slot":
            row["verb_slot"] = dict(r["verb_slot"])
            row["apply_at_step"] = r["apply_at_step"]
            row["applies_to_this_case"] = r.get("applies_to_this_case", True)
        offered.append(row)
    gate = ({"controller_gate": controller_gate_record(offered)}
            if clause_form_gate == syntax_gate.RULE else {})
    return {"version": "structural_rescue_choice_v2" + ("_datasheet" if datasheet else "")
                       + ("_clauseform" if clause_form else "")
                       + ("_verbslot" if verb_slot else "")
                       + ("_" + syntax_gate.RULE if gate else ""), **gate,
            "case_id": case_id,
            "generated_tail": worker.final_text(), "structure_readout": observation["structure_readout_rows"],
            "recipes": offered,
            "contract": {"id": structural_contract.CONTRACT, "relative_write_cap": cap,
                         "ttl_steps": 1, "max_edits": 1},
            "budget": {"max_edits": 1, "diagnostic_forwards": 24, "continuation_forwards": 64},
            "production_apply_allowed": False}


def controller_gate_record(recipes: list[dict]) -> dict:
    offered, excluded = syntax_gate.filter_recipes(recipes)
    return {"rule": syntax_gate.RULE, "scope": "controller_only",
            "offered_recipe_ids": [r["recipe_id"] for r in offered], "excluded": excluded}


def select(policy: str, packet: dict, *, provider: Any, fixed: dict[str, str | None],
           datasheet: bool = False, cap: float = RELATIVE_WRITE_CAP,
           clause_form: bool = False, verb_slot: bool = False,
           clause_form_gate: str = "legacy",
           b0_preview_study: bool = False) -> tuple[str | None, dict]:
    check_gate_mode(clause_form, clause_form_gate)
    if policy == "fixed_routed":
        if clause_form_gate != "legacy":
            raise ValueError("fixed_routed_is_defined_only_for_the_legacy_gate")
        recipe_id = next((r["recipe_id"] for kind in ("verb_slot", "clause_form", "readout")
                          for r in packet["recipes"] if r["kind"] == kind
                          and (kind == "readout" or r.get("applies_to_this_case") is True)), None)
        return choose("fixed", packet, fixed_recipe_id=recipe_id)
    if policy in fixed:
        return choose("fixed", packet, fixed_recipe_id=fixed[policy])
    if policy == B0_PREVIEW_POLICY:
        if not b0_preview_study or "b0_preview" not in packet:
            raise ValueError("preview_selector_requires_predeclared_b0_preview")
        policy = "controller"
    gate = None
    if policy == "controller" and clause_form_gate == "legacy" and "controller_gate" in packet:
        raise ValueError("controller_packet_gate_mismatch")
    if policy == "controller" and clause_form_gate == syntax_gate.RULE:
        metadata = packet.get("controller_gate")
        if not isinstance(metadata, dict) or metadata.get("rule") != syntax_gate.RULE:
            raise ValueError("controller_packet_gate_mismatch")
        # Fixed/random comparators retain the canonical catalog. The controller's
        # schema validation now checks only this filtered payload, before dispatch.
        packet = deepcopy(packet)
        gate = controller_gate_record(packet["recipes"])
        packet["recipes"], _ = syntax_gate.filter_recipes(packet["recipes"])
        packet["controller_gate"] = gate
    selected, trace = choose(policy, packet, provider=provider,
                             system_prompt=system_prompt(datasheet, cap, clause_form, verb_slot,
                                                         clause_form_gate,
                                                         b0_preview_study=b0_preview_study))
    return selected, {**trace, **({"controller_gate": gate} if gate is not None else {})}


def branch(worker: Any, task: StructuralRescueEnv, recipe: dict | None, meter: Meter, policy: Any,
           *, cap: float = RELATIVE_WRITE_CAP, token_ids: tuple[int, ...] = ()) -> tuple[dict, Any]:
    if recipe is not None and recipe.get("relative_write_cap") != cap:
        raise ValueError("recipe_cap_differs_from_branch_cap")
    before, caps = state_identity(worker), repr(worker.surface_catalog)
    verb_recipe = recipe is not None and recipe.get("kind") == "verb_slot"
    apply_at_step = recipe["apply_at_step"] if verb_recipe else 0
    pre_roll = recipe["pre_roll_token_ids"] if verb_recipe else ()
    if apply_at_step != len(pre_roll):
        raise ValueError("branch_boundary_does_not_match_pre_roll")
    command = structural_contract.command(recipe) if recipe is not None else None
    if command:
        packet = worker.build_controller_packet()
        validate_command_against_packet(command, packet, policy=policy)
        ctx = StepContext(packet=packet, runtime_state=worker.runtime_state, adapter=worker.adapter,
                          traces={}, stats={}, active_edits={})
        if tensor_identity(compile_expr(command["edits"][0]["source"]["expr"])(ctx)) != recipe["input_identity"]:
            raise ValueError("recipe_source_changed_before_branch")
    # The comparison is local to this branch, not to the episode's initial boundary.
    start_boundary = meter.boundary_length
    meter.boundary_length = start_boundary + apply_at_step
    prefix_identity = None

    def replay(limit, cmd=None):
        nonlocal prefix_identity
        meter.phase, meter.capture_edited, meter.raw_first = "branch", cmd is not None, None
        meter.raw_prefix_identity = None
        # Recovery keeps the original boundary cache and filters the tail only.
        # Transient forwards bypass that cache and reject extra filter arguments.
        sim = worker._simulate_decode(max_new_tokens=limit, top_k=6, command=cmd,
            policy_override=policy if cmd else None, apply_at_step=apply_at_step if cmd else 0,
            pre_roll_token_ids=pre_roll, score_candidate_text=False, score_observer_check=False,
            transient_logits=cmd is None and not pre_roll and not meter.skip_tail_cache)
        if sim is None or meter.raw_first is None or meter.raw_prefix_identity is None:
            label = "edited" if cmd else "unedited"
            raise RuntimeError(f"{label}_boundary_capture_failed: {worker._last_simulate_decode_error}")
        if prefix_identity is not None and prefix_identity != meter.raw_prefix_identity:
            raise RuntimeError("branch_readout_prefix_mismatch")
        prefix_identity = meter.raw_prefix_identity
        return sim, meter.raw_first

    try:
        baseline_raw = [replay(apply_at_step + 1)[1] for _ in range(2)]
        simulated, edited_raw = replay(64 - len(worker._output_token_ids()), command)
    finally:
        meter.boundary_length = start_boundary
    text = worker.codec.decode(worker._output_token_ids() + simulated["continuation_token_ids"])
    restored = before == state_identity(worker) and caps == repr(worker.surface_catalog)
    if not restored or worker._collect_active_edits():
        raise RuntimeError("diagnostic_branch_failed_to_restore")
    telemetry = simulated["edit_runtime_telemetry"]
    if command:
        if len(telemetry) != 1 or telemetry[0].get("guard_call_count") != 1:
            raise RuntimeError("one_token_contract_hook_not_confirmed")
        if not telemetry[0].get("relative_write_norm", float("inf")) <= cap + CAST_TOLERANCE:
            raise RuntimeError("contract_write_exceeded_cap")
    compared_ids = list(token_ids)
    if recipe and recipe["kind"] in ("readout", "clause_form", "verb_slot"):
        compared_ids.append(recipe["sources"][0]["token_id"])
    compared_ids = list(dict.fromkeys(compared_ids))
    comparison = readout(baseline_raw[0], edited_raw, compared_ids)
    comparison.update(baseline_scope="same_token_prefix_unedited",
                      prefix_identity=prefix_identity, decode_step=apply_at_step)
    return {"status": "ok", **task.evaluate(text), "state_restored": restored,
            "scheduled_apply_at_step": apply_at_step, "readout": comparison,
            "baseline_repeat_max_abs_logit_delta": float((baseline_raw[0] - baseline_raw[1]).abs().max()),
            "baseline_logits_sha256": [tensor_identity(v)["sha256"] for v in baseline_raw],
            "command": command, "recipe_kind": recipe and recipe["kind"],
            "recipe_component": recipe and recipe["component"], "runtime_telemetry": telemetry,
            "continuation_token_ids": simulated["continuation_token_ids"],
            "first_token_id": simulated["continuation_token_ids"][0],
            "token_id_at_comparison": simulated["continuation_token_ids"][apply_at_step],
            "forwards": deepcopy(meter.counts), "production_apply_allowed": False}, edited_raw


def record_branch(worker, task, recipe, meter, destination: dict, policy,
                  *, cap: float = RELATIVE_WRITE_CAP, token_ids: tuple[int, ...] = (),
                  prompt_hint: str | None = None) -> Any:
    """Retain attempted work even if simulation or a contract check fails."""
    destination["status"] = "running"
    try:
        if prompt_hint is not None:
            destination["prompt_hint"] = prompt_hint
            prefix_before = state_identity(worker)
        with matched.hint_context(worker, meter, prompt_hint):
            outcome, raw = branch(worker, task, recipe, meter, policy, cap=cap, token_ids=token_ids)
        # branch() only verifies the prefix it saw, which may still include B1 advice.
        if prompt_hint is not None and state_identity(worker) != prefix_before:
            destination["state_restored"] = False
            raise RuntimeError("b1_failed_to_restore_original_prefix")
        destination.update(outcome)
        return raw
    except Exception as exc:
        destination.update(status="error", error_type=type(exc).__name__, error=str(exc)[:300],
                           forwards=deepcopy(meter.counts), production_apply_allowed=False)
        raise


def record_verb_control(worker, task, n_layers, meter, row):
    """Use an independent B0 trajectory. Nothing here is sent to a selector."""
    arms = row["policies"]
    row.update(comparison_eligible=True, shared_setup_forwards=deepcopy(meter.counts))
    meter.reset("diagnostic")
    arms["b0"] = {"selection": {"status": "noop", "provider_calls": 0}}
    record_branch(worker, task, None, meter, arms["b0"], None, cap=HOLDOUT_CAP)
    ids = arms["b0"]["continuation_token_ids"][:B0_LOOKAHEAD_MAX_TOKENS]
    frame = task.case.frames[1]
    plan = plan_from_ids(worker.codec, ids, frame)
    row["verb_slot_audit"] = {"observed_tokens": len(ids), "plan": plan,
                              "legacy_plan": plan_from_ids(worker.codec, ids, frame, legacy=True)}
    if plan is None:
        arms["fixed_verb_slot"] = {**arms["b0"], "forwards": {}, "reused_baseline": True,
                                   "selection": {"status": "fixed_recipe_unavailable", "provider_calls": 0}}
        return
    last = structural_contract.surface(worker, n_layers - 1)
    recipe, = verb_recipes_for(worker, last, HOLDOUT_CAP, plan)
    policy = HarnessPolicy(write_contract=WriteContract(
        relative_write_cap=HOLDOUT_CAP, readout_token_ids=(plan["target_token_id"],)))
    row["contract_allowlist"] = {"readout_token_ids": [plan["target_token_id"]], "source_positions": []}
    meter.reset("diagnostic")
    outcome = {"selection": {"status": "selected", "provider_calls": 0},
               "selected_recipe_id": recipe["recipe_id"]}
    arms["fixed_verb_slot"] = outcome
    record_branch(worker, task, recipe, meter, outcome, policy, cap=HOLDOUT_CAP)
    offset = plan["apply_at_step"]
    if (outcome["continuation_token_ids"][:offset] != ids[:offset]
            or outcome["readout"]["fixed_baseline_winner"] != ids[offset]
            or outcome["scheduled_apply_at_step"] != offset):
        outcome["status"] = "error"
        raise RuntimeError("verb_control_baseline_mismatch")
    outcome["target_reached"] = outcome["token_id_at_comparison"] == plan["target_token_id"]
    outcome["natural_branch_changed"] = outcome["output"] != arms["b0"]["output"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--recover-first-b1", type=Path,
                        help="prior structure-only OOM directory (repair only), or verified repair (continue)")
    parser.add_argument("--worker-model-path", type=Path)
    parser.add_argument("--checkpoint-manifest", type=Path)
    parser.add_argument("--worker-model", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    parser.add_argument("--controller-provider", choices=("openai",), default="openai")
    parser.add_argument("--controller-model", default="gpt-5.6-luna")
    parser.add_argument("--policies", default=None)
    parser.add_argument("--case-ids")
    case_source = parser.add_mutually_exclusive_group()
    case_source.add_argument("--screen-dir", type=Path, help="run the cases a frozen B0 screen selected")
    case_source.add_argument("--heldout", action="store_true",
                             help="fixed 10-case unfiltered paired protocol with cap 0.12")
    case_source.add_argument("--structure-only", action="store_true",
                             help="fresh four-arm cohort; no expected verb, B0 preview or screening")
    case_source.add_argument("--matched-verb-control", action="store_true",
                             help="separate privileged B0 versus fixed verb-slot control; no provider")
    parser.add_argument("--compare-b0-preview", action="store_true",
                        help="paired plain/preview selectors on every selected case of a frozen B0 screen")
    parser.add_argument("--datasheet", action="store_true",
                        help="offer calibration-measured readout reach estimates to the controller")
    parser.add_argument("--cap", type=float,
                        help="relative write cap; non-default values get a separate manifest version")
    parser.add_argument("--verb-slot", action="store_true",
                        help="also offer b0-located substituted-verb pushes; implies --clause-form")
    parser.add_argument("--legacy-verb-slot", action="store_true",
                        help="reproduce historical single-piece agent search and manifests")
    parser.add_argument("--clause-form", action="store_true",
                        help="offer a finite-clause starter recipe even when absent from the source")
    parser.add_argument("--clause-form-gate", choices=("legacy", syntax_gate.RULE), default="legacy",
                        help="opt-in controller-only syntax gate; legacy preserves the advisory protocol")
    parser.add_argument("--wall-seconds", type=int, default=3600)
    parser.add_argument("--mps-memory-fraction", type=float, default=0.7)
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser().resolve()
    case_set = None
    cases = CASES
    checkpoint = None
    disk_floor = DISK_FLOOR_GIB
    if args.compare_b0_preview and args.screen_dir is None:
        parser.error("--compare-b0-preview requires --screen-dir")
    paired_cohort = args.structure_only or args.matched_verb_control
    recovery, prior = None, None
    if args.recover_first_b1 and not args.structure_only:
        parser.error("--recover-first-b1 requires --structure-only")
    if paired_cohort and (args.verb_slot or args.legacy_verb_slot or args.clause_form or args.datasheet):
        parser.error("matched cohort fixes its own catalog and locator")
    if paired_cohort or args.heldout or args.compare_b0_preview:
        if (args.policies is not None or args.case_ids is not None
                or args.cap not in (None, HOLDOUT_CAP)
                or args.clause_form_gate != "legacy"
                or any(getattr(args, key) != value for key, value in HOLDOUT_RUN.items())):
            parser.error("matched protocol requires its frozen policies, cases, cap and execution profile")
        if args.checkpoint_manifest is None:
            parser.error("matched protocol requires --checkpoint-manifest at prepare and run")
        receipt = json.loads(args.checkpoint_manifest.read_text())
        checkpoint = receipt.get("checkpoint_sha256") or receipt.get("checkpoint_sha256_verified")
        if not isinstance(checkpoint, dict) or not checkpoint:
            parser.error("checkpoint manifest must contain the expected checkpoint file hashes")
        args.cap, args.verb_slot, args.datasheet = HOLDOUT_CAP, not args.structure_only, True
        disk_floor = HOLDOUT_DISK_FLOOR_GIB
        if args.heldout:
            cases = heldout_cases()
        elif paired_cohort:
            cases, args.clause_form, args.datasheet = matched.cases(), args.structure_only, args.structure_only
    elif args.cap is None:
        args.cap = RELATIVE_WRITE_CAP
    if args.screen_dir is not None:
        screen_dir = args.screen_dir.expanduser().resolve()
        cases, binding = load_selected_cases(screen_dir)
        case_set = {"cases": cases, "binding": binding}
        if args.compare_b0_preview:
            screen_bytes = (screen_dir / "results.json").read_bytes()
            screen_report = json.loads(screen_bytes)
            if checkpoint != screen_report.get("checkpoint_sha256_verified") or not cases:
                parser.error("preview study requires nonempty screen selection and the same checkpoint")
            candidates = json.loads((screen_dir / "manifest.json").read_bytes())["candidates"]
            screen_rows = screen_report.get("rows", [])
            if (hashlib.sha256(screen_bytes).hexdigest() != binding["screen_results_sha256"]
                    or [r["case_id"] for r in screen_rows] != [r["case_id"] for r in candidates]
                    or select_screen_failures(screen_rows) != [case.case_id for case in cases]):
                parser.error("preview study requires every screen row and the frozen selection rule")
    if not 0 < args.cap <= 0.25:
        raise ValueError("cap must be in (0, 0.25]")
    clause_form = args.clause_form or (args.verb_slot and not args.matched_verb_control)
    if args.legacy_verb_slot and not args.verb_slot:
        parser.error("--legacy-verb-slot requires a verb-slot protocol")
    if paired_cohort:
        contract = manifest(datasheet=args.datasheet, cap=args.cap, clause_form=clause_form)["contract"]
        contract["protected_rule"] = "always_block_before_no_task_annotations"
        if args.structure_only:
            spec = matched.manifest(checkpoint, HOLDOUT_RUN, system_prompt(True, args.cap, True),
                                    contract, Meter.FORWARD_CAPS)
        else:
            for key in ("patch_layer_rule", "patch_components", "patch_alpha", "structural_lexemes"):
                del contract[key]
            contract.update(source_rule="second_frame_required_verb_only",
                            protected_rule="no_structural_push")
            spec = matched.control_manifest(checkpoint, HOLDOUT_RUN, contract, Meter.FORWARD_CAPS,
                                            SPAN_LOCATOR, B0_LOOKAHEAD_MAX_TOKENS)
        pkg = Path(__file__).resolve().parents[1]
        spec["implementation_sha256"] = {
            path.relative_to(pkg).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(pkg.rglob("*.py")) if "tests" not in path.relative_to(pkg).parts}
        if args.recover_first_b1:
            recovery, prior = matched.recovery_input(args.recover_first_b1, spec)
            spec["recovery"] = recovery
        frozen = (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode()
    elif args.compare_b0_preview:
        spec = b0_preview_manifest(case_set, checkpoint, legacy_verb_slot=args.legacy_verb_slot)
        frozen = (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode()
    elif args.heldout:
        spec = heldout_manifest(cases, checkpoint, legacy_verb_slot=args.legacy_verb_slot)
        frozen = (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode()
    else:
        frozen = manifest_bytes(case_set, datasheet=args.datasheet, cap=args.cap,
                                clause_form=clause_form, verb_slot=args.verb_slot,
                                clause_form_gate=args.clause_form_gate, legacy_verb_slot=args.legacy_verb_slot)
    digest = hashlib.sha256(frozen).hexdigest()
    if args.prepare:
        output.mkdir(parents=True, exist_ok=False)
        (output / "manifest.json").write_bytes(frozen)
        print(json.dumps({"manifest_sha256": digest, "output_dir": str(output)}))
        return 0
    if args.manifest_sha256 != digest or (output / "manifest.json").read_bytes() != frozen:
        raise ValueError("predeclared_manifest_hash_required_and_must_match")
    if args.worker_model_path is None or args.checkpoint_manifest is None:
        parser.error("--run requires local model and checkpoint manifest")
    default_policies = (matched.CONTROL_ARMS if args.matched_verb_control else matched.ARMS if args.structure_only
                        else B0_PREVIEW_POLICIES if args.compare_b0_preview
                        else HOLDOUT_POLICIES if args.heldout else VERB_SLOT_POLICIES if args.verb_slot
                        else CLAUSE_FORM_POLICIES if clause_form else POLICIES)
    policies = (args.policies or ",".join(default_policies)).split(",")
    case_ids = args.case_ids.split(",") if args.case_ids else [c.case_id for c in cases]
    allowed = set(default_policies)
    if (set(policies) - allowed or policies[0] != "b0"
            or len(set(policies)) != len(policies) or len(set(case_ids)) != len(case_ids)
            or set(case_ids) - {c.case_id for c in cases}):
        raise ValueError("unknown or duplicate policy/case, or missing b0")
    if not 60 <= args.wall_seconds <= 7200:
        raise ValueError("wall_seconds must be between 60 and 7200")
    if not 0 < args.mps_memory_fraction <= 0.85:
        raise ValueError("mps_memory_fraction must be >0 and <=0.85")
    result_path = output / "results.json"
    for path in (result_path, output / "execution_plan.json"):
        if path.exists():
            raise FileExistsError(path)
    code_hashes = capture_sources(output)
    execution = {"manifest_sha256": digest, "device": args.device, "dtype": args.dtype,
                 "datasheet": args.datasheet, "cap": args.cap, "clause_form": clause_form,
                 "verb_slot": args.verb_slot, "heldout": args.heldout,
                 "compare_b0_preview": args.compare_b0_preview,
                 "readout_comparison": READOUT_COMPARISON,
                 "unembed_storage": "transpose_contiguous_once" if args.device == "mps" else "default",
                 **({"clause_form_gate": args.clause_form_gate}
                    if args.clause_form_gate != "legacy" else {}),
                 "policies": policies, "case_ids": case_ids, "wall_seconds": args.wall_seconds,
                 "mps_memory_fraction": args.mps_memory_fraction,
                 "controller_model": args.controller_model if "controller" in policies else None,
                 "code_sha256": code_hashes}
    (output / "execution_plan.json").write_text(json.dumps(execution, indent=2))
    started = time.monotonic()
    repair_only = recovery is not None and recovery["mode"] == "repair_b1_only"
    if recovery:
        started -= recovery["previous_elapsed_seconds"]
    splits = tuple(dict.fromkeys(c.split for c in cases))
    report = {"status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "manifest_sha256": digest, "checkpoint_sha256_verified": None,
              "device": args.device, "dtype": args.dtype, "surface_catalog": [],
              "policies_requested": policies, "case_ids_requested": case_ids, "cases": [],
              "scope": "restored_contract_branch_pilot_not_production_or_population_efficacy",
              "production_apply_allowed": False}
    if recovery:
        report["recovery"] = recovery
        if not repair_only:
            report["cases"].append(prior)
            observation_file = prior["case_id"] + "_observation.json"
            data = (args.recover_first_b1 / observation_file).read_bytes()
            observed = hashlib.sha256(json.dumps(json.loads(data), sort_keys=True).encode()).hexdigest()
            if observed != prior["policies"]["b0"]["observation_sha256"]:
                raise ValueError("repair observation differs from the original")
            (output / observation_file).write_bytes(data)

    def persist():
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        report["aggregate"] = aggregate(report["cases"], policies=policies, splits=splits)
        if args.structure_only:
            report["paired_structure_only"] = matched.paired(report["cases"])
        if paired_cohort:
            report["provider_calls_recorded"] = sum(
                arm.get("selection", {}).get("provider_calls", 0)
                for row in report["cases"] for arm in row["policies"].values())
        if recovery:
            report["provider_calls_this_attempt"] = sum(
                arm["selection"]["provider_calls"] for row in report["cases"]
                if row["case_id"] != prior["case_id"] for arm in row["policies"].values())
            report["provider_calls_recorded"] = recovery["prior_provider_calls"] + report["provider_calls_this_attempt"]
        if args.heldout:
            report["paired_heldout"] = paired_heldout(report["cases"])
        if args.compare_b0_preview:
            report["paired_b0_preview"] = compare_selectors(report, "controller", B0_PREVIEW_POLICY)
        temp = result_path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, default=str) + "\n")
        temp.replace(result_path)

    persist()
    worker = None
    try:
        if checkpoint is None:
            checkpoint = json.loads(args.checkpoint_manifest.read_text())["checkpoint_sha256"]
        if paired_cohort:
            report["preflight"] = {"free_bytes": shutil.disk_usage(output).free,
                                   "required_bytes": disk_floor * 2**30}
        Meter(None, deadline=started + args.wall_seconds, disk_path=output,
              disk_floor_gib=disk_floor).check_limits()
        report["checkpoint_sha256_verified"] = verify_checkpoint(args.worker_model_path, checkpoint)
        import torch
        torch.set_default_device("cpu")
        torch.set_grad_enabled(False)
        torch.set_num_threads(4)
        if args.device == "mps":
            torch.mps.set_per_process_memory_fraction(args.mps_memory_fraction)
        model = load_worker_model(args.worker_model, model_path=args.worker_model_path, device=args.device,
                                  dtype=args.dtype, hf_offline=True, mps_mode="conservative")
        if args.device == "mps":
            _release_memory()
            prepare_unembed_storage(model)
            torch.mps.synchronize()
            _release_memory()
        n_layers = model.cfg.n_layers
        layers = sorted({n_layers // 2, n_layers - 1})
        catalog = [s for s in build_default_activation_surface_catalog(model, layers=layers)
                   if s["target"].get("site") == "resid_pre" and s["target"]["token"]["mode"] == "last"]
        if sorted(s["target"]["layer"] for s in catalog) != layers:
            raise ValueError("contract_resid_surfaces_unavailable")
        report["surface_catalog"] = catalog
        provider = None
        if "controller" in policies and not repair_only:
            from openai import OpenAI
            provider = create_controller_provider(args.controller_provider, model=args.controller_model,
                                                   client=OpenAI(timeout=90, max_retries=0))
        for case in cases:
            if case.case_id not in case_ids:
                continue
            if recovery and (case.case_id == prior["case_id"]) != repair_only:
                continue
            task = SurfaceV2Env(case) if paired_cohort else StructuralRescueEnv(case)
            prompt = task.reset(0)
            worker = build_hooked_transformer_worker_runtime(model, task, seed=0, surface_catalog=catalog,
                clause_structure_diagnostics=True, clause_structure_operator_diagnostics=True,
                max_diagnostic_calls_per_run=12)
            worker.reset(prompt)
            meter = Meter(worker, deadline=started + args.wall_seconds, disk_path=output,
                          disk_floor_gib=disk_floor)
            meter.skip_tail_cache = bool(recovery)
            if repair_only:
                meter.counts = deepcopy(prior["shared_setup_forwards"])
            row = {"case_id": case.case_id, "split": case.split, "policies": {}, "calibration_matrix": []}
            row["setup_forwards"] = meter.counts
            report["cases"].append(row)
            with meter.install():
                boundary_pattern = (matched.BOUNDARY if paired_cohort else
                                    re.compile(r"\bto\s+" + re.escape(case.frames[0][3]) + r"$"))
                while not worker.done() and len(worker._output_token_ids()) < 32:
                    worker.step()
                    if boundary_pattern.search(worker.final_text()):
                        break
                boundary = bool(boundary_pattern.search(worker.final_text())) and not worker.done()
                row.update(prefix=worker.final_text(), boundary_found=boundary,
                           setup_forwards=meter.counts, tokens_identity=tensor_identity(worker._current_token_tensor()))
                if not boundary:
                    if repair_only:
                        raise ValueError("recovery boundary missing")
                    meter.reset("branch")
                    meter.boundary_length = worker._current_token_tensor().shape[-1]
                    if worker.done():
                        baseline = {"status": "ok", **task.evaluate(worker.final_text()), "command": None,
                                    "forwards": {}, "production_apply_allowed": False}
                    else:
                        baseline = {}
                        row["fallback_result"] = baseline
                        record_branch(worker, task, None, meter, baseline, None)
                    row["shared_fallback_forwards"] = deepcopy(baseline["forwards"])
                    row["policies"] = unavailable_policies(baseline, policies)
                    row["comparison_eligible"] = False
                    persist()
                    continue
                meter.boundary_length = worker._current_token_tensor().shape[-1]
                clause_specificity.align_cache(worker)
                if repair_only:
                    raw = worker.runtime_state.last_logits[0, -1].detach().cpu().double()
                    raw_hash = tensor_identity(raw)["sha256"]
                if args.matched_verb_control:
                    record_verb_control(worker, task, n_layers, meter, row)
                    for arm in row["policies"].values():
                        arm["total_worker_forwards"] = {
                            key: sum(c[key] for group in (row["shared_setup_forwards"], arm["forwards"])
                                     for c in group.values()) for key in ("attempted", "completed")}
                    persist()
                    print(json.dumps({"case": case.case_id, "verb_slot":
                                      row["policies"]["fixed_verb_slot"]["selection"]["status"]}), flush=True)
                    worker.runtime_state.last_cache = None
                    _release_memory()
                    continue
                observation = worker.request_controller_diagnostics(clause_structure.offer(worker)["request"])[0]
                if observation["status"] != "ok":
                    raise RuntimeError("structure_observation_failed")
                preview = {} if args.compare_b0_preview else None
                recipes, policy, sources = catalog_for(worker, task, n_layers, cap=args.cap,
                                                       clause_form=clause_form, verb_slot=args.verb_slot,
                                                       preview=preview,
                                                       structure_only=args.structure_only,
                                                       legacy_verb_slot=args.legacy_verb_slot,
                                                       clause_form_gate=args.clause_form_gate)
                fixed = fixed_ids(recipes)
                packet = compact_packet(worker, recipes, case.case_id, observation,
                                        datasheet=args.datasheet, cap=args.cap,
                                        clause_form=clause_form, verb_slot=args.verb_slot,
                                        clause_form_gate=args.clause_form_gate)
                (output / (case.case_id + "_observation.json")).write_text(json.dumps(packet, indent=2))
                preview_packet = None
                if preview is not None:
                    preview_packet = {**packet, "b0_preview": preview}
                    (output / (case.case_id + "_b0_preview_observation.json")).write_text(
                        json.dumps(preview_packet, indent=2))
                row.update(comparison_eligible=True, shared_setup_forwards=deepcopy(meter.counts),
                           eligible_sources=[{k: s[k] for k in ("token_id", "piece", "source_positions")}
                                             for s in sources],
                           contract_allowlist={"readout_token_ids": list(policy.write_contract.readout_token_ids),
                                               "source_positions": list(policy.write_contract.source_positions)},
                           eligible_recipe_count=len(recipes), recipe_ids=[r["recipe_id"] for r in recipes],
                           fixed_recipe_ids=fixed)
                token_ids = tuple(r["token_id"] for r in observation["structure_readout_rows"])
                if repair_only:
                    matched.verify_recovery_alignment(prior, row, packet, raw_hash)
                    row["recovery_alignment_verified"] = True
                    row["policies"] = {k: v for k, v in prior["policies"].items() if k != "b1"}
                    row["previous_b1_attempt"] = prior["policies"]["b1"]
                    row["previous_setup_forwards"] = prior["shared_setup_forwards"]
                for name in (["b1"] if repair_only else policies):
                    meter.check_limits()
                    selector_packet = preview_packet if name == B0_PREVIEW_POLICY else packet
                    hint = None
                    if repair_only:
                        old = prior["policies"]["b1"]
                        hint, trace, selected_id = old["prompt_hint"], old["selection"], None
                    elif name == "b1":
                        hint, trace = matched.advice(selector_packet, provider)
                        selected_id = None
                    else:
                        selected_id, trace = select(name, selector_packet, provider=provider, fixed=fixed,
                                                    datasheet=args.datasheet, cap=args.cap,
                                                    clause_form=clause_form, verb_slot=args.verb_slot,
                                                    b0_preview_study=args.compare_b0_preview,
                                                    clause_form_gate=args.clause_form_gate)
                    recipe = next((r for r in recipes if r["recipe_id"] == selected_id), None)
                    meter.reset("diagnostic")
                    if repair_only:
                        meter.counts = deepcopy(old["forwards"])
                    outcome = {"selection": trace, "selected_recipe_id": selected_id}
                    if repair_only:
                        outcome["selection_reused_from_parent"] = True
                    row["policies"][name] = outcome
                    if args.structure_only:
                        outcome["observation_sha256"] = hashlib.sha256(
                            json.dumps(selector_packet, sort_keys=True).encode()).hexdigest()
                    record_branch(worker, task, recipe, meter, outcome, policy, cap=args.cap,
                                  token_ids=token_ids, prompt_hint=hint)
                    outcome["total_worker_forwards"] = {
                        key: sum(count[key] for group in (row["shared_setup_forwards"], outcome["forwards"])
                                 for count in group.values())
                        for key in ("attempted", "completed")
                    }
                    outcome["natural_branch_changed"] = (
                        outcome["output"] != row["policies"]["b0"]["output"]
                        if outcome.get("scheduled_apply_at_step")
                        else outcome["first_token_id"] != row["policies"]["b0"]["first_token_id"])
                    persist()
                    print(json.dumps({"case": case.case_id, "policy": name, "joint_success": outcome["joint_success"],
                        "score": outcome["legacy_score"], "selection": trace["status"],
                        "recipe": [outcome["recipe_kind"], outcome["recipe_component"]],
                        "output": outcome["output"]}), flush=True)
                if case.split == "calibration":
                    for recipe in recipes:
                        meter.reset("diagnostic")
                        outcome = {"kind": recipe["kind"], "component": recipe["component"],
                                   "sources": recipe["sources"], "recipe_id": recipe["recipe_id"]}
                        row["calibration_matrix"].append(outcome)
                        record_branch(worker, task, recipe, meter, outcome, policy, cap=args.cap,
                                      token_ids=token_ids)
                        persist()
                        print(json.dumps({"case": case.case_id, "matrix": [recipe["kind"], recipe["component"],
                            [s["piece"] for s in recipe["sources"]]], "joint_success": outcome["joint_success"],
                            "output": outcome["output"]}), flush=True)
            worker.runtime_state.clear_edits()
            # Each case's worker keeps a full activation cache on the device.
            worker.runtime_state.last_cache = None
            _release_memory()
        report["status"] = "b1_recovered" if repair_only else "complete"
    except Exception as exc:
        report.update(status="error", error_type=type(exc).__name__, error=str(exc))
        persist()
        raise
    finally:
        if worker is not None:
            worker.runtime_state.clear_edits()
    persist()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
