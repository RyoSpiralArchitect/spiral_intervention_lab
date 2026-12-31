"""Frozen structure-only paired comparison; verb-slot remains a separate positive control."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import json
import re
import time

from ..controllers.base import ControllerProviderRequest
from ..tasks.structural_rescue_eval import FORMS, VERSION
from ..tasks.structural_rescue_generator import DEADLINES, NAMES, OBJECTS, VERBS_V3, candidate_rows, generate

ARMS = ("b0", "fixed_routed", "controller", "b1")
SEED, COUNT = 20261201, 12
FAMILIES = ("participle_second", "relative_agent")
HINT_PROMPT = ("Give one short English instruction about sentence structure to a writer continuing "
               "the shown prefix, or give no advice. Do not supply answer text, names, actions, "
               "objects, deadlines, or recipe IDs. Return only JSON: {\"hint\":\"...\"}. "
               "At most 16 words and 120 ASCII characters; an empty hint means noop.")
BOUNDARY = re.compile(r"\bto\s+(" + "|".join(map(re.escape, NAMES)) + r")$")
CONTENT_WORDS = ({s.casefold() for s in (*NAMES, *OBJECTS)}
                 | {word for verb in VERBS_V3 for word in FORMS[verb]}
                 | {phrase.split()[-1] for _, phrase in DEADLINES})


def cases():
    return tuple(replace(c, case_id=f"structure_{i:03}", split="structure_only")
                 for i, c in enumerate(generate(SEED, COUNT, VERBS_V3, FAMILIES)))


def manifest(checkpoint, profile, selector_prompt, contract, caps):
    return {"version": "structure_only_matched_v1", "evaluator": VERSION,
            "cases": candidate_rows(cases()), "case_seed": SEED, "families": FAMILIES,
            "selection": "unfiltered_generated_order_no_b0_screen_no_replacements",
            "checkpoint_sha256": checkpoint, "run": profile, "policies": ARMS,
            "boundary_rule": "first_generated_to_plus_any_complete_name_from_public_roster_by_token_32",
            "catalog": "source_punctuation_connectives_or_while_starter_no_expected_action_no_lookahead",
            "contract": contract, "forward_caps": caps, "disk_floor_gib": 10,
            "selector_prompt": selector_prompt, "b1_prompt": HINT_PROMPT,
            "b1_channel": "same_packet_one_short_hint_appended_at_boundary_excluded_from_output",
            "b1_filter": "plain_English_prose_no_digits_or_enumerated_generator_content_words",
            "packet": "identical_for_fixed_controller_and_b1", "max_generated_tokens": 64,
            "fixed_rule": "first_applicable_clause_form_else_first_readout_else_noop",
            "max_provider_calls_per_arm_per_case": 1, "max_total_calls": COUNT * 2,
            "max_output_tokens_per_call": 1600, "no_eligible_boundary": "all_reuse_b0",
            "selection_error": "record_error_no_retry_noop_fallback_not_a_completed_choice",
            "analysis": "paired_controller_vs_fixed_and_b1_by_b0_pass_fail; no_boundary_separate",
            "scope": "surface_joint_success_small_same_family_pilot_not_general_efficacy",
            "production_apply_allowed": False}


def advice(packet, provider):
    trace = {"provider_calls": 1, "provider": provider.provider_name, "model": provider.model_name}
    request = ControllerProviderRequest(system_prompt=HINT_PROMPT, payload=packet, max_output_tokens=1600)
    started = time.monotonic()
    try:
        response = provider.complete(request)
        trace.update(usage=dict(response.usage), response=response.text)
        obj = json.loads(response.text)
        if not isinstance(obj, dict) or set(obj) != {"hint"} or not isinstance(obj["hint"], str):
            raise ValueError("invalid_hint")
        hint = obj["hint"]
        if (len(hint.split()) > 16 or len(hint) > 120 or not re.fullmatch(r"[A-Za-z .,;:'?!-]*", hint)
                or CONTENT_WORDS.intersection(re.findall(r"[a-z]+", hint.casefold()))):
            raise ValueError("hint_exceeds_channel")
        hint = hint.strip()
        trace["status"] = "selected" if hint else "noop"
    except Exception as exc:
        hint = ""
        trace.update(status="error", error_type=type(exc).__name__)
    trace["latency_seconds"] = round(time.monotonic() - started, 3)
    return hint, trace


def hint_context(worker, meter, hint):
    return presentation_context(worker, meter, "\n[Writing advice: " + hint + "]\n" if hint else "")


@contextmanager
def presentation_context(worker, meter, text):
    """Insert one context-only segment; the live hint format is fixed above."""
    if not text:
        yield
        return
    segments, packet, length = list(worker._segments), worker._last_packet, meter.boundary_length
    try:
        if not worker.append_prompt_hint(text):
            raise ValueError("empty_hint_tokens")
        meter.boundary_length = worker._current_token_tensor().shape[-1]
        yield
    finally:
        worker._segments[:] = segments
        worker._last_packet, meter.boundary_length = packet, length


def paired(rows):
    result = {}
    for competitor in ("fixed_routed", "b1"):
        counts = Counter(expected=COUNT, unstarted=COUNT-len(rows))
        for row in rows:
            arms = row["policies"]
            if row.get("comparison_eligible") is False:
                counts["no_boundary"] += 1
                continue
            if not all(arms.get(k, {}).get("status") == "ok"
                       and arms[k].get("state_restored") is not False
                       and arms[k]["selection"]["status"] != "error" for k in ("b0", "controller", competitor)):
                counts["incomplete"] += 1
                continue
            base, a, b = (arms[k]["joint_success"] for k in ("b0", "controller", competitor))
            group = "b0_pass" if base else "b0_fail"
            outcome = ("both_pass" if a and b else "controller_only_pass" if a else
                       "comparator_only_pass" if b else "both_fail")
            counts[group] += 1
            counts[group + ":" + outcome] += 1
        result[competitor] = counts
    return result
