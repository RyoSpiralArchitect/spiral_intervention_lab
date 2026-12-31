"""Retrospective, tokenizer-only timing audit. Does not select edits or change scores.

Run with python -m scripts.audit_structural_rescue_timing CONTROL --tokenizer-json
PATH --out NEW_FILE. Locate the predicate on saved greedy B0 only. Optionally
inspect the choices and generated text of the stopped four-arm study separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct

from SpiralInterventionLab.examples.compare_structural_rescue_channels import score_arm
from SpiralInterventionLab.examples.rescore_structural_rescue import load_run, sha, task_from
from SpiralInterventionLab.examples.structural_rescue_matched import ARMS, BOUNDARY
from SpiralInterventionLab.runtime.clause_form_gate import _FIRST, assess
from SpiralInterventionLab.tasks.structural_rescue_generator import NAMES, OBJECTS, VERBS_V3


def at_first_predicate(source: str, prefix: str):
    """Only the public source and the prefix so far. No lookahead or role labels."""
    first = _FIRST.match(" ".join(source.split()))
    if first is None or source.count(".") != 1:
        return None
    agent, verb, theme, recipient = first.group("agent", "action", "theme", "recipient")
    if (agent not in NAMES or recipient not in NAMES or agent == recipient
            or theme not in OBJECTS or verb not in VERBS_V3):
        return None
    if re.fullmatch(rf"{agent} (?:{verb}s|(?:will|must|can|may|should) {verb})", prefix.strip()):
        return recipient
    return None


def name_signal(recipient, top_id, name_ids):
    """Only flag a complete, unambiguous roster name, not a shared first piece."""
    hits = [name for name, ids in name_ids.items() if ids[0] == top_id]
    if not hits:
        return "not_roster_initial"
    if len(hits) != 1 or len(name_ids[hits[0]]) != 1:
        return "ambiguous_or_split"
    return "source_recipient" if hits[0] == recipient else "other_roster_name"


def verify_prefix(tokenizer, prompt, row):
    # Re-encoding is not token provenance unless the FULL saved int64 tensor matches.
    context = tokenizer.encode(prompt, add_special_tokens=False).ids
    generated = tokenizer.encode(row["prefix"], add_special_tokens=False).ids
    ids = context + generated
    identity = {"shape": [1, len(ids)], "dtype": "torch.int64",
                "sha256": sha(struct.pack(f"<{len(ids)}q", *ids))}
    if (identity != row["tokens_identity"] or tokenizer.decode(generated) != row["prefix"]
            or not row["policies"]["b0"]["output"].startswith(row["prefix"])):
        raise ValueError("cannot verify greedy prefix IDs: " + row["case_id"])
    return generated


def trace(tokenizer, name_ids, case, row):
    task = task_from(case)
    ids = verify_prefix(tokenizer, task.current_episode.prompt, row)
    source = case["source"]
    first = None
    boundary = None
    for pos in range(1, len(ids) + 1):
        prefix = tokenizer.decode(ids[:pos])
        if first is None and (recipient := at_first_predicate(source, prefix)):
            first = (pos, prefix, recipient)
        if BOUNDARY.search(prefix):
            boundary = pos
            break
    if boundary != (len(ids) if row["boundary_found"] else None):
        raise ValueError("boundary does not match recorded prefix: " + row["case_id"])

    # Descriptive alignment only. Never feed these fields back into the locator.
    frames = case["frames_evaluation_only"]
    endpoint = "no_boundary"
    if boundary is not None:
        name = BOUNDARY.search(row["prefix"])[1]
        endpoint = {frames[0][3]: "first_recipient", frames[1][3]: "second_recipient"}.get(name, "other")
    record = {"case_id": row["case_id"], "b0_pass": row["policies"]["b0"]["joint_success"],
              "boundary_endpoint": endpoint, "boundary_after_tokens": boundary, "probe": None}
    if first and first[0] < len(ids):
        pos, prefix, recipient = first
        top_id = ids[pos]
        record["probe"] = {
            "prefix": prefix, "after_tokens": pos, "source_recipient": recipient,
            "greedy_next_id": top_id, "greedy_next_piece": tokenizer.decode([top_id]),
            "signal": name_signal(recipient, top_id, name_ids),
            "tokens_until_boundary": boundary - pos if boundary is not None else None,
        }
    return record


def word_signal(source: str, output: str):
    """Historical outputs lack prompt+prefix token hashes. Count words, not top IDs."""
    for match in re.finditer(r"[A-Za-z]+", output):
        recipient = at_first_predicate(source, output[:match.end()])
        if recipient:
            word = re.match(r"\s+([A-Za-z]+)\b", output[match.end():])
            if not word:
                return "unavailable"
            if word[1] not in NAMES:
                return "not_roster_name"
            return "source_recipient" if word[1] == recipient else "other_roster_name"
    return "unavailable"


def historical_screen(path: Path):
    identity, spec, _, cases, rows, _ = load_run(path)
    if "candidates" not in spec:
        raise ValueError("expected an unfiltered historical B0 screen")
    groups = {}
    for case, row in zip(cases, rows, strict=True):
        task_from(case)  # Validate prompt hash; the locator never sees the task.
        signal = word_signal(case["source"], row["output"])
        groups.setdefault(signal, []).append(case["case_id"])
    return {**identity, "scope": "whole_words_only_not_token_evidence", "n": len(cases),
            "counts": {name: len(group) for name, group in groups.items()}, "case_ids": groups}


def inspect_advice(tokenizer, prefix: str, arm: dict | None):
    if not arm or arm.get("status") != "ok":
        return {"status": "incomplete"}
    status = arm["selection"]["status"]
    if status != "selected":
        return {"status": status}
    if not arm.get("prompt_hint"):
        raise ValueError("selected advice missing")
    ids = arm.get("continuation_token_ids")
    if ids is None:
        # Earlier successful branches stored text, not the generated token IDs.
        return {"status": "missing_continuation_ids", "recorded_pass": arm["joint_success"]}
    if not ids or ("first_token_id" in arm and arm["first_token_id"] != ids[0]):
        raise ValueError("invalid advice continuation IDs")
    suffix = tokenizer.decode(ids, skip_special_tokens=False)
    if prefix + suffix != arm["output"]:
        raise ValueError("advice branch does not match its generated suffix")
    marker = re.search(r"\[(Writing advice|Note):", suffix, re.I)
    return {"status": status, "marker_in_generated_tokens": marker[1] if marker else None,
            "recorded_pass": arm["joint_success"]}


def inspect_choice(tokenizer, task, row, name):
    arm = row["policies"].get(name)
    if arm is None:
        return {"status": "not_started"}
    choice = {"status": arm.get("status", "incomplete"), "selection": arm["selection"]["status"],
              "recipe_id": arm.get("selected_recipe_id")}
    if choice["status"] != "ok" or choice["selection"] == "error":
        return {**choice, "status": "incomplete"}
    if not row["boundary_found"]:
        return {"status": "no_boundary"}
    base = row["policies"]["b0"]
    # The original pre-recovery snapshot stored comparison IDs but not the suffix.
    suffix = arm.get("continuation_token_ids")
    if suffix is not None and (not suffix or suffix[0] != arm["first_token_id"]
            or row["prefix"] + tokenizer.decode(suffix, skip_special_tokens=False) != arm["output"]):
        raise ValueError("continuation IDs differ from saved output")
    if (not arm["state_restored"] or arm["production_apply_allowed"] is not False
            or arm["observation_sha256"] != base["observation_sha256"]
            or arm["baseline_logits_sha256"] != base["baseline_logits_sha256"]
            or arm["readout"]["prefix_identity"] != row["tokens_identity"]
            or arm["readout"]["fixed_baseline_winner"] != base["first_token_id"]
            or arm["readout"]["edited_winner"] != arm["first_token_id"]
            or arm["scheduled_apply_at_step"] != 0 or arm["first_token_id"] != arm["token_id_at_comparison"]
            or (choice["selection"] == "selected") != bool(choice["recipe_id"])
            or bool(choice["recipe_id"]) != bool(arm["recipe_kind"])):
        raise ValueError("decision and measured context differ: " + row["case_id"])
    score = score_arm(task, name, arm)
    if choice["recipe_id"] and (choice["recipe_id"] not in row["recipe_ids"]
            or choice["recipe_id"] != arm["runtime_telemetry"][0]["edit_id"]
            or choice["recipe_id"] != arm["command"]["edits"][0]["id"]):
        raise ValueError("diagnostic write differs from selected recipe")
    return {**choice, "channel": score["channel"], "target_reached": score["target_reached"],
            "token_evidence": "comparison_id_only" if suffix is None else "continuation_ids_checked",
            "winner": tokenizer.decode([arm["first_token_id"]]),
            "output_changed": arm["output"] != base["output"],
            "recorded_pass": score["recorded_pass"], "axes_pass": score["joint_success"]}


def starter_check(path, source, row):
    raw = (path / (row["case_id"] + "_observation.json")).read_bytes()
    packet = json.loads(raw)
    digest = sha(json.dumps(packet, sort_keys=True).encode())
    if (packet["case_id"] != row["case_id"] or packet["generated_tail"] != row["prefix"]
            or digest != row["policies"]["b0"]["observation_sha256"]
            or [r["recipe_id"] for r in packet["recipes"]] != row["recipe_ids"]):
        raise ValueError("packet does not match saved observation")
    starters = [r for r in packet["recipes"] if r["kind"] == "clause_form"]
    return {"observation_sha256": digest,
            "recorded_starters": {r["recipe_id"]: r["applies_to_this_case"] for r in starters},
            "offline_only": assess(source, row["prefix"])}


def study_observations(path, control, rows, tokenizer):
    """Retain missingness for stopped studies; never produce paired effect estimates here."""
    raw = (path / "manifest.json").read_bytes()
    receipt = (path / "results.json").read_bytes()
    spec, results = json.loads(raw), json.loads(receipt)
    common = ("cases", "checkpoint_sha256", "boundary_rule", "evaluator")
    observed_ids = [c["case_id"] for c in results["cases"]]
    if (spec["version"] != "structure_only_matched_v1" or spec["policies"] != list(ARMS)
            or results["status"] not in ("complete", "error") or sha(raw) != results["manifest_sha256"]
            or results["checkpoint_sha256_verified"] != control["checkpoint_sha256"]
            or any(spec[k] != control[k] for k in common)
            or (results["status"] == "complete" and len(observed_ids) != len(rows))
            or observed_ids != [c["case_id"] for c in rows[:len(observed_ids)]]):
        raise ValueError("study must be stopped and bound to the same cohort and checkpoint")
    evidence = []
    for i, reference in enumerate(rows):
        item = {"case_id": reference["case_id"]}
        if i >= len(results["cases"]):
            item["status"] = "not_started"
        else:
            row = results["cases"][i]
            baseline = row["policies"].get("b0", {})
            if baseline.get("status") != "ok":
                item["status"] = "incomplete_b0"
            else:
                b0 = reference["policies"]["b0"]
                if (any(row[k] != reference[k] for k in ("boundary_found", "prefix", "tokens_identity"))
                        or baseline["output"] != b0["output"]
                        or (row["boundary_found"] and (baseline["baseline_logits_sha256"] != b0["baseline_logits_sha256"]
                            or baseline["first_token_id"] != b0["first_token_id"]))):
                    raise ValueError("unmatched B0 prefix, output or boundary logits")
                item["status"] = "b0_matched"
                task = task_from(control["cases"][i])
                if row["boundary_found"]:
                    item["b0_winner"] = tokenizer.decode([baseline["first_token_id"]])
                    item["starter_check"] = starter_check(path, task.case.source, row)
                for name in ("fixed_routed", "controller"):
                    item[name] = inspect_choice(tokenizer, task, row, name)
                item["advice"] = inspect_advice(tokenizer, row["prefix"], row["policies"].get("b1"))
        evidence.append(item)
    return {"run": path.name, "status": results["status"], "manifest_sha256": sha(raw),
            "results_sha256": sha(receipt), "cases": evidence}


def audit(directory: Path, tokenizer_json: Path, screens=(), study=None):
    from tokenizers import Tokenizer

    identity, spec, results, cases, rows, arms = load_run(directory)
    if (spec["version"] != "matched_verb_control_v1" or arms != ["b0", "fixed_verb_slot"]
            or results["checkpoint_sha256_verified"] != spec["checkpoint_sha256"]
            or results["provider_calls_recorded"] != 0 or not cases):
        raise ValueError("expected independent matched verb control")
    raw = tokenizer_json.read_bytes()
    if sha(raw) != spec["checkpoint_sha256"]["tokenizer.json"]:
        raise ValueError("tokenizer does not match checkpoint")
    tokenizer = Tokenizer.from_str(raw.decode())
    name_ids = {n: tokenizer.encode(" " + n, add_special_tokens=False).ids for n in NAMES}
    records = [trace(tokenizer, name_ids, c, r) for c, r in zip(cases, rows, strict=True)]
    return {
        **identity, "tokenizer_sha256": sha(raw), "audit_sha256": sha(Path(__file__).read_bytes()),
        "scope": "post_hoc_saved_greedy_token_proxy_not_a_live_readout_or_intervention",
        "new_model_calls": 0, "production_apply_allowed": False,
        "boundary_endpoints": Counter(r["boundary_endpoint"] for r in records),
        "signals": Counter(r["probe"]["signal"] if r["probe"] else "unavailable" for r in records),
        "cases": records,
        "historical_word_checks": [historical_screen(p) for p in screens],
        "study_check": study_observations(study, spec, rows, tokenizer) if study else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("--tokenizer-json", required=True, type=Path)
    parser.add_argument("--screen", action="append", type=Path, default=[])
    parser.add_argument("--study", type=Path, help="Optional stopped study to inspect choices and advice")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.control, args.tokenizer_json, args.screen, args.study)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
