"""Compare saved outcomes, not just winners. No generation, API calls or reselection."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from ..tasks.structural_rescue_axes import VERSION, evaluate_axes
from .rescore_structural_rescue import completed_arm, load_run, sha, task_from


def audit_slot(tokenizer, row, case):
    """Old receipts only retain text; re-encoding is a locator test, not a model replay."""
    import torch
    from .structural_rescue_benchmark_v2 import plan_from_ids
    from .structural_rescue_selection import B0_LOOKAHEAD_MAX_TOKENS

    b0 = row["policies"]["b0"]
    if not b0["output"].startswith(row["prefix"]):
        raise ValueError("saved prefix not present in B0")
    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    codec = SimpleNamespace(encode=lambda s: torch.tensor(encode(s)), decode=tokenizer.decode)
    suffix = b0["output"][len(row["prefix"]):]
    ids = b0.get("continuation_token_ids")
    source = "generated_ids"
    if ids is None:
        ids = encode(suffix)
        source = "retokenized_text_not_model_replay"
        if codec.decode(ids) != suffix:
            raise ValueError("continuation did not round-trip")
    frame = case["frames_evaluation_only"][1]
    ids = ids[:B0_LOOKAHEAD_MAX_TOKENS]
    return {"agent": frame[0], "source": source, "legacy": plan_from_ids(codec, ids, frame, legacy=True),
            "current": plan_from_ids(codec, ids, frame)}


def score_arm(task, name, arm, *, screen=False):
    selection = arm.get("selection", {}).get("status")
    if not completed_arm(arm, screen=screen):
        return {"selection": selection, "channel": "incomplete", "joint_success": None}
    kind = arm.get("recipe_kind")
    if kind:
        if (not arm["state_restored"] or arm["production_apply_allowed"] is not False
                or len(arm["runtime_telemetry"]) != 1 or arm["runtime_telemetry"][0]["guard_call_count"] != 1):
            raise ValueError("edit lacks restored single-write evidence")
        channel = {"readout": "structure_readout", "patch": "structure_patch",
                   "clause_form": "clause_starter", "verb_slot": "privileged_verb"}[kind]
    else:
        channel = "text_advice" if name == "b1" and arm.get("prompt_hint") else "none"
    output = arm["output"]
    axes = evaluate_axes(task, output)
    # The earliest delayed branches only recorded the first token at the
    # initial boundary. It is not the winner at the later verb slot.
    delayed = kind == "verb_slot"
    step = arm.get("scheduled_apply_at_step", None if delayed else 0)
    token = arm.get("token_id_at_comparison", None if delayed else arm.get("first_token_id"))
    target = None
    if kind and kind != "patch":
        target, = arm["command"]["edits"][0]["source"]["expr"]["target_token_ids"]
    return {"selection": selection, "channel": channel, "recorded_pass": arm["joint_success"],
            "surface_v2_pass": axes["surface_v2_pass"], "normcap_v2_pass": axes["normcap_v2_pass"],
            "actions_covered": axes["actions_covered"], "role_status": axes["role_status"],
            "clause_joins": None if axes["clause_joins"] is None else [j["kind"] for j in axes["clause_joins"]],
            "dangling_final_word": axes["dangling_final_word"], "joint_success": axes["joint_success"],
            "step": step, "observed_id": token, "target_id": target,
            "target_reached": token == target if target is not None and token is not None else None}


def summarize(path, *, tokenizer=None, tokenizer_sha256=None):
    identity, manifest, results, cases, observed, names = load_run(path)
    screen = "candidates" in manifest
    if tokenizer is not None and results["checkpoint_sha256_verified"]["tokenizer.json"] != tokenizer_sha256:
        raise ValueError("tokenizer does not match checkpoint")
    totals = {name: Counter() for name in names}
    records = []
    for case, row in zip(cases, observed, strict=True):
        task = task_from(case)
        arms = {"b0": row} if screen else row["policies"]
        if set(arms) != set(names):
            raise ValueError("incomplete policy set")
        scores = {name: score_arm(task, name, arms[name], screen=screen) for name in names}
        record = {"case_id": case["case_id"], "prompt_sha256": case["prompt_sha256"],
                  "boundary_found": row["boundary_found"], "arms": scores}
        if not screen and row["boundary_found"] and tokenizer is not None:
            record["slot"] = audit_slot(tokenizer, row, case)
        for name, score in scores.items():
            counts = totals[name]
            counts["cases"] += 1
            counts["no_boundary"] += not row["boundary_found"]
            if score["joint_success"] is None or scores["b0"]["joint_success"] is None:
                counts["incomplete"] += 1
                continue
            for key in ("recorded_pass", "surface_v2_pass", "normcap_v2_pass", "actions_covered", "joint_success"):
                counts[key] += score[key]
            counts["roles_bound"] += score["role_status"] == "pass"
            b0, now = scores["b0"]["joint_success"], score["joint_success"]
            counts["rescues"] += not b0 and now
            counts["regressions"] += b0 and not now
            counts["actions_recovered"] += not scores["b0"]["actions_covered"] and score["actions_covered"]
        records.append(record)
    return {**identity, "summary": totals, "cases": records}


def paired_channels(study, control):
    """Fail closed rather than pairing by display names, case IDs or score alone."""
    (_, m, r, cases, rows, arms), (_, c, v, controls, other, control_arms) = map(load_run, (study, control))
    if (m["version"] != "structure_only_matched_v1" or c["version"] != "matched_verb_control_v1"
            or arms != ["b0", "fixed_routed", "controller", "b1"] or control_arms != ["b0", "fixed_verb_slot"]
            or cases != controls or len(cases) != 12 or v["provider_calls_recorded"] != 0
            or r["provider_calls_recorded"] > 24):
        raise ValueError("not the matched control cohort")
    if (not m["checkpoint_sha256"] or m["checkpoint_sha256"] != c["checkpoint_sha256"]
            or r["checkpoint_sha256_verified"] != m["checkpoint_sha256"]
            or v["checkpoint_sha256_verified"] != m["checkpoint_sha256"]
            or {**m["run"], "controller_model": None} != c["run"]
            or any(m[k] != c[k] for k in ("evaluator", "boundary_rule", "forward_caps", "max_generated_tokens"))
            or any(m["contract"][k] != c["contract"][k] for k in ("relative_write_cap", "site", "ttl_steps"))):
        raise ValueError("checkpoint or execution profile mismatch")
    pairs = []
    for case, a, b in zip(cases, rows, other, strict=True):
        base, repeat = a["policies"]["b0"], b["policies"]["b0"]
        if not all(completed_arm(arm, screen=False) for arm in
                   (base, repeat, b["policies"]["fixed_verb_slot"])):
            raise ValueError("incomplete baseline or verb control: " + case["case_id"])
        if (any(a[k] != b[k] for k in ("prefix", "boundary_found", "tokens_identity"))
                or not a["tokens_identity"].get("sha256")
                or base["output"] != repeat["output"]):
            raise ValueError("unmatched prefix or B0 text: " + case["case_id"])
        if not a["boundary_found"]:
            pairs.append({"case_id": case["case_id"], "status": "no_boundary"})
            continue
        hashes = base["baseline_logits_sha256"]
        if (len(hashes) != 2 or not all(hashes) or hashes != repeat["baseline_logits_sha256"]
                or len(set(hashes)) != 1 or base["first_token_id"] != repeat["first_token_id"]):
            raise ValueError("unmatched B0 logits: " + case["case_id"])
        if len({a["policies"][arm]["observation_sha256"] for arm in arms}) != 1:
            raise ValueError("matched observation differs")
        if any(arm.get("recipe_kind") == "verb_slot" for arm in a["policies"].values()):
            raise ValueError("privileged verb in structure-only arm")
        plan = b["verb_slot_audit"]["plan"]
        verb = b["policies"]["fixed_verb_slot"]
        if plan is None:
            if not verb.get("reused_baseline") or verb["output"] != base["output"] or verb.get("command"):
                raise ValueError("missing slot must reuse B0")
            status = "no_slot"
        else:
            offset = plan["apply_at_step"]
            target = plan["target_token_id"]
            if (verb["scheduled_apply_at_step"] != offset or verb["recipe_kind"] != "verb_slot"
                    or verb["command"]["edits"][0]["source"]["expr"]["target_token_ids"] != [target]
                    or b["contract_allowlist"] != {"readout_token_ids": [target], "source_positions": []}
                    or verb["token_id_at_comparison"] != verb["continuation_token_ids"][offset]
                    or repeat["continuation_token_ids"][:offset] != plan["pre_roll_token_ids"]
                    or verb["continuation_token_ids"][:offset] != plan["pre_roll_token_ids"]
                    or verb["readout"]["fixed_baseline_winner"] != repeat["continuation_token_ids"][offset]):
                raise ValueError("unmatched delayed branch")
            status = "matched_slot"
        pairs.append({"case_id": case["case_id"], "status": status})
    return pairs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--tokenizer-json", type=Path, help="Optional checkpoint tokenizer for locator regression only")
    p.add_argument("--positive-control", type=Path, help="Match the sole study input against an independent control")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    report = {"type": "offline_channel_audit_not_new_runs", "evaluator": VERSION}
    if args.positive_control:
        if len(args.runs) != 1:
            p.error("positive control needs one structure-only study")
        report["pairs"] = paired_channels(args.runs[0], args.positive_control)
        args.runs.append(args.positive_control)
    kwargs = {}
    if args.tokenizer_json:
        from tokenizers import Tokenizer
        data = args.tokenizer_json.read_bytes()
        report["tokenizer_sha256"] = sha(data)
        kwargs = {"tokenizer": Tokenizer.from_str(data.decode()), "tokenizer_sha256": sha(data)}
    report["runs"] = [summarize(path, **kwargs) for path in args.runs]
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
