"""Check the prospective branch receipts and compare the four pre-suffix decisions."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from SpiralInterventionLab.runtime.clause_form_gate import _FIRST
from scripts import audit_first_object as audit
from scripts import run_first_object_cross as cross


def score(task, arm):
    axes = cross.evaluate_axes(task, arm["output"])
    if axes != arm["axes"] or not arm["output"].strip():
        raise ValueError("inconsistent saved evaluation")
    return {"axes_pass": axes["joint_success"], "literal_pass": axes["normcap_v2_pass"],
            "role": axes["role_status"], "join": axes["clause_join_ok"],
            "deadline_mentions": audit.count_phrase(arm["output"], task.case.deadline)}


def check_branch_counts(row, caps):
    """Each arm snapshots a shared meter. The boundary read supplied its first token."""
    counts = row["forwards"]
    arms = [row["b0"]]
    if "counterfactual" in row:
        arms.append(row["counterfactual"])
    if counts != arms[-1].get("forwards"):
        raise ValueError("forward totals differ from final branch")
    # One alignment precedes the guarded reads; pre-edit reads follow B0.
    checks = row["read_checks"]
    diagnostic = 1 + checks["unedited_reads"] + checks["edited_attempts"]
    baseline = diagnostic - checks["edited_attempts"] - checks.get("pre_edit_reads", 0)
    if (counts.get("diagnostic", {}).get("attempted") != diagnostic
            or arms[0]["forwards"].get("diagnostic", {}).get("attempted") != baseline
            or counts.get("setup") != arms[0]["forwards"].get("setup")):
        raise ValueError("forward counts disagree with boundary reads")
    continuation = 0
    for arm in arms:
        ids = arm["continuation_token_ids"]
        if not ids:
            raise ValueError("missing boundary token")
        continuation += len(ids) - 1
        snapshot = arm["forwards"]
        for phase, meter in snapshot.items():
            if (phase not in caps or not 0 < meter["attempted"] == meter["completed"] <= caps[phase]
                    or meter["attempted"] > counts.get(phase, {}).get("attempted", 0)):
                raise ValueError("forward budget mismatch")
        if snapshot.get("continuation", {}).get("attempted", 0) != continuation:
            raise ValueError("continuation count differs from generated tokens")


def check_row(case, row, plan, checkpoint):
    task = cross.task_from(case)
    obs, choices, b0 = row["observation"], row["choices"], row["b0"]
    paired = choices["all_complete_names"]
    checks = row["read_checks"]
    if (row["status"] != "complete" or row["case_id"] != case["case_id"]
            or choices != audit.project(obs, case["source"])
            or row["candidate_available"] is not paired or row["write_verified"] is not paired
            or ("counterfactual" in row) != paired or checks["edited_attempts"] != int(paired)
            or checks.get("failure") or checks.get("armed") or row["controller_choice"] is not None
            or row["production_apply_allowed"] is not False or b0["command"] is not None
            or b0["status"] != "ok" or b0["production_apply_allowed"] is not False):
        raise ValueError("unverified decision or branch")
    for arm in [b0] + ([row["counterfactual"]] if paired else []):
        if len(row["prefix_ids"]) + len(arm["continuation_token_ids"]) > 64:
            raise ValueError("generation cap mismatch")
    if obs["signal"] == "no_window":
        if (paired or "observed_context" in row or not obs["unsupported_reason"] or b0.get("runtime_telemetry")
                or checks["unedited_reads"] != 0 or checks.get("pre_edit_reads", 0) != 0):
            raise ValueError("invalid unavailable branch")
        # Without a boundary there is no diagnostic read or branch snapshot.
        expected = {"setup": len(row["prefix_ids"]), "continuation": len(b0["continuation_token_ids"])}
        if row["forwards"] != {phase: {"attempted": n, "completed": n} for phase, n in expected.items() if n}:
            raise ValueError("invalid no-window forward totals")
        if any(n > plan["forward_caps_shared_per_case"][phase] for phase, n in expected.items()):
            raise ValueError("forward budget mismatch")
        return
    if (b0.get("runtime_telemetry") != []
            or row["forwards"].get("setup", {}).get("attempted") != len(row["prefix_ids"])):
        raise ValueError("unexpected baseline write or missing forward accounting")
    check_branch_counts(row, plan["forward_caps_shared_per_case"])
    ctx = row["observed_context"]
    first = _FIRST.match(case["source"])
    name = obs["roster_name"]
    expected = None if name is None else name != first["recipient"]
    signal = "other_roster_name" if expected else "source_recipient"
    signals = {"ambiguous_or_split", "not_roster_initial"} if name is None else {signal}
    if ctx["winner"] == cross.trial.ARTICLE_ID and obs["signal"] != "not_roster_initial":
        raise ValueError("article cannot be a roster initial")
    if (ctx["checkpoint_identity"] != checkpoint or ctx["source_sha256"] != cross.sha(case["source"].encode())
            or not 0 < ctx["generated_tokens"] == len(row["prefix_ids"]) <= plan["predicate_search_limit"]
            or checks["winner"] != ctx["winner"] or ctx["winner"] != obs["raw_winner"]
            or b0["first_token_id"] != ctx["winner"] or checks["raw_sha256"] != ctx["raw_sha256"]
            or checks["tokens_identity"] != ctx["tokens_identity"] or checks["unedited_reads"] < 3
            or obs["source_recipient"] != first["recipient"] or obs["role_mismatch"] is not expected
            or (name is not None and (name not in cross.NAMES or row["raw_piece"] != " " + name))
            or obs["signal"] not in signals):
        raise ValueError("inconsistent observation")
    audit.check_arm(b0, ctx, task)
    if not paired:
        return
    trial = cross.trial
    edit, recipe = row["counterfactual"], row["recipe"]
    audit.check_arm(edit, ctx, task)
    write, = edit["runtime_telemetry"]
    if (checks["pre_edit_reads"] < 2 or write["guard_call_count"] != 1 or write["written_positions"] != 1
            or row["winner_changed"] is not (edit["first_token_id"] != ctx["winner"])
            or row["article_won"] is not (edit["first_token_id"] == trial.ARTICLE_ID)
            or write["surface_id"] != "s_resid_pre_l27_last" or write["op"] != "resid_add"
            or write["relative_write_cap"] != trial.CAP or write["edit_id"] != recipe["recipe_id"]
            or not 0 < write["relative_write_norm"] <= trial.CAP + trial.bench.CAST_TOLERANCE
            or edit["command"] != trial.structural_contract.command(recipe)
            or recipe["source_expression"] != {
                "fn": "readout_direction", "normalize": True, "target_token_ids": [trial.ARTICLE_ID]}
            or any(ctx[k] != row["probe_context"][k] for k in ctx if k != "remaining")):
        raise ValueError("unverified article intervention")


def summarize(plan, run):
    if (run["status"] != "complete" or run["provider_calls"] != 0
            or run["production_apply_allowed"] is not False or run["scope"] != plan["scope"]
            or run["verified_checkpoint_identity"] != cross.sha(
                json.dumps(plan["checkpoint_sha256"], sort_keys=True).encode())):
        raise ValueError("complete offline run required")
    summaries, differences, rows = {}, [], []
    cells = {verb: Counter() for verb in ("send", "give")}
    forwards = Counter()
    for case, row in zip(plan["cases"], run["cases"], strict=True):
        check_row(case, row, plan, run["verified_checkpoint_identity"])
        key, choices = case["case_id"], row["choices"]
        task = cross.task_from(case)
        verb = task.case.frames[0][1]
        signal = row["observation"]["signal"]
        cells[verb][signal] += 1
        forwards.update({phase: count["attempted"] for phase, count in row["forwards"].items()})
        base = score(task, row["b0"])
        edited = score(task, row["counterfactual"]) if row["write_verified"] else None
        entry = {"case_id": key, "block": case["block"], "verb": verb, "signal": signal,
                 "b0": base, "counterfactual": edited}
        if edited:
            arm = row["counterfactual"]
            target, = arm["readout"]["rows"]
            entry.update(article_won=arm["first_token_id"] == cross.trial.ARTICLE_ID,
                         gap_before=target["baseline_gap_to_fixed_winner"],
                         gap_after=target["edited_gap_to_fixed_winner"])
        rows.append(entry)
        if choices["mismatch_only"] != choices["send_only_shortcut"]:
            differences.append(key)
        for policy, probe in choices.items():
            summary = summaries.setdefault(policy, {"would_probe": [], "winner_changes": 0,
                "correct_recipient_probes": 0, "axes_pass": 0,
                "literal_pass": 0, "rescues": [], "regressions": [], "new_repeated_deadlines": []})
            selected = edited if probe else base
            if probe:
                summary["would_probe"].append(key)
                summary["winner_changes"] += int(row["winner_changed"])
                summary["correct_recipient_probes"] += int(signal == "source_recipient")
            for metric in ("axes_pass", "literal_pass"):
                summary[metric] += int(selected[metric])
            if selected["axes_pass"] != base["axes_pass"]:
                summary["rescues" if selected["axes_pass"] else "regressions"].append(key)
            if base["deadline_mentions"] < 2 <= selected["deadline_mentions"]:
                summary["new_repeated_deadlines"].append(key)
    return {"scope": "prospective_choices_shared_branches_not_controller_trials", "new_model_calls": 0,
            "production_apply_allowed": False, "total_cases": len(rows), "forwards": forwards,
            "natural_signals": cells, "mismatch_vs_send_disagreements": differences,
            "projections": summaries, "cases": rows}


def token_check(plan, run, tokenizer_json):
    """Post-hoc confound check, kept separate from the four frozen choices."""
    from tokenizers import Tokenizer

    digest = cross.sha(tokenizer_json.read_bytes())
    if digest != plan["checkpoint_sha256"]["tokenizer.json"]:
        raise ValueError("different tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    roster = tuple((name, tuple(tokenizer.encode(" " + name, add_special_tokens=False).ids))
                   for name in sorted(cross.NAMES))
    details, split_rule, mismatch_rule = [], [], []
    verified = 0
    for case, row in zip(plan["cases"], run["cases"], strict=True):
        prompt = cross.task_from(case).reset(0)
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids + row["prefix_ids"]
        ctx = row.get("observed_context")
        if ctx and cross.trial.tensor_identity(cross.torch.tensor([ids])) != ctx["tokens_identity"]:
            raise ValueError("different input token IDs")
        if tokenizer.decode(row["prefix_ids"]) != row["observation"]["prefix"]:
            raise ValueError("different predicate prefix")
        if ctx:
            first = _FIRST.match(case["source"])
            slot = cross.FirstObjectWindow(first["agent"], first["action"], first["recipient"], roster)
            if (slot.observe(row["observation"]["prefix"], ctx["winner"]) != row["observation"]
                    or tokenizer.decode([ctx["winner"]]) != row["raw_piece"]):
                raise ValueError("winner disagrees with tokenizer roster")
        for key in ("b0", "counterfactual"):
            if key not in row:
                continue
            arm = row[key]
            if tokenizer.decode(row["prefix_ids"] + arm["continuation_token_ids"]) != arm["output"]:
                raise ValueError("different output token IDs")
            verified += 1
        recipient = _FIRST.match(case["source"])["recipient"]
        pieces = tokenizer.encode(" " + recipient, add_special_tokens=False).ids
        if row["choices"]["all_complete_names"] and len(pieces) > 1:
            split_rule.append(row["case_id"])
        if row["choices"]["mismatch_only"]:
            mismatch_rule.append(row["case_id"])
        details.append({"case_id": row["case_id"], "recipient": recipient, "recipient_ids": pieces,
                        "winner": ctx and ctx["winner"]})
    return {"scope": "post_hoc_tokenization_check_not_a_frozen_arm", "tokenizer_sha256": digest,
            "verified_outputs": verified, "cases": details,
            "split_recipient_and_complete_winner": split_rule,
            "same_choices_as_mismatch_only": split_rule == mismatch_rule}


def project(path: Path, tokenizer_json=None):
    plan, raw = [(path / name).read_bytes() for name in ("manifest.json", "results.json")]
    run = json.loads(raw)
    frozen = json.loads(plan)
    if (run["manifest_sha256"] != cross.sha(plan)
            or frozen["protocol_sha256"] != cross.sha(cross.PROTOCOL.read_bytes())
            or frozen["cases"] != json.loads(json.dumps(cross.cohort()))
            or frozen["forward_caps_shared_per_case"] != cross.bench.Meter.FORWARD_CAPS):
        raise ValueError("manifest or factorial cases changed")
    result = dict(summarize(frozen, run), manifest_sha256=cross.sha(plan), results_sha256=cross.sha(raw))
    if tokenizer_json is not None:
        result["token_check"] = token_check(frozen, run, tokenizer_json)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path)
    args = parser.parse_args()
    projection = project(args.directory, args.tokenizer_json)
    with args.out.open("x") as out:
        out.write(json.dumps(projection, indent=2) + "\n")
    print(json.dumps({k: v for k, v in projection.items() if k != "cases"}, indent=2))
