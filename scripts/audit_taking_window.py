"""Recheck the frozen after-taking experiment offline; no model calls."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from SpiralInterventionLab.tasks.role_binding import check_role_frames
from scripts.audit_first_object_cross import check_branch_counts
from scripts import run_taking_window as study


FROZEN_SHA = "65d3620ba0915dc85c18ec4aea04f1a0c0677cc8b40b7e8c0220d608c8e3f475"


def check_arm(case, arm, ctx, task):
    audit = study.cross.audit
    score = audit.check_arm(arm, ctx, task)
    logits = arm["boundary_logits"]
    read, = arm["readout"]["rows"]
    before, after, delta = read["baseline_probability"], read["edited_probability"], read["probability_delta"]
    if (not all(type(p) in (float, int) and math.isfinite(p) for p in (before, after, delta))
            or not (0 <= before <= 1 and 0 <= after <= 1)
            or not math.isclose(after - before, delta, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("inconsistent article probability")
    if (not arm["output"].startswith(case["prefix"] + " ")
            or len(case["prefix_ids"]) + len(arm["continuation_token_ids"]) > 64
            or arm["baseline_repeat_max_abs_logit_delta"] != 0
            or arm["scheduled_apply_at_step"] != 0 or arm["readout"]["decode_step"] != 0
            or not all(math.isfinite(x) and x <= logits["max"] for x in logits.values())
            or (ctx["winner"] == arm["first_token_id"]
                and logits["max"] - logits["article"] != read["edited_gap_to_fixed_winner"])):
        raise ValueError("invalid branch readout or prefix")
    # Omitting the rest of the vocabulary can only raise the softmax probability.
    peak = max(logits["article"], logits["recipient"])
    article = math.exp(logits["article"] - peak)
    recipient = math.exp(logits["recipient"] - peak)
    if after > article / (article + recipient) + 1e-12:
        raise ValueError("article probability exceeds the two-token bound")
    for token, label in ((study.trial.ARTICLE_ID, "article"), (study.STEFAN, "recipient")):
        if arm["first_token_id"] == token and logits[label] != logits["max"]:
            raise ValueError("winner logit mismatch")
        if ctx["winner"] == token and logits[label] - logits["article"] != read["edited_gap_to_fixed_winner"]:
            raise ValueError("fixed winner logit mismatch")
    frames = case["frames_evaluation_only"]
    roles = check_role_frames(arm["output"], frames, v2=True)
    return dict(score, **study.nouns_audit.second_form(arm["output"], frames),
                both_roles=roles["role_binding_ok"], winner=arm["first_token_id"],
                article_minus_recipient=logits["article"] - logits["recipient"],
                article_probability=read["edited_probability"])


def check_row(case, row, plan, checkpoint, reference):
    ctx, probe = row["observed_context"], row["probe_context"]
    checks, alignment = row["read_checks"], row["alignment"]
    if (row["status"] != "complete" or row["case_id"] != case["case_id"]
            or row["prefix_ids"] != case["prefix_ids"] or ctx["generated_tokens"] != len(case["prefix_ids"])
            or row["controller_choice"] is not None or row["production_apply_allowed"] is not False
            or ctx["rule"] != study.SCOPE or ctx["checkpoint_identity"] != checkpoint
            or ctx["source_sha256"] != study.cross.sha(case["source"].encode())
            or alignment["tokens_identity"] != ctx["tokens_identity"]
            or alignment["context_after"] != ctx["state_identity"] or alignment["status"] != "ok"
            or any(ctx[k] != probe[k] for k in ctx if k != "remaining")
            or any(checks[k] != ctx[k] for k in ("raw_sha256", "tokens_identity", "winner"))
            or checks.get("failure") or checks["armed"] or checks["pre_edit_reads"] < 2
            or checks["edited_attempts"] != 1 or checks["unedited_reads"] < 5
            or row["write_verified"] is not True):
        raise ValueError("unverified fixed-prefix comparison")
    if set(row["forwards"]) != {"diagnostic", "continuation"}:
        raise ValueError("invalid fixed-prefix forward phases")
    check_branch_counts(row, plan["forward_caps_shared_per_case"])
    base, edit, recipe = row["b0"], row["counterfactual"], row["recipe"]
    write, = edit["runtime_telemetry"]
    op = plan["operation"]
    if (base["command"] is not None or base["runtime_telemetry"] or base["first_token_id"] != ctx["winner"]
            or base["raw_sha256"] != ctx["raw_sha256"] or study.verify_anchor(case, reference, base) != row["anchor_check"]
            or edit["command"] != study.trial.structural_contract.command(recipe)
            or recipe["production_apply_allowed"] is not False
            or recipe["source_expression"] != {"fn": "readout_direction", "normalize": True,
                                                "target_token_ids": [op["token_id"]]}
            or write["edit_id"] != recipe["recipe_id"] or write["guard_call_count"] != 1
            or write["surface_id"] != "s_resid_pre_l27_last" or write["op"] != "resid_add"
            or write["written_positions"] != 1
            or not write["relative_write_cap"] == op["relative_write_cap"] == recipe["relative_write_cap"]
            or not 0 < write["relative_write_norm"] <= op["relative_write_cap"] + op["cast_tolerance"]
            or row["winner_changed"] is not (ctx["winner"] != edit["first_token_id"])
            or row["article_won"] is not (edit["first_token_id"] == op["token_id"])):
        raise ValueError("invalid write or baseline")
    task = study.cross.task_from(case)
    before, after = [check_arm(case, arm, ctx, task) for arm in (base, edit)]
    if any(arm["readout"]["rows"][0]["baseline_probability"] != before["article_probability"]
           for arm in (base, edit)):
        raise ValueError("different baseline article probability")
    if case["primary"] and (before["axes_pass"] or not before["possessive"]):
        raise ValueError("primary failure not reproduced")
    entry = {k: case[k] for k in ("case_id", "parent_id", "context_id", "prefix_form",
                                  "second_noun", "prefix_origin", "primary")}
    entry.update(b0=before, counterfactual=after, winner_changed=row["winner_changed"],
                 article_won=row["article_won"], relative_write_norm=write["relative_write_norm"])
    entry["rescue"] = study.nouns_audit.is_possessive_rescue(entry) and after["both_roles"]
    return entry


def counts(rows):
    eligible = [r for r in rows if r["b0"]["possessive"] and not r["b0"]["axes_pass"]]
    return {
        "inputs": len(rows),
        "possessive_failures": len(eligible),
        "article_switches": sum(r["winner_changed"] and r["article_won"] for r in rows),
        "rescues": [r["case_id"] for r in eligible if r["rescue"]],
        "switch_without_rescue": [r["case_id"] for r in eligible if r["winner_changed"]
                                  and r["article_won"] and not r["rescue"]],
        "gains": [r["case_id"] for r in rows if not r["b0"]["axes_pass"] and r["counterfactual"]["axes_pass"]],
        "losses": [r["case_id"] for r in rows if r["b0"]["axes_pass"] and not r["counterfactual"]["axes_pass"]],
        **{arm: {k: sum(r[arm][k] for r in rows)
                 for k in ("possessive", "destination", "axes_pass", "literal_normcap_pass")}
           for arm in ("b0", "counterfactual")},
    }


def project(directory: Path, tokenizer_json=None):
    frozen, raw = [(directory / name).read_bytes() for name in ("manifest.json", "results.json")]
    plan, run = json.loads(frozen), json.loads(raw)
    if (study.cross.sha(frozen) != FROZEN_SHA or run["manifest_sha256"] != FROZEN_SHA
            or plan["protocol_sha256"] != study.cross.sha(study.PROTOCOL.read_bytes())
            or run["scope"] != study.SCOPE or run["status"] != "complete"
            or run["provider_calls"] != 0 or run["production_apply_allowed"] is not False):
        raise ValueError("complete frozen offline study required")
    parent, old = study.parent()
    checkpoint = study.cross.sha(json.dumps(plan["checkpoint_sha256"], sort_keys=True).encode())
    if (checkpoint != run["verified_checkpoint_identity"] or checkpoint != old["verified_checkpoint_identity"]
            or plan["cases"] != study.cohort(parent, old)):
        raise ValueError("different checkpoint or inputs")
    references = {r["case_id"]: r for r in old["cases"]}
    entries, forwards, pairs = [], Counter(), {}
    for case, row in zip(plan["cases"], run["cases"], strict=True):
        entry = check_row(case, row, plan, checkpoint, references[case["parent_id"]])
        entries.append(entry)
        forwards.update({k: v["attempted"] for k, v in row["forwards"].items()})
        pairs.setdefault(case["parent_id"], {})[case["prefix_form"]] = entry["b0"]["winner"]
    report = {
        "scope": study.SCOPE, "production_apply_allowed": False,
        "manifest_sha256": FROZEN_SHA, "results_sha256": study.cross.sha(raw),
        "forwards": forwards, "overall": counts(entries),
        "primary": counts([r for r in entries if r["primary"]]),
        "by_origin": {s: counts([r for r in entries if r["prefix_origin"] == s])
                      for s in ("b0", "counterfactual", "sibling")},
        "by_noun": {n: {form: counts([r for r in entries if r["second_noun"] == n and r["prefix_form"] == form])
                        for form in ("to", "dative")} for n in study.nouns.NOUNS},
        "different_unedited_winners": [k for k, v in pairs.items() if v["to"] != v["dative"]],
        "cases": entries,
    }
    if tokenizer_json is not None:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_json))
        if study.cross.sha(tokenizer_json.read_bytes()) != plan["checkpoint_sha256"]["tokenizer.json"]:
            raise ValueError("different tokenizer")
        study.check_tokens(plan["cases"], tokenizer)
        verified = 0
        for case, row in zip(plan["cases"], run["cases"], strict=True):
            prompt = study.cross.task_from(case).reset(0)
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids + row["prefix_ids"]
            ctx = row["observed_context"]
            if (study.trial.tensor_identity(study.torch.tensor([ids])) != ctx["tokens_identity"]
                    or tokenizer.decode([ctx["winner"]]) != row["raw_piece"]):
                raise ValueError("input tokens or unedited winner changed")
            for arm in (row["b0"], row["counterfactual"]):
                if tokenizer.decode(row["prefix_ids"] + arm["continuation_token_ids"]) != arm["output"]:
                    raise ValueError("different continuation")
                verified += 1
        report["verified_outputs"] = verified
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = project(args.directory, args.tokenizer_json)
    with args.out.open("x") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["primary"], indent=2))
