"""Reconcile both natural B0 paths before scoring an all-input timing contrast."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from SpiralInterventionLab.tasks.role_binding import check_role_frames
from scripts import audit_first_object_nouns as forms
from scripts import run_natural_write_timing as study


cross, trial = study.cross, study.trial
POLICIES = ("b0", *study.TIMINGS)


def outcome(case, arm, task):
    text = arm["output"]
    axes = cross.evaluate_axes(task, text)
    if (arm["status"] != "ok" or arm["production_apply_allowed"] is not False
            or arm["axes"] != axes or not text.strip()
            or any(arm[k] != v for k, v in task.evaluate(text).items())):
        raise ValueError("unverified arm evaluation")
    frames = case["frames_evaluation_only"]
    roles = check_role_frames(text, frames, v2=True)
    return dict(axes_pass=axes["joint_success"], literal_pass=axes["normcap_v2_pass"],
                both_roles=roles["role_binding_ok"], join=axes["clause_join_ok"],
                purpose_marker=bool(cross.audit.count_phrase(text, "to " + case["purpose"])),
                deadlines=cross.audit.count_phrase(text, case["deadline"]),
                **forms.second_form(text, frames))


def check_readout(arm, base, ctx, task):
    cross.audit.check_arm(arm, ctx, task)
    first, winner = arm["first_token_id"], ctx["winner"]
    logits = arm["boundary_logits"]
    fixed, article, peak = (logits[k] for k in ("fixed_winner", "article", "max"))
    read, = arm["readout"]["rows"]
    before, = base["readout"]["rows"]
    gap = read["baseline_gap_to_fixed_winner"]
    p, q = read["baseline_probability"], read["edited_probability"]
    if (arm["scheduled_apply_at_step"] != 0 or arm["readout"]["decode_step"] != 0
            or arm["token_id_at_comparison"] != first or arm["baseline_repeat_max_abs_logit_delta"] != 0
            or arm["readout"]["raw_greedy_branch_changed"] is not (winner != first)
            or not all(math.isfinite(x) and x <= peak for x in logits.values())
            or (first == trial.ARTICLE_ID and article != peak)
            or (winner == trial.ARTICLE_ID and article != fixed)
            or (winner == first and fixed != peak)
            or not 0 <= gap == before["edited_gap_to_fixed_winner"]
            or read["edited_gap_to_fixed_winner"] != fixed - article
            or read["rank_before"] != before["rank_after"]
            or (read["rank_after"] == 1) != (article == peak)
            or not 0 <= p == before["edited_probability"] <= 1 or not 0 <= q <= 1
            or not math.isclose(q - p, read["probability_delta"], rel_tol=0, abs_tol=1e-12)):
        raise ValueError("invalid boundary readout")
    # With a distinct competing token the two-token softmax is an upper bound.
    if first != trial.ARTICLE_ID or winner != trial.ARTICLE_ID:
        e = math.exp(article - peak)
        other = math.exp(fixed - peak) if first == trial.ARTICLE_ID else 1.0
        if q > e / (e + other) + 1e-12:
            raise ValueError("impossible article probability")


def check_write(row, plan):
    recipe, edit = row["recipe"], row["counterfactual"]
    write, = edit["runtime_telemetry"]
    cap = plan["operation"]["relative_write_cap"]
    descriptor = {k: v for k, v in recipe.items() if k not in ("recipe_id", "production_apply_allowed")}
    source, = recipe["sources"]
    if (recipe != trial.structural_contract._finish(descriptor)
            or recipe["contract"] != trial.structural_contract.CONTRACT
            or recipe["kind"] != "readout" or recipe["op"] != "resid_add"
            or recipe["surface"] != {"surface_id": "s_resid_pre_l27_last", "site": "resid_pre", "layer": 27}
            or (source["piece"], source["token_id"]) != (trial.ARTICLE, trial.ARTICLE_ID)
            or recipe["source_expression"] != {"fn": "readout_direction", "normalize": True,
                                                "target_token_ids": [trial.ARTICLE_ID]}
            or edit["command"] != trial.structural_contract.command(recipe)
            or write["edit_id"] != recipe["recipe_id"] or write["surface_id"] != recipe["surface"]["surface_id"]
            or write["op"] != "resid_add" or write["guard_call_count"] != 1 or write["written_positions"] != 1
            or not write["relative_write_cap"] == recipe["relative_write_cap"] == cap == trial.CAP
            or not 0 < recipe["alpha"] == recipe["site_norm"] * cap
            or not math.isclose(write["site_norm"], recipe["site_norm"], rel_tol=1e-5)
            or not math.isclose(write["write_norm"], write["site_norm"] * write["relative_write_norm"],
                                rel_tol=1e-5)
            or abs(write["relative_write_norm"] - cap) > plan["operation"]["cast_tolerance"]):
        raise ValueError("invalid one-position write")
    return write["relative_write_norm"]


def verify_tokens(tokenizer, task, row, plan):
    """Derive the first eligible stop from B0, not just the saved branch point."""
    prompt = task.reset(plan["seed"])
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    ids, _ = study.unedited(row)
    prefix = row["prefix_ids"]
    first = task.case.frames[0]
    slot = cross.FirstObjectWindow(first[0], first[1], first[3], ())
    vocab_size = tokenizer.get_vocab_size()

    def decode(tokens):
        if any(type(t) is not int or not 0 <= t < vocab_size for t in tokens):
            raise ValueError("invalid token ID")
        return tokenizer.decode(tokens, skip_special_tokens=False)

    for i in range(1, min(len(ids), plan["search_limit"]) + 1):
        text = decode(ids[:i])
        if task.stop_checker(text):
            expected = "stopped"
            break
        if (slot.matches(text) if row["timing"] == "early" else ids[i - 1] == study.TAKING):
            expected = "reached"
            break
    else:
        i, expected = plan["search_limit"], "search_limit"
    if prefix != ids[:i] or len(prefix) != i or row["window"] != expected or decode(prefix) != row["prefix"]:
        raise ValueError("not the first natural window")
    if expected == "reached":
        identity = trial.tensor_identity(cross.torch.tensor([encoded.ids + prefix], dtype=cross.torch.long))
        position = row["recipe"]["sources"][0]["position"]
        start = prompt.index(task.case.source)
        if (identity != row["observed_context"]["tokens_identity"] or not 0 <= position < len(encoded.ids)
                or encoded.ids[position] != trial.ARTICLE_ID
                or not start <= encoded.offsets[position][0] < start + len(task.case.source)):
            raise ValueError("incorrect branch input or article source")
    for key in ("b0", "counterfactual"):
        if key not in row:
            continue
        arm = row[key]
        tokens = prefix + arm["continuation_token_ids"]
        if (decode(tokens) != arm["output"]
                or any(task.stop_checker(decode(tokens[:j])) for j in range(1, len(tokens)))
                or not (task.stop_checker(arm["output"]) or len(tokens) == plan["max_generated_tokens"])):
            raise ValueError("output token or stop rule mismatch")


def verify_path(row, case, timing, checkpoint, plan, tokenizer):
    task = study.bench.SurfaceV2Env(cross.task_from(case).case)
    task.reset(plan["seed"])
    base = row["b0"]
    checks = row["read_checks"]
    reached = row["window"] == "reached"
    setup = len(row["prefix_ids"])
    caps = plan["forward_caps_per_timing"]
    if (row["status"] != "complete" or row["timing"] != timing or row["controller_choice"] is not None
            or row["production_apply_allowed"] is not False or row["write_verified"] is not reached
            or not 0 < setup <= plan["search_limit"] or ("counterfactual" in row) != reached
            or base["command"] is not None or base["runtime_telemetry"] != []
            or checks.get("failure") or checks.get("armed") or checks["edited_attempts"] != int(reached)
            or not all(arm["output"].startswith(row["prefix"])
                       and setup + len(arm["continuation_token_ids"]) <= plan["max_generated_tokens"]
                       for arm in [base] + ([row["counterfactual"]] if reached else []))):
        raise ValueError("invalid path or write status")
    verify_tokens(tokenizer, task, row, plan)
    b0 = outcome(case, base, task)
    summary = {"window": row["window"], "prefix_tokens": setup, "wrote": reached,
               "forwards": {p: n["attempted"] for p, n in row["forwards"].items()},
               "winner_changed": False, "output_changed": False, "article_won": False}
    first = task.case.frames[0]
    matches = (cross.FirstObjectWindow(first[0], first[1], first[3], ()).matches(row["prefix"])
               if timing == "early" else row["prefix_ids"][-1] == study.TAKING)
    if not reached:
        suffix = len(base["continuation_token_ids"])
        counts = {"setup": setup, "continuation": suffix}
        expected = {p: {"attempted": n, "completed": n} for p, n in counts.items() if n}
        reason = "stopped" if task.stop_checker(row["prefix"]) else "search_limit"
        if (row["window"] != reason or row["forwards"] != expected or any(n > caps[p] for p, n in counts.items())
                or (reason == "stopped" and suffix) or (reason == "search_limit" and
                    (matches or setup != plan["search_limit"] or not suffix))
                or checks != {"unedited_reads": 0, "edited_attempts": 0}
                or any(k in row for k in ("alignment", "recipe", "observed_context", "probe_context"))):
            raise ValueError("unverified missed window")
        return b0, b0, summary

    ctx, probe, alignment = row["observed_context"], row["probe_context"], row["alignment"]
    if (not matches or task.stop_checker(row["prefix"]) or ctx["rule"] != timing
            or ctx["checkpoint_identity"] != checkpoint or ctx["source_sha256"] != cross.sha(case["source"].encode())
            or ctx["generated_tokens"] != setup or summary["forwards"].get("setup") != setup
            or any(ctx[k] != probe[k] for k in ctx if k != "remaining")
            or any(ctx[k] != checks[k] for k in ("raw_sha256", "tokens_identity", "winner"))
            or checks["unedited_reads"] < 5 or checks["pre_edit_reads"] < 2
            or base["first_token_id"] != ctx["winner"] or base["raw_sha256"] != ctx["raw_sha256"]
            or alignment["status"] != "ok" or alignment["tokens_identity"] != ctx["tokens_identity"]
            or alignment["context_after"] != ctx["state_identity"] or alignment["generated_tokens"] != setup
            or alignment["generation_unchanged"] is not True or alignment["caps_unchanged"] is not True
            or alignment["physical_replay_count"] != 1 or alignment["production_apply_allowed"] is not False):
        raise ValueError("stale or ineligible branch")
    forms.prior.check_branch_counts(row, caps)
    before = {"setup": setup, "diagnostic": 1}
    for bound, counts in ((ctx, before), (probe, {p: n["attempted"] for p, n in base["forwards"].items()})):
        if bound["remaining"] != {k: v - counts.get(k, 0) for k, v in caps.items()}:
            raise ValueError("incorrect remaining forwards")
    edit = row["counterfactual"]
    for arm in (base, edit):
        check_readout(arm, base, ctx, task)
    study.check_one_step(base, edit)
    summary.update(relative_norm=check_write(row, plan),
                   winner_changed=ctx["winner"] != edit["first_token_id"],
                   article_won=edit["first_token_id"] == trial.ARTICLE_ID,
                   already_article=ctx["winner"] == trial.ARTICLE_ID,
                   output_changed=base["output"] != edit["output"])
    return b0, outcome(case, edit, task), summary


def contrast(rows):
    def count(early, late):
        return sum(r["early"]["axes_pass"] is early and r["late"]["axes_pass"] is late for r in rows)

    difference = count(False, True) - count(True, False)
    return {"n": len(rows), "late_only": count(False, True), "early_only": count(True, False),
            "both_pass": count(True, True), "both_fail": count(False, False),
            "late_minus_early": difference, "rate_difference": difference / len(rows) if rows else None,
            "passes": {p: sum(r[p]["axes_pass"] for r in rows) for p in POLICIES}}


def totals(rows, policy):
    scores = [r[policy] for r in rows]
    counts = {k: sum(s[k] for s in scores) for k in (
        "axes_pass", "literal_pass", "both_roles", "purpose_marker", "possessive", "destination")}
    counts.update(join_pass=sum(s["join"] is True for s in scores),
                  join_unknown=sum(s["join"] is None for s in scores),
                  deadline_missing=sum(not s["deadlines"] for s in scores),
                  deadline_once=sum(s["deadlines"] == 1 for s in scores),
                  deadline_repeated=sum(s["deadlines"] > 1 for s in scores))
    if policy == "b0":
        return counts
    windows = [r["paths"][policy] for r in rows]
    norms = [w["relative_norm"] for w in windows if w["wrote"]]
    calls = Counter()
    for w in windows:
        calls.update(w["forwards"])
    counts.update(writes=len(norms), windows=Counter(w["window"] for w in windows),
                  missing=[r["case_id"] for r, w in zip(rows, windows, strict=True) if not w["wrote"]],
                  forwards=calls, already_article=sum(w.get("already_article", False) for w in windows),
                  article_wins=sum(w["article_won"] for w in windows),
                  winner_changes=sum(w["winner_changed"] for w in windows),
                  output_changes=sum(w["output_changed"] for w in windows),
                  relative_norm_range=[min(norms), max(norms)] if norms else None)
    for key, name in (("axes_pass", "structural"), ("literal_pass", "literal"),
                      ("both_roles", "roles"), ("purpose_marker", "purpose"), ("deadlines", "deadline_once")):
        def good(s):
            return s[key] == 1 if key == "deadlines" else s[key]

        counts[name + "_gains"] = [r["case_id"] for r in rows if not good(r["b0"]) and good(r[policy])]
        counts[name + "_losses"] = [r["case_id"] for r in rows if good(r["b0"]) and not good(r[policy])]
    eligible = [r for r in rows if r["b0"]["possessive"] and not r["b0"]["axes_pass"]]
    rescues = [r["case_id"] for r in eligible if r[policy]["both_roles"] and forms.is_possessive_rescue(
        dict(r["paths"][policy], b0=r["b0"], counterfactual=r[policy]))]
    counts.update(possessive_failures=len(eligible), possessive_repairs=rescues,
                  repair_rate=len(rescues) / len(eligible) if eligible else None)
    return counts


def project(directory: Path, expected_sha: str, tokenizer_json: Path):
    from tokenizers import Tokenizer

    data = (directory / "manifest.json").read_bytes()
    raw = (directory / "results.json").read_bytes()
    plan, run = json.loads(data), json.loads(raw)
    checkpoint = cross.sha(json.dumps(plan["checkpoint_sha256"], sort_keys=True).encode())
    if (cross.sha(data) != expected_sha or run["manifest_sha256"] != expected_sha
            or plan["scope"] != study.SCOPE or run["scope"] != study.SCOPE
            or plan["cases"] != json.loads(study.nouns.serialize(study.cohort()))
            or run["status"] != "complete" or run["provider_calls"] != 0
            or run["production_apply_allowed"] is not False or plan["production_apply_allowed"] is not False
            or run["verified_checkpoint_identity"] != checkpoint or not run["preload_free_gib"] >= 20
            or not 0 < run["elapsed_seconds"] <= plan["run"]["wall_seconds"]):
        raise ValueError("complete frozen offline run required")
    if tokenizer_json is None or cross.sha(tokenizer_json.read_bytes()) != plan["checkpoint_sha256"]["tokenizer.json"]:
        raise ValueError("matching tokenizer required")
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    rows = []
    for pair, case in zip(run["cases"], plan["cases"], strict=True):
        paths = pair["paths"]
        if (pair["status"] != "complete" or pair["case_id"] != case["case_id"]
                or list(paths) != case["timing_order"]):
            raise ValueError("incomplete or reordered pair")
        study.check_pair(paths)
        row = {k: case[k] for k in ("case_id", "block", "context_id", "second_noun", "swapped")}
        row.update(verb=case["frames_evaluation_only"][0][1], paths={})
        for timing in study.TIMINGS:
            baseline, row[timing], row["paths"][timing] = verify_path(
                paths[timing], case, timing, checkpoint, plan, tokenizer)
            if row.setdefault("b0", baseline) != baseline:
                raise ValueError("inconsistent B0 score")
        rows.append(row)
    common = [r for r in rows if all(w["wrote"] for w in r["paths"].values())]
    policies = {p: totals(rows, p) for p in POLICIES}
    calls = policies["early"]["forwards"] + policies["late"]["forwards"]
    strata = {k: {str(v): contrast([r for r in rows if r[k] == v]) for v in sorted({r[k] for r in rows})}
              for k in ("block", "verb", "second_noun")}
    return {"scope": study.SCOPE, "manifest_sha256": expected_sha, "results_sha256": cross.sha(raw),
            "new_model_calls": 0, "production_apply_allowed": False, "matching_b0_pairs": len(rows),
            "token_verified_outputs": 2 * len(rows) + sum(policies[p]["writes"] for p in study.TIMINGS),
            "all_inputs": contrast(rows), "both_reached": contrast(common), "by": strata,
            "policies": policies, "physical_forwards": calls, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = project(args.directory, args.manifest_sha256, args.tokenizer_json)
    with args.out.open("xb") as file:
        file.write(study.nouns.serialize(result))
    print(result["all_inputs"], result["physical_forwards"], result["token_verified_outputs"])


if __name__ == "__main__":
    main()
