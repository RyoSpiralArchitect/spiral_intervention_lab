"""Audit shared first-object branches; distinguish no opportunity from no rescue."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from SpiralInterventionLab.tasks.role_binding import check_role_frames
from scripts import audit_first_object_cross as prior
from scripts import run_first_object_lengths as study


FROZEN_SHA = "f6c47709d6748f81f01976a58b901db478301152a98649ec876512ee5b092bdc"
LENGTH = "split_recipient_only"


def classify_winner(case, row, roster):
    """Reconstruct the observation without looking at either continuation."""
    obs = row["observation"]
    signal = obs["signal"]
    if signal == "no_window":
        return signal
    first, second = case["frames_evaluation_only"]
    slot = study.cross.FirstObjectWindow(first[0], first[1], first[3],
                                         tuple((name, tuple(ids)) for name, ids in roster.items()))
    if slot.observe(obs["prefix"], obs["raw_winner"]) != obs:
        raise ValueError("invalid roster winner")
    if signal == "other_roster_name":
        return "wrong_second_agent" if obs["roster_name"] == second[0] else "other_wrong_name"
    return signal


def endpoint(entries):
    singles = [e for e in entries if e["cell"] == "1/1"]
    wrong = [e for e in singles if e["winner_kind"] == "wrong_second_agent"]
    failures = [e for e in wrong if not e["b0"]["axes_pass"]]
    rescues = [e["case_id"] for e in failures if e["article_rescue"]]
    return {
        "status": "observed" if rescues else "not_observed" if failures else "untested",
        "one_one_inputs": len(singles),
        "wrong_second_agent": len(wrong),
        "eligible_failures": len(failures),
        "rescues": rescues,
        "other_singleton_mismatches": [
            e["case_id"] for e in entries if e["recipient_tokens"] == 1
            and e["winner_kind"] == "other_wrong_name"],
    }


def length_projection(rows):
    summary = {"would_probe": [], "winner_changes": 0, "correct_recipient_probes": 0,
               "axes_pass": 0, "literal_pass": 0, "rescues": [], "regressions": [],
               "new_repeated_deadlines": []}
    for entry in rows:
        base, key = entry["b0"], entry["case_id"]
        chosen = base
        if entry[LENGTH]:
            chosen = entry["counterfactual"]
            summary["would_probe"].append(key)
            summary["winner_changes"] += int(entry["winner_changed"])
            summary["correct_recipient_probes"] += int(entry["signal"] == "source_recipient")
        for flag in ("axes_pass", "literal_pass"):
            summary[flag] += int(chosen[flag])
        if base["axes_pass"] != chosen["axes_pass"]:
            summary["rescues" if chosen["axes_pass"] else "regressions"].append(key)
        if base["deadline_mentions"] < 2 <= chosen["deadline_mentions"]:
            summary["new_repeated_deadlines"].append(key)
    return summary


def summarize(plan, run):
    # Reuse the original checks for prefix, commands, writes, restored state and scores.
    result = prior.summarize(plan, run)
    cells = {}
    differences = []
    for case, row, entry in zip(plan["cases"], run["cases"], result["cases"], strict=True):
        winner = classify_winner(case, row, plan["roster_ids"])
        split = row["choices"]["all_complete_names"] and case["recipient_tokens"] > 1
        if row.get(LENGTH) is not split:
            raise ValueError("missing or different length choice")
        role = row["choices"]["mismatch_only"]
        if role != split:
            differences.append(case["case_id"])
        cell = case["cell"]
        bucket = cells.setdefault(cell, {"inputs": 0, "winners": Counter(), "b0_pass": 0,
                                          "role_pass": 0, "length_pass": 0, "article_rescues": []})
        bucket["inputs"] += 1
        bucket["winners"][winner] += 1
        base, edit = entry["b0"], entry["counterfactual"]
        bucket["b0_pass"] += int(base["axes_pass"])
        bucket["role_pass"] += int((edit if role else base)["axes_pass"])
        bucket["length_pass"] += int((edit if split else base)["axes_pass"])
        rescue = False
        if edit and not base["axes_pass"] and edit["axes_pass"] and entry["article_won"]:
            roles = check_role_frames(row["counterfactual"]["output"], case["frames_evaluation_only"], v2=True)
            rescue = bool(row["winner_changed"] and roles["role_binding_ok"] and len(roles["frames"]) == 2)
            if rescue:
                bucket["article_rescues"].append(case["case_id"])
        entry.update(cell=cell, recipient_tokens=case["recipient_tokens"], winner_kind=winner,
                     winner_name=row["observation"].get("roster_name"), split_recipient_only=split,
                     article_rescue=rescue, winner_changed=row.get("winner_changed"))
    result["projections"][LENGTH] = length_projection(result["cases"])
    result.update(cells=cells, primary=endpoint(result["cases"]), role_vs_length_disagreements=differences)
    return result


def project(directory: Path, tokenizer_json=None):
    manifest = (directory / "manifest.json").read_bytes()
    raw = (directory / "results.json").read_bytes()
    plan, run = json.loads(manifest), json.loads(raw)
    if (study.cross.sha(manifest) != FROZEN_SHA or run["manifest_sha256"] != FROZEN_SHA
            or plan["protocol_sha256"] != study.cross.sha(study.PROTOCOL.read_bytes())
            or plan["cases"] != json.loads(json.dumps(study.cohort()))):
        raise ValueError("different frozen study")
    report = summarize(plan, run)
    report.update(manifest_sha256=FROZEN_SHA, results_sha256=study.cross.sha(raw))
    if tokenizer_json is not None:
        digest = plan["checkpoint_sha256"]["tokenizer.json"]
        if study.check_tokens(plan["cases"], tokenizer_json, digest) != plan["roster_ids"]:
            raise ValueError("different roster")
        verified = prior.token_check(plan, run, tokenizer_json)
        if verified["split_recipient_and_complete_winner"] != report["projections"][LENGTH]["would_probe"]:
            raise ValueError("different tokenizer-based choices")
        report["token_check"] = {"tokenizer_sha256": digest, "verified_outputs": verified["verified_outputs"]}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = project(args.directory, args.tokenizer_json)
    with args.out.open("x") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("primary", "cells", "role_vs_length_disagreements")}, indent=2))
