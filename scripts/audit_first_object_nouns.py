"""Audit paired first-object branches and compare second-item surface forms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from SpiralInterventionLab.tasks.role_binding import action_forms, check_role_frames
from scripts import audit_first_object_cross as prior
from scripts import audit_first_object_lengths as lengths
from scripts import run_first_object_nouns as study


FROZEN_SHA = "79b61353b13ac293202a3309d0b55533c802c7782ec01316c75d3e2c6150c6e0"


def second_form(text, frames):
    _, action, item, recipient = frames[1]
    forms = "|".join(map(re.escape, sorted(action_forms(action))))
    pattern = rf"\b(?:{forms})\s+{re.escape(recipient)}'s\s+{re.escape(item)}\b"
    possessive = re.search(pattern, text.replace("\u2019", "'"), re.I) is not None
    second = check_role_frames(text, frames, v2=True)["frames"][1]
    destination = second["status"] == "bound" and second["recipient_form"] == "to"
    return {"possessive": possessive, "destination": destination}


def compare_anchor(row, reference):
    def ids(branch, arm):
        return branch.get(arm, {}).get("continuation_token_ids")

    def raw(branch):
        return branch.get("observed_context", {}).get("raw_sha256")

    return {
        "prefix_equal": row["prefix_ids"] == reference["prefix_ids"],
        "raw_readout_equal": raw(row) == raw(reference) if raw(reference) is not None else None,
        "b0_equal": ids(row, "b0") == ids(reference, "b0"),
        "availability_equal": row["write_verified"] == reference["write_verified"],
        "edited_equal": (ids(row, "counterfactual") == ids(reference, "counterfactual")
                         if row["write_verified"] and reference["write_verified"] else None),
    }


def is_possessive_rescue(entry):
    base, edit = entry["b0"], entry["counterfactual"]
    return bool(base["possessive"] and not base["axes_pass"] and edit
                and entry["article_won"] and entry["winner_changed"]
                and edit["axes_pass"] and edit["destination"] and not edit["possessive"])


def counts(rows):
    paired = [r for r in rows if r["counterfactual"] is not None]
    eligible = [r for r in paired if r["b0"]["possessive"] and not r["b0"]["axes_pass"]]
    rescues = [r["case_id"] for r in eligible if is_possessive_rescue(r)]
    return {
        "inputs": len(rows),
        "b0_possessive": sum(r["b0"]["possessive"] for r in rows),
        "b0_destination": sum(r["b0"]["destination"] for r in rows),
        "b0_pass": sum(r["b0"]["axes_pass"] for r in rows),
        "writes": len(paired),
        "article_wins": sum(r["article_won"] for r in paired),
        "eligible_possessive_failures": len(eligible),
        "possessive_rescues": rescues,
        "possessive_rescue_status": "observed" if rescues else "not_observed" if eligible else "untested",
        "gains": [r["case_id"] for r in paired if not r["b0"]["axes_pass"] and r["counterfactual"]["axes_pass"]],
        "losses": [r["case_id"] for r in paired if r["b0"]["axes_pass"] and not r["counterfactual"]["axes_pass"]],
        "all_names_pass": sum((r["counterfactual"] or r["b0"])["axes_pass"] for r in rows),
    }


def matched(entries):
    contexts = {}
    for entry in entries:
        group = contexts.setdefault(entry["context_id"], {})
        if entry["second_noun"] in group:
            raise ValueError("duplicate noun in context")
        group[entry["second_noun"]] = entry
    if any(group.keys() != set(study.NOUNS) for group in contexts.values()):
        raise ValueError("incomplete triplet")
    contrasts = {}
    labels = {(True, True): "both", (False, False): "neither",
              (True, False): "badge_only", (False, True): "alternative_only"}
    for noun in ("voucher", "permit"):
        bins = {label: [] for label in labels.values()}
        for key, group in contexts.items():
            pair = group["badge"]["b0"]["possessive"], group[noun]["b0"]["possessive"]
            bins[labels[pair]].append(key)
        contrasts[noun] = bins
    shared = [k for k, group in contexts.items() if all(r["counterfactual"] for r in group.values())]
    return {
        "b0_possessive_badge_vs": contrasts,
        "all_three_probed": shared,
        "common_support": {noun: counts([contexts[k][noun] for k in shared]) for noun in study.NOUNS},
        "by_noun": {noun: counts([group[noun] for group in contexts.values()]) for noun in study.NOUNS},
    }


def summarize(plan, run, references):
    # Validate branch identity, read/write counts, restoration and original scores first.
    report = prior.summarize(plan, run)
    anchors = {}
    entries = report["cases"]
    for case, row, entry in zip(plan["cases"], run["cases"], entries, strict=True):
        entry.update(context_id=case["context_id"], second_noun=case["second_noun"], anchor=case["anchor"],
                     winner_kind=lengths.classify_winner(case, row, plan["roster_ids"]),
                     winner_changed=row.get("winner_changed"))
        for arm in ("b0", "counterfactual"):
            if arm in row:
                entry[arm].update(second_form(row[arm]["output"], case["frames_evaluation_only"]))
        entry["possessive_rescue"] = is_possessive_rescue(entry)
        if case["anchor"]:
            anchors[case["context_id"]] = compare_anchor(row, references[case["context_id"]])
    report.update(anchors=anchors, overall=counts(entries), matched=matched(entries),
                  by_block={str(b): matched([r for r in entries if r["block"] == b]) for b in (0, 1)},
                  by_input={k: counts([r for r in entries if r["anchor"] == anchor])
                            for k, anchor in (("repeats", True), ("new", False))})
    return report


def project(directory: Path, tokenizer_json=None):
    frozen = (directory / "manifest.json").read_bytes()
    raw = (directory / "results.json").read_bytes()
    old = (study.PARENT / "results.json").read_bytes()
    plan, run = json.loads(frozen), json.loads(raw)
    if (study.cross.sha(frozen) != FROZEN_SHA or run["manifest_sha256"] != FROZEN_SHA
            or study.cross.sha(old) != plan["anchor_results_sha256"]
            or study.cross.sha(study.PROTOCOL.read_bytes()) != plan["protocol_sha256"]
            or plan["cases"] != json.loads(json.dumps(study.cohort()))):
        raise ValueError("different frozen study")
    references = {r["case_id"]: r for r in json.loads(old)["cases"]}
    report = summarize(plan, run, references)
    report.update(manifest_sha256=FROZEN_SHA, results_sha256=study.cross.sha(raw))
    if tokenizer_json is not None:
        from tokenizers import Tokenizer

        verified = prior.token_check(plan, run, tokenizer_json)
        roster = study.lengths.check_tokens(plan["cases"], tokenizer_json, verified["tokenizer_sha256"])
        inputs = study.check_triplets(plan["cases"], Tokenizer.from_file(str(tokenizer_json)))
        if roster != plan["roster_ids"] or inputs != plan["input_check"]:
            raise ValueError("different tokenizer bindings")
        report["token_check"] = {key: verified[key] for key in ("tokenizer_sha256", "verified_outputs")}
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
    print(json.dumps(result["overall"], indent=2))
