"""Post-hoc screen audit. Re-tokenized text is not a measured worker winner."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from SpiralInterventionLab.examples.compare_structural_rescue_channels import score_arm
from SpiralInterventionLab.examples.rescore_structural_rescue import load_run, sha, task_from
from SpiralInterventionLab.runtime.clause_form_gate import assess
from scripts.audit_structural_rescue_timing import word_signal


def first_comma_signal(source, output, encode, decode, name_ids):
    """Only test the first comma; allow a source-attested deadline before it."""
    left, comma, right = output.partition(",")
    if not comma:
        return "no_comma"
    deadlines = re.findall(r"\bbefore [a-z]+\b", source.casefold())
    if len(deadlines) != 1 or not assess(source, left.removesuffix(" " + deadlines[0]))["applies"]:
        return "unverified_first_clause"
    prefix = encode(left + comma)
    ids = encode(output)
    if (not right or decode(ids) != output or decode(prefix) != left + comma
            or ids[:len(prefix)] != prefix or len(ids) <= len(prefix)):
        return "unaligned_text"
    piece = ids[len(prefix)]
    matches = [tokens for tokens in name_ids.values() if tokens[0] == piece]
    if not matches:
        return "other"
    return "single_name" if len(matches) == len(matches[0]) == 1 else "split_or_ambiguous"


def screen(path, tokenizer, tokenizer_sha):
    identity, spec, results, cases, rows, _ = load_run(path)
    if ("candidates" not in spec or
            results["checkpoint_sha256_verified"]["tokenizer.json"] != tokenizer_sha):
        raise ValueError("need a completed screen with matching tokenizer")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    names = {name: encode(" " + name) for name in spec["pools"]["names"]}
    counts, splice_counts, recipient_verbs = Counter(), Counter(), Counter()
    splices = []
    for case, row in zip(cases, rows, strict=True):
        source, output = case["source"], row["output"]
        signal = first_comma_signal(source, output, encode, tokenizer.decode, names)
        counts[signal] += 1
        word = word_signal(source, output)
        # Only after computing the text signals do we consult evaluation labels.
        if word == "source_recipient":
            recipient_verbs[case["frames_evaluation_only"][0][1]] += 1
            counts["recipient_without_old_boundary"] += not row["boundary_found"]
        if word == "other_roster_name":
            counts["other_roster_name_after_predicate"] += 1
        score = score_arm(task_from(case), "b0", row, screen=True)
        if score["joint_success"] is None:
            raise ValueError("incomplete baseline: " + case["case_id"])
        counts["cases"] += 1
        counts["axes_fail"] += not score["joint_success"]
        counts["surface_fail"] += not score["surface_v2_pass"]
        if score["clause_joins"] == ["comma_splice"]:
            splice_counts[signal] += 1
            counts["splice_surface_pass"] += score["surface_v2_pass"]
            splices.append({"case_id": case["case_id"], "signal": signal})
    return {**identity, "counts": counts, "recipient_verbs": recipient_verbs,
            "splice_signals": splice_counts, "splices": splices}


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screens", nargs="+", type=Path)
    parser.add_argument("--tokenizer-json", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    raw = args.tokenizer_json.read_bytes()
    tokenizer = Tokenizer.from_str(raw.decode())
    digest = sha(raw)
    report = {"scope": "post_hoc_retokenized_text_only_not_observed_logits_or_rescues",
              "tokenizer_sha256": digest, "new_model_calls": 0, "production_apply_allowed": False,
              "screens": [screen(path, tokenizer, digest) for path in args.screens]}
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
