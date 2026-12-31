"""Freeze and run the first-object role x name-token-length study, offline."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time

from scripts import audit_first_object_cross as prior
from scripts import run_first_object_cross as cross


ROOT = cross.trial.ROOT
PROTOCOL = ROOT / "docs/first_object_lengths_protocol.md"
PREVIOUS = ROOT / "results/first_object_cross_20261214/manifest.json"
SCOPE = "prospective_first_object_lengths_v1"
BLOCKS = (
    ("Yusuf", ("Jonas", "Ugo"), ("Lars", "Tilda"), "Stefan", "ticket", "badge", "eat", "before supper"),
    ("Wanda", ("Boris", "Nikos"), ("Felix", "Ilse"), "Alma", "letter", "permit", "leave", "before dawn"),
)


def cohort():
    rows = []
    for la, lb in ((1, 1), (1, 2), (2, 1), (2, 2)):
        for block, (agent, pool_a, pool_b, last, theme, other, goal, deadline) in enumerate(BLOCKS):
            a, b = pool_a[la - 1], pool_b[lb - 1]
            for swap, (recipient, second) in enumerate(((a, b), (b, a))):
                nr, ns = (lb, la) if swap else (la, lb)
                for verb in ("send", "give"):
                    key = f"len_{block}_{la}{lb}_{swap}_{verb}"
                    frames = ((agent, verb, theme, recipient), (second, "take", other, last))
                    source = cross._source_v3("participle_second", goal, deadline,
                                              cross._clause(*frames[0]), "", frames[1])
                    case = cross.RescueCase(key, "first_object_lengths", source, frames, deadline)
                    row, = cross.candidate_rows((case,))
                    rows.append(dict(row, block=block, swapped=bool(swap), cell=f"{nr}/{ns}",
                                     recipient_tokens=nr, agent2_tokens=ns))
    return rows


def check_tokens(cases, tokenizer_json, expected_hash):
    from tokenizers import Tokenizer

    if cross.sha(tokenizer_json.read_bytes()) != expected_hash:
        raise ValueError("different tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    roster = {name: tokenizer.encode(" " + name, add_special_tokens=False).ids for name in cross.NAMES}
    for case in cases:
        task = cross.task_from(case)
        prompt = task.reset(0)
        encoded = tokenizer.encode(prompt, add_special_tokens=False)
        # The header also lists the names. Only count the two SOURCE occurrences.
        offset = prompt.index(case["source"])
        for name, count in ((task.case.frames[0][3], case["recipient_tokens"]),
                            (task.case.frames[1][0], case["agent2_tokens"])):
            start = offset + case["source"].index(" " + name)
            stop = start + 1 + len(name)
            ids = [token for token, (l, r) in zip(encoded.ids, encoded.offsets, strict=True)
                   if l < stop and start < r]
            if len(ids) != count or ids != roster[name] or tokenizer.decode(ids) != " " + name:
                raise ValueError(f"{case['case_id']}: unexpected SOURCE tokenization for {name}: {ids}")
    return roster


def manifest(tokenizer_json):
    plan = cross.manifest()
    previous = PREVIOUS.read_bytes()
    if cross.sha(previous) != "c47d5918056c46e1d441044cf0170975564e09b475443bc66a75e2cf328a6627":
        raise ValueError("different prior study")
    history = []
    plan["prior_manifest_hashes"][PREVIOUS.parent.name] = cross.sha(previous)
    for folder, digest in plan["prior_manifest_hashes"].items():
        data = (ROOT / "results" / folder / "manifest.json").read_bytes()
        if cross.sha(data) != digest:
            raise ValueError("history changed")
        spec = json.loads(data)
        history.extend(spec.get("cases", spec.get("candidates", [])))
    cases = cohort()
    counts = cross.overlap_check(cases, history)
    roster = check_tokens(cases, tokenizer_json, plan["checkpoint_sha256"]["tokenizer.json"])
    for path in (Path(__file__).resolve(), Path(prior.__file__).resolve()):
        plan["code_sha256"][path.relative_to(ROOT).as_posix()] = cross.sha(path.read_bytes())
    return dict(plan, scope=SCOPE, protocol_sha256=cross.sha(PROTOCOL.read_bytes()),
                cases=cases, prior_unique=counts, roster_ids=roster)


def record_length_choice(row, roster):
    """Called on observation, before the shared runner generates either suffix."""
    if "observation" not in row:
        return
    obs = row["observation"]
    split = (obs["signal"] in {"source_recipient", "other_roster_name"}
             and len(roster[obs["source_recipient"]]) > 1)
    if "split_recipient_only" not in row:
        if "b0" in row or "counterfactual" in row:
            raise ValueError("late length decision")
        row["split_recipient_only"] = split
    elif row["split_recipient_only"] is not split:
        raise ValueError("length decision changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run-manifest-sha256")
    args = parser.parse_args()
    output = args.output_dir
    plan = manifest(args.worker_model_path / "tokenizer.json")
    data = (json.dumps(plan, sort_keys=True, indent=2) + "\n").encode()
    frozen = output / "manifest.json"
    if args.prepare:
        output.mkdir(parents=True, exist_ok=False)
        frozen.write_bytes(data)
        print(cross.sha(data), len(plan["cases"]), plan["prior_unique"])
        return
    if args.run_manifest_sha256 != cross.sha(data) or frozen.read_bytes() != data:
        parser.error("matching frozen manifest required")
    started = time.monotonic()
    deadline = started + plan["run"]["wall_seconds"]
    cross.bench.Meter(None, deadline=deadline, disk_path=output,
                      disk_floor_gib=plan["disk_floor_gib"]).check_limits()
    report = {"status": "running", "scope": SCOPE, "manifest_sha256": cross.sha(data),
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "provider_calls": 0,
              "production_apply_allowed": False, "cases": [],
              "environment": {p: version(p) for p in ("torch", "transformers", "transformer-lens")}}
    receipt = output / "results.json"
    receipt.touch(exist_ok=False)

    def persist():
        row = report["cases"][-1] if report["cases"] else {}
        record_length_choice(row, plan["roster_ids"])
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        temp = output / "results.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(receipt)
        if row.get("status") != "running":
            print(report["elapsed_seconds"], report["status"], row.get("case_id"),
                  row.get("observation", {}).get("signal"), row.get("write_verified"), flush=True)

    persist()
    try:
        cross.run(args.worker_model_path, output, plan, report, persist, deadline)
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="error", error_type=type(exc).__name__,
                      error=str(exc).replace(str(args.worker_model_path), "<local-model>")[:350])
        if report["cases"] and report["cases"][-1]["status"] == "running":
            report["cases"][-1]["status"] = "error"
        raise
    finally:
        persist()


if __name__ == "__main__":
    main()
