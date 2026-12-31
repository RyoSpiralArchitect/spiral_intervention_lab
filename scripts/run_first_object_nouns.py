"""Freeze and run matched second-item triplets with the first-object worker."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import time

from scripts import run_first_object_cross as cross
from scripts import run_first_object_lengths as lengths


ROOT = lengths.ROOT
PROTOCOL = ROOT / "docs/first_object_nouns_protocol.md"
PARENT = ROOT / "results/first_object_lengths_20261216"
PARENT_SHA = "f6c47709d6748f81f01976a58b901db478301152a98649ec876512ee5b092bdc"
ANCHOR_SHA = "08ff62ae68cfb17f7dd97765f68bc1a86f05560e10251e8e2aeddbd7ba065211"
SCOPE = "prospective_first_object_nouns_v1"
NOUNS = ("badge", "voucher", "permit")


def cohort():
    cases = []
    contexts = [r for r in lengths.cohort() if r["cell"] == "1/1"]
    if len(contexts) != 8:
        raise ValueError("changed 1/1 cohort")
    for i, context in enumerate(contexts):
        first, (agent, action, item, recipient) = context["frames_evaluation_only"]
        shift = i % len(NOUNS)
        for noun in NOUNS[shift:] + NOUNS[:shift]:
            key = f"noun_{context['block']}_{int(context['swapped'])}_{first[1]}_{noun}"
            frames = (first, (agent, action, noun, recipient))
            source = context["source"].replace(f" taking the {item} to ", f" taking the {noun} to ")
            case = cross.RescueCase(key, "first_object_nouns", source, frames, context["deadline"])
            row, = cross.candidate_rows((case,))
            if (row["prompt_sha256"] == context["prompt_sha256"]) != (noun == item):
                raise ValueError("anchor identity changed")
            cases.append(dict(row, block=context["block"], swapped=context["swapped"],
                              context_id=context["case_id"], second_noun=noun, anchor=noun == item,
                              recipient_tokens=1, agent2_tokens=1))
    return cases


def check_triplets(cases, tokenizer):
    masked, ids = {}, {}
    for noun in NOUNS:
        token, = tokenizer.encode(" " + noun, add_special_tokens=False).ids
        ids[noun] = token
    if len(set(ids.values())) != len(NOUNS):
        raise ValueError("indistinguishable nouns")
    positions = {}
    for case in cases:
        key, noun = case["context_id"], case["second_noun"]
        prompt = cross.task_from(case).reset(0)
        encoded = tokenizer.encode(prompt, add_special_tokens=False)
        tokens = list(encoded.ids)
        header, source = [i for i, t in enumerate(tokens) if t == ids[noun]]
        if not encoded.offsets[header][0] < prompt.index(case["source"]) < encoded.offsets[source][0]:
            raise ValueError("expected noun once in header and once in SOURCE")
        tokens[header] = tokens[source] = -1
        if masked.setdefault(key, tokens) != tokens:
            raise ValueError(f"{key}: input changed outside the second item")
        positions[key] = [header, source]
    return {"noun_ids": ids, "prompt_positions_no_bos": positions}


def serialize(plan):
    return (json.dumps(plan, sort_keys=True, indent=2) + "\n").encode()


def manifest(tokenizer_json):
    from tokenizers import Tokenizer

    plan = lengths.manifest(tokenizer_json)
    if (cross.sha(serialize(plan)) != PARENT_SHA or (PARENT / "manifest.json").read_bytes() != serialize(plan)
            or cross.sha((PARENT / "results.json").read_bytes()) != ANCHOR_SHA):
        raise ValueError("length study changed")
    cases = cohort()
    plan["prior_manifest_hashes"][PARENT.name] = PARENT_SHA
    history = []
    for folder in plan["prior_manifest_hashes"]:
        spec = json.loads((ROOT / "results" / folder / "manifest.json").read_bytes())
        history.extend(spec.get("cases", spec.get("candidates", [])))
    counts = cross.overlap_check([r for r in cases if not r["anchor"]], history)
    lengths.check_tokens(cases, tokenizer_json, plan["checkpoint_sha256"]["tokenizer.json"])
    tokens = check_triplets(cases, Tokenizer.from_file(str(tokenizer_json)))
    path = Path(__file__).resolve()
    plan["code_sha256"][path.relative_to(ROOT).as_posix()] = cross.sha(path.read_bytes())
    return dict(plan, scope=SCOPE, protocol_sha256=cross.sha(PROTOCOL.read_bytes()),
                cases=cases, prior_unique=counts, anchor_results_sha256=ANCHOR_SHA,
                input_check=tokens, preflight_free_gib=20)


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
    data = serialize(plan)
    frozen = output / "manifest.json"
    if args.prepare:
        output.mkdir(parents=True, exist_ok=False)
        frozen.write_bytes(data)
        print(cross.sha(data), len(plan["cases"]), plan["prior_unique"], plan["input_check"])
        return
    if args.run_manifest_sha256 != cross.sha(data) or frozen.read_bytes() != data:
        parser.error("matching frozen manifest required")
    free = shutil.disk_usage(output).free / 2**30
    if free < plan["preflight_free_gib"]:
        parser.error(f"only {free:.2f} GiB free")
    started = time.monotonic()
    report = {"status": "running", "scope": SCOPE, "manifest_sha256": cross.sha(data),
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "provider_calls": 0,
              "production_apply_allowed": False, "cases": [], "initial_free_gib": round(free, 3),
              "environment": {p: version(p) for p in ("torch", "transformers", "transformer-lens")}}
    receipt = output / "results.json"
    receipt.touch(exist_ok=False)

    def persist():
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        temp = output / "results.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(receipt)
        row = report["cases"][-1] if report["cases"] else {}
        if row.get("status") != "running":
            print(report["elapsed_seconds"], report["status"], row.get("case_id"),
                  row.get("observation", {}).get("signal"), row.get("write_verified"), flush=True)

    persist()
    try:
        cross.run(args.worker_model_path, output, plan, report, persist, started + plan["run"]["wall_seconds"])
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
