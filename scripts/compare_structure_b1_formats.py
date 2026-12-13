"""Paired, offline B1 presentation diagnostic. Never send advice to a provider."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import time

import torch

from SpiralInterventionLab.examples import structural_rescue_benchmark_v2 as bench
from SpiralInterventionLab.examples.rescore_structural_rescue import task_from
from scripts import replay_structure_b1_cache as replay

REFERENCE = replay.ROOT / "results/structure_b1_cache_replay_20261213/results.json"
REFERENCE_SHA = "08ce46850cdd8a0b2b22eb59277414e6ca7fec46732495731cc0d90a16e1641c"
FORMATS = {
    "b0": "",
    "original": "\n[Writing advice: {hint}]\n",
    "label": "\nWriting advice: {hint}\n",
    "brackets": "\n[{hint}]\n",
    "plain": "\n{hint}\n",
    "space": "\n[Writing advice: {hint}] ",
    "answer_tag": "\nWriting advice: {hint}\nAnswer:",
}
CONTROL_FIELDS = ("output", "baseline_logits_sha256", "first_token_id")


def build_plan(model_path):
    from tokenizers import Tokenizer

    spec, receipt = replay.source_study()
    if replay.sha(REFERENCE) != REFERENCE_SHA:
        raise ValueError("offline replay receipt changed")
    prior = json.loads(REFERENCE.read_bytes())
    if prior["source_sha256"] != replay.RECEIPT or prior["status"] != "complete":
        raise ValueError("unbound offline replay")
    path = model_path / "tokenizer.json"
    if replay.sha(path) != spec["checkpoint_sha256"][path.name]:
        raise ValueError("different tokenizer")
    tokenizer = Tokenizer.from_file(str(path))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    cases, excluded = [], []
    for row in receipt["cases"]:
        case_id = row["case_id"]
        b0, b1 = (row["policies"][key] for key in ("b0", "b1"))
        hint = b1["prompt_hint"]
        if b1["selection"]["status"] != "selected" or not hint:
            excluded.append({"case_id": case_id, "reason": "no_validated_hint"})
            continue
        case = next(c for c in spec["cases"] if c["case_id"] == case_id)
        prefix_ids = encode(task_from(case).reset(0)) + encode(row["prefix"])
        inputs = {}
        for name, template in FORMATS.items():
            ids = prefix_ids + encode(template.format(hint=hint))
            inputs[name] = bench.tensor_identity(torch.tensor([ids], dtype=torch.long, device="cpu"))
        interrupted = b1["status"] != "ok"
        original = prior["b1"] if interrupted else b1
        original_input = replay.HINTED_PREFIX if interrupted else b1["readout"]["prefix_identity"]
        if (inputs["b0"] != row["tokens_identity"] or inputs["original"] != original_input
                or (interrupted and prior["case_id"] != case_id)):
            raise ValueError("cannot reconstruct archived inputs")
        if any(inputs[k]["shape"] != original_input["shape"] for k in ("space", "answer_tag")):
            raise ValueError("length-matched contrasts no longer matched")
        cases.append({"case_id": case_id, "prompt_sha256": case["prompt_sha256"],
                      "hint": hint, "prefix": row["prefix"], "inputs": inputs,
                      "original_reference": "offline_replay" if interrupted else "live",
                      "controls": {k: {f: arm[f] for f in CONTROL_FIELDS}
                                   for k, arm in (("b0", b0), ("original", original))}})
    if [c["case_id"] for c in cases] != ["structure_000", "structure_002"]:
        raise ValueError("unexpected hint cohort")
    pkg = replay.ROOT / "SpiralInterventionLab"
    paths = [p for p in pkg.rglob("*.py") if "tests" not in p.relative_to(pkg).parts]
    paths.extend([Path(__file__).resolve(), Path(replay.__file__).resolve()])
    return {
        "scope": "offline_presentation_only_not_a_live_study_completion",
        "source_sha256": replay.RECEIPT, "replay_sha256": REFERENCE_SHA,
        "source_manifest_sha256": receipt["manifest_sha256"],
        "implementation_sha256": {str(p.relative_to(replay.ROOT)): replay.sha(p) for p in paths},
        "cases": cases, "excluded": excluded,
        "unstarted": len(spec["cases"]) - len(receipt["cases"]),
        "order": list(FORMATS), "templates": FORMATS,
        "primary": "surface_v2_joint_success_by_case; compare original/label/brackets/plain",
        "secondary": "same_token_count_as_original: space and answer_tag",
        "diagnostics": "suffix only: format marker, any hint 4-gram, first 4 prefix words",
        "prediction": "removing label/brackets may reduce format echoes without restoring success",
        "failure_rule": "stop on first mismatch or error; no retries, no dropping cases",
        "provider_calls": 0, "edits": 0, "seed": 0, "greedy": True,
        "max_generated_tokens": spec["max_generated_tokens"], "wall_seconds": replay.WALL_SECONDS,
        "disk_floor_gib": spec["disk_floor_gib"], "forward_caps": spec["forward_caps"],
        "worker": {k: spec["run"][k] for k in ("worker_model", "device", "dtype", "mps_memory_fraction")},
        "checkpoint_sha256": spec["checkpoint_sha256"],
    }


def diagnostics(prefix, hint, output):
    if not output.startswith(prefix):
        raise ValueError("generated prefix changed")
    suffix = output[len(prefix):]

    def grams(text):
        words = re.findall(r"[a-z]+", text.casefold())
        return [tuple(words[i:i+4]) for i in range(len(words)-3)]

    generated, opening = set(grams(suffix)), grams(prefix)[:1]
    return {"suffix": suffix,
            "format_echo": bool(re.search(r"\[|\b(?:writing\s+advice|answer)\s*:", suffix, re.I)),
            "hint_copy": bool(generated.intersection(grams(hint))),
            "prefix_restart": bool(generated.intersection(opening))}


def run_arm(worker, meter, task, case, name, record):
    before = bench.state_identity(worker)
    length, packet = meter.boundary_length, worker._last_packet
    expected = case["inputs"][name]
    text = FORMATS[name].format(hint=case["hint"])
    meter.reset("diagnostic")
    record.update(status="running", forwards=meter.counts)
    with bench.matched.presentation_context(worker, meter, text):
        record["input"] = bench.tensor_identity(worker._current_token_tensor())
        if record["input"] != expected or worker.final_text() != case["prefix"]:
            raise ValueError("unexpected input before decode")
        outcome, raw = bench.branch(worker, task, None, meter, None)
    if (before != bench.state_identity(worker) or worker._collect_active_edits()
            or meter.boundary_length != length or worker._last_packet is not packet
            or not outcome["state_restored"]):
        raise RuntimeError("failed to restore unhinted boundary")
    if outcome["readout"]["prefix_identity"] != expected or outcome["command"] is not None:
        raise ValueError("unexpected metered input or intervention")
    record.update({k: outcome[k] for k in (*CONTROL_FIELDS, "joint_success", "role_status",
                  "constraint_violations", "missing", "forbidden", "evaluator", "state_restored")})
    record.update(diagnostics(case["prefix"], case["hint"], record["output"]))
    record["added_tokens"] = expected["shape"][-1] - length
    if outcome["baseline_logits_sha256"] != [bench.tensor_identity(raw)["sha256"]] * 2:
        raise ValueError("repeat logits mismatch")
    if name in case["controls"] and any(record[k] != v for k, v in case["controls"][name].items()):
        raise ValueError(f"{name} differs from archived reference")
    record["status"] = "ok"


def run_case(model, case, row, task, meter, result, persist):
    worker = replay.build_worker(model, task)
    meter.worker = worker
    current = result["setup"] = {"status": "running", "forwards": meter.counts}
    try:
        with meter.install():
            current["prefix"] = replay.align_boundary(worker, meter, row)
            current["status"] = "ok"
            persist()
            for name in FORMATS:
                current = result["arms"][name] = {}
                run_arm(worker, meter, task, case, name, current)
                persist()
                print(case["case_id"], name, current["status"], flush=True)
    except Exception:
        current["status"] = "error"
        raise
    finally:
        worker.runtime_state.clear_edits()
        worker.runtime_state.last_cache = None
        meter.worker = None


def summarize(rows):
    fields = ("joint_success", "format_echo", "hint_copy", "prefix_restart")
    summary = {}
    for name in FORMATS:
        arms = [r["arms"][name] for r in rows]
        if not all(arm["status"] == "ok" for arm in arms):
            raise ValueError("incomplete arm")
        summary[name] = {f: sum(arm[f] for arm in arms) for f in fields}
    return summary


@torch.no_grad()
def execute(plan, digest, output, model_path):
    started = time.monotonic()
    target = output / "results.json"
    report = {"status": "running", "manifest_sha256": digest, "provider_calls": 0, "cases": []}

    def persist():
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(target)

    with target.open("x") as f:
        json.dump(report, f)
    try:
        spec, receipt = replay.source_study()
        meter = bench.Meter(None, deadline=started + plan["wall_seconds"], disk_path=output,
                            disk_floor_gib=plan["disk_floor_gib"])
        meter.check_limits()
        report["versions"] = {key: version(key) for key in ("torch", "transformer-lens", "transformers", "tokenizers")}
        report["checkpoint_sha256_verified"] = bench.verify_checkpoint(model_path, plan["checkpoint_sha256"])
        model = replay.load_model(model_path, plan["worker"])
        for case in plan["cases"]:
            case_id = case["case_id"]
            row = next(r for r in receipt["cases"] if r["case_id"] == case_id)
            source = next(c for c in spec["cases"] if c["case_id"] == case_id)
            task = bench.SurfaceV2Env(task_from(source).case)
            result = {"case_id": case_id, "arms": {}}
            report["cases"].append(result)
            meter.reset("setup")
            run_case(model, case, row, task, meter, result, persist)
            bench._release_memory()
        report["summary"] = summarize(report["cases"])
        report["status"] = "complete"
    except Exception as exc:
        report.update(status="error", error_type=type(exc).__name__, error=str(exc)[:300])
        raise
    finally:
        persist()
        print(report["status"], report["elapsed_seconds"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args(argv)
    if not all(os.getenv(k) == "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        parser.error("set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1")
    plan = build_plan(args.worker_model_path)
    data = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(data).hexdigest()
    path = args.output_dir / "manifest.json"
    if args.prepare:
        path.parent.mkdir(parents=True, exist_ok=False)
        path.write_bytes(data)
        print(digest)
        return
    if digest != args.manifest_sha256 or path.read_bytes() != data:
        raise ValueError("frozen manifest required; mismatch")
    execute(plan, digest, args.output_dir, args.worker_model_path)


if __name__ == "__main__":
    main()
