"""Offline resource diagnostic for the interrupted structure_002 B1 branch.

One greedy prefix, B0, stored-hint B1 and a single full-cache reference
forward. Never contact a provider or update a historical score.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import torch

from SpiralInterventionLab.examples import structural_rescue_benchmark_v2 as bench
from SpiralInterventionLab.examples.rescore_structural_rescue import task_from

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = ROOT / "results/structural_rescue_matched_v1_20261213_attempt2"
RECEIPT = "901726ecbb58f049517fd315981e02c1251ca603f0914e2e15764f06f7b9f5b0"
# Reconstructed from the verified prefix and archived hint format, not an
# observed hash from the interrupted run. See the offline replay report.
HINTED_PREFIX = {"shape": [1, 139], "dtype": "torch.int64",
                 "sha256": "f9013bfbafd108361cd26410cbd1e03d4fa7dde756441bfc90ae5538df25e600"}
WALL_SECONDS = 900


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hinted_input(stage, tokens, identities):
    if stage in ("b1", "reference") and stage not in identities:
        identities[stage] = bench.tensor_identity(tokens)
        if identities[stage] != HINTED_PREFIX:
            raise ValueError(f"{stage}: different hinted prefix")


def source_study():
    if sha(ORIGIN / "results.json") != RECEIPT:
        raise ValueError("source receipt changed")
    receipt = json.loads((ORIGIN / "results.json").read_bytes())
    if sha(ORIGIN / "manifest.json") != receipt["manifest_sha256"]:
        raise ValueError("source manifest changed")
    spec = json.loads((ORIGIN / "manifest.json").read_bytes())
    if spec["forward_caps"] != bench.Meter.FORWARD_CAPS:
        raise ValueError("forward caps changed")
    return spec, receipt


def inputs():
    spec, receipt = source_study()
    row = receipt["cases"][2]
    case = spec["cases"][2]
    b1 = row["policies"]["b1"]
    if (case["case_id"] != row["case_id"] or row["case_id"] != "structure_002"
            or "MPS backend out of memory" not in b1["error"]
            or b1["selection"]["status"] != "selected" or not b1["prompt_hint"]):
        raise ValueError("expected the frozen interrupted B1 branch")
    return spec, row, bench.SurfaceV2Env(task_from(case).case)


def load_model(path, profile):
    torch.set_default_device("cpu")
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(profile["mps_memory_fraction"])
    model = bench.load_worker_model(profile["worker_model"], model_path=path,
        device=profile["device"], dtype=profile["dtype"], hf_offline=True, mps_mode="conservative")
    bench._release_memory()
    bench.prepare_unembed_storage(model)
    torch.mps.synchronize()
    bench._release_memory()
    return model


def build_worker(model, task):
    layers = [model.cfg.n_layers // 2, model.cfg.n_layers - 1]
    surfaces = [s for s in bench.build_default_activation_surface_catalog(model, layers=layers)
                if s["target"]["site"] == "resid_pre" and s["target"]["token"]["mode"] == "last"]
    prompt = task.reset(0)
    worker = bench.build_hooked_transformer_worker_runtime(model, task, seed=0, surface_catalog=surfaces,
        clause_structure_diagnostics=True, clause_structure_operator_diagnostics=True,
        max_diagnostic_calls_per_run=12)
    worker.reset(prompt)
    return worker


def align_boundary(worker, meter, row, record):
    while not worker.done() and len(worker._output_token_ids()) < 32:
        worker.step()
        if bench.matched.BOUNDARY.search(worker.final_text()):
            break
    prefix = bench.tensor_identity(worker._current_token_tensor())
    # Keep the observed identity even when validation or the diagnostic fails.
    record["prefix"] = prefix
    if prefix != row["tokens_identity"] or worker.final_text() != row["prefix"]:
        raise ValueError("different prefix")
    meter.boundary_length = prefix["shape"][-1]
    bench.clause_specificity.align_cache(worker)
    observation = worker.request_controller_diagnostics(bench.clause_structure.offer(worker)["request"])[0]
    if observation["status"] != "ok":
        raise ValueError("diagnostic unavailable")


def run(args, report, persist, deadline):
    spec, row, task = inputs()
    meter = bench.Meter(None, deadline=deadline, disk_path=args.output_dir,
                        disk_floor_gib=spec["disk_floor_gib"])
    meter.check_limits()
    report["checkpoint_sha256_verified"] = bench.verify_checkpoint(
        args.worker_model_path, spec["checkpoint_sha256"])
    worker = build_worker(load_model(args.worker_model_path, spec["run"]), task)
    meter.worker = worker
    runtime = worker.runtime_state
    original = runtime.run_with_cache
    stage = "setup"

    def sample(tokens, **kwargs):
        check_hinted_input(stage, tokens, report["hinted_inputs"])
        result = original(tokens, **kwargs)
        torch.mps.synchronize()
        report["samples"].append({"stage": stage, "tokens": tokens.shape[-1],
            "transient": kwargs.get("transient_logits", False),
            "allocated_bytes": torch.mps.current_allocated_memory(),
            "driver_bytes": torch.mps.driver_allocated_memory(),
            "cache_elements": sum(t.numel() for _, t in result[1].items())})
        return result

    runtime.run_with_cache = sample
    try:
        with meter.install():
            align_boundary(worker, meter, row, report)
            report["forwards"][stage] = deepcopy(meter.counts)
            before = bench.state_identity(worker)
            persist()
            for stage in ("b0", "b1", "reference"):
                meter.reset("diagnostic")
                hint = "" if stage == "b0" else row["policies"]["b1"]["prompt_hint"]
                with bench.matched.hint_context(worker, meter, hint):
                    if stage == "reference":
                        meter.phase = "branch"
                        meter.capture_edited = False
                        sim = worker._simulate_decode(max_new_tokens=1, top_k=6, score_candidate_text=False,
                                                      score_observer_check=False, transient_logits=False)
                        if sim is None or meter.raw_first is None:
                            raise RuntimeError(worker._last_simulate_decode_error)
                        digest = bench.tensor_identity(meter.raw_first)["sha256"]
                        report["reference_logits_sha256"] = digest
                        if report["b1"]["baseline_logits_sha256"] != [digest, digest]:
                            raise ValueError("B1 reference logits mismatch")
                    else:
                        outcome, _ = bench.branch(worker, task, None, meter, None)
                        report[stage] = {key: outcome[key] for key in (
                            "output", "first_token_id", "baseline_logits_sha256", "state_restored")}
                        if stage == "b0" and any(report[stage][k] != row["policies"]["b0"][k]
                                                 for k in report[stage]):
                            raise ValueError("B0 differs from recorded baseline")
                if before != bench.state_identity(worker) or worker._collect_active_edits():
                    raise RuntimeError("failed to restore original prefix")
                report["restored"].append(stage)
                report["forwards"][stage] = deepcopy(meter.counts)
                persist()
    finally:
        report["forwards"][stage] = deepcopy(meter.counts)
        del runtime.run_with_cache
        runtime.clear_edits()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"status": "running", "scope": "offline_memory_diagnostic_not_efficacy",
              "case_id": "structure_002", "source_sha256": RECEIPT, "provider_calls": 0,
              "torch": str(torch.__version__), "wall_seconds": WALL_SECONDS,
              "samples": [], "forwards": {}, "restored": [], "hinted_inputs": {},
              "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (
                  Path(__file__).resolve(), Path(bench.__file__).resolve(),
                  ROOT / "SpiralInterventionLab/runtime/worker.py",
                  ROOT / "SpiralInterventionLab/runtime/tlens_runtime.py")}}

    def persist():
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        temp = args.output_dir / "results.tmp"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(args.output_dir / "results.json")
        print(report["status"], report["elapsed_seconds"], report["restored"], flush=True)

    persist()
    try:
        run(args, report, persist, started + WALL_SECONDS)
        report["status"] = "complete"
    except Exception as exc:
        report.update(status="error", error_type=type(exc).__name__, error=str(exc)[:350])
        raise
    finally:
        persist()


if __name__ == "__main__":
    main()
