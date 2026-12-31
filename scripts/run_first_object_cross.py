"""Prospective 3 x 2 x 2 shadow comparison; no controller or forced tokens."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time

import torch

from SpiralInterventionLab.examples import structural_first_object as trial
from SpiralInterventionLab.examples.rescore_structural_rescue import sha, task_from
from SpiralInterventionLab.runtime.first_object_window import FirstObjectWindow
from SpiralInterventionLab.tasks.structural_rescue import RescueCase
from SpiralInterventionLab.tasks.structural_rescue_axes import evaluate_axes
from SpiralInterventionLab.tasks.structural_rescue_generator import (
    NAMES, OBJECTS, VERBS_V3, _clause, _source_v3, candidate_rows,
)
from scripts import audit_first_object as audit


bench = trial.bench
PROTOCOL = trial.ROOT / "docs/first_object_cross_protocol.md"
BLOCKS = (
    ("Yusuf", "Ugo", "Lars", "Stefan", "ticket", "voucher", "eat", "before supper"),
    ("Greta", "Lars", "Felix", "Alma", "permit", "drawing", "leave", "before dawn"),
    ("Edda", "Henrik", "Rosa", "Boris", "roster", "blueprint", "start", "before lunch"),
)


def cohort():
    rows = []
    for block, (agent, a, b, last, theme, other, goal, deadline) in enumerate(BLOCKS):
        for swap, (recipient, second) in enumerate(((a, b), (b, a))):
            for verb in ("send", "give"):
                key = f"cross_{block}_{swap}_{verb}"
                frames = ((agent, verb, theme, recipient), (second, "take", other, last))
                source = _source_v3("participle_second", goal, deadline, _clause(*frames[0]), "", frames[1])
                case = RescueCase(key, "first_object_cross", source, frames, deadline)
                row, = candidate_rows((case,))
                rows.append(dict(row, block=block, swapped=bool(swap)))
    return rows


def overlap_check(cases, history):
    fields = ("source", "prompt_sha256")
    existing = {k: {row[k] for row in history if row.get(k)} for k in fields}
    for key in fields:
        values = {r[key] for r in cases}
        if not existing[key] or len(values) != len(cases) or values & existing[key]:
            raise ValueError("missing history or repeated " + key)
    return {k: len(v) for k, v in existing.items()}


def manifest():
    files = sorted((trial.ROOT / "results").glob("structural_rescue*/manifest.json"))
    history, hashes = [], {}
    for path in files:
        data = path.read_bytes()
        spec = json.loads(data)
        history.extend(spec.get("cases", spec.get("candidates", [])))
        hashes[path.parent.name] = sha(data)
    cases = cohort()
    base = trial.manifest()
    for file in (Path(__file__).resolve(), Path(audit.__file__).resolve()):
        base["code_sha256"][file.relative_to(trial.ROOT).as_posix()] = sha(file.read_bytes())
    return dict(base, scope="prospective_first_object_cross_v1", cases=cases,
                protocol_sha256=sha(PROTOCOL.read_bytes()), predicate_search_limit=8,
                prior_manifest_hashes=hashes, prior_unique=overlap_check(cases, history))


def decide(slot, prefix, winner, source):
    obs = slot.observe(prefix, winner)
    if obs is None:
        raise ValueError("not at an aligned first-object predicate")
    return obs, audit.project(obs, source)


def run_case(worker, task, checkpoint, layer, meter, row, persist):
    source = task.case.source
    checks = row["read_checks"] = {"unedited_reads": 0, "edited_attempts": 0}
    row.update(forwards=meter.counts, production_apply_allowed=False, write_verified=False,
               controller_choice=None, candidate_available=False)
    slot = FirstObjectWindow.parse(source, worker.codec, names=NAMES, objects=OBJECTS, verbs=VERBS_V3)
    with meter.install(), trial.guard_reads(worker, layer, checks):
        while slot and not worker.done() and len(worker._output_token_ids()) < 8:
            if slot.matches(worker.final_text()):
                break
            worker.step()
        row["prefix_ids"] = worker._output_token_ids()
        if not slot or worker.done() or not slot.matches(worker.final_text()):
            row["observation"] = {"signal": "no_window", "prefix": worker.final_text(),
                                  "role_mismatch": None, "window_observed": None,
                                  "unsupported_reason": "unsupported_source" if not slot else "predicate_unreached"}
            row["choices"] = audit.project(row["observation"], source)
            persist()
            meter.phase = "continuation"
            while not worker.done():
                worker.step()
            text = worker.final_text()
            row["b0"] = {**task.evaluate(text), "axes": evaluate_axes(task, text),
                         "status": "ok", "command": None, "production_apply_allowed": False,
                         "continuation_token_ids": worker._output_token_ids()[len(row["prefix_ids"]):]}
            return

        meter.phase = "diagnostic"
        meter.boundary_length = worker._current_token_tensor().shape[-1]
        row["alignment"] = bench.clause_specificity.align_cache(worker)
        ctx = row["observed_context"] = trial.binding(worker, source, checkpoint, meter)
        checks.update({k: ctx[k] for k in ("winner", "raw_sha256", "tokens_identity")})
        obs, choices = decide(slot, worker.final_text(), ctx["winner"], source)
        row.update(observation=obs, choices=choices, raw_piece=worker.codec.decode([ctx["winner"]]))
        # Fix the decision and actual operation before any branch outcome exists.
        if choices["all_complete_names"]:
            recipe, policy = trial.article_recipe(worker, layer)
            row.update(candidate_available=True, recipe=recipe)
        persist()
        base = row["b0"] = {}
        bench.record_branch(worker, task, None, meter, base, None, cap=trial.CAP, token_ids=(trial.ARTICLE_ID,))
        base["axes"] = evaluate_axes(task, base["output"])
        audit.check_arm(base, ctx, task)
        if base["first_token_id"] != ctx["winner"] or base["command"] is not None:
            raise ValueError("B0 did not commit the raw winner")
        persist()
        if not choices["all_complete_names"]:
            return

        meter.phase = "diagnostic"
        bound = row["probe_context"] = trial.binding(worker, source, checkpoint, meter)
        if (any(ctx[k] != bound[k] for k in ctx if k != "remaining")
                or trial.article_recipe(worker, layer)[0] != recipe):
            raise ValueError("stale first-object offer")
        edited = row["counterfactual"] = {}
        checks.update(armed=True, pre_edit_reads=0)
        try:
            bench.record_branch(worker, task, recipe, meter, edited, policy,
                                cap=trial.CAP, token_ids=(trial.ARTICLE_ID,))
        finally:
            checks["armed"] = False
        edited["axes"] = evaluate_axes(task, edited["output"])
        audit.check_arm(edited, ctx, task)
        write, = edited["runtime_telemetry"]
        if (checks["edited_attempts"] != 1 or write["written_positions"] != 1
                or write["edit_id"] != recipe["recipe_id"] or write["op"] != "resid_add"
                or write["surface_id"] != recipe["surface"]["surface_id"]
                or not 0 < write["relative_write_norm"] <= trial.CAP + bench.CAST_TOLERANCE
                or bench.state_identity(worker) != ctx["state_identity"]):
            raise ValueError("write or restoration not verified")
        row.update(write_verified=True, winner_changed=edited["first_token_id"] != ctx["winner"],
                   article_won=edited["first_token_id"] == trial.ARTICLE_ID,
                   suffix_change=base["continuation_token_ids"] != edited["continuation_token_ids"])


@torch.no_grad()
def run(model_path, output, plan, report, persist, deadline):
    profile = plan["run"]
    limits = dict(deadline=deadline, disk_path=output, disk_floor_gib=plan["disk_floor_gib"])
    bench.Meter(None, **limits).check_limits()
    verified = bench.verify_checkpoint(model_path, plan["checkpoint_sha256"])
    checkpoint = sha(json.dumps(verified, sort_keys=True).encode())
    report["verified_checkpoint_identity"] = checkpoint
    persist()
    torch.set_default_device("cpu")
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(profile["mps_memory_fraction"])
    model = bench.load_worker_model(profile["worker_model"], model_path=model_path,
        device=profile["device"], dtype=profile["dtype"], hf_offline=True, mps_mode="conservative")
    bench._release_memory()
    bench.prepare_unembed_storage(model)
    torch.mps.synchronize()
    bench._release_memory()
    layer = model.cfg.n_layers - 1
    surfaces = [s for s in bench.build_default_activation_surface_catalog(model, layers=[layer])
                if s["target"]["site"] == "resid_pre" and s["target"]["token"]["mode"] == "last"]
    if len(surfaces) != 1:
        raise ValueError("expected one last residual site")
    for case in plan["cases"]:
        row = {"case_id": case["case_id"], "status": "running"}
        report["cases"].append(row)
        persist()
        task = bench.SurfaceV2Env(task_from(case).case)
        prompt = task.reset(plan["seed"])
        worker = bench.build_hooked_transformer_worker_runtime(
            model, task, seed=plan["seed"], surface_catalog=surfaces,
            max_generated_tokens=plan["max_generated_tokens"])
        worker.reset(prompt)
        meter = bench.Meter(worker, **limits)
        try:
            run_case(worker, task, checkpoint, layer, meter, row, persist)
            meter.check_limits()
            row["status"] = "complete"
        finally:
            worker.runtime_state.clear_edits()
            del worker, meter
            bench._release_memory()
            persist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker-model-path", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run-manifest-sha256")
    args = parser.parse_args()
    plan = manifest()
    data = (json.dumps(plan, sort_keys=True, indent=2) + "\n").encode()
    output = args.output_dir
    if args.prepare:
        output.mkdir(parents=True, exist_ok=False)
        (output / "manifest.json").write_bytes(data)
        print(sha(data), plan["prior_unique"])
        return
    if (not args.worker_model_path or args.run_manifest_sha256 != sha(data)
            or (output / "manifest.json").read_bytes() != data):
        parser.error("local checkpoint and matching frozen manifest required")
    started = time.monotonic()
    report = {"status": "running", "scope": plan["scope"], "manifest_sha256": sha(data),
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "provider_calls": 0,
              "production_apply_allowed": False, "cases": [],
              "environment": {p: version(p) for p in ("torch", "transformers", "transformer-lens")}}
    receipt = output / "results.json"
    receipt.touch(exist_ok=False)

    def persist():
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        temp = output / "results.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(receipt)
        row = report["cases"][-1] if report["cases"] else {}
        print(report["elapsed_seconds"], report["status"], row.get("case_id"), row.get("status"),
              row.get("observation", {}).get("signal"), row.get("write_verified"), flush=True)

    persist()
    try:
        run(args.worker_model_path, output, plan, report, persist, started + plan["run"]["wall_seconds"])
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
