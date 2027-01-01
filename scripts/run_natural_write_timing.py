"""Spend one article write early or late on fresh, unforced greedy paths."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import time

import torch

from scripts import run_first_object_nouns as nouns


ROOT, cross = nouns.ROOT, nouns.cross
trial, bench = cross.trial, cross.bench
PROTOCOL = ROOT / "docs/natural_write_timing_protocol.md"
SCOPE = "natural_write_timing_v1"
TIMINGS = ("early", "late")
TAKING = 4737
SEARCH_LIMIT = 40
BLOCKS = (
    ("Yusuf", "Boris", "Felix", "Stefan", "ticket", "eat", "before supper"),
    ("Wanda", "Jonas", "Lars", "Alma", "letter", "leave", "before dawn"),
)


def cohort():
    rows = []
    for block, (agent, a, b, last, theme, goal, deadline) in enumerate(BLOCKS):
        for swap, (recipient, second) in enumerate(((a, b), (b, a))):
            for verb in ("send", "give"):
                context = f"timing_{block}_{swap}_{verb}"
                shift = len(rows) // 3 % 3
                for noun in nouns.NOUNS[shift:] + nouns.NOUNS[:shift]:
                    frames = ((agent, verb, theme, recipient), (second, "take", noun, last))
                    source = cross._source_v3("participle_second", goal, deadline,
                                              cross._clause(*frames[0]), "", frames[1])
                    case = cross.RescueCase(f"{context}_{noun}", "natural_write_timing", source,
                                            frames, deadline)
                    row, = cross.candidate_rows((case,))
                    parity = block + swap + (verb == "give") + nouns.NOUNS.index(noun)
                    order = TIMINGS[::-1] if parity % 2 else TIMINGS
                    rows.append(dict(row, context_id=context, block=block, swapped=bool(swap),
                                     recipient_tokens=1, agent2_tokens=1, second_noun=noun,
                                     purpose=goal, timing_order=list(order)))
    return rows


def prior_inputs(cases):
    results = ROOT / "results"
    history, hashes = [], {}
    for path in sorted(results.rglob("manifest.json")):
        key = path.parent.relative_to(results).as_posix()
        if not key.startswith(("structural_", "structure_b1_", "first_object_", "taking_window_")):
            continue
        data = path.read_bytes()
        hashes[key] = cross.sha(data)
        spec = json.loads(data)
        for field in ("cases", "candidates"):
            history.extend(r for r in spec.get(field, []) if isinstance(r, dict))
    for name in ("first_object_nouns_20261216", "taking_window_20261216"):
        if name not in hashes:
            raise ValueError(f"missing prior study: {name}")
    return hashes, cross.overlap_check(cases, history)


def manifest(tokenizer_json):
    from tokenizers import Tokenizer

    plan = trial.manifest()
    caps = plan.pop("forward_caps_shared_per_case")
    if caps["setup"] != SEARCH_LIMIT or plan.pop("observer") != "first_object_v1":
        raise ValueError("observer or setup budget changed")
    cases = cohort()
    history, counts = prior_inputs(cases)
    roster = nouns.lengths.check_tokens(cases, tokenizer_json, plan["checkpoint_sha256"]["tokenizer.json"])
    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    for piece, token in ((" taking", TAKING), (trial.ARTICLE, trial.ARTICLE_ID)):
        if tokenizer.encode(piece, add_special_tokens=False).ids != [token]:
            raise ValueError(f"unexpected token for {piece!r}")
    for path in (Path(__file__).resolve(), ROOT / "scripts/audit_natural_write_timing.py",
                 ROOT / "scripts/audit_first_object_nouns.py", ROOT / "scripts/audit_first_object_lengths.py",
                 *(Path(m.__file__).resolve() for m in (cross, cross.audit, nouns, nouns.lengths,
                                                       nouns.lengths.prior))):
        plan["code_sha256"][path.relative_to(ROOT).as_posix()] = cross.sha(path.read_bytes())
    return dict(plan, scope=SCOPE, protocol_sha256=cross.sha(PROTOCOL.read_bytes()),
                cases=cases, prior_manifest_hashes=history, prior_unique=counts, roster_ids=roster,
                input_check=nouns.check_triplets(cases, tokenizer), preflight_free_gib=20,
                forward_caps_per_timing=caps, search_limit=SEARCH_LIMIT, max_writes_per_timing=1,
                windows={"early": "first_object_v1", "late": {"last_token_id": TAKING}},
                missing_window="unedited", primary="joint_success_late_minus_early_all_inputs")


def locate(worker, task, timing):
    """Consume only the worker's own greedy output; never inspect a future suffix."""
    if timing not in TIMINGS or worker._output_token_ids() or worker._steps or worker._collect_active_edits():
        raise ValueError("unknown timing or non-fresh worker")
    if timing == "early":
        slot = cross.FirstObjectWindow.parse(task.case.source, worker.codec, names=cross.NAMES,
                                             objects=cross.OBJECTS, verbs=cross.VERBS_V3)
        if slot is None:
            raise ValueError("unsupported first predicate")
    while not worker.done() and worker._steps < SEARCH_LIMIT:
        worker.step()
        if worker.done():
            return "stopped"
        if timing == "early" and slot.matches(worker.final_text()):
            return "reached"
        if timing == "late" and worker._output_token_ids()[-1] == TAKING:
            return "reached"
    return "stopped" if worker.done() else "search_limit"


def unedited(row):
    return row["prefix_ids"] + row["b0"]["continuation_token_ids"], row["b0"]["output"]


def check_pair(paths):
    if set(paths) != set(TIMINGS) or unedited(paths["early"]) != unedited(paths["late"]):
        raise ValueError("unmatched natural baselines")


def check_one_step(base, edited):
    if (base["first_token_id"] == edited["first_token_id"]
            and base["continuation_token_ids"] != edited["continuation_token_ids"]):
        raise ValueError("greedy suffix changed despite unchanged one-step winner")


def run_path(worker, task, timing, checkpoint, layer, meter, row, persist):
    checks = {"unedited_reads": 0, "edited_attempts": 0}
    row.update(timing=timing, read_checks=checks, forwards=meter.counts,
               production_apply_allowed=False, write_verified=False, controller_choice=None)
    with meter.install(), trial.guard_reads(worker, layer, checks):
        row["window"] = locate(worker, task, timing)
        prefix = row["prefix_ids"] = worker._output_token_ids()
        row["prefix"] = worker.final_text()
        if row["window"] != "reached":
            persist()
            meter.phase = "continuation"
            while not worker.done():
                worker.step()
            text = worker.final_text()
            row["b0"] = {**task.evaluate(text), "axes": cross.evaluate_axes(task, text),
                         "status": "ok", "command": None, "production_apply_allowed": False,
                         "runtime_telemetry": [], "continuation_token_ids": worker._output_token_ids()[len(prefix):]}
            return

        def bind():
            return dict(trial.binding(worker, task.case.source, checkpoint, meter), rule=timing)

        meter.phase = "diagnostic"
        meter.boundary_length = worker._current_token_tensor().shape[-1]
        row["alignment"] = bench.clause_specificity.align_cache(worker)
        ctx = row["observed_context"] = bind()
        checks.update({k: ctx[k] for k in ("winner", "raw_sha256", "tokens_identity")})
        recipe, policy = trial.article_recipe(worker, layer)
        row["recipe"] = recipe
        persist()

        def branch(key, edit, policy_override):
            arm = row[key] = {}
            raw = bench.record_branch(worker, task, edit, meter, arm, policy_override,
                                      cap=trial.CAP, token_ids=(trial.ARTICLE_ID,))
            arm["axes"] = cross.evaluate_axes(task, arm["output"])
            cross.audit.check_arm(arm, ctx, task)
            winner, arm["raw_sha256"] = trial.winner_digest(raw)
            if winner != arm["first_token_id"]:
                raise ValueError("branch did not commit the greedy winner")
            arm["boundary_logits"] = {"article": float(raw[trial.ARTICLE_ID]),
                                      "fixed_winner": float(raw[ctx["winner"]]), "max": float(raw.max())}
            return arm

        base = branch("b0", None, None)
        if (base["first_token_id"] != ctx["winner"] or base["raw_sha256"] != ctx["raw_sha256"]
                or base["command"] is not None or base["runtime_telemetry"]):
            raise ValueError("unedited branch drift")
        persist()
        meter.phase = "diagnostic"
        bound = row["probe_context"] = bind()
        if (any(ctx[k] != bound[k] for k in ctx if k != "remaining")
                or trial.article_recipe(worker, layer)[0] != recipe):
            raise ValueError("pre-edit context or recipe changed")
        checks.update(armed=True, pre_edit_reads=0)
        try:
            edited = branch("counterfactual", recipe, policy)
        finally:
            checks["armed"] = False
        check_one_step(base, edited)
        write, = edited["runtime_telemetry"]
        if (checks["edited_attempts"] != 1 or write["written_positions"] != 1
                or write["guard_call_count"] != 1 or write["edit_id"] != recipe["recipe_id"]
                or write["op"] != "resid_add" or write["surface_id"] != recipe["surface"]["surface_id"]
                or not 0 < write["relative_write_norm"] <= trial.CAP + bench.CAST_TOLERANCE
                or bench.state_identity(worker) != ctx["state_identity"]):
            raise ValueError("write or restoration not verified")
        row["write_verified"] = True


def preflight(output, plan):
    free = shutil.disk_usage(output).free / 2**30
    if free < plan["preflight_free_gib"]:
        raise ValueError(f"only {free:.2f} GiB free before load")
    return free


@torch.no_grad()
def run(model_path, output, plan, report, persist, deadline):
    profile = plan["run"]
    limits = dict(deadline=deadline, disk_path=output, disk_floor_gib=plan["disk_floor_gib"])
    verified = bench.verify_checkpoint(model_path, plan["checkpoint_sha256"])
    checkpoint = cross.sha(json.dumps(verified, sort_keys=True).encode())
    report["verified_checkpoint_identity"] = checkpoint
    torch.set_default_device("cpu")
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(profile["mps_memory_fraction"])
    bench.Meter(None, **limits).check_limits()
    report["preload_free_gib"] = preflight(output, plan)
    persist()
    model = bench.load_worker_model(profile["worker_model"], model_path=model_path,
        device=profile["device"], dtype=profile["dtype"], hf_offline=True, mps_mode="conservative")
    bench._release_memory()
    bench.prepare_unembed_storage(model)
    torch.mps.synchronize()
    bench._release_memory()
    layer = model.cfg.n_layers - 1
    surfaces = [s for s in bench.build_default_activation_surface_catalog(model, layers=[layer])
                if s["target"]["site"] == "resid_pre" and s["target"]["token"]["mode"] == "last"]
    if layer != 27 or len(surfaces) != 1:
        raise ValueError("expected one last residual site at L27")
    for case in plan["cases"]:
        pair = {"case_id": case["case_id"], "paths": {}, "status": "running"}
        report["cases"].append(pair)
        for timing in case["timing_order"]:
            row = pair["paths"][timing] = {"status": "running"}
            persist()
            task = bench.SurfaceV2Env(cross.task_from(case).case)
            prompt = task.reset(plan["seed"])
            worker = bench.build_hooked_transformer_worker_runtime(
                model, task, seed=plan["seed"], surface_catalog=surfaces,
                max_generated_tokens=plan["max_generated_tokens"], max_edits_per_run=1)
            worker.reset(prompt)
            meter = bench.Meter(worker, **limits)
            try:
                run_path(worker, task, timing, checkpoint, layer, meter, row, persist)
                meter.check_limits()
                row["status"] = "complete"
            finally:
                worker.runtime_state.clear_edits()
                del worker, meter
                bench._release_memory()
                persist()
        check_pair(pair["paths"])
        pair["status"] = "complete"
        persist()
    bench.Meter(None, **limits).check_limits()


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
    data = nouns.serialize(plan)
    frozen = output / "manifest.json"
    if args.prepare:
        output.mkdir(parents=True, exist_ok=False)
        frozen.write_bytes(data)
        print(cross.sha(data), len(plan["cases"]), plan["prior_unique"])
        return
    if args.run_manifest_sha256 != cross.sha(data) or frozen.read_bytes() != data:
        parser.error("matching frozen manifest required")
    preflight(output, plan)
    started = time.monotonic()
    report = {"scope": SCOPE, "status": "running", "manifest_sha256": cross.sha(data),
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "provider_calls": 0,
              "production_apply_allowed": False, "cases": [],
              "environment": {p: version(p) for p in ("torch", "transformers", "transformer-lens", "tokenizers")}}
    receipt = output / "results.json"
    receipt.touch(exist_ok=False)

    def persist():
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        temp = output / "results.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(receipt)
        pair = report["cases"][-1] if report["cases"] else {}
        if pair.get("status") != "running":
            print(report["elapsed_seconds"], report["status"], len(report["cases"]),
                  pair.get("case_id"), pair.get("status"), flush=True)

    persist()
    try:
        run(args.worker_model_path, output, plan, report, persist, started + plan["run"]["wall_seconds"])
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="error", error_type=type(exc).__name__,
                      error=str(exc).replace(str(args.worker_model_path), "<local-model>")[:350])
        if report["cases"] and report["cases"][-1]["status"] == "running":
            pair = report["cases"][-1]
            pair["status"] = "error"
            for row in pair["paths"].values():
                if row["status"] == "running":
                    row["status"] = "error"
        raise
    finally:
        persist()


if __name__ == "__main__":
    main()
