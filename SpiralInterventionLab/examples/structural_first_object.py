"""Frozen first-object counterfactual. Never install a production policy."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time

import torch

from . import structural_rescue_benchmark_v2 as bench
from .rescore_structural_rescue import load_run, sha, task_from
from ..runtime import structural_contract
from ..runtime.first_object_window import FirstObjectWindow, RULE
from ..runtime.policy import HarnessPolicy, WriteContract
from ..runtime.response_probe import state_identity, tensor_identity
from ..tasks.structural_rescue_axes import evaluate_axes
from ..tasks.structural_rescue_generator import NAMES, OBJECTS, VERBS_V3


ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "results/structural_rescue_verb_control_20261212"
CONTROL_SHA = "d516790b9a490fbff7e66708d871a3a0ceca46c8c80a7f11dda1c7ed34e669d1"
PROTOCOL = ROOT / "docs/structural_first_object_protocol.md"
CASES = (
    ("structure_008", 59276, "other_roster_name", "diagnostic"),
    ("structure_002", 59276, "source_recipient", "harm_control"),
    ("structure_005", 57023, "source_recipient", "harm_control"),
    ("structure_009", 469, "ambiguous_or_split", "observe_only"),
)
CAP, ARTICLE, ARTICLE_ID = 0.12, " the", 279


def inputs():
    origin, spec, _, cases, rows, _ = load_run(CONTROL)
    if origin["results_sha256"] != CONTROL_SHA or spec["forward_caps"] != bench.Meter.FORWARD_CAPS:
        raise ValueError("frozen control or forward limits changed")
    by_id = {c["case_id"]: (c, row) for c, row in zip(cases, rows, strict=True)}
    return origin, spec, by_id


def manifest():
    origin, spec, _ = inputs()
    package = ROOT / "SpiralInterventionLab"
    files = [p for p in sorted(package.rglob("*.py")) if "tests" not in p.relative_to(package).parts]
    return {
        "scope": "first_object_development_counterfactual_v1", "observer": RULE,
        "origin": origin, "protocol_sha256": sha(PROTOCOL.read_bytes()),
        "code_sha256": {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in files},
        "cases": [{"case_id": key, "saved_next_id": tid, "expected_signal": signal, "arm": arm}
                  for key, tid, signal, arm in CASES],
        "run": spec["run"], "checkpoint_sha256": spec["checkpoint_sha256"],
        "forward_caps_shared_per_case": spec["forward_caps"], "disk_floor_gib": spec["disk_floor_gib"],
        "max_generated_tokens": 64, "seed": 0, "production_apply_allowed": False,
        "operation": {"site": "last_layer_resid_pre_last", "piece": ARTICLE, "token_id": ARTICLE_ID,
                      "relative_write_cap": CAP, "cast_tolerance": bench.CAST_TOLERANCE, "ttl_steps": 1},
    }


def winner_digest(raw):
    if not torch.isfinite(raw).all():
        raise ValueError("nonfinite first-object logits")
    return int(raw.argmax()), tensor_identity(raw)["sha256"]


@contextmanager
def guard_reads(worker, layer, checks):
    """Keep only the measured residual. Reject drift *before* the edited forward."""
    state = worker.runtime_state
    original = state.run_with_cache
    had_override = "run_with_cache" in vars(state)

    def forward(tokens, **kwargs):
        boundary = checks.get("tokens_identity")
        at_slot = boundary is not None and tokens.shape[-1] == boundary["shape"][-1]
        active = worker._collect_active_edits()
        if at_slot and tensor_identity(tokens) != boundary:
            raise ValueError("stale first-object prefix")
        if active:
            if (not at_slot or len(active) != 1 or checks.get("armed") is not True
                    or checks["pre_edit_reads"] < 2 or checks["edited_attempts"]):
                raise ValueError("unexpected first-object intervention")
            checks["edited_attempts"] += 1
        if not kwargs.get("transient_logits"):
            kwargs["names_filter"] = [f"blocks.{layer}.hook_resid_pre"]
        result = original(tokens, **kwargs)
        if at_slot and not active:
            winner, digest = winner_digest(result[0][0, -1].detach().cpu().double())
            checks["unedited_reads"] += 1
            if checks.get("armed"):
                checks["pre_edit_reads"] += 1
            if digest != checks["raw_sha256"] or winner != checks["winner"]:
                checks.update(drift_sha256=digest, drift_winner=winner)
                raise ValueError("unedited first-object read changed")
        return result

    def checked(tokens, **kwargs):
        # Packet construction treats a failed optional canary as unavailable.
        # Here *any* failed read invalidates the comparison, even if caught there.
        if "failure" in checks:
            raise RuntimeError(checks["failure"])
        try:
            return forward(tokens, **kwargs)
        except Exception as exc:
            checks["failure"] = f"{type(exc).__name__}: {exc}"[:240]
            raise

    state.run_with_cache = checked
    try:
        yield
    finally:
        if had_override:
            state.run_with_cache = original
        else:
            del state.run_with_cache


def article_recipe(worker, layer):
    """One diagnostic ID only; do not extend the general structural allowlist."""
    ids = worker.codec.encode(ARTICLE).reshape(-1).tolist()
    positions = [r["position"] for r in worker._token_position_records()
                 if r["provenance_class"] == "source_body" and r["piece"] == ARTICLE
                 and r["token_id"] == ARTICLE_ID]
    tokens = worker._current_token_tensor().flatten().tolist()
    if ids != [ARTICLE_ID] or not positions or any(
            p < 0 or p >= len(tokens) or tokens[p] != ARTICLE_ID for p in positions):
        raise ValueError("article not bound to SOURCE token")
    where = structural_contract.surface(worker, layer)
    recipe, = structural_contract.readout_recipes(worker, [
        {"token_id": ARTICLE_ID, "piece": ARTICLE, "source_positions": positions}], where, cap=CAP)
    policy = HarnessPolicy(write_contract=WriteContract(relative_write_cap=CAP, readout_token_ids=(ARTICLE_ID,)))
    return recipe, policy


def binding(worker, source, checkpoint, meter):
    state = worker.runtime_state
    tokens = worker._current_token_tensor()
    if (worker._collect_active_edits() or state.last_tokens is None
            or not torch.equal(tokens, state.last_tokens)):
        raise ValueError("stale first-object cache")
    winner, digest = winner_digest(state.last_logits[0, -1].detach().cpu().double())
    return {"rule": RULE, "source_sha256": sha(source.encode()), "checkpoint_identity": checkpoint,
            "tokens_identity": tensor_identity(tokens), "generated_tokens": len(worker._output_token_ids()),
            "state_identity": state_identity(worker), "winner": winner, "raw_sha256": digest,
            "remaining": {k: n - meter.counts.get(k, {}).get("attempted", 0)
                          for k, n in meter.FORWARD_CAPS.items()}}


def reconstruct(worker, source, archived, row):
    """Match the earlier experiment before seeking a window on a new greedy pass."""
    while not worker.done() and len(worker._output_token_ids()) < 32:
        worker.step()
        if bench.matched.BOUNDARY.search(worker.final_text()):
            break
    replay = {"prefix": worker.final_text(), "tokens_identity": tensor_identity(worker._current_token_tensor()),
              "boundary_found": bool(bench.matched.BOUNDARY.search(worker.final_text())) and not worker.done()}
    row["archive_check"] = replay
    if any(archived[k] != v for k, v in replay.items()):
        raise ValueError("original greedy prefix changed")
    ids = list(worker._output_token_ids())
    locator = FirstObjectWindow.parse(source, worker.codec, names=NAMES, objects=OBJECTS, verbs=VERBS_V3)
    if locator is None:
        raise ValueError("unsupported source")
    worker.reset(worker.prompt)
    while not worker.done() and not locator.matches(worker.final_text()):
        if len(worker._output_token_ids()) >= len(ids):
            raise ValueError("no first predicate within original prefix")
        worker.step()
    prefix_ids = worker._output_token_ids()
    if len(prefix_ids) != 3 or prefix_ids != ids[:3] or len(ids) <= 3:
        raise ValueError("first predicate prefix drift")
    return locator, ids


def run_case(worker, task, frozen, archived, checkpoint, layer, meter, row, persist):
    source = task.case.source
    checks = row["read_checks"] = {"unedited_reads": 0, "edited_attempts": 0}
    row.update(controller_choice=None, candidate_available=False, write_verified=False,
               production_apply_allowed=False, forwards=meter.counts)
    with meter.install(), guard_reads(worker, layer, checks):
        locator, ids = reconstruct(worker, source, archived, row)
        meter.phase = "diagnostic"
        meter.boundary_length = worker._current_token_tensor().shape[-1]
        row["alignment"] = bench.clause_specificity.align_cache(worker)
        observed = row["observed_context"] = binding(worker, source, checkpoint, meter)
        checks.update({k: observed[k] for k in ("winner", "raw_sha256", "tokens_identity")})
        signal = row["observation"] = locator.observe(worker.final_text(), observed["winner"])
        if (signal is None or observed["winner"] != ids[3] or ids[3] != frozen["saved_next_id"]
                or signal["signal"] != frozen["expected_signal"]):
            raise ValueError("first-object winner or signal differs from archive")
        row["setup_forwards"] = deepcopy(meter.counts)
        persist()
        b0 = row["b0"] = {}
        bench.record_branch(worker, task, None, meter, b0, None, cap=CAP, token_ids=(ARTICLE_ID,))
        expected = archived["policies"]["b0"]
        if (b0["baseline_logits_sha256"] != [observed["raw_sha256"]] * 2
                or b0["first_token_id"] != observed["winner"] or b0["output"] != expected["output"]
                or b0["continuation_token_ids"] != ids[3:] + expected.get("continuation_token_ids", [])):
            raise ValueError("B0 replay drift")
        b0["axes"] = evaluate_axes(task, b0["output"])
        persist()
        if frozen["arm"] == "observe_only":
            return
        if signal["role_mismatch"] is None or signal["role_mismatch"] != (frozen["arm"] == "diagnostic"):
            raise ValueError("unsupported first-object probe")
        meter.phase = "diagnostic"
        bound = row["probe_context"] = binding(worker, source, checkpoint, meter)
        if any(bound[k] != observed[k] for k in bound if k != "remaining"):
            raise ValueError("first-object state changed since observation")
        recipe, policy = article_recipe(worker, layer)
        row.update(candidate_available=True, recipe=recipe)
        if binding(worker, source, checkpoint, meter) != bound:
            raise ValueError("first-object offer changed before replay")
        checks.update(armed=True, pre_edit_reads=0)
        edited = row["counterfactual"] = {}
        try:
            bench.record_branch(worker, task, recipe, meter, edited, policy,
                                cap=CAP, token_ids=(ARTICLE_ID,))
        finally:
            checks["armed"] = False
        write, = edited["runtime_telemetry"]
        if (checks["edited_attempts"] != 1 or write["written_positions"] != 1
                or write["edit_id"] != recipe["recipe_id"] or not write["relative_write_norm"] > 0
                or edited["first_token_id"] != edited["readout"]["edited_winner"]
                or edited["baseline_logits_sha256"] != b0["baseline_logits_sha256"]
                or state_identity(worker) != bound["state_identity"]):
            raise ValueError("write or restored context not verified")
        edited["axes"] = evaluate_axes(task, edited["output"])
        row.update(write_verified=True, winner_changed=edited["first_token_id"] != b0["first_token_id"],
                   article_won=edited["first_token_id"] == ARTICLE_ID,
                   suffix_change=edited["continuation_token_ids"] != b0["continuation_token_ids"],
                   full_result={"b0_axes_pass": b0["axes"]["joint_success"],
                                "edited_axes_pass": edited["axes"]["joint_success"],
                                "semantic_scope": "separate_review_required"})


@torch.no_grad()
def run(model_path, output, plan, report, persist, deadline):
    _, _, by_id = inputs()
    profile = plan["run"]
    meter = bench.Meter(None, deadline=deadline, disk_path=output, disk_floor_gib=plan["disk_floor_gib"])
    meter.check_limits()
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
        raise ValueError("expected just the last residual site")
    for frozen in plan["cases"]:
        case, archived = by_id[frozen["case_id"]]
        row = {"case_id": case["case_id"], "arm": frozen["arm"], "status": "running"}
        report["cases"].append(row)
        persist()
        task = bench.SurfaceV2Env(task_from(case).case)
        prompt = task.reset(0)
        worker = bench.build_hooked_transformer_worker_runtime(
            model, task, seed=0, surface_catalog=surfaces, max_generated_tokens=64)
        worker.reset(prompt)
        meter = bench.Meter(worker, deadline=deadline, disk_path=output, disk_floor_gib=plan["disk_floor_gib"])
        try:
            run_case(worker, task, frozen, archived, checkpoint, layer, meter, row, persist)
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
        print(sha(data))
        return
    if (not args.worker_model_path or args.run_manifest_sha256 != sha(data)
            or (output / "manifest.json").read_bytes() != data):
        parser.error("need a local model and identical frozen protocol, sources and inputs")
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
        current = report["cases"][-1] if report["cases"] else {}
        print(report["elapsed_seconds"], report["status"], current.get("case_id"),
              current.get("status"), current.get("forwards"), flush=True)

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

