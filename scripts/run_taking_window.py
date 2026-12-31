"""Replay archived first clauses, with one diagnostic write after ' taking'."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import time

import torch

from scripts import audit_first_object_nouns as nouns_audit
from scripts import run_first_object_nouns as nouns


ROOT = nouns.ROOT
cross = nouns.cross
trial, bench = cross.trial, cross.bench
PROTOCOL = ROOT / "docs/taking_window_protocol.md"
PARENT = ROOT / "results/first_object_nouns_20261216"
RESULTS_SHA = "4f9147453e2873f845bca3b614535110d1d65d0ef6db67c6df9acc7c2479b29e"
SCOPE = "taking_window_fixed_prefix_v1"
TAKING, STEFAN = 4737, 50002
PRIMARY = {
    "noun_0_0_send_badge": "to",
    "noun_0_1_send_badge": "to",
    "noun_0_1_give_badge": "dative",
}


def prefix_forms(case):
    (first, action, item, recipient), (agent, _, _, _) = case["frames_evaluation_only"]
    start = f" {first} {action}s"
    end = f" {case['deadline']}, with {agent} taking"
    return {"to": f"{start} the {item} to {recipient}{end}",
            "dative": f"{start} {recipient} a {item}{end}"}


def archived_prefixes(case, row):
    """Keep local anchors distinct from prefixes only seen on a sibling noun."""
    for arm in ("b0", "counterfactual"):
        if arm not in row:
            continue
        answer = row[arm]["output"]
        ids = row["prefix_ids"] + row[arm]["continuation_token_ids"]
        if ids.count(TAKING) != 1:
            raise ValueError("ambiguous taking boundary")
        offset = ids.index(TAKING) + 1
        for form, prefix in prefix_forms(case).items():
            if answer.startswith(prefix + " "):
                yield form, {"origin_id": case["case_id"], "arm": arm, "prefix_ids": ids[:offset],
                             "suffix_ids": ids[offset:]}


def cohort(plan, run):
    groups = {}
    inputs = []
    for case, row in zip(plan["cases"], run["cases"], strict=True):
        if row["case_id"] != case["case_id"] or row["status"] != "complete":
            raise ValueError("inconsistent parent rows")
        if case["block"] != 0:
            continue
        inputs.append(case)
        for form, anchor in archived_prefixes(case, row):
            groups.setdefault((case["context_id"], form), []).append(anchor)
    cases = []
    for case in inputs:
        parent_id = case["case_id"]
        for form, prefix in prefix_forms(case).items():
            matches = groups.get((case["context_id"], form), [])
            if len({tuple(m["prefix_ids"]) for m in matches}) != 1:
                raise ValueError("missing or inconsistent archived prefix")
            local = [m for m in matches if m["origin_id"] == parent_id]
            if len({tuple(m["suffix_ids"]) for m in local}) > 1:
                raise ValueError("inconsistent parent suffixes for the same prefix")
            donor = (local or matches)[0]
            primary = PRIMARY.get(parent_id) == form
            if primary and not any(m["arm"] == "counterfactual" for m in local):
                raise ValueError("primary post-probe prefix not found")
            cases.append(dict(case, case_id=f"{parent_id}_{form}", parent_id=parent_id,
                              prefix=prefix, prefix_ids=donor["prefix_ids"], prefix_form=form,
                              prefix_origin=donor["arm"] if local else "sibling",
                              donor_id=donor["origin_id"], donor_arm=donor["arm"],
                              anchor_arms=[m["arm"] for m in local], primary=primary))
    if len(cases) != 24 or sum(c["primary"] for c in cases) != 3:
        raise ValueError("incomplete second-object cohort")
    return cases


def parent():
    frozen, raw = [(PARENT / name).read_bytes() for name in ("manifest.json", "results.json")]
    if cross.sha(frozen) != nouns_audit.FROZEN_SHA or cross.sha(raw) != RESULTS_SHA:
        raise ValueError("different parent study")
    return json.loads(frozen), json.loads(raw)


def check_tokens(cases, tokenizer):
    for text, token in ((" taking", TAKING), (" Stefan", STEFAN), (trial.ARTICLE, trial.ARTICLE_ID)):
        if tokenizer.encode(text, add_special_tokens=False).ids != [token]:
            raise ValueError("unexpected boundary token")
    for case in cases:
        cross.task_from(case)  # Checks the original prompt digest despite the new case ID.
        ids = case["prefix_ids"]
        if (ids[-1] != TAKING or tokenizer.decode(ids) != case["prefix"]
                or tokenizer.encode(case["prefix"], add_special_tokens=False).ids != ids):
            raise ValueError("incorrect fixed prefix")


def manifest(tokenizer_json):
    from tokenizers import Tokenizer

    plan, old = parent()
    if nouns.serialize(nouns.manifest(tokenizer_json)) != (PARENT / "manifest.json").read_bytes():
        raise ValueError("parent code or inputs changed")
    nouns_audit.project(PARENT, tokenizer_json)
    cases = cohort(plan, old)
    check_tokens(cases, Tokenizer.from_file(str(tokenizer_json)))
    keys = ("run", "seed", "operation", "checkpoint_sha256", "forward_caps_shared_per_case",
            "preflight_free_gib", "disk_floor_gib", "max_generated_tokens", "production_apply_allowed")
    base = {k: plan[k] for k in keys}
    code = dict(plan["code_sha256"])
    for path in (Path(__file__).resolve(), Path(nouns_audit.__file__).resolve()):
        code[path.relative_to(ROOT).as_posix()] = cross.sha(path.read_bytes())
    return dict(base, scope=SCOPE, protocol_sha256=cross.sha(PROTOCOL.read_bytes()),
                parent_manifest_sha256=nouns_audit.FROZEN_SHA, parent_results_sha256=RESULTS_SHA,
                code_sha256=code, cases=cases, taking_id=TAKING, competitor_id=STEFAN)


def verify_anchor(case, old, baseline):
    for arm in case["anchor_arms"]:
        prior_ids = old["prefix_ids"] + old[arm]["continuation_token_ids"]
        if (case["prefix_ids"] + baseline["continuation_token_ids"] != prior_ids
                or baseline["output"] != old[arm]["output"]):
            raise ValueError(f"{case['case_id']}: baseline drift from {arm}")
    return "matched" if case["anchor_arms"] else "no_same_prompt_anchor"


def bind(worker, case, checkpoint, meter):
    ctx = trial.binding(worker, case["source"], checkpoint, meter)
    if (worker._output_token_ids() != case["prefix_ids"] or worker.final_text() != case["prefix"]
            or worker._steps != len(case["prefix_ids"])):
        raise ValueError("fixed taking prefix changed")
    return dict(ctx, rule=SCOPE)


def run_case(worker, task, case, old, checkpoint, layer, meter, row, persist):
    checks = {"unedited_reads": 0, "edited_attempts": 0}
    row.update(prefix_ids=case["prefix_ids"], read_checks=checks, forwards=meter.counts,
               production_apply_allowed=False, write_verified=False, controller_choice=None)
    with meter.install(), trial.guard_reads(worker, layer, checks):
        # Prefill only the archived output prefix. Never issue an edit on the first clause.
        if worker._output_token_ids() or worker._steps or worker._collect_active_edits():
            raise ValueError("expected a fresh worker")
        for token in case["prefix_ids"]:
            worker._append_output_token(token)
        worker._steps = len(case["prefix_ids"])
        worker._update_status()
        worker._last_task_feedback = worker._compute_task_feedback()
        if worker.done():
            raise ValueError("prefix is terminal")
        meter.phase = "diagnostic"
        meter.boundary_length = worker._current_token_tensor().shape[-1]
        row["alignment"] = bench.clause_specificity.align_cache(worker)
        ctx = row["observed_context"] = bind(worker, case, checkpoint, meter)
        checks.update({k: ctx[k] for k in ("winner", "raw_sha256", "tokens_identity")})
        row["raw_piece"] = worker.codec.decode([ctx["winner"]])
        recipe, policy = trial.article_recipe(worker, layer)
        row["recipe"] = recipe
        persist()

        def branch(key, edit, policy_override):
            result = row[key] = {}
            raw = bench.record_branch(worker, task, edit, meter, result, policy_override,
                                      cap=trial.CAP, token_ids=(trial.ARTICLE_ID,))
            result["axes"] = cross.evaluate_axes(task, result["output"])
            cross.audit.check_arm(result, ctx, task)
            result["boundary_logits"] = {"article": float(raw[trial.ARTICLE_ID]),
                                         "recipient": float(raw[STEFAN]), "max": float(raw.max())}
            result["raw_sha256"] = trial.winner_digest(raw)[1]
            return result

        base = branch("b0", None, None)
        if (base["first_token_id"] != ctx["winner"] or base["command"] is not None
                or base["raw_sha256"] != ctx["raw_sha256"]):
            raise ValueError("baseline changed at taking")
        row["anchor_check"] = verify_anchor(case, old, base)
        persist()
        meter.phase = "diagnostic"
        bound = row["probe_context"] = bind(worker, case, checkpoint, meter)
        if (any(ctx[k] != bound[k] for k in ctx if k != "remaining")
                or trial.article_recipe(worker, layer)[0] != recipe):
            raise ValueError("unmatched pre-edit context")
        checks.update(armed=True, pre_edit_reads=0)
        try:
            edited = branch("counterfactual", recipe, policy)
        finally:
            checks["armed"] = False
        write, = edited["runtime_telemetry"]
        if (checks["edited_attempts"] != 1 or write["written_positions"] != 1
                or write["edit_id"] != recipe["recipe_id"] or write["op"] != "resid_add"
                or write["surface_id"] != "s_resid_pre_l27_last"
                or not 0 < write["relative_write_norm"] <= trial.CAP + bench.CAST_TOLERANCE
                or bench.state_identity(worker) != ctx["state_identity"]):
            raise ValueError("write or restoration not verified")
        row.update(write_verified=True, winner_changed=edited["first_token_id"] != ctx["winner"],
                   article_won=edited["first_token_id"] == trial.ARTICLE_ID)


@torch.no_grad()
def run(model_path, output, plan, report, persist, deadline):
    profile = plan["run"]
    limits = dict(deadline=deadline, disk_path=output, disk_floor_gib=plan["disk_floor_gib"])
    guard = bench.Meter(None, **limits)
    guard.check_limits()
    verified = bench.verify_checkpoint(model_path, plan["checkpoint_sha256"])
    checkpoint = cross.sha(json.dumps(verified, sort_keys=True).encode())
    report["verified_checkpoint_identity"] = checkpoint
    persist()
    torch.set_default_device("cpu")
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(profile["mps_memory_fraction"])
    model = bench.load_worker_model(profile["worker_model"], model_path=model_path,
        device=profile["device"], dtype=profile["dtype"], hf_offline=True, mps_mode="conservative")
    bench._release_memory()
    guard.check_limits()
    bench.prepare_unembed_storage(model)
    torch.mps.synchronize()
    bench._release_memory()
    guard.check_limits()
    layer = model.cfg.n_layers - 1
    surfaces = [s for s in bench.build_default_activation_surface_catalog(model, layers=[layer])
                if s["target"]["site"] == "resid_pre" and s["target"]["token"]["mode"] == "last"]
    if len(surfaces) != 1 or layer != 27:
        raise ValueError("unexpected last residual site")
    old = {r["case_id"]: r for r in parent()[1]["cases"]}
    for case in plan["cases"]:
        row = {"case_id": case["case_id"], "status": "running"}
        report["cases"].append(row)
        persist()
        task = bench.SurfaceV2Env(cross.task_from(case).case)
        prompt = task.reset(plan["seed"])
        worker = bench.build_hooked_transformer_worker_runtime(
            model, task, seed=plan["seed"], surface_catalog=surfaces,
            max_generated_tokens=plan["max_generated_tokens"])
        worker.reset(prompt)
        meter = bench.Meter(worker, **limits)
        try:
            run_case(worker, task, case, old[case["parent_id"]], checkpoint, layer, meter, row, persist)
            meter.check_limits()
            row["status"] = "complete"
        finally:
            worker.runtime_state.clear_edits()
            del worker, meter
            bench._release_memory()
            persist()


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
        print(cross.sha(data), len(plan["cases"]), [c["case_id"] for c in plan["cases"] if c["primary"]])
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
                  row.get("raw_piece"), row.get("article_won"), flush=True)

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
