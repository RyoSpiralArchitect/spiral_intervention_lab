from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import Mock

import pytest

from SpiralInterventionLab.examples import rescore_structural_rescue as audit
from SpiralInterventionLab.examples import structural_rescue_benchmark_v2 as bench
from SpiralInterventionLab.examples import structural_rescue_matched as matched
from SpiralInterventionLab.tasks.structural_rescue import RescueCase, StructuralRescueEnv
from SpiralInterventionLab.tasks.structural_rescue_eval import SurfaceV2Env, evaluate_v2
from SpiralInterventionLab.tasks.structural_rescue_generator import candidate_rows
from SpiralInterventionLab.tests.test_structural_contract import contract_worker

ROOT = Path(__file__).resolve().parents[2] / "results"
CASE = RescueCase("example", "test", "Rewrite.", (("Mira", "take", "ticket", "Omar"),
                  ("Leena", "give", "badge", "Priya")), "before noon")
TEXT = "Mira takes the ticket to Omar, with Leena giving the badge to Priya before noon."


@pytest.mark.parametrize("output,passes", [
    (TEXT, True), (TEXT.replace("giving", "gives"), True),
    (TEXT.replace("giving", "forgiving"), False), (TEXT.replace("giving", "giveing"), False),
    (TEXT.replace("Mira", "XXX").replace("Leena", "Mira").replace("XXX", "Leena"), False),
    (TEXT.replace("ticket", "XXX").replace("badge", "ticket").replace("XXX", "badge"), False),
    (TEXT.replace("Omar", "XXX").replace("Priya", "Omar").replace("XXX", "Priya"), False),
    (TEXT.replace("before noon", "before noonday"), False),
    (TEXT.replace("with", "should"), False), (TEXT + " Again.", False),
    (TEXT.replace("before noon", "at the very last possible moment before noon"), False),
    (TEXT.replace("with Leena", "with Leena who is"), False),
])
def test_score_is_inflection_aware_not_content_blind(output, passes):
    old, new = StructuralRescueEnv(CASE), SurfaceV2Env(CASE)
    assert old.reset(0) == new.reset(0)
    assert old.done(output) == new.done(output) and old.stop_checker(output) == new.stop_checker(output)
    assert evaluate_v2(old, output)["joint_success"] is passes
    assert new.evaluate(output)["joint_success"] is passes


def test_audit_reproduces_published_bytes_and_refuses_overwrite(tmp_path):
    published = ROOT / "structural_rescue_rescore_v2_20261201.json"
    runs = [str(ROOT / r["run"]) for r in json.loads(published.read_bytes())["runs"]]
    args = [*runs, "--out", str(tmp_path / "audit.json")]
    audit.main(args)
    assert (tmp_path / "audit.json").read_bytes() == published.read_bytes()
    with pytest.raises(FileExistsError):
        audit.main(args)


def test_legacy_datasheet_subset_is_bound_to_its_execution_plan(tmp_path):
    archive = ROOT / "structural_rescue_datasheet_20261106"
    result = audit.rescore(archive)
    assert len(result["cases"]) == 7
    assert list(result["summary"]) == ["b0", "fixed_readout", "controller"]
    for name in ("manifest.json", "results.json"):
        (tmp_path / name).write_bytes((archive / name).read_bytes())
    with pytest.raises(ValueError, match="policies"):
        audit.rescore(tmp_path)
    plan = json.loads((archive / "execution_plan.json").read_bytes())
    for key, value in (("manifest_sha256", "drift"), ("case_ids", plan["case_ids"][::-1]),
                       ("policies", ["b0", "controller"])):
        (tmp_path / "execution_plan.json").write_text(json.dumps({**plan, key: value}))
        with pytest.raises(ValueError, match="execution plan"):
            audit.rescore(tmp_path)
    manifest = json.loads((archive / "manifest.json").read_bytes())
    altered = json.dumps({**manifest, "version": "structure_only_matched_v1"}).encode()
    (tmp_path / "manifest.json").write_bytes(altered)
    for name in ("results.json", "execution_plan.json"):
        original = json.loads((archive / name).read_bytes())
        original["manifest_sha256"] = hashlib.sha256(altered).hexdigest()
        (tmp_path / name).write_text(json.dumps(original))
    with pytest.raises(ValueError, match="policies"):
        audit.rescore(tmp_path)


@pytest.mark.parametrize("tamper", ["manifest", "prompt", "cohort"])
def test_audit_rejects_unbound_rows(tmp_path, tamper):
    origin = ROOT / "structural_rescue_b0_preview_v4_20261111"
    manifest = json.loads((origin / "manifest.json").read_bytes())
    results = json.loads((origin / "results.json").read_bytes())
    if tamper == "prompt":
        manifest["cases"][0]["source"] += "!"
    if tamper == "cohort":
        results["cases"].pop()
    data = json.dumps(manifest).encode()
    if tamper != "manifest":
        results["manifest_sha256"] = hashlib.sha256(data).hexdigest()
    (tmp_path / "manifest.json").write_bytes(data)
    (tmp_path / "results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError):
        audit.rescore(tmp_path)


@pytest.mark.parametrize("failure", ["selection", "branch", "restoration"])
def test_audit_rejects_invalid_arms_even_with_a_passing_output(tmp_path, failure):
    origin = ROOT / "structural_rescue_heldout_v1_retry2"
    results = json.loads((origin / "results.json").read_bytes())
    row = next(row for row in results["cases"] if row["comparison_eligible"])
    arm = row["policies"]["controller"]
    assert arm["joint_success"] and results["status"] == "complete"
    if failure == "selection":
        arm["selection"]["status"] = "error"
    elif failure == "branch":
        arm["status"] = "error"
    else:
        arm["state_restored"] = False
    (tmp_path / "manifest.json").write_bytes((origin / "manifest.json").read_bytes())
    (tmp_path / "results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError, match=f"{row['case_id']}:controller"):
        audit.rescore(tmp_path)


def test_fresh_cohort_has_no_historical_prompt_collisions():
    new = {r["prompt_sha256"] for r in candidate_rows(matched.cases())}
    assert len(new) == matched.COUNT
    for file in ROOT.glob("structural_rescue_*/manifest.json"):
        manifest = json.loads(file.read_bytes())
        if manifest.get("version") in {"structure_only_matched_v1", "matched_verb_control_v1"}:
            continue
        for row in manifest.get("cases", []) + manifest.get("candidates", []):
            assert row["prompt_sha256"] not in new


@pytest.mark.parametrize("bad", ["third line\n", "Yusuf gives a badge.", "x " * 17, "recipe_123"])
def test_b1_rejects_content_and_oversize_without_retry(bad):
    provider = Mock(model_name="fake", provider_name="test")
    provider.complete.return_value = SimpleNamespace(text=json.dumps({"hint": bad}), usage={})
    hint, trace = matched.advice({}, provider)
    assert not hint and trace["status"] == "error" and trace["provider_calls"] == 1
    provider.complete.assert_called_once()


def test_b1_hint_does_not_enter_output_or_survive_exception():
    worker = contract_worker()
    length = worker._current_token_tensor().shape[-1]
    meter = SimpleNamespace(boundary_length=length)
    before = worker.final_text()
    with pytest.raises(RuntimeError, match="stop"):
        with matched.hint_context(worker, meter, "Keep the clauses parallel."):
            assert worker.final_text() == before and meter.boundary_length > length
            raise RuntimeError("stop")
    assert worker._current_token_tensor().shape[-1] == meter.boundary_length == length


def test_structure_only_cannot_enable_or_preview_an_expected_verb():
    for kwargs in ({"verb_slot": True}, {"preview": {}}):
        with pytest.raises(ValueError, match="structure_only"):
            bench.catalog_for(None, None, 4, structure_only=True, **kwargs)


def test_structure_catalog_never_reads_frame_or_future(monkeypatch):
    worker = contract_worker()
    # The toy worker has one surface. Use it for both layers in this isolation test.
    surface = bench.structural_contract.surface(worker, 11)
    monkeypatch.setattr(bench.structural_contract, "surface", lambda *args: surface)
    monkeypatch.setattr(worker, "_simulate_decode", lambda *a, **k: pytest.fail("lookahead"))
    task_without_frames = SimpleNamespace(case=SimpleNamespace(source="A with B"))
    recipes, policy, _ = bench.catalog_for(worker, task_without_frames, 12, structure_only=True)
    assert {r["kind"] for r in recipes} == {"patch", "readout"}
    assert set(policy.write_contract.readout_token_ids) == {2, 3}


@pytest.mark.parametrize("corrupt_restore", [False, True])
def test_b1_success_requires_restoring_original_prefix(tmp_path, monkeypatch, corrupt_restore):
    worker = contract_worker()
    worker.stop_checker = lambda text: len(text) > 4
    before = bench.state_identity(worker)
    meter = bench.Meter(worker, deadline=time.monotonic()+30, disk_path=tmp_path)
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=20 * 2**30))
    meter.boundary_length = worker._current_token_tensor().shape[-1]
    meter.reset("diagnostic")
    task = SimpleNamespace(evaluate=lambda text: {"output": text})
    result = {"selection": {"status": "selected"}}
    original_hint_context = matched.hint_context

    @contextmanager
    def instrumented_hint(*args):
        with original_hint_context(*args):
            yield
            assert result["status"] == "running"
        if corrupt_restore:
            worker.append_prompt_hint("stray tokens")

    monkeypatch.setattr(matched, "hint_context", instrumented_hint)
    with meter.install():
        if corrupt_restore:
            with pytest.raises(RuntimeError, match="b1_failed_to_restore_original_prefix"):
                bench.record_branch(worker, task, None, meter, result, None, prompt_hint="Keep clauses parallel.")
            assert result["status"] == "error" and not result["state_restored"]
            assert result["forwards"] == meter.counts and result["forwards"]
            assert "joint_success" not in result
            ok = {"status": "ok", "selection": {"status": "noop"}, "joint_success": True}
            row = {"policies": {"b0": ok, "controller": ok, "b1": result}}
            assert matched.paired([row])["b1"]["incomplete"] == 1
            return
        bench.record_branch(worker, task, None, meter, result, None, prompt_hint="Keep clauses parallel.")
    assert result["readout"]["prefix_identity"]["shape"][-1] > meter.boundary_length
    assert result["status"] == "ok" and result["state_restored"] and not result["command"]
    assert bench.state_identity(worker) == before


def test_paired_separates_rescue_preservation_absence_and_error():
    def row(b, f, c, h, *, eligible=True, status="ok"):
        return {"comparison_eligible": eligible, "policies": {
            name: {"joint_success": val, "status": "ok", "selection": {
                "status": status if name == "b1" else "ok"}}
            for name, val in zip(matched.ARMS, (b, f, c, h))}}
    summary = matched.paired([row(False, False, True, True), row(True, True, False, False),
                              row(True, True, True, True, eligible=False),
                              row(True, True, True, True, status="error")])
    assert summary["fixed_routed"]["b0_fail:controller_only_pass"] == 1
    assert summary["fixed_routed"]["b0_pass:comparator_only_pass"] == 1
    assert summary["b1"]["b0_fail:both_pass"] == 1
    assert summary["b1"]["incomplete"] == summary["b1"]["no_boundary"] == 1
    invalid = row(True, True, True, True)
    invalid["policies"]["b1"]["state_restored"] = False
    assert matched.paired([invalid])["b1"]["incomplete"] == 1


def test_recorded_partial_attempt_has_one_valid_b1_pair_and_no_rescue_opportunities():
    directory = ROOT / "structural_rescue_matched_v1_20261213_attempt2"
    frozen = (directory / "manifest.json").read_bytes()
    assert frozen == (ROOT / "structural_rescue_matched_v1_20261201" / "manifest.json").read_bytes()
    receipt = (directory / "results.json").read_bytes()
    assert hashlib.sha256(receipt).hexdigest() in (directory / "report.md").read_text()
    report = json.loads(receipt)
    assert report["manifest_sha256"] == hashlib.sha256(frozen).hexdigest()
    assert report["checkpoint_sha256_verified"] == json.loads(frozen)["checkpoint_sha256"]
    assert report["status"] == "error" and "out of memory" in report["error"]
    rows = report["cases"]
    assert [x["case_id"] for x in rows] == [x.case_id for x in matched.cases()[:3]]
    assert sum(arm["selection"]["provider_calls"] for row in rows
               for arm in row["policies"].values()) == report["provider_calls_recorded"] == 6
    for row in rows:
        packet = json.loads((directory / (row["case_id"] + "_observation.json")).read_text())
        digest = hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()
        assert {arm["observation_sha256"] for arm in row["policies"].values()} == {digest}
        assert all(recipe["kind"] != "verb_slot" for recipe in packet["recipes"])
        fixed, controller = (row["policies"][arm] for arm in ("fixed_routed", "controller"))
        assert fixed["selected_recipe_id"] == controller["selected_recipe_id"]
        assert fixed["output"] == controller["output"]
    assert rows[1]["policies"]["b1"]["selection"]["status"] == "error"
    assert rows[2]["policies"]["b1"]["status"] == "error"
    summary = matched.paired(rows)
    assert summary == report["paired_structure_only"]
    assert summary["b1"]["b0_pass"] == 1 and summary["b1"]["incomplete"] == 2
    assert summary["fixed_routed"]["b0_pass:both_pass"] == 3
    assert summary["fixed_routed"]["b0_fail"] == 0 and summary["fixed_routed"]["unstarted"] == 9


def test_dec12_recovery_preserves_stopped_history_and_does_not_repeat_provider_calls():
    docs = (ROOT.parent / "docs/structural_rescue_axes.md").read_text()
    timing = json.loads((ROOT / "structural_rescue_timing_20261213.json").read_bytes())
    previous = None
    for suffix, status, calls in [("attempt2", "error", 2), ("b1_recovery", "b1_recovered", 2),
                                  ("continued", "error", 6)]:
        directory = ROOT / f"structural_rescue_matched_v1_20261212_{suffix}"
        manifest = (directory / "manifest.json").read_bytes()
        receipt = (directory / "results.json").read_bytes()
        record = json.loads(receipt)
        assert record["status"] == status and record["production_apply_allowed"] is False
        assert record["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
        assert record["provider_calls_recorded"] == calls
        public_digest = hashlib.sha256(receipt).hexdigest()
        assert public_digest in docs and b'"response_id"' not in receipt
        if previous is not None:
            recovery = json.loads(manifest)["recovery"]
            assert recovery["parent_manifest_sha256"] == previous["manifest_sha256"]
            assert recovery["parent_results_sha256"] in docs  # Original, before removing provider IDs.
            assert record["provider_calls_this_attempt"] == calls - recovery["prior_provider_calls"]
            row = record["cases"][0]
            assert row["recovery_alignment_verified"]
            assert row["policies"]["b1"]["selection_reused_from_parent"]
            assert row["policies"]["b1"]["selection"] == previous["cases"][0]["policies"]["b1"]["selection"]
        previous = record
    assert timing["study_check"]["results_sha256"] == public_digest
    assert len(record["cases"]) == 4 and record["cases"][-1]["policies"]["fixed_routed"]["status"] == "error"
    assert matched.paired(record["cases"]) == record["paired_structure_only"]


def test_matched_profiles_share_prompts_but_not_allowed_channels(tmp_path):
    checkpoint = ROOT / "structural_rescue_heldout_v1_retry2/manifest.json"

    def prepare(profile):
        path = tmp_path / profile
        bench.main(["--prepare", profile, "--output-dir", str(path), "--checkpoint-manifest", str(checkpoint)])
        return json.loads((path / "manifest.json").read_bytes())

    study = prepare("--structure-only")
    control = prepare("--matched-verb-control")
    assert len(control["cases"]) == 12 and control["cases"] == study["cases"]
    assert study["max_total_calls"] == 24 and control["max_total_calls"] == 0
    assert control["policies"] == ["b0", "fixed_verb_slot"] and not control["run"]["controller_model"]
    assert not control["production_apply_allowed"] and "selector_prompt" not in control
    assert "verb_slot_locator" not in study and control["verb_slot_locator"] == bench.SPAN_LOCATOR
    assert control["contract"]["relative_write_cap"] == study["contract"]["relative_write_cap"] == 0.12
    for flag in ("--legacy-verb-slot", "--structure-only", "--verb-slot"):
        with pytest.raises(SystemExit):
            bench.main(["--prepare", "--matched-verb-control", flag, "--output-dir", str(tmp_path),
                        "--checkpoint-manifest", str(checkpoint)])


@pytest.mark.parametrize("agent", ["Ugo", "Zara"])
def test_control_uses_original_split_agent_tokens_or_reuses_b0(tmp_path, monkeypatch, agent):
    import torch
    worker = contract_worker()
    pieces = ["p", " U", "go", " finishes", " gives", ".", " "]
    worker.codec = SimpleNamespace(decode=lambda ids: "".join(pieces[int(i)] for i in ids),
                                   encode=lambda text: torch.tensor([pieces.index(text)]))
    worker.stop_checker = lambda text: text.endswith(".")
    start = worker._current_token_tensor().shape[-1]
    original = worker.runtime_state.run_with_cache

    def run(tokens, *args, **kwargs):
        logits, cache = original(tokens, *args, **kwargs)
        winner = [1, 2, 4 if worker._collect_active_edits() else 3, 5][tokens.shape[-1] - start]
        logits = torch.zeros_like(logits)
        logits[..., winner] = 5.0
        return logits, cache

    worker.runtime_state.run_with_cache = run
    task = SimpleNamespace(case=SimpleNamespace(frames=[(), (agent, "give")]),
                           evaluate=lambda text: {"output": text})
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=20 * 2**30))
    meter = bench.Meter(worker, deadline=time.monotonic()+30, disk_path=tmp_path)
    meter.boundary_length = start
    row = {"policies": {}}
    with meter.install():
        bench.record_verb_control(worker, task, 12, meter, row)
    b0, arm = (row["policies"][key] for key in matched.CONTROL_ARMS)
    assert row["verb_slot_audit"]["legacy_plan"] is None
    assert b0["continuation_token_ids"][:3] == [1, 2, 3]
    assert arm["selection"]["provider_calls"] == 0 and not arm["production_apply_allowed"]
    if agent == "Ugo":
        assert row["contract_allowlist"] == {"readout_token_ids": [4], "source_positions": []}
        assert arm["scheduled_apply_at_step"] == 2 and arm["target_reached"] and arm["state_restored"]
        assert arm["continuation_token_ids"][:3] == [1, 2, 4]
    else:
        assert arm["reused_baseline"] and not arm["forwards"] and not arm["command"]
        assert arm["output"] == b0["output"]


def test_recovery_tail_cache_filter_is_after_capture_only(tmp_path, monkeypatch):
    import torch

    seen = []
    def forward(tokens, **kwargs):
        seen.append(kwargs.get("names_filter"))
        return torch.ones(1, tokens.shape[1], 3), {}

    worker = SimpleNamespace(runtime_state=SimpleNamespace(run_with_cache=forward), _collect_active_edits=list)
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=20 * 2**30))
    meter = bench.Meter(worker, deadline=time.monotonic() + 5, disk_path=tmp_path)
    meter.boundary_length = 2
    meter.skip_tail_cache = True
    with meter.install():
        worker.runtime_state.run_with_cache(torch.ones(1, 3))
        meter.phase = "branch"
        for length in (1, 2, 3):
            worker.runtime_state.run_with_cache(torch.ones(1, length))
        worker._collect_active_edits = lambda: ["active"]
        worker.runtime_state.run_with_cache(torch.ones(1, 3))
    assert seen == [None, None, None, [], None]
    assert meter.raw_prefix_identity["shape"] == [1, 2]
    assert meter.counts["continuation"]["completed"] == 3


def test_recovery_binds_previous_attempt_and_verifies_boundary(tmp_path):
    parent = ROOT / "structural_rescue_matched_v1_20261212_attempt2"
    target = tmp_path / "recovery"
    bench.main(["--prepare", "--structure-only", "--recover-first-b1", str(parent),
                "--checkpoint-manifest", str(parent / "manifest.json"), "--output-dir", str(target)])
    spec = json.loads((target / "manifest.json").read_bytes())
    recovery = spec.pop("recovery")
    assert recovery["mode"] == "repair_b1_only" and recovery["max_new_provider_calls"] == 0
    assert recovery["prior_provider_calls"] == 2
    _, row = matched.recovery_input(parent, spec)
    packet = json.loads((parent / (row["case_id"] + "_observation.json")).read_bytes())
    raw = row["policies"]["b0"]["baseline_logits_sha256"][0]
    matched.verify_recovery_alignment(row, row, packet, raw)
    for bad, obs, logits in ((dict(row, prefix="other"), packet, raw),
                             (row, dict(packet, recipes=[]), raw), (row, packet, "other")):
        with pytest.raises(ValueError, match="cannot reuse"):
            matched.verify_recovery_alignment(row, bad, obs, logits)
    with pytest.raises(ValueError, match="incompatible"):
        matched.recovery_input(parent, dict(spec, selector_prompt="other"))
    report = json.loads((parent / "results.json").read_bytes())
    report["manifest_sha256"] = hashlib.sha256((target / "manifest.json").read_bytes()).hexdigest()
    (target / "results.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="verified B1"):
        matched.recovery_input(target, spec)
    report["status"] = "b1_recovered"
    report["cases"][0]["policies"]["b1"].update(status="ok", state_restored=True)
    report["cases"][0]["recovery_alignment_verified"] = True
    (target / "results.json").write_text(json.dumps(report))
    resume, _ = matched.recovery_input(target, spec)
    assert resume["mode"] == "continue_after_repair" and resume["max_new_provider_calls"] == 22
