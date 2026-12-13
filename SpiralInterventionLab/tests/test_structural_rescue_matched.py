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
        if manifest.get("version") == "structure_only_matched_v1":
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
