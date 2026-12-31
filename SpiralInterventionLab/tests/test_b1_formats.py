import hashlib
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from SpiralInterventionLab.tests.test_structural_contract import contract_worker
from scripts import compare_structure_b1_formats as study


def test_suffix_checks_distinguish_format_hint_and_restart():
    prefix = " Felix takes the badge to Ilse"
    hint = "Begin with a finite clause."
    clean = study.diagnostics(prefix, hint, prefix + " before noon.")
    assert not any(clean[k] for k in ("format_echo", "hint_copy", "prefix_restart"))
    echo = study.diagnostics(prefix, hint, prefix + "[Writing advice: Begin with a finite verb.")
    assert echo["format_echo"] and echo["hint_copy"] and not echo["prefix_restart"]
    restart = study.diagnostics(prefix, hint, prefix + "\n" + prefix)
    assert restart["prefix_restart"] and not restart["format_echo"]
    with pytest.raises(ValueError, match="prefix changed"):
        study.diagnostics(prefix, hint, "another text")


@pytest.mark.parametrize("name", study.FORMATS)
def test_format_keeps_hint_context_only_and_checks_tokens(name, tmp_path, monkeypatch):
    worker = contract_worker()
    meter = study.bench.Meter(worker, deadline=time.monotonic()+30, disk_path=tmp_path)
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=20 * 2**30))
    before = study.bench.state_identity(worker)
    meter.boundary_length = worker._current_token_tensor().shape[-1]
    case = {"prefix": worker.final_text(), "hint": "Keep clauses parallel.", "controls": {}}
    text = study.FORMATS[name].format(hint=case["hint"])
    assert text.count(case["hint"]) == int(name != "b0")
    with study.bench.matched.presentation_context(worker, meter, text):
        case["inputs"] = {name: study.bench.tensor_identity(worker._current_token_tensor())}
        assert worker.final_text() == case["prefix"]
    if name == "original":
        with study.bench.matched.hint_context(worker, meter, case["hint"]):
            assert study.bench.tensor_identity(worker._current_token_tensor()) == case["inputs"][name]
    task = SimpleNamespace(evaluate=lambda text: dict(output=text, joint_success=False, role_status="unknown",
        constraint_violations=[], missing=[], forbidden=[], evaluator="toy"))
    record = {}
    with meter.install():
        study.run_arm(worker, meter, task, case, name, record)
        assert record["status"] == "ok" and record["state_restored"]
        assert record["forwards"]["diagnostic"] == {"attempted": 3, "completed": 3}
        assert study.bench.state_identity(worker) == before
        case["inputs"][name]["sha256"] = "drift"
        with pytest.raises(ValueError, match="before decode"):
            study.run_arm(worker, meter, task, case, name, {})
        assert not meter.counts and study.bench.state_identity(worker) == before


def test_freeze_and_first_failure_are_not_overwritten(tmp_path, monkeypatch):
    for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(flag, "1")
    monkeypatch.setattr(study, "build_plan", lambda _: {"wall_seconds": 900, "disk_floor_gib": 10})
    monkeypatch.setattr(study.bench.Meter, "check_limits", Mock(side_effect=RuntimeError("gate")))
    out = tmp_path / "study"
    args = ["--output-dir", str(out), "--worker-model-path", str(tmp_path)]
    study.main(args + ["--prepare"])
    digest = hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="mismatch"):
        study.main(args + ["--run", "--manifest-sha256", "changed"])
    assert not (out / "results.json").exists()
    run = args + ["--run", "--manifest-sha256", digest]
    with pytest.raises(RuntimeError, match="gate"):
        study.main(run)
    first = (out / "results.json").read_bytes()
    assert json.loads(first)["status"] == "error"
    with pytest.raises(FileExistsError):
        study.main(run)
    assert (out / "results.json").read_bytes() == first


@pytest.mark.parametrize("mismatch", [True, False])
def test_boundary_failure_retains_the_actual_prefix(mismatch, monkeypatch):
    worker = contract_worker()
    monkeypatch.setattr(worker, "done", lambda: True)
    observed = study.bench.tensor_identity(worker._current_token_tensor())
    row = {"tokens_identity": {} if mismatch else observed, "prefix": worker.final_text()}
    align = Mock(side_effect=RuntimeError("alignment failed"))
    monkeypatch.setattr(study.bench.clause_specificity, "align_cache", align)
    record = {}
    with pytest.raises(ValueError if mismatch else RuntimeError,
                       match="different prefix" if mismatch else "alignment failed"):
        study.replay.align_boundary(worker, SimpleNamespace(), row, record)
    assert record["prefix"] == observed
    assert align.call_count == int(not mismatch)


def test_archived_formats_are_paired_and_rescore_without_model_or_provider():
    directory = study.replay.ROOT / "results/structure_b1_formats_20261213"
    manifest = (directory / "manifest.json").read_bytes()
    plan = json.loads(manifest)
    receipt = json.loads((directory / "results.json").read_bytes())
    assert receipt["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
    assert receipt["status"] == "complete" and receipt["provider_calls"] == 0
    assert receipt["checkpoint_sha256_verified"] == plan["checkpoint_sha256"]
    spec, original = study.replay.source_study()
    assert plan["source_sha256"] == study.replay.RECEIPT
    assert plan["replay_sha256"] == study.replay.sha(study.REFERENCE) == study.REFERENCE_SHA
    prior = json.loads(study.REFERENCE.read_bytes())
    assert prior["source_sha256"] == plan["source_sha256"] and prior["status"] == "complete"
    assert plan["excluded"] == [{"case_id": "structure_001", "reason": "no_validated_hint"}]
    assert [c["case_id"] for c in plan["cases"]] == ["structure_000", "structure_002"]
    assert plan["order"] == list(study.FORMATS) and plan["templates"] == study.FORMATS
    for case, row in zip(plan["cases"], receipt["cases"], strict=True):
        assert row["case_id"] == case["case_id"] and list(row["arms"]) == plan["order"]
        source = next(r for r in original["cases"] if r["case_id"] == case["case_id"])
        assert case["hint"] == source["policies"]["b1"]["prompt_hint"]
        replayed = case["case_id"] == prior["case_id"]
        assert case["original_reference"] == ("offline_replay" if replayed else "live")
        controls = {"b0": source["policies"]["b0"],
                    "original": prior["b1"] if replayed else source["policies"]["b1"]}
        assert case["controls"] == {
            name: {key: value[key] for key in study.CONTROL_FIELDS} for name, value in controls.items()}
        assert row["setup"]["prefix"] == source["tokens_identity"] == case["inputs"]["b0"]
        frozen = next(c for c in spec["cases"] if c["case_id"] == case["case_id"])
        task = study.bench.SurfaceV2Env(study.task_from(frozen).case)
        task.reset(0)
        for name, arm in row["arms"].items():
            assert arm["status"] == "ok" and arm["state_restored"]
            assert arm["input"] == case["inputs"][name]
            assert all(v["attempted"] == v["completed"] for v in arm["forwards"].values())
            checks = study.diagnostics(case["prefix"], case["hint"], arm["output"])
            checks.update(case["controls"].get(name, {}))
            assert all(arm[k] == value for k, value in checks.items())
            score = task.evaluate(arm["output"])
            for key in ("joint_success", "role_status", "constraint_violations", "missing", "forbidden"):
                assert score[key] == arm[key]
        assert len({row["arms"][k]["added_tokens"] for k in ("original", "space", "answer_tag")}) == 1
    assert study.summarize(receipt["cases"]) == receipt["summary"]
