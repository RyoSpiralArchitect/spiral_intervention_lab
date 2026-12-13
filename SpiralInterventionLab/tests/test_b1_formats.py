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
