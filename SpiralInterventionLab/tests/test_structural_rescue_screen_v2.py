import hashlib
import json

import pytest

from SpiralInterventionLab.examples import run_hygiene
from SpiralInterventionLab.examples import structural_rescue2_treatment as treat
from SpiralInterventionLab.examples import structural_rescue_screen_v2 as screen2


def treatment(**changes):
    """A treatment with every required key, frozen for this evaluator (values are placeholders)."""
    return {**{key: None for key in treat.REQUIRED_KEYS}, "version": treat.VERSION,
            "evaluator_sha256": run_hygiene.evaluator_sha256(), "r_star": 0.08, **changes}


def test_screen2_quotas_follow_generation_order_and_ids_are_fresh():
    kept, excluded = screen2.candidates()
    assert len(kept) == 144 and not excluded and kept[0].case_id == "s2_000"
    rows = [{"case_id": f"s2_{i:03d}", "boundary_found": i % 5 != 0, "joint_success": i % 3 != 0}
            for i in range(80)]
    chosen = screen2.select(rows)
    assert len(chosen["rescue"]) == 12 and len(chosen["harm"]) == 24
    assert chosen["rescue"] == sorted(chosen["rescue"]) and not set(chosen["rescue"]) & set(chosen["harm"])
    assert screen2.manifest_bytes(treatment()) == screen2.manifest_bytes(treatment())
    assert screen2.manifest_bytes(treatment()) != screen2.manifest_bytes(treatment(r_star=0.1))


def test_screen2_refuses_anything_but_a_complete_v2_treatment_for_this_evaluator(tmp_path):
    incomplete = {k: v for k, v in treatment().items() if k != "datasheets"}
    for bad, message in ((treatment(version="structural_rescue2_treatment_v1"), "treatment_is_not"),
                         ({"r_star": 0.08}, "treatment_is_not"), ([], "treatment_is_not"),
                         (incomplete, "treatment_lacks:datasheets"),
                         (treatment(evaluator_sha256="0" * 64), "evaluator")):
        with pytest.raises(ValueError, match=message):
            screen2.manifest_bytes(bad)
    # --prepare refuses before it creates the run directory.
    path = tmp_path / "treatment.json"
    path.write_text(json.dumps({"r_star": 0.08}))
    with pytest.raises(ValueError, match="treatment_is_not"):
        screen2.main(["--output-dir", str(tmp_path / "run"), "--prepare", "--treatment", str(path)])
    assert not (tmp_path / "run").exists()


def test_screen2_selection_is_rebuilt_and_bound(tmp_path):
    frozen = treatment()
    (tmp_path / "manifest.json").write_bytes(screen2.manifest_bytes(frozen))
    rows = [{"case_id": f"s2_{i:03d}", "boundary_found": True, "joint_success": i >= 12} for i in range(36)]
    results = {"status": "complete", "manifest_sha256": hashlib.sha256(screen2.manifest_bytes(frozen)).hexdigest(),
               "rows": rows, "selected": screen2.select(rows)}
    (tmp_path / "results.json").write_text(json.dumps(results))
    rescue, harm, binding = screen2.selected_cases(tmp_path, frozen)
    assert [c.split for c in rescue] == ["rescue"] * 12 and [c.split for c in harm] == ["harm"] * 24
    assert binding["rescue"][0] == "s2_000"
    with pytest.raises(ValueError, match="differs"):
        screen2.selected_cases(tmp_path, treatment(r_star=0.1))
    results["selected"] = {"rescue": [], "harm": []}
    (tmp_path / "results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError, match="rule"):
        screen2.selected_cases(tmp_path, frozen)
