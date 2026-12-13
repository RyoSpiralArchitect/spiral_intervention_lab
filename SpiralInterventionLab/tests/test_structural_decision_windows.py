import json
from pathlib import Path

import pytest

from scripts.audit_structural_decision_windows import first_comma_signal, sha


ROOT = Path(__file__).resolve().parents[2] / "results"
SOURCE = ("In order to eat before supper, Yusuf should send the ticket to Ugo, "
          "with Lars taking the drawing to Stefan.")


@pytest.mark.parametrize("text,signal", [
    ("Yusuf sends the ticket to Ugo, Lars takes", "single_name"),
    ("Yusuf sends the ticket to Ugo before supper, Lars", "single_name"),
    ("Yusuf sends the ticket to Ugo before noon, Lars", "unverified_first_clause"),
    ("Yusuf sends the ticket to Ugo, Ilse takes", "split_or_ambiguous"),
    ("Yusuf sends the ticket to Ugo, while Lars", "other"),
    ("Yusuf sends the ticket to Ugo.", "no_comma"),
    ("Yusuf sends Lars the drawing to Stefan, Lars", "unverified_first_clause"),
])
def test_saved_text_window_does_not_consult_later_clause(text, signal):
    def encode(value):
        return value.replace(",", " ,").replace("Ilse", "Il se").split()

    def decode(ids):
        return " ".join(ids).replace(" ,", ",").replace("Il se", "Ilse")

    names = {name: encode(name) for name in ("Lars", "Ilse")}
    assert first_comma_signal(SOURCE, text, encode, decode, names) == signal


def test_retokenization_must_preserve_prefix_before_counting_a_name():
    prefix = "Yusuf sends the ticket to Ugo,"
    text = prefix + " Lars"
    encodings = {prefix: [1], text: [2, 3]}
    def decode(tokens):
        return prefix if tokens == [1] else text
    assert first_comma_signal(SOURCE, text, encodings.get, decode, {"Lars": [3]}) == "unaligned_text"


def test_screen_breakdown_is_scoped_to_frozen_axes_not_extra_rescues():
    axes = json.loads((ROOT / "structural_rescue_axes_20261212.json").read_bytes())
    audit = json.loads((ROOT / "structural_rescue_decision_windows_20261214.json").read_bytes())
    assert not audit["production_apply_allowed"] and audit["new_model_calls"] == 0
    assert audit["tokenizer_sha256"] == axes["tokenizer_sha256"]
    for screen in audit["screens"]:
        run, = (r for r in axes["runs"] if r["run"] == screen["run"])
        assert all(screen[k] == run[k] for k in ("manifest_sha256", "results_sha256"))
        rows = run["cases"]
        splices = [r for r in rows if r["arms"]["b0"]["clause_joins"] == ["comma_splice"]]
        assert [r["case_id"] for r in screen["splices"]] == [r["case_id"] for r in splices]
        assert len(splices) == screen["counts"]["splice_surface_pass"]
        assert all(r["arms"]["b0"]["surface_v2_pass"] for r in splices)
        assert screen["counts"]["axes_fail"] == sum(not r["arms"]["b0"]["joint_success"] for r in rows)


def test_stopped_lineages_share_three_selector_inputs_and_no_b0_failure_in_common():
    dirs = [ROOT / f"structural_rescue_matched_v1_{suffix}"
            for suffix in ("20261212_continued", "20261213_attempt2")]
    a, b = [json.loads((d / "results.json").read_bytes()) for d in dirs]
    assert a["status"] == b["status"] == "error"
    assert a["checkpoint_sha256_verified"] == b["checkpoint_sha256_verified"]
    assert (len(a["cases"]), len(b["cases"])) == (4, 3)
    for left, right in zip(a["cases"][:3], b["cases"], strict=True):
        for field in ("case_id", "tokens_identity", "prefix", "recipe_ids"):
            assert left[field] == right[field]
        packets = [(d / (left["case_id"] + "_observation.json")).read_bytes() for d in dirs]
        assert packets[0] == packets[1]
        digest = sha(json.dumps(json.loads(packets[0]), sort_keys=True).encode())
        x, y = left["policies"], right["policies"]
        assert x["b0"]["joint_success"] and y["b0"]["joint_success"]
        for field in ("output", "baseline_logits_sha256"):
            assert x["b0"][field] == y["b0"][field]
        for field in ("model", "packet_sha256", "system_prompt_sha256"):
            assert x["controller"]["selection"][field] == y["controller"]["selection"][field]
        for arm in (x["fixed_routed"], x["controller"], y["fixed_routed"], y["controller"]):
            assert arm["observation_sha256"] == digest
            assert arm["selection"]["status"] == "selected" and arm["state_restored"]
            for field in ("selected_recipe_id", "command", "readout", "output"):
                assert arm[field] == x["controller"][field]
