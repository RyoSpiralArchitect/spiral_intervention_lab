import hashlib
import json

import pytest

from SpiralInterventionLab.examples import structural_controller_sampling as sampling
from SpiralInterventionLab.examples import structural_rescue_benchmark_v2 as v2
from SpiralInterventionLab.runtime.response_probe import identity
from SpiralInterventionLab.tests.test_structural_controller_sampling import (
    CAP, FakeClient, argv, frozen, prepare, results, run, sha256, table_row, write_table,
)
from SpiralInterventionLab.tests.test_structural_controller_sampling import harness  # noqa: F401 (pytest fixture)


def test_a_modified_tree_is_refused_at_prepare_and_at_run(harness):
    calls = []

    def git(*args):
        calls.append(args)
        return " M SpiralInterventionLab/runtime/reach_datasheet.py"

    harness.monkeypatch.setattr(sampling.run_hygiene, "_git", git)
    clean_only = [a for a in argv(harness, "dirty") if a != "--allow-dirty"]
    with pytest.raises(RuntimeError, match="modified_git_tree"):
        sampling.main([*clean_only, "--prepare"])
    with pytest.raises(RuntimeError, match="modified_git_tree"):
        sampling.main([*clean_only, "--run", "--manifest-sha256", "0" * 64])
    assert calls == [("status", "--porcelain", "--untracked-files=no")] * 2
    assert not (harness.tmp / "dirty").exists()


def test_sources_are_captured_before_any_call_and_the_manifest_pins_the_code(harness):
    log = []
    real = sampling.capture_sources
    harness.monkeypatch.setattr(sampling, "capture_sources", lambda output: log.append("capture") or real(output))
    assert run(harness, FakeClient(log=log)) == 0
    assert log[0] == "capture" and log.count("capture") == 1 and "create" in log
    out = harness.tmp / "sampling"
    plan = json.loads((out / "execution_plan.json").read_text())
    assert plan["manifest_sha256"] == sha256(out / "manifest.json") == results(harness)["manifest_sha256"]
    assert (out / "source_snapshot.tgz").is_file() and (out / "environment.json").is_file()
    pinned = frozen(harness)["code_sha256"]
    assert sorted(pinned) == sorted(sampling.PINNED_SOURCES)
    for path in sampling.PINNED_SOURCES:
        assert pinned[path] == sha256(sampling.REPO / path) == plan["code_sha256"][path]
    assert "examples/structural_controller_sampling.py" in sampling.PINNED_SOURCES[0]


def test_every_distinct_packet_is_stored_and_sent_byte_for_byte(harness):
    client = FakeClient()
    assert run(harness, client) == 0
    out = harness.tmp / "sampling"
    files = {path.stem: path.read_text() for path in (out / "packets").iterdir()}
    manifest = frozen(harness)
    # controller and controller_mechanics see the same packet; controller_datasheet sees packet v3.
    assert len(files) == 3 * 2
    for case_id, by_arm in manifest["packet_sha256"].items():
        assert by_arm["controller"] == by_arm["controller_mechanics"] != by_arm["controller_datasheet"]
        for packet_sha in by_arm.values():
            assert identity("packet:", json.loads(files[packet_sha[len("packet:"):]])) == packet_sha
    rows = results(harness)["choices"]
    assert len(rows) == len(client.created) == 27
    for request, row in zip(client.created, rows):
        assert row["packet_sha256"] == manifest["packet_sha256"][row["case_id"]][row["arm"]]
        assert request["input"] == "JSON packet:\n" + files[row["packet_sha256"][len("packet:"):]]
        assert request["instructions"] == manifest["system_prompts"][row["arm"]]
        assert request["max_output_tokens"] == sampling.MAX_OUTPUT_TOKENS


def test_run_refuses_a_stored_packet_that_changed_after_prepare(harness):
    digest = prepare(harness)
    stored = next((harness.tmp / "sampling" / "packets").iterdir())
    stored.write_text(stored.read_text().replace("Ann", "Anna"))
    harness.monkeypatch.setattr(sampling, "make_client", lambda: pytest.fail("no client before the checks"))
    with pytest.raises(ValueError, match="stored_packet_missing_or_changed:" + stored.stem):
        sampling.main([*argv(harness, "sampling"), "--run", "--manifest-sha256", digest])
    assert not (harness.tmp / "sampling" / "results.json").exists()


def test_the_manifest_states_the_stop_and_replay_rules():
    assert sampling.RETRY_RULE.startswith("one_retry_after_5_s_only_when_no_response_arrived")
    assert "still_fails_after_that_retry_is_persisted_and_stops_the_run" in sampling.RETRY_RULE
    assert "continues_past_invalid_outputs_and_isolated_non_transient_call_errors" in sampling.MISSING_DATA_RULE
    assert "after_3_consecutive_failed_calls_of_any_kind_overall_or_within_one_arm" in sampling.MISSING_DATA_RULE
    assert "error_rows_included_is_final_and_never_asked_again" in sampling.REPLAY_RULE


# ---------------------------------------------------------------- PR #39 test-retest


def pr39_table(h, name, rows, *, broken=None):
    """A table whose manifest references a receipt holding a PR #39-style controller trace per case."""
    plain = hashlib.sha256(sampling.prompt("controller", CAP).encode()).hexdigest()
    traces = []
    for case in rows + [table_row("not_in_table", 9)]:
        shown = sampling.arm_packet("controller", case["packets"][f"{CAP:.2f}"], case, None, opaque=False)
        traces.append({"case_id": case["case_id"], "policies": {"controller": {"selection": {
            "packet_sha256": "packet:" + "0" * 24 if case["case_id"] == broken else identity("packet:", shown),
            "system_prompt_sha256": plain, "response_metadata": {"response_id": f"resp_old_{case['case_id']}"}}}}})
    receipt = h.tmp / f"{name}_receipt.json"
    receipt.write_text(json.dumps({"cases": traces + [{"case_id": "no_controller", "policies": {"b0": {}}}]}))
    h.table = write_table(h.tmp / name, {"part_000_002_r1": ("complete", rows)}, cases=2,
                          references={str(receipt): sha256(receipt)})
    return receipt


def test_the_controller_packet_must_match_pr39_before_any_call_is_paid_for(harness):
    receipt = pr39_table(harness, "matching", [table_row("c0", 0), table_row("c1", 1)])
    prepare(harness, "matched")
    assert frozen(harness, "matched")["pr39_packet_check"] == {
        "reference_traces": 3, "compared": 2, "matched": 2, "not_sampled": ["not_in_table"], "other_prompt": [],
        "skipped": None}
    # Opaque case IDs cannot match by construction: the check is skipped and says so.
    prepare(harness, "opaque", "--opaque-case-ids")
    assert frozen(harness, "opaque")["pr39_packet_check"]["skipped"] == "opaque_case_ids"
    # A receipt that changed since the table was frozen is refused.
    receipt.write_text(receipt.read_text() + "\n")
    with pytest.raises(ValueError, match="reference_receipt_changed"):
        prepare(harness, "changed")
    pr39_table(harness, "differing", [table_row("c0", 0), table_row("c1", 1)], broken="c1")
    with pytest.raises(ValueError, match="differs_from_the_pr39_controller_trace:c1"):
        prepare(harness, "differs")
    assert not (harness.tmp / "differs").exists()


def test_pr39_snapshots_are_looked_up_once_each_and_never_stop_the_run(harness):
    pr39_table(harness, "snapshots", [table_row("c0", 0), table_row("c1", 1)])
    log = []
    real = sampling.capture_sources
    harness.monkeypatch.setattr(sampling, "capture_sources", lambda output: log.append("capture") or real(output))
    client = FakeClient(models={"resp_old_c0": "gpt-5.6-luna-2026-10-01"}, log=log)
    assert run(harness, client) == 0
    report = results(harness)
    assert report["status"] == "complete"
    assert report["pr39_resolved_models"] == {"resp_old_c0": "gpt-5.6-luna-2026-10-01",
                                              "resp_old_c1": "error:LookupError",
                                              "resp_old_not_in_table": "error:LookupError"}
    assert client.retrieved == ["resp_old_c0", "resp_old_c1", "resp_old_not_in_table"]
    assert log.index("capture") < log.index("retrieve") < log.index("create")
    assert frozen(harness)["pr39_snapshot_rule"] == sampling.PR39_SNAPSHOT_RULE


def test_reference_traces_read_the_pr39_receipts():
    path = "results/structural_rescue_contract_20261103/rescue/results.json"
    traces = sampling.reference_traces({path: sha256(sampling.REPO / path)})
    assert len(traces) == 7 and all(t["response_id"].startswith("resp_") for t in traces)
    assert {t["system_prompt_sha256"] for t in traces} == {hashlib.sha256(v2.SYSTEM_PROMPT.encode()).hexdigest()}
    assert all(t["packet_sha256"].startswith("packet:") and t["receipt"] == path for t in traces)
