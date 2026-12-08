import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from SpiralInterventionLab.examples import structural_controller_sampling as sampling
from SpiralInterventionLab.examples import structural_rescue_benchmark_v2 as v2
from SpiralInterventionLab.examples.structural_table_io import load_table
from SpiralInterventionLab.runtime import reach_datasheet
from SpiralInterventionLab.runtime.response_probe import identity

RECEIPTS = Path(__file__).resolve().parents[2] / "results" / "structural_rescue_contract_20261103"
CAP, B0, COMMA, PERIOD, AND = 0.08, 1603, 11, 13, 323
NOOP = '{"decision":"noop"}'


# ---------------------------------------------------------------- shared fakes (no model, no network)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recipes(case_id: str) -> list[dict]:
    patch = {"recipe_id": f"{case_id}:patch", "kind": "patch", "component": "common_orthogonal",
             "sources": [{"token_id": COMMA, "piece": ","}, {"token_id": AND, "piece": " and"}]}
    return [patch] + [{"recipe_id": f"{case_id}:{name}", "kind": "readout", "component": "readout",
                       "sources": [{"token_id": token, "piece": piece}]}
                      for name, token, piece in (("comma", COMMA, ","), ("period", PERIOD, "."))]


def table_row(case_id: str, index: int, *, status: str = "ok", boundary: bool = True,
              push_error: str | None = None) -> dict:
    """A first-token table row in the runner's format, with its packet stored at CAP."""
    row = {"case_id": case_id, "split": "rescue", "pool_index": index, "status": status,
           "boundary_found": boundary, "pushes": [], "outcomes": [], "packets": {}}
    if status == "error":
        return {**row, "error_type": "RuntimeError", "error": "observation_failed"}
    if not boundary:
        return row
    offered = recipes(case_id)
    readout = [{"token_id": COMMA, "gap_to_top1": 1.5, "is_greedy_token": False},
               {"token_id": PERIOD, "gap_to_top1": 3.0, "is_greedy_token": False}]
    pushes = []
    for recipe in offered:
        if recipe["recipe_id"] == push_error:
            pushes.append({**recipe, "cap": CAP, "status": "error", "error_type": "RuntimeError",
                           "error": "push_failed"})
        else:
            first = recipe["sources"][0]["token_id"] if recipe["kind"] == "readout" else B0
            pushes.append({**recipe, "cap": CAP, "status": "ok", "first_token_id": first})
    row.update(b0={"first_token_id": B0, "joint_success": False, "output": " Ann sends the key to Bo before noon."},
               b0_winner_id=B0, structure_readout=readout,
               eligible_sources=[{"token_id": COMMA, "piece": ","}, {"token_id": PERIOD, "piece": "."}],
               pushes=pushes, packet_forwards={}, decomposition_mismatches=[COMMA] if status == "invalid" else [],
               packets={f"{CAP:.2f}": {"version": "structural_rescue_choice_v2", "case_id": case_id,
                                       "generated_tail": " Ann sends the key to Bo", "structure_readout": readout,
                                       "recipes": offered}})
    return row


def write_table(root: Path, parts: dict[str, tuple[str, list[dict]]], *, cases: int = 3,
                references: dict | None = None) -> Path:
    """Parts in the table runner's layout, as structural_table_io.load_table reads them."""
    root.mkdir(parents=True)
    manifest = {"version": "structural_first_token_table_v1", "cases": [{} for _ in range(cases)], "caps": [CAP],
                "packet_caps": [CAP], "evaluator_sha256": "e", "references": references or {}}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    digest = sha256(root / "manifest.json")
    code = b"x = 1\n"
    for name, (status, rows) in parts.items():
        part = root / name
        part.mkdir()
        with tarfile.open(part / "source_snapshot.tgz", "w:gz") as archive:
            member = tarfile.TarInfo("SpiralInterventionLab/a.py")
            member.size = len(code)
            archive.addfile(member, io.BytesIO(code))
        (part / "execution_plan.json").write_text(json.dumps({
            "manifest_sha256": digest, "code_sha256": {"SpiralInterventionLab/a.py": hashlib.sha256(code).hexdigest()},
            "device": "mps", "dtype": "float16", "mps_memory_fraction": 0.85, "evaluator_sha256": "e",
            "startup": {"user_site": False}}))
        (part / "environment.json").write_text(json.dumps({"torch": "2"}))
        (part / "results.json").write_text(json.dumps({
            "manifest_sha256": digest, "status": status, "cases": rows, "checkpoint_sha256_verified": {"m": "1"},
            "imported_repo_modules_sha256": {"SpiralInterventionLab/a.py": "h"}}))
    return root


class HTTPError(Exception):
    def __init__(self, status: int):
        super().__init__(f"status {status}")
        self.status_code = status


class APITimeoutError(Exception):
    pass


class FakeClient:
    """openai.OpenAI as the sampler uses it. responses.create answers from a script (or a function of the
    request), noop once the script is used up; responses.retrieve looks earlier responses up in ``models``."""

    def __init__(self, *script, answer=None, models=None, log=None):
        self.script, self.answer, self.models = list(script), answer, models or {}
        self.log = log if log is not None else []
        self.created, self.retrieved = [], []
        self.responses = self

    def create(self, **request):
        self.created.append(request)
        self.log.append("create")
        item = self.answer(request) if self.answer else (self.script.pop(0) if self.script else NOOP)
        if isinstance(item, BaseException):
            raise item
        text, model = item if isinstance(item, tuple) else (item, "snap-1")
        return SimpleNamespace(output_text=text, model=model, id=f"resp_new_{len(self.created)}",
                               status="completed", incomplete_details=None, usage=None)

    def retrieve(self, response_id):
        self.retrieved.append(response_id)
        self.log.append("retrieve")
        if response_id not in self.models:
            raise LookupError(response_id)
        return SimpleNamespace(model=self.models[response_id])


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setattr(sampling, "RETRY_SECONDS", 0)
    monkeypatch.setattr(sampling.run_hygiene, "provenance", lambda: {"git_head": "test"})
    rows = [table_row("c0", 0), table_row("c1", 1), table_row("c2", 2)]
    sheet = tmp_path / "sheet.json"
    sheet.write_text(json.dumps(reach_datasheet.build([], cap=CAP, provenance={}), indent=2, sort_keys=True) + "\n")
    return SimpleNamespace(tmp=tmp_path, monkeypatch=monkeypatch, sheet=sheet,
                           table=write_table(tmp_path / "table", {"part_000_003_r1": ("complete", rows)}))


def argv(h, out: str, *extra: str) -> list[str]:
    return ["--table-dir", str(h.table), "--datasheets", str(h.sheet), "--cap", "0.08",
            "--output-dir", str(h.tmp / out), "--allow-dirty", *extra]


def prepare(h, out: str = "sampling", *extra: str) -> str:
    assert sampling.main([*argv(h, out, *extra), "--prepare"]) == 0
    return sha256(h.tmp / out / "manifest.json")


def run(h, client, out: str = "sampling", *extra: str, replay: Path | None = None) -> int:
    h.monkeypatch.setattr(sampling, "make_client", lambda: client)
    digest = prepare(h, out, *extra)
    more = ["--replay-from", str(replay)] if replay else []
    return sampling.main([*argv(h, out, *extra), "--run", "--manifest-sha256", digest, *more])


def results(h, out: str = "sampling") -> dict:
    return json.loads((h.tmp / out / "results.json").read_text())


def frozen(h, out: str = "sampling") -> dict:
    return json.loads((h.tmp / out / "manifest.json").read_text())


# ---------------------------------------------------------------- prompts and packets


def test_the_plain_arm_is_the_pr39_prompt_and_packet():
    assert sampling.prompt("controller", 0.08) == v2.SYSTEM_PROMPT
    assert "0.12 of the" in sampling.prompt("controller", 0.12)
    assert sampling.prompt("controller_datasheet", 0.08).startswith(sampling.prompt("controller_mechanics", 0.08))
    stored = json.loads((RECEIPTS / "rescue" / "gen_058_observation.json").read_text())
    trace = next(c for c in json.loads((RECEIPTS / "rescue" / "results.json").read_text())["cases"]
                 if c["case_id"] == "gen_058")["policies"]["controller"]["selection"]
    case = {"case_id": "gen_058", "structure_readout": stored["structure_readout"]}
    assert identity("packet:", sampling.arm_packet("controller", stored, case, None, opaque=False)) \
        == trace["packet_sha256"]


def test_mechanics_states_only_facts_true_by_construction_and_the_datasheet_explains_every_band():
    flat = lambda text: " ".join(text.split())
    mechanics = flat(sampling.MECHANICS)
    assert "The edit acts on the next token only" in mechanics
    assert "If the next token stays the same, the whole continuation is identical to noop." in mechanics
    assert "A target that is sentence-final punctuation ends the answer" in mechanics
    # Neither the already-top claim nor the empirical calibration claim is shown as a fact.
    assert "already" not in mechanics and "calibration" not in mechanics and "cannot" not in mechanics
    datasheet = flat(sampling.DATASHEET)
    assert "describes those prompts, not this one" in datasheet
    for band in ("likely (gap below min)", "borderline (between min and max)", "unlikely (at or above max)",
                 f"uncalibrated (fewer than {reach_datasheet.MIN_N} calibration pushes)",
                 "already_top (the target is already the top token here;"):
        assert band in datasheet
    assert sampling.prompt("controller_datasheet", CAP) == v2.SYSTEM_PROMPT + sampling.MECHANICS + sampling.DATASHEET


def test_datasheet_arm_adds_entries_and_opaque_ids_hide_the_split():
    stored = json.loads((RECEIPTS / "rescue" / "gen_058_observation.json").read_text())
    case = {"case_id": "gen_058", "structure_readout": stored["structure_readout"], "b0_winner_id": 1603,
            "eligible_sources": [{"token_id": r["sources"][0]["token_id"]} for r in stored["recipes"]
                                 if r["kind"] == "readout"]}
    sheet = reach_datasheet.build([], cap=0.08, provenance={})
    shown = sampling.arm_packet("controller_datasheet", stored, case, sheet, opaque=True)
    assert shown["case_id"] == sampling.opaque_id("gen_058") and "gen" not in shown["case_id"]
    readouts = [r for r in shown["recipes"] if r["kind"] == "readout"]
    assert [r["datasheet"]["reach"] for r in readouts] == ["uncalibrated"] * 3
    assert [r["datasheet"]["ends_output"] for r in readouts] == [False, False, True]
    assert all("datasheet" not in r for r in stored["recipes"])
    with pytest.raises(ValueError, match="datasheet_missing_for_case:gen_058"):
        sampling.arm_packet("controller_datasheet", stored, case, None, opaque=True)


def test_leave_one_out_sheets_must_exclude_their_own_case(tmp_path):
    sheets = {case_id: reach_datasheet.build([], cap=CAP, provenance={}, exclude_case=case_id)
              for case_id in ("c0", "c1")}
    path = tmp_path / "loo.json"
    path.write_text(json.dumps(sheets))
    loaded, digest = sampling.sheets_for(path, CAP)
    assert set(loaded) == {"c0", "c1"} and digest == sha256(path)
    path.write_text(json.dumps({**sheets, "c1": sheets["c0"]}))
    with pytest.raises(ValueError, match="does_not_exclude_its_case:c1"):
        sampling.sheets_for(path, CAP)


# ---------------------------------------------------------------- one call


class Provider:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def complete(self, request):
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item, usage={}, metadata={}, raw=SimpleNamespace(model="snap-1"))


def test_one_retry_only_without_a_response_and_the_failure_kind_is_recorded(monkeypatch):
    monkeypatch.setattr(sampling, "RETRY_SECONDS", 0)
    packet = {"recipes": [{"recipe_id": "r1"}]}
    retried = sampling.ask(Provider(APITimeoutError(), '{"decision":"probe","recipe_id":"r1"}'), "s", packet)
    assert retried["status"] == "selected" and retried["recipe_id"] == "r1" and len(retried["attempts"]) == 1
    assert retried["resolved_model"] == "snap-1" and "failure" not in retried
    outage = sampling.ask(Provider(HTTPError(503), HTTPError(400)), "s", packet)
    assert outage["status"] == "error" and outage["failure"] == "after_transport_retry"
    assert [a["http_status"] for a in outage["attempts"]] == [503, 400]
    failed = sampling.ask(Provider(HTTPError(400)), "s", packet)
    assert failed["status"] == "error" and failed["failure"] == "non_transient" and failed["recipe_id"] is None
    invalid = sampling.ask(Provider('{"decision":"probe","recipe_id":"other"}'), "s", packet)
    assert invalid["status"] == "invalid" and invalid["response"] and "failure" not in invalid
    assert sampling.ask(Provider(NOOP), "s", packet)["status"] == "noop"
    assert sampling.transient(HTTPError(429)) and sampling.transient(APITimeoutError())
    assert not sampling.transient(HTTPError(400))


# ---------------------------------------------------------------- which cases


def test_cases_come_from_the_shared_selector_and_the_binding_is_frozen(harness):
    # Range 0:4 stopped with an error after case 1 failed; its rerun of 1:2 completed case 1.
    harness.table = write_table(harness.tmp / "reran", {
        "part_000_004_r1": ("error", [table_row("c0", 0), table_row("c1", 1, status="error"),
                                      table_row("c2", 2, status="invalid"), table_row("c3", 3, boundary=False)]),
        "part_001_002_r2": ("complete", [table_row("c1", 1)])}, cases=4)
    client = FakeClient()
    assert run(harness, client) == 0
    table = frozen(harness)["table"]
    # One row per pool index; the invalid case, the errored attempt and the case without a boundary are never sampled.
    assert table["sampled_cases"] == [{"pool_index": 0, "case_id": "c0"}, {"pool_index": 1, "case_id": "c1"}]
    assert table["chosen_parts"] == {"0": "part_000_004_r1", "1": "part_001_002_r2",
                                     "2": "part_000_004_r1", "3": "part_000_004_r1"}
    assert table["invalid_cases"] == ["c2"]
    assert [(e["case_id"], e["part"]) for e in table["case_errors"]] == [("c1", "part_000_004_r1")]
    assert table["table_parts"] == {name: sha256(harness.table / name / "results.json")
                                    for name in ("part_000_004_r1", "part_001_002_r2")}
    assert table["table_manifest_sha256"] == sha256(harness.table / "manifest.json")
    # The shared selector's whole binding is frozen, so the analyzer can compare it key by key.
    _manifest, _cases, binding = load_table(harness.table)
    assert {k: v for k, v in table.items() if k not in ("table_manifest_sha256", "table_parts", "sampled_cases")} \
        == {k: v for k, v in binding.items() if k != "manifest_sha256"}
    report = results(harness)
    assert report["status"] == "complete" and len(client.created) == 2 * 3 * 3
    assert sorted({r["case_id"] for r in report["choices"]}) == ["c0", "c1"]


def test_a_packet_offering_an_unpushed_recipe_is_refused_before_any_call(harness):
    # An errored push is a measurement (no flip at its cap, by the frozen rule), so it may be offered.
    harness.table = write_table(harness.tmp / "errored_push", {"part_000_002_r1": ("complete", [
        table_row("c0", 0), table_row("c1", 1, push_error="c1:period")])}, cases=2)
    prepare(harness, "a")
    assert (harness.tmp / "a" / "manifest.json").exists()
    # A table that changes after --prepare is refused by --run, before the provider exists.
    harness.table = write_table(harness.tmp / "changed", {"part_000_002_r1": ("complete", [
        table_row("c0", 0), table_row("c1", 1)])}, cases=2)
    digest = prepare(harness, "b")
    part = harness.table / "part_000_002_r1" / "results.json"
    report = json.loads(part.read_text())
    report["cases"][1]["pushes"] = report["cases"][1]["pushes"][:-1]
    part.write_text(json.dumps(report))
    harness.monkeypatch.setattr(sampling, "make_client", lambda: pytest.fail("no client before the checks"))
    with pytest.raises(ValueError, match="offered_recipe_not_pushed:c1:c1:period:not_pushed"):
        sampling.main([*argv(harness, "b"), "--run", "--manifest-sha256", digest])
    assert not (harness.tmp / "b" / "results.json").exists()


def test_a_measured_case_without_a_packet_or_a_cap_without_packets_is_refused(harness):
    row = table_row("c1", 1)
    row["packets"] = {}
    harness.table = write_table(harness.tmp / "no_packet", {"part_000_002_r1": ("complete", [
        table_row("c0", 0), row])}, cases=2)
    with pytest.raises(ValueError, match="measured_case_without_a_packet_at_this_cap:c1"):
        prepare(harness)
    with pytest.raises(ValueError, match="no packets at this cap"):
        sampling.main([*argv(harness, "other_cap"), "--prepare", "--cap", "0.06"])


def test_rows_must_be_exactly_k_per_case_and_arm():
    cases = [{"case_id": "a"}, {"case_id": "b"}]
    rows = [{"case_id": c, "arm": "controller", "sample": s} for c in "ab" for s in range(2)]
    sampling.check_rows(rows, cases, ["controller"], 2)
    for broken in (rows + [rows[0]], rows[:-1], rows + [{"case_id": "a", "arm": "controller", "sample": 2}]):
        with pytest.raises(RuntimeError, match="not_exactly_k"):
            sampling.check_rows(broken, cases, ["controller"], 2)


# ---------------------------------------------------------------- outages and intention to treat


def test_a_call_that_still_fails_after_the_retry_is_persisted_and_stops_the_run(harness):
    client = FakeClient(NOOP, APITimeoutError("read timeout"), HTTPError(503))
    with pytest.raises(RuntimeError, match="failed_after_the_transport_retry"):
        run(harness, client)
    report = results(harness)
    assert report["status"] == "error" and report["error_type"] == "RuntimeError"
    assert len(report["choices"]) == 2 and len(client.created) == 3
    last = report["choices"][-1]
    assert last["status"] == "error" and last["failure"] == "after_transport_retry"
    assert [a["error_type"] for a in last["attempts"]] == ["APITimeoutError", "HTTPError"]


def test_isolated_errors_and_invalid_outputs_are_noops_but_three_failed_calls_in_a_row_stop(harness):
    client = FakeClient(HTTPError(400), '{"decision":"probe","recipe_id":"unoffered"}', HTTPError(400), NOOP)
    assert run(harness, client, "isolated") == 0
    report = results(harness, "isolated")
    assert report["status"] == "complete" and len(report["choices"]) == 3 * 3 * 3
    assert [r["status"] for r in report["choices"][:4]] == ["error", "invalid", "error", "noop"]
    assert report["choices"][0]["failure"] == "non_transient"
    failing = FakeClient(HTTPError(400), HTTPError(401), HTTPError(404))
    with pytest.raises(RuntimeError, match="3_consecutive_failed_provider_calls"):
        run(harness, failing, "outage")
    report = results(harness, "outage")
    assert report["status"] == "error" and [r["status"] for r in report["choices"]] == ["error"] * 3


def test_three_failed_calls_in_a_row_within_one_arm_stop_the_run(harness):
    # A systematic 400 on one arm never gives three failures in a row overall, since arms are interleaved.
    client = FakeClient(answer=lambda request: HTTPError(400) if "datasheet measured" in request["instructions"]
                        else NOOP)
    with pytest.raises(RuntimeError, match="consecutive_failed_provider_calls"):
        run(harness, client)
    report = results(harness)
    assert len(report["choices"]) == 9
    assert [r["status"] for r in report["choices"] if r["arm"] == "controller_datasheet"] == ["error"] * 3
    assert {r["status"] for r in report["choices"] if r["arm"] != "controller_datasheet"} == {"noop"}


def test_a_resolved_model_change_is_persisted_with_its_row_before_the_run_stops(harness):
    client = FakeClient((NOOP, "snap-1"), (NOOP, "snap-2"))
    with pytest.raises(RuntimeError, match="resolved_controller_model_changed"):
        run(harness, client)
    report = results(harness)
    assert report["status"] == "error" and len(report["choices"]) == 2
    assert report["choices"][-1]["resolved_model"] == "snap-2"
    assert report["resolved_models"] == ["snap-1", "snap-2"]


# ---------------------------------------------------------------- replay


def test_a_rerun_replays_every_recorded_row_errors_included_and_is_bound_to_the_manifest(harness):
    first = FakeClient(NOOP, APITimeoutError("t"), APITimeoutError("t"))
    with pytest.raises(RuntimeError):
        run(harness, first, "first")
    recorded = harness.tmp / "first" / "results.json"
    second = FakeClient()
    assert run(harness, second, "second", replay=recorded) == 0
    report = results(harness, "second")
    assert report["status"] == "complete" and len(report["choices"]) == 27
    assert report["replay_from"] == {"path": str(recorded.resolve()), "sha256": sha256(recorded),
                                     "status": "error", "rows": 2}
    replayed = [r for r in report["choices"] if r["replayed"]]
    assert [(r["status"], r["replay_source_index"]) for r in replayed] == [("noop", 0), ("error", 1)]
    assert replayed[1]["failure"] == "after_transport_retry"
    # The recorded error is final: it is never asked again, so 25 calls remain.
    assert len(second.created) == 25
    # A results.json of another manifest is refused before any call.
    other = FakeClient()
    with pytest.raises(ValueError, match="not_a_run_of_this_manifest"):
        run(harness, other, "third", "--samples", "2", replay=recorded)
    assert other.created == [] and not (harness.tmp / "third" / "results.json").exists()


def test_a_replay_file_with_rows_outside_this_manifest_is_refused(harness):
    first = FakeClient()
    assert run(harness, first, "first") == 0
    recorded = harness.tmp / "first" / "results.json"
    report = json.loads(recorded.read_text())
    report["choices"].append({**report["choices"][0]})
    edited = harness.tmp / "edited.json"
    edited.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="duplicated_or_outside_this_manifest"):
        run(harness, FakeClient(), "second", replay=edited)
