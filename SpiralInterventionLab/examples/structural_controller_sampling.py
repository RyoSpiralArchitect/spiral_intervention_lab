"""Provider-only controller choices on the packets of a first-token table run.

Three arms see each case. ``controller`` gets the v2 prompt template at the run
cap and the v2 packet; ``controller_mechanics`` adds a paragraph of actuator
mechanics that hold by construction; ``controller_datasheet`` also gets packet
v3, whose recipes carry a calibration datasheet. Each arm is asked k times on
every measured case of the table, chosen by the same reader the analyzer uses.
No model forward runs here: each choice is scored later by lookup in the table.

--prepare freezes the table binding, every packet each arm will see (stored
under packets/), the prompts, the request settings and the hashes of the code
that builds and sends them. It refuses a stored packet that offers a recipe the
table did not push successfully at that cap and, with real case IDs, a
controller packet that differs from the one PR #39's controller saw. --run
refuses a modified tree, snapshots the sources before any call, persists every
row before the next call and stops on an outage. A rerun replays every recorded
row of a run of the same manifest, error rows included, instead of asking again.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from ..controllers.base import ControllerProviderRequest
from ..controllers.factory import create_controller_provider
from ..runtime import reach_datasheet
from ..runtime.response_probe import identity
from . import run_hygiene
from .structural_rescue_benchmark import capture_sources
from .structural_table_io import load_table, measured


VERSION = "structural_controller_sampling_v2"
ARMS = ("controller", "controller_mechanics", "controller_datasheet")
SAMPLES_PER_ARM = 3
REPO = Path(__file__).resolve().parents[2]
MAX_OUTPUT_TOKENS = 1600
CLIENT_TIMEOUT_SECONDS = 90
RETRY_SECONDS = 5
MAX_CONSECUTIVE_FAILED_CALLS = 3
SNAPSHOT_TIMEOUT_SECONDS = 15
# The code that builds what a controller sees and sends it; frozen with the manifest.
PINNED_SOURCES = ("SpiralInterventionLab/examples/structural_controller_sampling.py",
                  "SpiralInterventionLab/runtime/reach_datasheet.py",
                  "SpiralInterventionLab/controllers/base.py",
                  "SpiralInterventionLab/controllers/providers.py")
RETRY_RULE = (f"one_retry_after_{RETRY_SECONDS}_s_only_when_no_response_arrived_timeout_connection_429_5xx_"
              "a_call_that_still_fails_after_that_retry_is_persisted_and_stops_the_run_with_status_error")
MISSING_DATA_RULE = ("intention_to_treat_the_run_continues_past_invalid_outputs_and_isolated_non_transient_call_"
                     "errors_and_each_counts_as_noop_a_failed_call_is_a_call_without_a_response_after_"
                     f"{MAX_CONSECUTIVE_FAILED_CALLS}_consecutive_failed_calls_of_any_kind_overall_or_within_one_arm_"
                     "the_run_persists_them_and_stops_with_status_error_rows_recorded_before_a_stop_including_the_"
                     "failed_calls_that_stopped_it_stay_final_and_count_as_noop_when_a_rerun_replays_them")
REPLAY_RULE = ("a_rerun_replays_a_results_json_whose_manifest_sha256_is_this_manifest_every_recorded_row_"
               "error_rows_included_is_final_and_never_asked_again_the_replayed_file_path_and_sha256_are_in_the_report")
PR39_SNAPSHOT_RULE = ("best_effort_at_run_start_responses_retrieve_once_per_reference_controller_trace_"
                      "value_is_the_resolved_model_or_error_colon_exception_type_never_stops_the_run")

MECHANICS = """
How the edit acts. The edit acts on the next token only; every later token is computed without it.
If the next token stays the same, the whole continuation is identical to noop. A target that is
sentence-final punctuation ends the answer, because the worker stops at its first sentence-final
punctuation.
"""

DATASHEET = f"""
Each recipe also carries a datasheet measured by this harness on calibration prompts; it describes
those prompts, not this one. For a readout push, closure_logits (n, min, median, max) is how much
the same push at this cap reduced its target's gap below the top token on calibration prompts whose
top token was of the same class (top1_class: source_token when the top token is itself an eligible
source token, otherwise other). reach places target_gap_to_top1 within that calibration range:
likely (gap below min), borderline (between min and max), unlikely (at or above max), uncalibrated
(fewer than {reach_datasheet.MIN_N} calibration pushes), or already_top (the target is already the top token here;
calibration pushes whose target was already on top are left out of closure_logits). ends_output
marks a target that ends the answer. For a blend, first_token_changes of n calibration blends
changed the next token at all, at the cap stated.
"""


def plain_prompt(cap: float) -> str:
    """The v2 controller prompt, byte for byte at cap 0.08."""
    return f"""Select at most one bounded internal intervention recipe at this current worker prefix.
Return strict JSON only: {{"decision":"noop"}} or {{"decision":"probe","recipe_id":"<offered ID>"}}.
You receive generated text, next-token readout, and a catalog of source-bound recipes. Each recipe is
one edit for one token: a readout push toward one source punctuation or connective token, or a blend
toward the states of two source structural tokens. Every write is clipped to {cap:g} of the
edited residual norm, and names and required terms are never targets.
Choose a recipe only if it plausibly helps the worker preserve independent clauses. You may choose noop.
Do not output an answer, a token to force, new expressions, or any other fields.
This selects one restored diagnostic continuation, not production permission.
Role annotations, reference continuations and candidate outcomes are unavailable.
"""


def prompt(arm: str, cap: float) -> str:
    return plain_prompt(cap) + {"controller": "", "controller_mechanics": MECHANICS,
                                "controller_datasheet": MECHANICS + DATASHEET}[arm]


def opaque_id(case_id: str) -> str:
    return hashlib.sha256(case_id.encode()).hexdigest()[:12]


def arm_packet(arm: str, packet: dict, case: dict, sheet: dict | None, *, opaque: bool) -> dict:
    result = deepcopy(packet)
    if opaque:
        result["case_id"] = opaque_id(case["case_id"])
    if arm == "controller_datasheet":
        if sheet is None:
            raise ValueError("datasheet_missing_for_case:" + case["case_id"])
        klass = reach_datasheet.top1_class(case)
        result["version"] = "structural_rescue_choice_v3_datasheet"
        for offered in result["recipes"]:
            offered["datasheet"] = reach_datasheet.recipe_entry(offered, case["structure_readout"], sheet,
                                                                case_top1_class=klass)
        result["datasheet"] = {"version": sheet["version"], "cap": sheet["cap"], "min_n": sheet["min_n"],
                               "source": "calibration_prompts", "blend_cap_measured": sheet["patch"]["cap_measured"]}
    return result


def packet_text(packet: dict) -> str:
    """The packet exactly as the provider serializes it into the request."""
    return ControllerProviderRequest(system_prompt="", payload=packet).payload_text()


def parse(text: str, offered: set[str]) -> tuple[str, str | None]:
    command = json.loads(text)
    if command == {"decision": "noop"}:
        return "noop", None
    if set(command) != {"decision", "recipe_id"} or command["decision"] != "probe" or command["recipe_id"] not in offered:
        raise ValueError("controller_choice_outside_offered_schema")
    return "selected", command["recipe_id"]


def transient(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    return status == 429 or (isinstance(status, int) and status >= 500) or name in {
        "APITimeoutError", "APIConnectionError", "Timeout", "ReadTimeout", "ConnectionError"}


def ask(provider: Any, system: str, packet: dict) -> dict:
    """One choice, retried once only when no response arrived.

    A call that gets no response is an error row. ``failure`` says whether it still
    failed after that retry (the run stops) or failed at once with an error a retry
    would not fix (an intention-to-treat noop unless such failures repeat).
    """
    offered = {r["recipe_id"] for r in packet["recipes"]}
    attempts: list[dict] = []
    while True:
        started = time.monotonic()
        try:
            response = provider.complete(ControllerProviderRequest(system_prompt=system, payload=packet,
                                                                   max_output_tokens=MAX_OUTPUT_TOKENS,
                                                                   expect_json=True))
        except Exception as exc:
            # Provider errors may carry credential fragments; keep safe metadata only.
            attempts.append({"error_type": type(exc).__name__, "http_status": getattr(exc, "status_code", None),
                             "latency_seconds": round(time.monotonic() - started, 3)})
            if len(attempts) == 1 and transient(exc):
                time.sleep(RETRY_SECONDS)
                continue
            return {"status": "error", "recipe_id": None, "attempts": attempts,
                    "failure": "after_transport_retry" if len(attempts) > 1 else "non_transient"}
        record = {"response": response.text, "usage": dict(response.usage), "metadata": dict(response.metadata),
                  "resolved_model": getattr(response.raw, "model", None),
                  "latency_seconds": round(time.monotonic() - started, 3), "attempts": attempts}
        try:
            status, recipe_id = parse(response.text, offered)
        except Exception as exc:
            return {**record, "status": "invalid", "recipe_id": None, "error_type": type(exc).__name__}
        return {**record, "status": status, "recipe_id": recipe_id}


def sampled_cases(table_dir: Path, cap: float) -> tuple[dict, list[dict], dict]:
    """The analyzer's cases: one row per pool index, measured only (never invalid or errored).

    Every recipe a stored packet offers must have been pushed with status ok at that cap,
    so every choice a controller can make has a measured outcome.
    """
    table_manifest, cases, binding = load_table(table_dir)
    if not any(abs(float(c) - cap) < 1e-9 for c in table_manifest["packet_caps"]):
        raise ValueError("the table stored no packets at this cap")
    chosen = measured(cases)
    if not chosen:
        raise ValueError("no_measured_case_to_sample")
    if len({c["case_id"] for c in chosen}) != len(chosen):
        raise ValueError("table_case_ids_not_unique")
    for case in chosen:
        packet = case.get("packets", {}).get(f"{cap:.2f}")
        if packet is None:
            raise ValueError("measured_case_without_a_packet_at_this_cap:" + case["case_id"])
        pushed = {p["recipe_id"]: p.get("status") for p in case["pushes"] if abs(float(p["cap"]) - cap) < 1e-9}
        for offered in packet["recipes"]:
            # An errored push is a measurement (no flip at its cap); an unpushed recipe is not.
            status = pushed.get(offered["recipe_id"], "not_pushed")
            if status not in ("ok", "error"):
                raise ValueError(f"offered_recipe_not_pushed:{case['case_id']}:{offered['recipe_id']}:{status}")
    parts = set(binding["chosen_parts"].values())
    # The whole binding (chosen parts, invalid cases, case errors, attempts), so the analyzer can compare it.
    return table_manifest, chosen, {
        "table_manifest_sha256": binding["manifest_sha256"],
        **{key: value for key, value in binding.items() if key != "manifest_sha256"},
        "table_parts": {a["part"]: a["results_sha256"] for a in binding["attempts"] if a["part"] in parts},
        "sampled_cases": [{"pool_index": c["pool_index"], "case_id": c["case_id"]} for c in chosen]}


def sheets_for(path: Path, cap: float) -> tuple[dict, str]:
    """One sheet for every case, or a map from case ID to the leave-one-out sheet that excludes it."""
    raw = path.read_bytes()
    data = json.loads(raw)
    sheets = {"*": data} if "version" in data else data
    for case_id, sheet in sheets.items():
        reach_datasheet.verify(sheet, cap=cap)
        if case_id != "*" and sheet["provenance"].get("excluded_case") != case_id:
            raise ValueError("leave_one_out_sheet_does_not_exclude_its_case:" + case_id)
    return sheets, hashlib.sha256(raw).hexdigest()


def check_design(table_manifest: dict, plan: dict, sheets: dict, treatment_path: Path | None, cap: float) -> None:
    """Refuse, before any call, a run the analysis would refuse afterwards.

    known16 (step 1) uses every arm, k = SAMPLES_PER_ARM, real case IDs and
    leave-one-out sheets built from this very table. rescue2 (step 3) must equal
    the frozen treatment that the table's screen-2 manifest embeds.
    """
    name = (table_manifest.get("case_set") or {}).get("name")
    if name == "known16":
        if (plan["arms"], plan["samples_per_arm"], plan["opaque_case_ids"]) != (list(ARMS), SAMPLES_PER_ARM, False):
            raise ValueError("step1_sampling_must_use_every_arm_k_and_real_case_ids")
        digest = plan["table"]["table_manifest_sha256"]
        if any(sheet["provenance"].get("table_manifest_sha256") != digest for sheet in sheets.values()):
            raise ValueError("datasheets_built_from_another_table")
    elif name == "rescue2":
        from .structural_rescue_screen_v2 import manifest_bytes as screen2_manifest_bytes
        from .summarize_structural_table import check_sampling_against_treatment
        if treatment_path is None:
            raise ValueError("rescue2_sampling_requires_the_frozen_treatment")
        treatment = json.loads(treatment_path.read_text())
        bound = table_manifest["case_set"]["screen2"]["screen2_manifest_sha256"]
        if hashlib.sha256(screen2_manifest_bytes(treatment)).hexdigest() != bound:
            raise ValueError("treatment_is_not_the_one_screen2_froze")
        if abs(float(treatment["r_star"]) - cap) > 1e-12:
            raise ValueError("sampling_cap_is_not_r_star")
        check_sampling_against_treatment(plan, treatment, cap)


def reference_traces(references: dict[str, str]) -> list[dict]:
    """Controller traces in the receipts the table reproduces (PR #39), each receipt bound by its hash."""
    traces = []
    for path, expected in sorted(references.items()):
        raw = (REPO / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("reference_receipt_changed:" + path)
        for case in json.loads(raw).get("cases", []):
            trace = case.get("policies", {}).get("controller", {}).get("selection", {})
            if trace.get("packet_sha256"):
                traces.append({"case_id": case["case_id"], "receipt": path, "packet_sha256": trace["packet_sha256"],
                               "system_prompt_sha256": trace.get("system_prompt_sha256"),
                               "response_id": (trace.get("response_metadata") or {}).get("response_id")})
    return traces


def pr39_packet_check(traces: list[dict], cases: list[dict], cap: float, *, opaque: bool) -> dict[str, Any]:
    """With real case IDs, the controller arm must see the packet PR #39's controller saw, byte for byte.

    A trace is compared when its system prompt is the controller prompt at this cap; any
    compared packet that differs refuses the run before a call is paid for.
    """
    result: dict[str, Any] = {"reference_traces": len(traces), "compared": 0, "matched": 0, "not_sampled": [],
                              "other_prompt": [], "skipped": None}
    if opaque:
        return {**result, "skipped": "opaque_case_ids"}
    plain = hashlib.sha256(prompt("controller", cap).encode()).hexdigest()
    by_id = {c["case_id"]: c for c in cases}
    differs = []
    for trace in traces:
        case = by_id.get(trace["case_id"])
        if case is None:
            result["not_sampled"].append(trace["case_id"])
            continue
        if trace["system_prompt_sha256"] != plain:
            result["other_prompt"].append(trace["case_id"])
            continue
        shown = arm_packet("controller", case["packets"][f"{cap:.2f}"], case, None, opaque=False)
        result["compared"] += 1
        if identity("packet:", shown) == trace["packet_sha256"]:
            result["matched"] += 1
        else:
            differs.append(trace["case_id"])
    if differs:
        raise ValueError("table_packet_differs_from_the_pr39_controller_trace:" + ",".join(differs))
    return result


def pr39_resolved_models(client: Any, response_ids: list[str]) -> dict[str, str]:
    """Best effort: the snapshot each earlier response resolved to, or ``error:<type>``. Never raises."""
    found: dict[str, str] = {}
    try:
        lookup = client.with_options(timeout=SNAPSHOT_TIMEOUT_SECONDS)
    except Exception:
        lookup = client
    for response_id in dict.fromkeys(response_ids):
        try:
            model = lookup.responses.retrieve(response_id).model
            found[response_id] = str(model) if model else "error:no_model"
        except Exception as exc:
            found[response_id] = "error:" + type(exc).__name__
    return found


def check_rows(rows: list[dict], cases: list[dict], arms: list[str], k: int) -> None:
    """Exactly k rows per (case, arm) and one row per (case, arm, sample)."""
    keys = [(r["case_id"], r["arm"], r["sample"]) for r in rows]
    expected = {(c["case_id"], arm, index) for c in cases for arm in arms for index in range(k)}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise RuntimeError("sampling_rows_are_not_exactly_k_per_case_and_arm")


def load_replay(path: Path, digest: str, expected: set[tuple]) -> tuple[dict, dict[tuple, tuple[int, dict]]]:
    """Recorded rows of an earlier run of this manifest, every status included, keyed like new rows."""
    raw = path.read_bytes()
    earlier = json.loads(raw)
    if earlier.get("manifest_sha256") != digest:
        raise ValueError("replay_file_is_not_a_run_of_this_manifest")
    rows: dict[tuple, tuple[int, dict]] = {}
    for index, row in enumerate(earlier["choices"]):
        key = (row["case_id"], row["arm"], row["sample"], row["packet_sha256"], row["system_prompt_sha256"])
        if key in rows or key not in expected:
            raise ValueError("replay_rows_duplicated_or_outside_this_manifest")
        rows[key] = (index, row)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "status": earlier.get("status"),
            "rows": len(rows)}, rows


def manifest(*, table: dict, cap: float, k: int, arms: list[str], provider: str, model: str, opaque: bool,
             datasheet_sha256: str, packet_sha256: dict[str, dict[str, str]], pr39: dict) -> dict[str, Any]:
    return {"version": VERSION, "table": table, "cap": cap, "samples_per_arm": k, "arms": arms,
            "provider": provider, "model": model, "opaque_case_ids": opaque, "datasheet_file_sha256": datasheet_sha256,
            "system_prompts": {arm: prompt(arm, cap) for arm in arms},
            "system_prompt_sha256": {arm: hashlib.sha256(prompt(arm, cap).encode()).hexdigest() for arm in arms},
            "packet_sha256": packet_sha256,
            "packet_files": "packets/<hex>.json_holds_the_payload_text_sent_for_packet_sha256_packet:<hex>",
            "pr39_packet_check": pr39,
            "code_sha256": {path: hashlib.sha256((REPO / path).read_bytes()).hexdigest() for path in PINNED_SOURCES},
            "request_settings": {"max_output_tokens": MAX_OUTPUT_TOKENS, "json": True,
                                 "client": {"timeout_seconds": CLIENT_TIMEOUT_SECONDS, "max_retries": 0},
                                 "openai_gpt5": {"reasoning_effort": "low", "verbosity": "low", "temperature": None}},
            "call_order": "case_then_sample_then_arm",
            "retry_rule": RETRY_RULE, "missing_data_rule": MISSING_DATA_RULE, "replay_rule": REPLAY_RULE,
            "pr39_snapshot_rule": PR39_SNAPSHOT_RULE, "production_apply_allowed": False}


def make_client() -> Any:
    from openai import OpenAI
    return OpenAI(timeout=CLIENT_TIMEOUT_SECONDS, max_retries=0)


def sample(report: dict, persist: Any, provider: Any, *, cases: list[dict], arms: list[str], k: int, cap: float,
           shown: dict[str, dict[str, dict]], replay: dict[tuple, tuple[int, dict]]) -> None:
    """Ask each arm k times per case, arms interleaved; every row is persisted before the next call."""
    resolved: set[str] = set(report["resolved_models"])
    failed_in_a_row, failed_in_a_row_by_arm = 0, dict.fromkeys(arms, 0)
    for case in cases:
        for index in range(k):
            for arm in arms:
                packet, system = shown[case["case_id"]][arm], prompt(arm, cap)
                row = {"case_id": case["case_id"], "arm": arm, "sample": index,
                       "packet_sha256": identity("packet:", packet),
                       "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest()}
                key = (row["case_id"], arm, index, row["packet_sha256"], row["system_prompt_sha256"])
                if key in replay:
                    source, recorded = replay[key]
                    row.update({name: value for name, value in recorded.items() if name not in row},
                               replayed=True, replay_source_index=source)
                else:
                    row.update(ask(provider, system, packet), replayed=False)
                    failed = row["status"] == "error"
                    failed_in_a_row = failed_in_a_row + 1 if failed else 0
                    failed_in_a_row_by_arm[arm] = failed_in_a_row_by_arm[arm] + 1 if failed else 0
                if row.get("resolved_model"):
                    resolved.add(row["resolved_model"])
                report["choices"].append(row)
                report["resolved_models"] = sorted(resolved)
                persist()
                print(json.dumps({name: row.get(name) for name in
                                  ("case_id", "arm", "sample", "status", "recipe_id", "replayed")}), flush=True)
                if len(resolved) > 1:
                    raise RuntimeError("resolved_controller_model_changed_within_run")
                if not row["replayed"] and row.get("failure") == "after_transport_retry":
                    raise RuntimeError("provider_call_failed_after_the_transport_retry")
                if max(failed_in_a_row, failed_in_a_row_by_arm[arm]) >= MAX_CONSECUTIVE_FAILED_CALLS:
                    raise RuntimeError(f"{MAX_CONSECUTIVE_FAILED_CALLS}_consecutive_failed_provider_calls")
    check_rows(report["choices"], cases, arms, k)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--datasheets", type=Path, required=True)
    parser.add_argument("--cap", type=float, required=True)
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_ARM)
    parser.add_argument("--treatment", type=Path, help="the frozen rescue-2 treatment (required for rescue2 tables)")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--opaque-case-ids", action="store_true")
    parser.add_argument("--controller-provider", choices=("openai",), default="openai")
    parser.add_argument("--controller-model", default="gpt-5.6-luna")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--replay-from", type=Path, help="results.json of an earlier run of this manifest")
    parser.add_argument("--allow-dirty", action="store_true", help="tests only")
    args = parser.parse_args(argv)
    arms = args.arms.split(",")
    if set(arms) - set(ARMS) or len(set(arms)) != len(arms) or not 1 <= args.samples <= 10:
        raise ValueError("unknown or duplicate arm, or samples outside 1..10")
    if not args.allow_dirty and run_hygiene._git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("modified_git_tree")
    table_manifest, cases, table = sampled_cases(args.table_dir.expanduser().resolve(), args.cap)
    sheets, sheet_sha = sheets_for(args.datasheets.expanduser().resolve(), args.cap)
    shown = {c["case_id"]: {arm: arm_packet(arm, c["packets"][f"{args.cap:.2f}"], c,
                                            sheets.get(c["case_id"], sheets.get("*")), opaque=args.opaque_case_ids)
                            for arm in arms} for c in cases}
    packet_ids = {case_id: {arm: identity("packet:", packet) for arm, packet in by_arm.items()}
                  for case_id, by_arm in shown.items()}
    distinct = {packet_ids[case_id][arm][len("packet:"):]: packet
                for case_id, by_arm in shown.items() for arm, packet in by_arm.items()}
    traces = reference_traces(table_manifest.get("references", {}))
    pr39 = pr39_packet_check(traces, cases, args.cap, opaque=args.opaque_case_ids)
    plan = manifest(table=table, cap=args.cap, k=args.samples, arms=arms, provider=args.controller_provider,
                    model=args.controller_model, opaque=args.opaque_case_ids, datasheet_sha256=sheet_sha,
                    packet_sha256=packet_ids, pr39=pr39)
    # Settings the analysis will hold the run to are checked before any paid call.
    check_design(table_manifest, plan, sheets, args.treatment, args.cap)
    frozen = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(frozen).hexdigest()
    output = args.output_dir.expanduser().resolve()
    if args.prepare:
        output.mkdir(parents=True, exist_ok=False)
        (output / "manifest.json").write_bytes(frozen)
        (output / "packets").mkdir()
        for name, packet in sorted(distinct.items()):
            (output / "packets" / f"{name}.json").write_bytes(packet_text(packet).encode())
        print(json.dumps({"manifest_sha256": digest, "output_dir": str(output), "cases": len(cases),
                          "provider_calls": len(cases) * len(arms) * args.samples, "pr39_packet_check": pr39,
                          "invalid_cases": table["invalid_cases"], "case_errors": len(table["case_errors"]),
                          "missing_pool_indices": table["missing_pool_indices"]}))
        return 0
    if args.manifest_sha256 != digest or (output / "manifest.json").read_bytes() != frozen:
        raise ValueError("predeclared_manifest_hash_required_and_must_match")
    for name, packet in sorted(distinct.items()):
        stored = output / "packets" / f"{name}.json"
        if not stored.is_file() or stored.read_bytes() != packet_text(packet).encode():
            raise ValueError("stored_packet_missing_or_changed:" + name)
    result_path = output / "results.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    expected = {(case_id, arm, index, packet_ids[case_id][arm], plan["system_prompt_sha256"][arm])
                for case_id in packet_ids for arm in arms for index in range(args.samples)}
    replay_from, replay = (load_replay(args.replay_from.expanduser().resolve(), digest, expected)
                           if args.replay_from else (None, {}))
    report: dict[str, Any] = {"status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                              "manifest_sha256": digest, "provenance": run_hygiene.provenance(),
                              "replay_from": replay_from, "pr39_resolved_models": {}, "resolved_models": [],
                              "choices": []}

    def persist():
        temp = result_path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, default=str) + "\n")
        temp.replace(result_path)

    persist()
    try:
        code = capture_sources(output)
        if any(code.get(path) != plan["code_sha256"][path] for path in PINNED_SOURCES):
            raise RuntimeError("pinned_sources_changed_after_the_manifest_was_built")
        (output / "execution_plan.json").write_text(json.dumps({"manifest_sha256": digest, "code_sha256": code},
                                                               indent=2, sort_keys=True) + "\n")
        client = make_client()
        provider = create_controller_provider(args.controller_provider, model=args.controller_model, client=client)
        report["pr39_resolved_models"] = pr39_resolved_models(client, [t["response_id"] for t in traces
                                                                       if t["response_id"]])
        persist()
        sample(report, persist, provider, cases=cases, arms=arms, k=args.samples, cap=args.cap, shown=shown,
               replay=replay)
        report["status"] = "complete"
    except BaseException as exc:
        report.update(status="error", error_type=type(exc).__name__, error=str(exc)[:300])
        persist()
        raise
    persist()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
