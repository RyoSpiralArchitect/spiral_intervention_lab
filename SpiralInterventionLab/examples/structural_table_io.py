"""Read first-token table runs the same way everywhere.

One selector decides which attempt of which part supplies each case, so the
controller sampler and the analyzer can never see different case sets. Parts
are verified against the frozen manifest and their executed sources; parts that
contributed cases must agree on the repo code they imported, their startup
state, environment, device, dtype, MPS fraction and checkpoint. Attempts that
stopped before verifying the checkpoint are listed but never compared.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import tarfile
from typing import Any

from .summarize_structural_rescue import snapshot_member

PART = re.compile(r"^part_(\d{3})_(\d{3})_r(\d+)$")
SAME_ACROSS_PARTS = ("device", "dtype", "mps_memory_fraction", "evaluator_sha256", "startup")


def _parts(table_dir: Path) -> list[tuple[tuple[int, int, int], Path]]:
    found = []
    for path in table_dir.iterdir():
        match = PART.match(path.name)
        if path.is_dir() and match:
            found.append(((int(match[1]), int(match[2]), int(match[3])), path))
    return sorted(found)


def load_table(table_dir: Path) -> tuple[dict, list[dict], dict[str, Any]]:
    """Manifest, one row per pool index (the last attempt in which it is ok or invalid), and the binding."""
    manifest_bytes = (table_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    attempts = []
    for key, part in _parts(table_dir):
        raw = (part / "results.json").read_bytes()
        report = json.loads(raw)
        execution = json.loads((part / "execution_plan.json").read_text())
        if report["manifest_sha256"] != digest or execution["manifest_sha256"] != digest:
            raise ValueError("frozen_manifest_hash_mismatch:" + part.name)
        with tarfile.open(part / "source_snapshot.tgz", "r:gz") as snapshot:
            for path, expected in execution["code_sha256"].items():
                item = snapshot.extractfile(snapshot_member(path))
                if item is None or hashlib.sha256(item.read()).hexdigest() != expected:
                    raise ValueError("executed_source_snapshot_mismatch:" + path)
        attempts.append({"key": key, "part": part.name, "report": report, "execution": execution,
                         "environment": json.loads((part / "environment.json").read_text()),
                         "results_sha256": hashlib.sha256(raw).hexdigest()})
    chosen: dict[int, tuple[dict, str]] = {}
    for attempt in attempts:
        for case in attempt["report"]["cases"]:
            if case.get("status") in ("ok", "invalid"):
                chosen[case["pool_index"]] = (case, attempt["part"])
    contributing = {part for _case, part in chosen.values()}
    reference, aborted = None, []
    for attempt in attempts:
        if attempt["part"] not in contributing:
            if attempt["report"].get("checkpoint_sha256_verified") is None:
                aborted.append(attempt["part"])
            continue
        identity = {k: attempt["execution"].get(k) for k in SAME_ACROSS_PARTS}
        identity.update(environment=attempt["environment"],
                        checkpoint=attempt["report"].get("checkpoint_sha256_verified"),
                        imported=attempt["report"].get("imported_repo_modules_sha256"))
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("parts_ran_different_code_or_environment:" + attempt["part"])
    if reference and reference["evaluator_sha256"] != manifest["evaluator_sha256"]:
        raise ValueError("evaluator_differs_from_the_frozen_manifest")
    cases = [chosen[i][0] for i in sorted(chosen)]
    return manifest, cases, {
        "manifest_sha256": digest,
        "missing_pool_indices": [i for i in range(len(manifest["cases"])) if i not in chosen],
        "chosen_parts": {str(i): chosen[i][1] for i in sorted(chosen)},
        "invalid_cases": [c["case_id"] for c in cases if c.get("status") == "invalid"],
        "case_errors": [{"pool_index": c["pool_index"], "case_id": c["case_id"], "part": a["part"],
                         "error": c.get("error")}
                        for a in attempts for c in a["report"]["cases"] if c.get("status") == "error"],
        "aborted_before_checkpoint": aborted,
        "attempts": [{"part": a["part"], "status": a["report"]["status"], "results_sha256": a["results_sha256"],
                      "elapsed_seconds": a["report"].get("elapsed_seconds")} for a in attempts]}


def measured(cases: list[dict]) -> list[dict]:
    """Cases whose lookups are valid: ok status, a boundary and a B0 branch. Invalid cases are excluded."""
    return [c for c in cases if c.get("status") == "ok" and c.get("boundary_found") and "b0" in c]
