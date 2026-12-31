"""Offline projections over recorded first-object branches, not policy trials."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from SpiralInterventionLab.examples import structural_first_object as trial
from SpiralInterventionLab.examples.rescore_structural_rescue import sha, task_from
from SpiralInterventionLab.runtime.clause_form_gate import _FIRST
from SpiralInterventionLab.tasks.structural_rescue_axes import evaluate_axes

FROZEN_SHA = "110ff81b7eed024bc46cd0487e3dd64bbc78578d2d5b209cf7b898ddc934c0a2"
RESULTS_SHA = "565dbb0f45c7f5ec3df9e62baa1d04ddf051fcf0f9ff60f58a03a61fa467e9f7"


def count_phrase(text, phrase):
    return len(re.findall(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", " ".join(text.split()), re.I))


def project(observation, source):
    """Select only from evidence available before the next token is committed."""
    known = observation["signal"] in ("other_roster_name", "source_recipient")
    return {"b0": False, "all_complete_names": known,
            "mismatch_only": known and observation["role_mismatch"] is True,
            "send_only_shortcut": known and _FIRST.match(source)["action"] == "send"}


def check_arm(arm, context, task):
    readout = arm["readout"]
    target, = readout["rows"]
    evaluation = task.evaluate(arm["output"])
    if (arm["status"] != "ok" or arm["state_restored"] is not True
            or arm["production_apply_allowed"] is not False
            or arm["baseline_logits_sha256"] != [context["raw_sha256"]] * 2
            or target["token_id"] != trial.ARTICLE_ID
            or readout["prefix_identity"] != context["tokens_identity"]
            or readout["fixed_baseline_winner"] != context["winner"]
            or arm["first_token_id"] != readout["edited_winner"]
            or arm["first_token_id"] != arm["continuation_token_ids"][0]
            or arm["role_report"] != evaluation["role_report"]
            or arm["axes"] != evaluate_axes(task, arm["output"])):
        raise ValueError("unverified first-object arm")
    return {"axes_pass": arm["axes"]["joint_success"],
            "literal_normcap_pass": arm["axes"]["normcap_v2_pass"],
            "deadline_mentions": count_phrase(arm["output"], task.case.deadline),
            "deliveries": [{"status": f["status"], "form": f.get("bound_recipient_mode")}
                           for f in arm["role_report"]["frames"]]}


def audit(directory: Path):
    data = (directory / "manifest.json").read_bytes()
    raw = (directory / "results.json").read_bytes()
    plan, run = json.loads(data), json.loads(raw)
    origin, spec, archive = trial.inputs()
    expected = [(r["case_id"], r["saved_next_id"], r["expected_signal"], r["arm"]) for r in plan["cases"]]
    if (run["status"] != "complete" or sha(data) != FROZEN_SHA or run["manifest_sha256"] != FROZEN_SHA
            or plan["protocol_sha256"] != sha(trial.PROTOCOL.read_bytes())
            or run["provider_calls"] or run["production_apply_allowed"] is not False
            or plan["origin"] != origin or tuple(expected) != trial.CASES
            or run["verified_checkpoint_identity"] != sha(json.dumps(spec["checkpoint_sha256"], sort_keys=True).encode())
            or plan["forward_caps_shared_per_case"] != spec["forward_caps"]):
        raise ValueError("expected a complete matched first-object diagnostic")
    rows, summaries = [], {}
    for row, (key, top, signal, arm) in zip(run["cases"], trial.CASES, strict=True):
        case, old = archive[key]
        task = task_from(case)
        observed, ctx = row["observation"], row["observed_context"]
        paired = arm != "observe_only"
        if (row.get("controller_choice", ...) is not None or row.get("production_apply_allowed") is not False
                or row["b0"].get("runtime_telemetry") != [] or row["b0"].get("command", ...) is not None):
            raise ValueError("unexpected controller or baseline write: " + key)
        if (row["case_id"] != key or row["status"] != "complete" or row["arm"] != arm
                or row["archive_check"]["tokens_identity"] != old["tokens_identity"]
                or ctx["checkpoint_identity"] != run["verified_checkpoint_identity"]
                or ctx["source_sha256"] != sha(case["source"].encode())
                or ctx["winner"] != top or observed["raw_winner"] != top or observed["signal"] != signal
                or observed["role_mismatch"] is not (None if not paired else signal == "other_roster_name")
                or row["b0"]["output"] != old["policies"]["b0"]["output"]
                or row["b0"]["first_token_id"] != top
                or row["write_verified"] is not paired or ("counterfactual" in row) != paired
                or row["read_checks"]["edited_attempts"] != int(paired)):
            raise ValueError("incomplete or mismatched pair: " + key)
        for stage, cap in spec["forward_caps"].items():
            n = row["forwards"][stage]
            if not 0 < n["completed"] == n["attempted"] <= cap:
                raise ValueError("invalid forward counts")
        choices = project(observed, case["source"])
        base = check_arm(row["b0"], ctx, task)
        entry = {"case_id": key, "signal": signal, "b0": base, "counterfactual": None}
        if paired:
            edited = row["counterfactual"]
            write, = edited["runtime_telemetry"]
            if (write["guard_call_count"] != 1 or write["written_positions"] != 1
                    or write["edit_id"] != row["recipe"]["recipe_id"]
                    or write["relative_write_cap"] != trial.CAP
                    or row["recipe"]["relative_write_cap"] != trial.CAP
                    or not 0 < write["relative_write_norm"] <= trial.CAP + trial.bench.CAST_TOLERANCE
                    or write["surface_id"] != "s_resid_pre_l27_last" or write["op"] != "resid_add"
                    or edited["command"] != trial.structural_contract.command(row["recipe"])
                    or row["recipe"]["source_expression"] != {
                        "fn": "readout_direction", "target_token_ids": [trial.ARTICLE_ID], "normalize": True}):
                raise ValueError("unexpected write: " + key)
            entry["counterfactual"] = check_arm(edited, ctx, task)
        rows.append(entry)
        for name, use_edit in choices.items():
            outcome = entry["counterfactual"] if use_edit else base
            summary = summaries.setdefault(name, {"would_probe": [], "axes_pass": 0,
                "literal_normcap_pass": 0, "axes_rescues": [], "axes_regressions": [],
                "new_deadline_repetitions": []})
            if use_edit:
                summary["would_probe"].append(key)
            for metric in ("axes_pass", "literal_normcap_pass"):
                summary[metric] += int(outcome[metric])
            if outcome["axes_pass"] != base["axes_pass"]:
                summary["axes_rescues" if outcome["axes_pass"] else "axes_regressions"].append(key)
            if base["deadline_mentions"] < 2 <= outcome["deadline_mentions"]:
                summary["new_deadline_repetitions"].append(key)
    # Role and structural scores alone cannot authenticate the recorded suffix.
    if sha(raw) != RESULTS_SHA:
        raise ValueError("not the frozen first-object results")
    return {"scope": "post_hoc_saved_branch_projection_not_live_policy", "total_cases": len(rows),
            "manifest_sha256": sha(data), "results_sha256": sha(raw),
            "new_model_calls": 0, "production_apply_allowed": False,
            "semantic_scope": "not_inferred_from_deadline_counts", "projections": summaries, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.directory)
    with args.out.open("x") as out:
        out.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["projections"], indent=2))
