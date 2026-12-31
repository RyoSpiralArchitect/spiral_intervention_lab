"""Rescore complete frozen cohorts in a new file, without replay or reselection."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from ..tasks.structural_rescue import RescueCase, StructuralRescueEnv
from ..tasks.structural_rescue_eval import VERSION, evaluate_v2

COMPLETED_CHOICES = {"noop", "selected", "fixed_recipe_unavailable", "no_eligible_boundary"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def task_from(row):
    task = StructuralRescueEnv(RescueCase(row["case_id"], row["split"], row["source"],
        tuple(tuple(frame) for frame in row["frames_evaluation_only"]), row["deadline"]))
    if sha(task.reset(0).encode()) != row["prompt_sha256"]:
        raise ValueError("prompt identity mismatch: " + row["case_id"])
    return task


def completed_arm(result: dict, *, screen: bool) -> bool:
    # Legacy B0 screens have no selection and may predate branch status.
    status = result.get("status", "ok" if screen else None)
    selection = result.get("selection", {}).get("status")
    return (status == "ok" and result.get("state_restored") is not False
            and (selection in COMPLETED_CHOICES or (screen and selection is None)))


def load_run(path: Path):
    manifest, results = ((path / name).read_bytes() for name in ("manifest.json", "results.json"))
    m, r = json.loads(manifest), json.loads(results)
    if sha(manifest) != r["manifest_sha256"] or r["status"] != "complete":
        raise ValueError("completed results bound to original manifest required")
    screen = "candidates" in m
    frozen, observed = (m["candidates"], r["rows"]) if screen else (m["cases"], r["cases"])
    keys = [item["case_id"] for item in frozen]
    if len(set(keys)) != len(keys) or keys != [item["case_id"] for item in observed]:
        raise ValueError("cohort mismatch; never drop or replace cases")
    policies = ["b0"] if screen else r["policies_requested"]
    if not policies or policies[0] != "b0" or len(set(policies)) != len(policies):
        raise ValueError("policies differ from the frozen study")
    if not screen and m["policies"] != policies:
        # The legacy datasheet manifest listed available policies. Its separate
        # execution plan froze the subset actually requested for this cohort.
        plan_path = path / "execution_plan.json"
        if (m.get("version") != "structural_rescue_v2_norm_relative_contract_datasheet"
                or not set(policies) < set(m["policies"]) or not plan_path.is_file()):
            raise ValueError("policies differ from the frozen study")
        plan = json.loads(plan_path.read_bytes())
        if (plan.get("manifest_sha256") != sha(manifest) or plan.get("policies") != policies
                or plan.get("case_ids") != keys or r.get("case_ids_requested") != keys):
            raise ValueError("policy subset not bound to the legacy execution plan")
    identity = {"run": path.name, "manifest_sha256": sha(manifest), "results_sha256": sha(results)}
    return identity, m, r, frozen, observed, policies


def rescore(path: Path) -> dict:
    identity, m, _, frozen, observed, policies = load_run(path)
    screen = "candidates" in m
    counts = {arm: Counter() for arm in policies}
    records = []
    for case, row in zip(frozen, observed, strict=True):
        task = task_from(case)
        arms = {"b0": row} if screen else row["policies"]
        if set(arms) != set(policies):
            raise ValueError("incomplete policy set")
        scores = {}
        for arm, result in arms.items():
            if not completed_arm(result, screen=screen):
                raise ValueError(f"invalid arm for rescore: {case['case_id']}:{arm}")
            output = result["output"]
            v2 = evaluate_v2(task, output)
            old, new = result["joint_success"], v2["joint_success"]
            scores[arm] = {"recorded_pass": old, "v2": v2, "output": output,
                           "recipe_kind": result.get("recipe_kind")}
            counts[arm].update(cases=1, recorded_pass=int(old), v2_pass=int(new))
        for arm, score in scores.items():
            old = not scores["b0"]["recorded_pass"] and score["recorded_pass"]
            new = not scores["b0"]["v2"]["joint_success"] and score["v2"]["joint_success"]
            counts[arm].update(retained_rescues=int(old and new), recorded_only_rescues=int(old and not new),
                               new_only_rescues=int(new and not old),
                               v2_regressions=int(scores["b0"]["v2"]["joint_success"]
                                                  and not score["v2"]["joint_success"]))
        records.append({"case_id": case["case_id"], "prompt_sha256": case["prompt_sha256"],
                        "boundary_found": row["boundary_found"], "arms": scores})
    return {**identity, "summary": counts, "cases": records}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    report = {"evaluator": VERSION, "type": "offline_rescore_not_new_runs",
              "runs": [rescore(path) for path in args.runs]}
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
