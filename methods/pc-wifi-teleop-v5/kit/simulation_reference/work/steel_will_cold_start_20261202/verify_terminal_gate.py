"""Check the navigation, braking, and live celebration gates from native traces."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(run):
    precision = run / "precision"
    result, report = read(run / "transition.json"), read(precision / "report.json")
    memory_input = read(run / "memory_before.json")
    for field, source in (("trace_sha256", precision / "trace.npz"),
                          ("initial_memory_sha256", run / "memory_before.json"),
                          ("layout_sha256", precision / "layout.json")):
        if result[field] != digest(source):
            raise ValueError(f"{run.name} failed {field} verification")
    finish = report["independent_memory_finish"]
    audit = report["full_course_audit"]
    dance = finish["dance"] or {}
    continuity = finish["continuity"] or {}
    limit = 1350.
    with np.load(precision / "trace.npz", allow_pickle=False) as trace:
        path = trace["path"]
        line = read(precision / "layout.json")["finish_line_x"]
        crossed_indices = np.flatnonzero(path[:, 1] >= line)
        first_cross = float(path[crossed_indices[0], 0]) if len(crossed_indices) else None
        last_before_limit = path[np.searchsorted(path[:, 0], limit, side="right")-1]
        last = [float(value) for value in last_before_limit[:3]]
    if bool(result["full_route_and_dance_pass"]) != bool(finish["passed"]):
        raise ValueError(f"{run.name} has inconsistent outcome fields")
    same_state = (continuity.get("same_live_mjdata") and continuity.get("clock_contiguous")
                  and continuity.get("nav_integration_sha256") == continuity.get("first_step_input_integration_sha256"))
    check = bool(finish["passed"] and result["stop_s"] <= limit
                 and all(finish["gates"].values()) and 0 <= result["final_line_depth_m"] <= .02000001
                 and dance.get("dance_ticks") == 500 and dance.get("post_dance_hold_s", 0.) >= 2.
                 and same_state and not report["fell"] and not report["collision"])
    friction = run / "friction_model_receipt.json"
    return {
        "seed": result["seed"],
        "paths": {"result": str(run / "result.json"), "report": str(precision / "report.json"),
                  "trace": str(precision / "trace.npz")},
        "input_memory_keys": sorted(memory_input),
        "initial_memory_sha256": result["initial_memory_sha256"],
        "actor_sha256": result["actor_sha256"],
        "trace_sha256": result["trace_sha256"],
        "friction_receipt": read(friction) if friction.exists() else None,
        "passed_1350s_navigation_and_live_dance": check and friction.exists(),
        "navigation_and_dance_without_time_limit": bool(finish["passed"]),
        "reached_line_at_s": first_cross, "stop_s": result["stop_s"],
        "position_by_1350s": last,
        "completed_dance_at_s": continuity.get("end_physics_time_s"),
        "final_line_depth_m": result["final_line_depth_m"],
        "finish_yaw_error_deg": report["finish_yaw_error_deg"],
        "strict_settle_s": report["strict_settle_s"],
        "native_dance_ticks": dance.get("dance_ticks", 0),
        "post_dance_hold_s": dance.get("post_dance_hold_s", 0.),
        "fell": report["fell"], "collision": report["collision"],
        "max_tilt_deg": report["max_tilt_deg"],
        "slope_contact_coverage": [len(audit["supported_slopes"]), len(audit["required_slopes"])],
        "pit_contact_coverage": [len(audit["supported_pits"]), len(audit["required_pits"])],
        "local_returns": sum(event["event"] == "returned_to_local_junction" for event in report["events"]),
        "finish_gates": finish["gates"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("runs", nargs="+", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    reports = {run.name: verify(run) for run in args.runs}
    args.out.write_text(json.dumps({"navigation_deadline_s": 1350, "runs": reports},
                                   indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for name, row in reports.items():
        print(name, row["passed_1350s_navigation_and_live_dance"], row["stop_s"],
              row["slope_contact_coverage"], row["pit_contact_coverage"])


if __name__ == "__main__":
    main()
