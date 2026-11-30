"""Run one new level-10 pacing policy against the recorded, qualified full route."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from steel_will import assemble
from steel_will_curriculum import trial


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def course_targets(layout):
    barrier_ids = [w["name"].removeprefix("late_wall_") for w in layout["walls"]
                   if w["name"].startswith("late_wall_")]
    barriers = {(name + "_cross", name + "_exit") for name in barrier_ids}
    targets = [dict(zone=p["zone"], y=p["y"],
                    x_bounds=[p["x"] + p["points"][0], p["x"] + p["points"][-1]])
               for p in layout["terrain"]["profiles"] if p["zone"] not in layout["optional_grade_zones"]]
    return barriers, targets


def comparison_trace(trace, baseline_trace):
    changes = {}
    for field, time_field in (("gait", "gait"), ("qpos", "path")):
        base = baseline_trace[field]
        trial = trace[field]
        n = min(len(base), len(trial))
        changed = np.flatnonzero(np.any(trial[:n] != base[:n], axis=1))
        if len(changed):
            i = int(changed[0])
            changes[field] = dict(identical_samples=i, first_difference_s=float(trace[time_field][i, 0]))
        else:
            changes[field] = dict(identical_samples=n, first_difference_s=None)
    gait = trace["gait"]
    fast = np.flatnonzero(gait[:, 2] > .1050001)
    return dict(prefix=changes, above_baseline_pace_ticks=len(fast),
                above_baseline_pace_first_s=None if len(fast) == 0 else float(gait[fast[0], 0]),
                above_baseline_pace_last_s=None if len(fast) == 0 else float(gait[fast[-1], 0]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verified", type=Path, required=True)
    cli.add_argument("--classroom", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--speed", type=float, required=True)
    cli.add_argument("--mode", choices=("baseline", "clear", "guarded", "finish"), default="clear")
    cli.add_argument("--seed", type=int)
    args = cli.parse_args()
    start = time.monotonic()
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom.resolve())
    import evaluate as ev

    layout = load(args.verified / "layout.json")
    graph = load(args.verified / "network.json")
    original = load(args.verified / "report.json")
    qualification = load(args.verified / "qualification.json")
    if not (qualification["strict_run_passed"] and original["level"] == 10
            and ev.sha(args.verified / "trace.npz") == qualification["trace_sha256"]
            and ev.sha(ev.BASE) == original["actor_sha256"]):
        cli.error("Baseline artifacts disagree with the registered actor, map or trace.")
    barriers, targets = course_targets(layout)
    if barriers != set(map(tuple, original["verified_blocked_edges"])):
        raise ValueError("Barrier list differs from the baseline.")
    if set(str(t["zone"]) for t in targets) != set(original["incline_support_ticks"]):
        raise ValueError("Slope targets differ from the baseline.")
    seed = args.seed if args.seed is not None else original["seed"]
    overrides = {}
    if args.mode != "baseline":
        overrides["finish_flat_speed_m_s" if args.mode == "finish" else "clear_flat_speed_m_s"] = args.speed
    if args.mode == "guarded":
        overrides["clear_flat_balance_guard"] = True
    graph.update(overrides)
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    (out / "layout.json").write_bytes((args.verified / "layout.json").read_bytes())
    save(out / "network.json", graph)
    save(out / "inputs.json", dict(verified=str(args.verified), seed=seed,
                                   layout_sha256=ev.sha(out / "layout.json"),
                                   actor_sha256=original["actor_sha256"],
                                   controller_sha256=ev.sha(Path(__file__).with_name("steel_will_dp6.py")),
                                   mission_sha256=ev.sha(Path(__file__).with_name("steel_will_curriculum.py")),
                                   graph_sha256=ev.sha(out / "network.json"),
                                   baseline_trace_sha256=qualification["trace_sha256"],
                                   changes=overrides))
    model = assemble(layout, ev.build_world)
    row, trace = trial(layout, graph, barriers, targets, model, seed, 2720., out / "progress.jsonl")
    np.savez_compressed(out / "trace.npz", **trace)
    row.update(level=10, title=layout["title"], trace_sha256=ev.sha(out / "trace.npz"),
               preceding_qualification_sha256=original["preceding_qualification_sha256"],
               actor_sha256=ev.sha(ev.BASE), wall_seconds=time.monotonic() - start)
    save(out / "report.json", row)
    for group in ("incline_segment_support_ticks", "mandatory_depression_support_ticks"):
        if set(row[group]) != set(original[group]):
            raise ValueError(f"Gate coverage mismatch for {group}")
    if row["strict_run_passed"]:
        save(out / "qualification.json", dict(level=10, seed=row["seed"], strict_run_passed=True,
                                              seconds=row["seconds"], trace_sha256=row["trace_sha256"],
                                              dance_s=row["celebration"]["dance_duration_s"],
                                              settle_s=row["strict_settle_s"], endpoint_error_m=row["final_error_m"],
                                              decision_count=len(row["verified_blocked_edges"]), title=layout["title"]))
    fields = ("strict_run_passed", "seconds", "fell", "collision", "fall_reason", "final_xy", "final_error_m",
              "strict_settle_s", "incline_segment_support_ticks", "mandatory_depression_support_ticks", "max_tilt_deg")
    source = "baseline" if seed == original["seed"] else "reference_on_other_seed"
    result = {name:{k:r.get(k) for k in fields} for name,r in ((source, original), ("trial",row))}
    result["wall_seconds"] = row["wall_seconds"]
    if seed == original["seed"]:
        with np.load(args.verified / "trace.npz") as baseline_trace:
            result["trace_comparison"] = comparison_trace(trace, baseline_trace)
    result["controller_event_counts"] = {
        name:sum(event["event"] == name for event in row["events"])
        for name in sorted({e["event"] for e in row["events"]})
    }
    save(out / "comparison.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
