"""Compare the third wave ablations and time the complete course by geometry."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def course_timing(run):
    layout = load(run / "layout.json")
    with np.load(run / "trace.npz", allow_pickle=False) as archive:
        gait = archive["gait"]
        state = archive["terminal_metrics"]
    if len(gait) != len(state) or not np.allclose(gait[:, 0], state[:, 0], atol=1e-8, rtol=0):
        raise ValueError("The gait and physical state timestamps were not recorded together")
    dt = np.diff(np.r_[0., state[:, 0]])
    vx, vy, yaw = gait[:, 2:5].T
    moving = np.hypot(vx, vy) > .002
    turning = (abs(yaw) > .01) & ~moving
    hold = ~moving & ~turning
    x, y = state[:, 1:3].T
    terrain = layout["terrain"]
    ramp = np.zeros(len(state), dtype=bool)
    pit = np.zeros(len(state), dtype=bool)
    for profile in terrain["profiles"]:
        progress = (x - profile["x"]) * profile["direction"]
        ramp |= ((abs(y - profile["y"]) <= profile["width"] / 2)
                 & (progress >= profile["points"][0]) & (progress <= profile["points"][-1]))
    for depression in terrain["pits"]:
        pit |= ((abs(y - depression["y"]) <= depression["width"] / 2)
                & (abs(x - depression["x"]) <= depression["length"] / 2))
    classes = {"flat_travel": moving & ~ramp & ~pit, "ramp_zone_travel": moving & ramp & ~pit,
               "pit_zone_travel": moving & pit, "in_place_turn": turning, "hold_or_settle": hold}
    assert np.all(np.sum(list(classes.values()), axis=0) == 1)
    report = {key: round(float(dt[mask].sum()), 2) for key, mask in classes.items()}
    report["total_s"] = round(float(dt.sum()), 2)
    return report


def compare_third_wave(root):
    names = ("none", "stand", "valley", "both")
    cases = {name: load(root / ("ab_" + name) / "transition.json") for name in names}
    reference = root / "ab_none/precision/trace.npz"
    prefix_end = cases["none"]["test_entry"]["time_s"]
    rows = {}
    with np.load(reference, allow_pickle=False) as baseline:
        shared = baseline["path"][:, 0] < prefix_end
        for name, row in cases.items():
            folder = root / ("ab_" + name) / "precision"
            report = load(folder / "report.json")
            with np.load(folder / "trace.npz", allow_pickle=False) as case:
                path = case["path"]
                qx, qy = case["qpos"][:, 4:6].T
                section = ((path[:, 1] >= 2.73) & (path[:, 1] <= 3.20) & (abs(path[:, 2] - 1.06) <= .24))
                tilt = np.degrees(np.arccos(np.clip(1 - 2 * (qx[section] ** 2 + qy[section] ** 2), -1, 1)))
                prefix = all(np.array_equal(case[k][:int(shared.sum())], baseline[k][shared]) for k in ("path", "qpos", "phase"))
                cleared = bool(np.any((path[:, 1] > 3.20) & (abs(path[:, 2] - 1.06) <= .24)))
            events = [e["event"] for e in report["events"] if e.get("edge") == row["test_edge"]]
            rows[name] = {"identical_to_baseline_before_test": prefix, "clear_toe": cleared,
                          "toe_peak_tilt_deg": round(float(tilt.max()), 2) if len(tilt) else None, "fell": row["fell"],
                          "collision": row["collision"], "fall_reason": row["fall_reason"],
                          "stand_applied": "preslope_stand_started" in events,
                          "valley_applied": "valley_second_ascent_support" in events,
                          "stop_s": row["stop_s"]}
    return {"test_entry_s": prefix_end, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--run", type=Path, action="append", default=[])
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = {"timing": {run.parent.name: course_timing(run) for run in args.run}}
    if args.ablation:
        result["third_wave"] = compare_third_wave(args.root)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
