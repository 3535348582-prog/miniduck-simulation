"""Score wave-valley runs against the frozen native controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from steel_will_valley_support_trial import read, wave_exit


def source_cases(previous):
    lead = "lead_300/b_closed"
    speed = "speed_gate/lead_320/b_closed"
    return {
        149053: previous / "fresh_full_149053/speed_gate/lead_2720_full/b_closed/149053/lead",
        146353: previous / lead / "146353/lead",
        146308: previous / speed / "146308/lead",
        147481: previous / speed / "147481/lead",
        147487: previous / speed / "147487/lead",
        147493: previous / lead / "147493/lead",
        147499: previous / lead / "147499/lead",
    }


def measured(path, reference, stop=290.):
    report = read(path / "report.json")
    reference_report = read(reference / "report.json")
    if (report["seed"], report["start_xyz"]) != (reference_report["seed"], reference_report["start_xyz"]):
        raise ValueError("Paired seed or starting pose differs")
    for name in ("actor_sha256", "source_map"):
        if read(path / "summary.json")[name] != read(reference / "summary.json")[name]:
            raise ValueError(f"Paired input differs: {name}")
    with np.load(path / "trace.npz", allow_pickle=False) as test, np.load(
        reference / "trace.npz", allow_pickle=False
    ) as old:
        data = test["path"]
        common = min(len(data), len(old["path"]))
        divergence = np.flatnonzero(np.any(test["qpos"][:common] != old["qpos"][:common], axis=1))
        first_pose_change = float(data[divergence[0], 0]) if len(divergence) else None
        data = data[data[:, 0] <= stop]
        exit_point = wave_exit(data, np)
    fell = bool(report["fell"] and report["seconds"] <= stop)
    collision = bool(report["collision"] and report["seconds"] <= stop)
    return dict(exit_s=exit_point["t_s"] if exit_point else None, fell=fell, collision=collision,
                completed=bool(exit_point and not fell and not collision), first_pose_change=first_pose_change,
                ended_s=report["seconds"], final_xy=report["final_xy"],
                peak_tilt_deg=report["max_tilt_deg"], reached=report["goal_reached"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--previous", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    reference_folders = source_cases(args.previous)
    rows = []
    for outcome in sorted(args.out.glob("*_290/*/outcome.json")):
        result = read(outcome)
        variant, seed = result["variant"], result["seed"]
        reference = reference_folders[seed]
        record = measured(outcome.parent / variant, reference)
        baseline = measured(reference, reference)
        status = ("rescued" if record["completed"] and not baseline["completed"]
                  else "regressed" if baseline["completed"] and not record["completed"]
                  else "preserved" if record["completed"] else "still_failed")
        rows.append(dict(seed=seed, variant=variant, status=status, baseline=baseline, candidate=record))
    (args.out / "paired_290.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row["variant"], row["seed"], row["status"], row["baseline"]["exit_s"],
              row["candidate"]["exit_s"], row["candidate"]["fell"],
              row["candidate"]["first_pose_change"])
    full_rows = []
    for outcome in sorted(args.out.glob("*_2720/*/outcome.json")):
        result = read(outcome)
        report = read(outcome.parent / result["variant"] / "report.json")
        strict = result["audit"] or {}
        finish = report.get("independent_memory_finish", {})
        dance = finish.get("dance") or {}
        full_rows.append(dict(seed=result["seed"], variant=result["variant"],
                              seconds=report["seconds"], finish_error_m=report["final_error_m"],
                              settle_s=report["strict_settle_s"], peak_tilt_deg=report["max_tilt_deg"],
                              arrival=report["goal_reached"], fell=report["fell"],
                              collision=report["collision"], final_xy=report["final_xy"],
                              navigation_pass=strict.get("memory_assisted_route_completed"),
                              dance_ticks=dance.get("dance_ticks", 0),
                              hold_s=dance.get("post_dance_hold_s", 0.),
                              combined_pass=finish.get("passed", False),
                              original_all_walls_pass=report["strict_run_passed"],
                              walls=strict.get("wall_coverage_this_run")))
    (args.out / "full_course_results.json").write_text(
        json.dumps(full_rows, indent=2) + "\n", encoding="utf-8")
    for row in full_rows:
        print("full", row["variant"], row["seed"], row["seconds"], row["arrival"],
              row["fell"], row["combined_pass"])


if __name__ == "__main__":
    main()
