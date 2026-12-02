"""Check trace receipts and summarize the completed terrain-handover experiments."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from transition_metrics import course_timing, load


ACTOR = "e20d7bd9a8bd9138dfe5e51e6c8d0e60b44d4dd08c57fa6a8e4e773dce058eb7"
HANDOVER = "flat_confirmed_with_recent_both_feet_support"


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def complete(root, name):
    run = root / name
    data = load(run / "transition.json")
    physics = run / "precision"
    report = load(physics / "report.json")
    if data["actor_sha256"] != ACTOR or data["trace_sha256"] != digest(physics / "trace.npz"):
        raise ValueError(f"Policy or trace mismatch in {name}")
    if bool(data["full_route_and_dance_pass"]) != bool(report["independent_memory_finish"]["passed"]):
        raise ValueError(f"Inconsistent native acceptance in {name}")
    memory = report["independent_memory_finish"]
    if memory["passed"]:
        if not all(memory["gates"].values()) or not 0 <= data["final_line_depth_m"] <= .02000001:
            raise ValueError(f"Acceptance criteria unmet in {name}")
        continuity = memory["continuity"]
        if (not continuity["same_live_mjdata"] or not continuity["clock_contiguous"]
                or memory["dance"]["dance_ticks"] != 500 or memory["dance"]["post_dance_hold_s"] < 2.):
            raise ValueError(f"Missing same-state dance in {name}")
    nav = report["full_course_audit"]
    counts = {"slopes": len(nav["supported_slopes"]), "pits": len(nav["supported_pits"]),
              "walls_observed_this_run": nav["wall_coverage_this_run"]}
    fields = {key: data.get(key) for key in (
        "seed", "stop_s", "fell", "collision", "fall_reason", "final_xy", "final_line_depth_m",
        "full_route_and_dance_pass", "max_tilt_deg", "trace_sha256", "handover", "accepted_prefix",
        "verified_flat_pace_ticks", "initial_memory_sha256")}
    return fields | counts | {"native_dance_ticks": memory["dance"]["dance_ticks"] if memory["dance"] else 0,
                              "timing_s": course_timing(physics),
                              "blocking_observations": sum(e["event"] == "blocked_connector" for e in report["events"]),
                              "local_returns": sum(e["event"] == "returned_to_local_junction" for e in report["events"])}


def same_track(first, second):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        return {key: bool(np.array_equal(a[key], b[key])) for key in ("path", "qpos", "gait", "phase")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    names = ("terrain_146308", "terrain_149053", "stress_warm_146711", "stress_warm_149711",
             "stress_shift_149053", "stress_cold_146308", "cold_valley_only_146308", "flat112_146308", "flat112_149053")
    trials = {name: complete(root, name) for name in names}
    verification = load(root / "ablation_and_baseline_timing.json")
    isolated = verification["third_wave"]["cases"]
    assert all(result["identical_to_baseline_before_test"] for result in isolated.values())
    dynamics = {}
    speed = {}
    for seed in (146308, 149053):
        old = args.reference / f"first_{seed}/precision/trace.npz"
        new = root / f"terrain_{seed}/precision/trace.npz"
        dynamics[str(seed)] = same_track(old, new)
        baseline = trials[f"terrain_{seed}"]
        candidate = trials[f"flat112_{seed}"]
        speed[str(seed)] = (round(baseline["stop_s"] - candidate["stop_s"], 2)
                            if baseline["full_route_and_dance_pass"] and candidate["full_route_and_dance_pass"] else None)
    retained = all(trials[name]["full_route_and_dance_pass"] and trials[name]["handover"]
                   and trials[name]["handover"]["reason"] == HANDOVER for name in names[:4])
    smoke = load(root / "smoke_v2/transition.json")
    assert smoke["smoke_pass"] and all(smoke["accepted_prefix"].values())
    report = {"retained_terrain_candidate": retained, "frozen_actor_sha256": ACTOR,
              "trials": trials, "same_track_as_previous": dynamics, "flat112_saved_seconds_if_both_pass": speed,
              "flat112_promoted": False, "isolated_third_wave": verification["third_wave"], "smoke_pass": True}
    (root / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
