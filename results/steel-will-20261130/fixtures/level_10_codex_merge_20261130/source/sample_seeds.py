"""Parallel native sampling of new dev/val seeds: b_closed paired (adaptive vs early+merge_slow)
plus a_closed open-road negative. Each run lands on disk immediately; slip events are counted as
independent sign-reversal episodes, not windowed frames."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

sys.path.insert(0, r"C:/Users/沈佳乐/Documents/Codex/2026-11-12/cu/work/miniduck_fixed_maze")

for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[n] = "1"

import numpy as np

from five_junction_maze import edge_id
from steel_will_learned_edges_probe import load, save
from steel_will_memory_recheck_trial import run


DEV = (146304, 146305, 146306, 146307, 146308, 146309)
VAL = (146314, 146315)
HORIZON = 300


def early_factory(network):
    from steel_will_enclosed_sheet import sheet_witness as witness
    import steel_will_curriculum as course
    genuine = course.make_pilot

    def factory(graph, limit):
        class Early(genuine(graph, limit)):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.seen_closure = False
                self.previous_sheet = None

            def event(self, name, t, pose, **details):
                super().event(name, t, pose, **details)
                if name == "blocked_connector" and details["scans"] >= 2:
                    self.seen_closure = True
                if name == "confirmed_early_sheet":
                    self.early_sheet_confirmed = True

            def command(self, pose, t, hits=None):
                self.current_clock = t
                self.actual_pose = pose
                return super().command(pose, t, hits)

            def barrier(self, a, b, pos, yaw, hits):
                old = super().barrier(a, b, pos, yaw, hits)
                if not self.seen_closure or not (a.endswith("_cross") and b.endswith("_exit")):
                    self.previous_sheet = None
                    return old
                m = witness(hits, pos, yaw, network["nodes"][a], network["nodes"][b])
                key = edge_id(a, b)
                prev = self.previous_sheet
                t = self.current_clock
                self.previous_sheet = (key, t, m["plane_m"]) if m else None
                if not m or not prev:
                    return old
                if prev[0] != key or not (0. < t - prev[1] < .12) or abs(prev[2] - m["plane_m"]) > .052:
                    return old
                self.votes = 1
                self.vote_edge = key
                self.event("confirmed_early_sheet", t, self.actual_pose, edge=list(key), **m)
                return True
        return Early
    return factory


def slip_episodes(path):
    vx = np.gradient(path[:, 1], path[:, 0])
    episodes = 0
    slipping = False
    for i in range(len(vx)):
        if not slipping and vx[i] < -0.02:
            slipping = True
            episodes += 1
        elif slipping and vx[i] > 0.02:
            slipping = False
    return episodes


def work(args):
    seed, scene, mode, source, out, classroom = args
    import steel_will_curriculum as course
    folder = out / scene / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    place = folder / mode
    if mode == "adaptive":
        shutil.copy2(source / "memory_before.json", folder / "memory_before.json")
        row = run((mode, source / scene, folder, classroom, seed, HORIZON))
    else:
        network = load(source / scene / "network.json")
        place.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "memory_before.json", folder / "memory_before.json")
        with patch.object(course, "make_pilot", early_factory(network)):
            row = run(("early", source / scene, folder, classroom, seed, HORIZON))
    z = np.load(place / "trace.npz", allow_pickle=False)
    path = z["path"]
    vx = np.gradient(path[:, 1], path[:, 0])
    rev = None
    for i in range(1, len(vx)):
        if vx[i - 1] > 0.01 and vx[i] < -0.02:
            rev = round(float(path[i, 0]), 2)
            break
    out_crossed = bool(np.any(path[:, 1] > -18.26))
    result = dict(seed=seed, scene=scene, mode=mode, fell=row["fell"], collision=row["collision"],
                  final_x=round(float(path[-1, 1]), 3), final_t=round(float(path[-1, 0]), 1),
                  first_reversal_s=rev, exit_crossed=out_crossed, slip_episodes=slip_episodes(path))
    (folder / f"{mode}_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--merge-source", type=Path, required=True)  # b_closed network has merge_slow
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--classroom", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEV))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    args.source = args.source.resolve()
    args.merge_source = args.merge_source.resolve()
    args.out = args.out.resolve()
    args.classroom = args.classroom.resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for seed in args.seeds:
        # b_closed: original rule (adaptive, no merge) vs candidate (early + merge_slow)
        jobs.append((seed, "b_closed", "adaptive", args.source, args.out, args.classroom))
        jobs.append((seed, "b_closed", "early", args.merge_source, args.out, args.classroom))
        # a_closed: open-road negative (candidate == original rule here)
        jobs.append((seed, "a_closed", "early", args.source, args.out, args.classroom))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(work, jobs))
    summary = {}
    for r in rows:
        summary.setdefault((r["scene"], r["mode"]), []).append(r)
    for key in sorted(summary):
        rs = summary[key]
        print(key, json.dumps([{k: r[k] for k in ("seed", "fell", "collision", "final_x", "slip_episodes", "first_reversal_s")} for r in rs], ensure_ascii=False), flush=True)
    save(args.out / "sample_results.json", rows)
    print("total rows", len(rows), flush=True)


if __name__ == "__main__":
    main()
