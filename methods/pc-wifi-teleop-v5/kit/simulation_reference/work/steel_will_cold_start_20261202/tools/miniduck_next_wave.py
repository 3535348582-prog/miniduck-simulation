"""Physical Steel Will navigation and precision-finish experiments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(repo, classroom, assets):
    os.environ.update(
        MINIDUCK_ROOT=str(assets),
        MINIDUCK_TRAINING=str(classroom),
        MINIDUCK_ASSET_ROOT=str(classroom),
        MINIDUCK_XML_DIR=str(classroom / "training/adapted/playground/open_duck_mini_v2/xmls"),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    sys.path[:0] = [
        str(repo / "work/miniduck_fixed_maze"),
        str(repo / "work/miniduck_native_gate_20261123"),
        str(classroom / "training"),
        str(classroom / "vendor"),
    ]


def shifted_layout(layout, graph):
    # Swap two physical blockers between visits. Keep nodes, route costs, and
    # the road-memory file unchanged. Only the native scanner sees the new wall.
    existing = next(wall for wall in layout["walls"] if wall["name"] == "late_wall_B0")
    shift = graph["nodes"]["A0_cross"][1] - graph["nodes"]["B0_cross"][1]
    existing.update(name="late_wall_A0", y_bounds=[y + shift for y in existing["y_bounds"]])
    return layout


def route_score(target, graph):
    import numpy as np

    row = read(target / "report.json")
    result = read(target / "summary.json")
    live = row["events"]
    with np.load(target / "trace.npz", allow_pickle=False) as trace:
        path = trace["path"]
        # Cached memory may make J1 observation unnecessary. The physical
        # cross-section is identical for every run regardless of route events.
        distance = np.linalg.norm(path[:, 1:3] - graph["nodes"]["J0"], axis=1)
        passed_fork = path[:, 1] > graph["nodes"]["J1"][0] + .12
        early = int(np.flatnonzero(passed_fork)[0]) if passed_fork.any() else len(path) - 1
    events = [event for event in live if event["time_s"] <= path[early, 0]]
    blocks = [event for event in events if event["event"] == "blocked_connector" and event["scans"] >= 2]
    returns = [event["node"] for event in events if event["event"] == "returned_to_local_junction"]
    revised = [event for event in events if event["event"] == "reconsider_local_memory"]
    lanes = [
        label for lo, hi, label in [(-1.7, -.56, "A"), (-.45, .45, "C"), (.56, 1.7, "B")]
        if ((path[:, 1] > graph["nodes"]["A0_exit"][0] - .15)
            & (path[:, 1] < graph["nodes"]["A0_exit"][0] + .15)
            & (path[:, 2] >= lo) & (path[:, 2] <= hi)).any()
    ]
    blocked_edges = [event["edge"] for event in blocks]
    return {
        **result,
        "reached_first_merge": result["gate_time_s"] is not None,
        "first_fork_confirmed_walls": blocked_edges,
        "first_fork_repeated_block_count": len(blocked_edges) - len({tuple(e) for e in blocked_edges}),
        "first_fork_local_returns": returns,
        "first_fork_revisions": revised,
        "first_fork_lanes_reaching_exit": lanes,
        "max_distance_from_first_junction_before_merge_m": float(distance[:early + 1].max()),
        "returned_to_start_after_closure": bool(blocks and (
            (path[:, 0] >= blocks[0]["time_s"]) & (path[:, 0] <= path[early, 0])
            & (path[:, 1] < graph["nodes"]["start"][0] + .13)
        ).any()),
        "goal_reached": row["goal_reached"],
        "fall_reason": row["fall_reason"],
        "final_xy": row["final_xy"],
        "peak_tilt_deg": row["max_tilt_deg"],
        "cleared_first_wave_exit": bool(((path[:, 1] >= graph["nodes"]["A1_exit"][0] - .68)
                                         & (abs(path[:, 2] - graph["nodes"]["A1_exit"][1]) <= .45)).any()),
    }


def postpone_reopening(memory, standard, adaptive):
    """Keep suspect closures until the current fork needs a fallback."""
    from five_junction_maze import edge_id

    connectors = {
        edge_id(node, node.replace("_cross", "_exit"))
        for node, neighbors in memory.neighbors.items()
        if node.endswith("_cross") and node.replace("_cross", "_exit") in neighbors
    }

    class Pilot(standard):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.closed.update(memory.walls)
            self.confirmed_now = set()
            self.changed_forks = set()

        def event(self, name, t, pose, **details):
            super().event(name, t, pose, **details)
            if name != "blocked_connector" or details["scans"] < 2:
                return
            observed = edge_id(*details["edge"])
            self.confirmed_now.add(observed)
            if observed in memory.open:
                self.changed_forks.add(observed)
            if adaptive and any(
                prior == observed or memory.parallel_choice(observed, prior) for prior in self.changed_forks
            ):
                local_choices = {edge for edge in connectors if memory.parallel_choice(observed, edge)}
                unopened = local_choices - self.closed - self.rough_edges
                uncertain = (local_choices & memory.walls) - self.confirmed_now
                if unopened and uncertain:
                    super().event("defer_recheck_at_fork", t, pose, blocked=list(observed),
                                  available=sorted(unopened), held=sorted(uncertain))
                elif uncertain:
                    self.closed.difference_update(uncertain)
                    memory.walls.difference_update(uncertain)
                    super().event("reconsider_local_memory", t, pose, blocked=list(observed),
                                  uncertain=sorted(uncertain))
            memory.walls.add(observed)
            memory.open.discard(observed)

    return Pilot


def route_trial(args, mode, seed):
    configure(args.repo, args.classroom, args.assets)
    import steel_will_curriculum as course
    import steel_will_recovery as recovery
    from steel_will_fullcourse_audit import course_requirements
    from steel_will_memory_recheck_trial import run
    from steel_will_revisable_memory import RoadMemory

    fixtures = args.repo / "results/steel-will-20261130/fixtures"
    previous = fixtures / "level_10_codex_merge_20261130"
    root = fixtures / "level_10_choice_v3_native_swapped_sides_20261130"
    original = root / "b_closed"
    trial_dir = args.out / str(seed) / mode
    inputs = trial_dir / "input"
    inputs.mkdir(parents=True)
    graph = read(original / "network.json")
    graph.update(merge_slow=True, merge_lateral_m=.15, merge_speed_m_s=.055, merge_turn_lead_m=.10)
    layout = read(original / "layout.json")
    if mode.startswith("changed"):
        shifted_layout(layout, graph)
    barriers, _ = course_requirements(layout, graph)
    save(inputs / "layout.json", layout)
    save(inputs / "network.json", graph)
    initial_memory = trial_dir / "memory_before.json"
    if args.memory:
        shutil.copyfile(args.memory, initial_memory)
    elif mode.endswith("empty"):
        RoadMemory(graph).store(initial_memory)
    else:
        shutil.copyfile(root / "memory_before.json", initial_memory)
    archived = load_module(previous / "speed_gate/source/steel_will_dp6.py")
    early = load_module(previous / "source/sample_seeds.py")
    pilot_patch = (patch.object(RoadMemory, "pilot", postpone_reopening)
                   if args.rule == "defer" else nullcontext())
    pace_patch = nullcontext()
    if args.uphill_cap is not None:
        cap = args.uphill_cap

        class UphillPreview(recovery.ToePacePreview):
            def command(self, command, max_vx=None, minimum_forecast_tilt=39.):
                if self.nav.surface == "up" and self.nav.near_grade > 5.2:
                    limit = cap if max_vx is None else min(cap, max_vx)
                    command = replace(command, vx=min(command.vx, limit))
                    max_vx = limit
                return super().command(command, max_vx, minimum_forecast_tilt)

        pace_patch = patch.object(recovery, "ToePacePreview", UphillPreview)

    uphill_support = nullcontext()
    if args.lateral_up:
        import evaluate as ev
        import numpy as np
        from steel_will_valley_support_trial import with_lateral_support
        side_aware = with_lateral_support(
            SimpleNamespace(EarlyDescentRecovery=recovery.SlopeRecovery),
            ev.A, ev.mujoco, np, "capture_transitions",
        )
        uphill_support = patch.object(recovery, "SlopeRecovery", side_aware)

    with patch.object(course, "make_pilot", archived.make_pilot), pilot_patch, pace_patch, uphill_support:
        factory = early.early_factory(graph)
        with patch.object(course, "make_pilot", factory):
            run((mode, inputs, trial_dir, args.classroom, seed, args.seconds))
    result = route_score(trial_dir / mode, graph)
    result.update(
        memory_rule=args.rule,
        uphill_cap_m_s=args.uphill_cap,
        lateral_uphill_support=args.lateral_up,
        layout_walls=sorted(barriers),
        unannounced_blocker=["A0_cross", "A0_exit"] if mode.startswith("changed") else None,
        initial_memory_sha256=sha256(initial_memory),
        physical_world="native MuJoCo",
    )
    save(trial_dir / "result.json", result)
    print(f"{seed} {mode}: merge={result['gate_time_s']} fall={result['fell']} collision={result['collision']}", flush=True)
    return result


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "classroom", "assets", "out"):
        parser.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=True)
    parser.add_argument("--seed", type=int, nargs="+", default=[146308])
    parser.add_argument("--seconds", type=int, default=210)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--rule", choices=("legacy", "defer"), default="legacy")
    parser.add_argument("--memory", type=lambda v: Path(v).resolve())
    parser.add_argument("--uphill-cap", type=float)
    parser.add_argument("--lateral-up", action="store_true")
    parser.add_argument("--cases", nargs="+", choices=("stable_warm", "stable_empty", "changed_warm", "changed_empty"),
                        default=["stable_warm", "stable_empty", "changed_warm", "changed_empty"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    jobs = [(args, mode, seed) for seed in args.seed for mode in args.cases]
    if len(jobs) == 1:
        summary = [route_trial(*jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = [pool.submit(route_trial, *job) for job in jobs]
            summary = [result.result() for result in results]
    for seed in args.seed:
        rows = [row for row in summary if row["seed"] == seed]
        assert len({(tuple(row["start"]), row["actor_sha256"]) for row in rows}) == 1
    save(args.out / "comparison.json", dict(scope="first fork, changed wall geometry after prior visit",
                                             script_sha256=sha256(Path(__file__)), trials=summary))


if __name__ == "__main__":
    main()
