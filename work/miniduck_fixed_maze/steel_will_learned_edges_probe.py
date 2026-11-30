"""Compare one cold lap with one familiar-map lap, using only previous encounter events."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from five_junction_maze import edge_id


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def memory_from(events):
    walls, pits = {}, {}
    for i, e in enumerate(events):
        if e["event"] == "blocked_connector":
            walls[edge_id(*e["edge"])] = e["time_s"]
        elif e["event"] == "depression_connector_bypassed":
            returned = next(r for r in events[i+1:] if r["event"] == "returned_to_local_junction")
            # A measured cost for having to get back out if this branch is rejected.
            # Finite, so mandatory rough terrain stays available.
            pits[edge_id(*e["edge"])] = returned["time_s"] - e["time_s"]
    return walls, pits


def run(args):
    folder, classroom, result, seed, mode, seconds, full = args
    os.environ["MINIDUCK_TRAINING"] = str(classroom)
    import steel_will_curriculum as task
    import evaluate as ev
    from steel_will import assemble
    src = load(folder/"report.json")
    if not src["strict_run_passed"] or src["seed"] == seed or src["actor_sha256"] != ev.sha(ev.BASE):
        raise ValueError("Expected a qualified prior on a different seed of the frozen actor")
    layout = load(folder/"layout.json")
    graph = load(folder/"network.json")
    dest = result/mode
    dest.mkdir()
    walls, pits = memory_from(src["events"])
    constructor = task.make_pilot
    def remembered(network, limit):
        standard = constructor(network, limit)
        class Remembered(standard):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.closed.update(walls)
        return Remembered
    if mode == "familiar":
        for e in graph["edges"]:
            e["seconds"] += pits.get(edge_id(e["a"], e["b"]), 0.)
    save(dest/"network.json", graph)
    save(dest/"layout.json", layout)
    model = assemble(layout, ev.build_world)
    if full:
        from steel_will_clearflat_full import course_targets
        barriers, slopes = course_targets(layout)
    else:
        barriers, slopes = set(), []
    with (patch.object(task, "make_pilot", remembered) if mode=="familiar" else nullcontext()):
        row, trace = task.trial(layout, graph, barriers, slopes, model, seed, seconds, dest/"progress.jsonl")
    row["scope"] = ("Full frozen course. Safe arrival and exhaustive wall audit scored separately."
                    if full else "Fixed-map prefix only, first merge. No full mission qualification.")
    if full:
        crossed = bool(np.any(trace["path"][:,1] > layout["finish_line_x"]))
        row["safe_arrival"] = bool(crossed and row["goal_reached"] and not row["fell"]
                                   and not row["collision"] and row["strict_settle_s"] >= 3.
                                   and row["final_error_m"] <= .05 and abs(row["finish_yaw_error_deg"]) <= 3.)
        if row["safe_arrival"] and "celebration" not in row:
            from slope10_finish_celebration import celebrate
            actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
            dance = []
            info = dict(path=trace["path"][:,1:3], seconds=row["seconds"], strict_nav_success=True)
            row["celebration"] = celebrate(actor, info, lambda pose,t: dance.append(pose.copy()),
                                           amplitude=1.7, goal=tuple(layout["goal_xy"]),
                                           finish_line_x=layout["finish_line_x"],
                                           exit_y_bounds=(layout["goal_xy"][1]-.13,layout["goal_xy"][1]+.13),
                                           sample_dt=.04)
            trace["dance_qpos"] = np.asarray(dance)
        dance = row.get("celebration",{})
        row["safe_arrival_and_dance"] = bool(row["safe_arrival"] and dance.get("pass")
                                             and dance["dance_ticks"] == 500 and dance["post_dance_hold_s"] >= 2.)
        row["mandatory_terrain_covered"] = all(c >= 10 for c in (
            *row["incline_segment_support_ticks"].values(),*row["mandatory_depression_support_ticks"].values()))
    row["seed"] = seed
    row["actor_sha256"] = ev.sha(ev.BASE)
    np.savez_compressed(dest/"trace.npz", **trace)
    row["trace_sha256"] = ev.sha(dest/"trace.npz")
    save(dest/"report.json", row)
    # The physical gate is fixed relative to the known route graph; all modes must
    # cross it forwards near the centre line, after rejoining from the side branch.
    gate = graph["nodes"]["J1"][0] + .12
    path = trace["path"]
    crossed = np.flatnonzero((path[:-1,1] < gate) & (path[1:,1] >= gate) & (abs(path[1:,2]) <= .25))
    when = None
    if len(crossed):
        i = crossed[0]
        w = (gate-path[i,1])/(path[i+1,1]-path[i,1])
        when = float(path[i,0]+w*(path[i+1,0]-path[i,0]))
    prior = mode == "familiar"
    events = [e for e in row["events"] if when is None or e["time_s"] <= when]
    plans = [e for e in events if e["event"]=="planned"]
    return dict(mode=mode, seed=seed, start_xyz=row["start_xyz"], gate_x=gate,
                gate_time=when, first_path=plans[0]["remaining"][:5],
                safe_arrival_and_dance=row.get("safe_arrival_and_dance"), original_full_audit=row["strict_run_passed"],
                mandatory_terrain_covered=row.get("mandatory_terrain_covered"), endpoint=row["final_xy"],
                walls_seen_before_gate=sum(e["event"]=="blocked_connector" for e in events),
                pits_bypassed_before_gate=sum(e["event"]=="depression_connector_bypassed" for e in events),
                replans_before_gate=len(plans)-1, fell_through_horizon=row["fell"],
                collision_through_horizon=row["collision"], simulated_s=row["seconds"],
                source_actor_sha256=row["actor_sha256"], trace_sha256=row["trace_sha256"],
                prior_event_report=ev.sha(folder/"report.json") if prior else None,
                prior_blocks=[list(k) for k in walls] if prior else [],
                prior_pit_delay_s=[dict(edge=list(k), seconds=v) for k,v in pits.items()] if prior else [])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for f in ("reference", "classroom", "out"):
        cli.add_argument("--"+f, type=Path, required=True)
    cli.add_argument("--seed", type=int, default=146301)
    cli.add_argument("--seconds", type=float, default=220.)
    cli.add_argument("--full", action="store_true")
    args=cli.parse_args()
    args.out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run,[(args.reference.resolve(),args.classroom.resolve(),args.out.resolve(),
                                 args.seed,m,args.seconds,args.full) for m in ("cold","familiar")]))
    if rows[0]["start_xyz"]!=rows[1]["start_xyz"]:
        raise ValueError("Mismatched starting states")
    save(args.out/"comparison.json", {"scope":"same-map full pair" if args.full else "same-map single-pair prefix", "trials":rows})
    for r in rows:
        print(r["mode"],r["gate_time"],r["walls_seen_before_gate"],r["fell_through_horizon"],
              r["collision_through_horizon"],flush=True)
