"""Verify the point/line celebration gate and braking for a physical barrier."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--classroom", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out = args.out.resolve()
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom.resolve())
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import evaluate as ev
    from steel_will import assemble
    from steel_will_curriculum import trial

    floor = dict(x_bounds=[-1., 2.], y_bounds=[-1., 1.], profiles=[],
                 pits=[dict(name="off_route", x=.3, y=.68, width=.3,
                            length=.2, depth=.008, mandatory=False)])
    walls = [dict(name="wall_left", x_bounds=[-.8, 1.6], y_bounds=[.77, .82]),
             dict(name="wall_right", x_bounds=[-.8, 1.6], y_bounds=[-.82, -.77])]
    base = dict(map_id="finish_guard_probe", title="Finish guard", walls=walls, fixtures=[],
                goal_xy=[.7, 0.], goal_radius=.05, wall_height=.41, finish_line_x=.53,
                start_xy_yaw=[0., 0., 0.], optional_grade_zones=[], grade_targets_deg={},
                ground_only_rays=True, terrain=floor)
    graph = dict(nodes={"start": [0., 0.], "finish": [.70, 0.]},
                 edges=[{"a": "start", "b": "finish", "seconds": 9.}], retreat_mode="reverse")
    rows = []
    for mode in ("reference", "point", "line", "blocked"):
        layout = deepcopy(base)
        if mode in ("point", "blocked"):
            layout["celebration_finish"] = dict(mode="point", xy=layout["goal_xy"], position_bound_m=0.)
        if mode == "line":
            layout["finish_line_x"] = .65
            layout["celebration_finish"] = dict(mode="line", start_xy=[.65, -.13], end_xy=[.65, .13],
                                                approach_direction=[1., 0.], position_bound_m=0.)
        if mode == "blocked":
            layout["walls"].append(dict(name="portable_wall", x_bounds=[.55, .58], y_bounds=[-.40, .40]))
        result, _ = trial(layout, graph, set(), [], assemble(layout, ev.build_world), 149211, 24.)
        wall_events = [e for e in result["events"] if e["event"] == "finish_corridor_blocked"]
        keys = ("goal_reached", "seconds", "final_xy", "final_error_m", "fell", "collision", "celebration")
        rows.append(dict(mode=mode, precision=result.get("precision_finish"), blocked_events=wall_events,
                         **{key: result.get(key) for key in keys}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    reference, point, line, blocked = rows
    assert reference["celebration"]["pass"]
    assert point["goal_reached"] and point["celebration"] is None and not point["precision"]["allowed"]
    assert line["precision"]["allowed"] and line["celebration"]["pass"] and line["celebration"]["dance_ticks"] == 500
    assert blocked["blocked_events"] and not blocked["goal_reached"] and blocked["celebration"] is None
    assert not any(row["fell"] or row["collision"] for row in rows)
    print("Four native finish checks passed.")


if __name__ == "__main__":
    main()
