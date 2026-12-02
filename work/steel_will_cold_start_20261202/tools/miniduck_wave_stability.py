"""Isolate uphill pace handover on the native Steel Will replay."""

import argparse
from dataclasses import replace
import math
from pathlib import Path
import shutil
import sys
from unittest.mock import patch


def attach_continuity(navigator, ev):
    """Keep an already-forecast pace briefly while ascending the same connector."""
    import numpy as np

    evaluate_command = navigator.command
    active = None
    lock_time = .42

    def command(pose, time, hits=None):
        nonlocal active
        current = evaluate_command(pose, time, hits)
        segment = tuple(navigator.path[:2])
        along_connector = (
            len(segment) == 2
            and segment[0].endswith("_cross")
            and segment[1].endswith("_exit")
        )
        moving = current.vx > .02 and abs(current.yaw_rate) < .005
        uphill = navigator.surface == "up" and navigator.near_grade > 4.4
        selected = navigator.toe_manages_pace and uphill
        if not along_connector or not moving or navigator.return_to is not None:
            active = None
            return current
        if active is not None:
            until, edge, saved, rate, heading = active
            error = abs(ev.wrap(float(pose[2]) - heading))
            upright = ev.A.data.site_xmat[ev.A.imu, 8]
            if (time < until and segment == edge and uphill and error < .20
                    and upright > math.cos(math.radians(45.))):
                navigator.toe_manages_pace = True
                navigator.heading_reference = heading
                navigator.phase_rate = rate
                return saved
            active = None
        if selected and navigator.heading_reference is not None:
            active = (time + lock_time, segment, current, navigator.phase_rate,
                      navigator.heading_reference)
            navigator.event("committed_uphill_pace", time, pose, seconds=lock_time,
                            vx_m_s=current.vx, phase_rate=navigator.phase_rate,
                            grade_deg=navigator.near_grade)
        return current

    navigator.command = command
    return navigator


def uphill_connector(navigator):
    segment = navigator.path[:2]
    return (navigator.surface == "up" and navigator.near_grade > 4.4
            and len(segment) == 2 and segment[0].endswith("_cross")
            and segment[1].endswith("_exit"))


def attach_upland_recovery(navigator):
    evaluate_command = navigator.command
    engaged = False

    def command(pose, time, hits=None):
        nonlocal engaged
        result = evaluate_command(pose, time, hits)
        if (uphill_connector(navigator) and result.vx > .02
                and abs(result.yaw_rate) < .005 and navigator.return_to is None):
            navigator.terminal_climb_active = True
            if not engaged:
                navigator.event("upslope_support_started", time, pose,
                                sensed_grade_deg=navigator.near_grade)
            engaged = True
        else:
            engaged = False
        return result

    navigator.command = command
    return navigator


def attach_valley_reentry(navigator):
    """Protect a second ascent after a descent has actually been commanded."""
    evaluate_command = navigator.command
    previous_edge = ()
    down_since = None
    active = False
    navigator.observed_descent_edge = None

    def command(pose, time, hits=None):
        nonlocal previous_edge, down_since, active
        result = evaluate_command(pose, time, hits)
        edge = tuple(navigator.path[:2])
        if previous_edge != edge or navigator.return_to is not None:
            previous_edge, down_since = edge, None
            navigator.observed_descent_edge = None
        if navigator.surface == "down" and navigator.near_grade < -4.4 and result.vx > .02:
            down_since = time if down_since is None else down_since
            if time - down_since >= .18:
                navigator.observed_descent_edge = edge
        else:
            down_since = None
        protect = uphill_connector(navigator) and navigator.observed_descent_edge == edge and result.vx > .02
        if protect:
            navigator.terminal_climb_active = True
            navigator.toe_manages_pace = False
            if not active:
                navigator.event("valley_second_ascent_support", time, pose, edge=list(edge),
                                grade_deg=navigator.near_grade)
        active = protect
        return result

    navigator.command = command
    return navigator


def attach_prestance(navigator, ev, slow_approach=False, align_nodes=None):
    """Settle on flat ground before the first ascent on a connector."""
    import numpy as np
    from heading_nav import ground_height

    evaluate_command = navigator.command
    handled = set()
    waiting_on = None
    approach = None
    stable_ticks = 0
    aligning = False

    def command(pose, time, hits=None):
        nonlocal waiting_on, approach, stable_ticks, aligning
        current = evaluate_command(pose, time, hits)
        edge = tuple(navigator.path[:2])
        straight = abs(current.yaw_rate) < .005
        if (not straight or navigator.return_to is not None or len(edge) != 2
                or navigator.phase in ("hold", "settle")
                or not edge[0].endswith("_cross") or not edge[1].endswith("_exit")):
            waiting_on = None
            approach = None
            aligning = False
            return current
        if waiting_on is not None and waiting_on != edge:
            waiting_on = None
        if (waiting_on is None and approach is None and edge not in handled
                and hits is not None and current.vx > .02):
            pos = np.asarray(pose[:2])
            heading = navigator.heading_reference
            if heading is None:
                return current
            direction = np.array([math.cos(heading), math.sin(heading)])
            origin_z = float(ev.A.data.qpos[2]) + .35
            heights = [ground_height(*(pos + direction * s), origin_z)
                       for s in (-.12, 0., .12, .38, .55)]
            if (None not in heights and max(heights[:3]) - min(heights[:3]) < .003
                    and heights[4] - heights[3] > .012
                    and heights[4] - heights[1] >= .026):
                if slow_approach:
                    approach = (edge, pos.copy(), direction)
                    handled.add(edge)
                else:
                    waiting_on, stable_ticks = edge, 0
                event = "preslope_crawl_started" if slow_approach else "preslope_stand_started"
                navigator.event(event, time, pose, edge=list(edge),
                                rise_ahead_m=heights[4] - heights[1])
        if approach is not None:
            active_edge, origin, direction = approach
            advance = float((np.asarray(pose[:2]) - origin) @ direction)
            if active_edge == edge and advance < .27 and current.vx > .02:
                cap = .032
                navigator.forward_command = min(navigator.forward_command, cap)
                if navigator.toe_manages_pace and current.vx > cap:
                    navigator.toe_manages_pace = False
                return replace(current, vx=min(current.vx, cap))
            approach = None
            navigator.event("preslope_crawl_finished", time, pose, advance_m=advance)
        if waiting_on is None:
            return current
        data = ev.A.data
        error = 0.
        if align_nodes is not None:
            entrance, exit_point = (align_nodes[key] for key in edge)
            desired = math.atan2(exit_point[1] - entrance[1], exit_point[0] - entrance[0])
            error = ev.wrap(desired - float(pose[2]))
        if aligning:
            navigator.forward_command = 0.
            navigator.toe_manages_pace = False
            navigator.phase_rate = 1.
            if abs(error) > .09:
                return ev.MotionCommand(0., 0., float(np.clip(2. * error, -.43, .43)), 1., "turn")
            aligning = False
            stable_ticks = 0
        stable = (np.linalg.norm(data.qvel[:2]) <= .022
                  and np.linalg.norm(ev.A.sensor("gyro")) <= .18
                  and bool(np.all(ev.A.contacts())))
        stable_ticks = stable_ticks + 1 if stable else 0
        if stable_ticks >= 8:
            if abs(error) > .16:
                aligning = True
                navigator.event("preslope_alignment_started", time, pose, error_rad=error)
            else:
                handled.add(waiting_on)
                waiting_on = None
                navigator.event("preslope_stand_released", time, pose, stable_s=stable_ticks * .02)
        navigator.forward_command = 0.
        navigator.toe_manages_pace = False
        return ev.brake()

    navigator.command = command
    return navigator


def measured(entry, arrays):
    import numpy as np

    path = arrays["path"]
    q = arrays["qpos"][:, 3:7]
    w, x, y, z = q.T
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x*x + y*y), -1., 1.)))
    roll = np.degrees(np.arctan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w*y - z*x), -1., 1.)))
    velocity = np.gradient(path[:, 1:3], path[:, 0], axis=0)
    inside = (path[:, 1] >= entry[0] - .35) & (path[:, 1] <= entry[1] + .05)
    frames = np.flatnonzero(inside & (abs(path[:, 2] - entry[2]) <= .42))
    if not len(frames):
        return dict(entered=False, wave_exit=False)
    sequence = path[frames]
    xs = sequence[:, 1]
    worst_backslide = float(np.max(np.maximum.accumulate(xs) - xs))
    exits = sequence[xs >= entry[1]]
    report = {
        "entered": True,
        "wave_exit": bool(len(exits)),
        "wave_exit_s": float(exits[0, 0]) if len(exits) else None,
        "wave_peak_tilt_deg": float(np.max(tilt[frames])),
        "wave_peak_abs_roll_deg": float(np.max(abs(roll[frames]))),
        "wave_worst_backslide_m": worst_backslide,
        "wave_forward_min_m_s": float(np.min(velocity[frames, 0])),
        "min_pitch_deg": float(np.min(pitch[frames])),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "classroom", "assets", "base", "out"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=215)
    parser.add_argument("--mode", choices=("control", "commit", "nominal_up", "plateau_up",
                                           "prestance_latched", "crawl", "valley", "valley_aligned"), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.base / "02_finish_full/149053_fine_brake"))
    from miniduck_next_wave import configure, read, route_trial, save, sha256
    configure(args.repo, args.classroom, args.assets)
    import evaluate as ev
    import numpy as np
    import steel_will_recovery as recovery

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / Path(__file__).name)
    args.rule, args.uphill_cap, args.lateral_up = "legacy", None, False
    args.memory = args.base / "01_route_ab/stable_warm/146308/stable_warm/stable_warm/memory_after.json"
    original = ev.run_case

    def wrapped(*call, **settings):
        create_navigator = settings["navigator_type"]
        nodes = (read(out / str(args.seed) / "stable_warm/input/network.json")["nodes"]
                 if args.mode == "valley_aligned" else None)

        def factory(*p, **kw):
            navigator = create_navigator(*p, **kw)
            if args.mode == "commit":
                return attach_continuity(navigator, ev)
            if args.mode in ("prestance_latched", "crawl"):
                return attach_prestance(navigator, ev, slow_approach=args.mode == "crawl")
            if args.mode in ("valley", "valley_aligned"):
                return attach_valley_reentry(attach_prestance(navigator, ev, align_nodes=nodes))
            return attach_upland_recovery(navigator)

        settings["navigator_type"] = factory
        return original(*call, **settings)

    if args.mode in ("commit", "prestance_latched", "crawl"):
        with patch.object(ev, "run_case", wrapped):
            result = route_trial(args, "stable_warm", args.seed)
    elif args.mode in ("nominal_up", "plateau_up", "valley", "valley_aligned"):
        from contextlib import nullcontext

        class UphillSupportPriority(recovery.ToePacePreview):
            def command(self, command, max_vx=None, minimum_forecast_tilt=39.):
                previously_descended = (
                    args.mode not in ("valley", "valley_aligned")
                    or getattr(self.nav, "observed_descent_edge", None) == tuple(self.nav.path[:2])
                )
                if uphill_connector(self.nav) and previously_descended:
                    self.selection = None
                    self.until = -1.
                    return command
                return super().command(command, max_vx, minimum_forecast_tilt)

        route_patch = (patch.object(ev, "run_case", wrapped)
                       if args.mode in ("plateau_up", "valley", "valley_aligned") else nullcontext())
        with patch.object(recovery, "ToePacePreview", UphillSupportPriority), route_patch:
            result = route_trial(args, "stable_warm", args.seed)
    else:
        result = route_trial(args, "stable_warm", args.seed)
    source = out / str(args.seed) / "stable_warm/stable_warm"
    record = read(source / "report.json")
    layout = read(source / "layout.json")
    zone = next(profile for profile in layout["terrain"]["profiles"] if profile["zone"] == 1)
    entry = [zone["x"] + zone["points"][0], zone["x"] + zone["points"][-1], zone["y"]]
    with np.load(source / "trace.npz", allow_pickle=False) as arrays:
        stability = measured(entry, arrays)
    result.update(
        variant=args.mode,
        wave_profile=entry,
        wave_stability=stability,
        selected_interventions=[e for e in record["events"] if e["event"] in (
            "committed_uphill_pace", "upslope_support_started", "preslope_stand_started",
            "preslope_stand_released", "preslope_crawl_started", "preslope_crawl_finished",
            "valley_second_ascent_support", "preslope_alignment_started"
        )],
        controller_sha256=sha256(out / Path(__file__).name),
    )
    save(out / "stability.json", result)
    print(args.mode,args.seed,stability,flush=True)


if __name__ == "__main__":
    main()
