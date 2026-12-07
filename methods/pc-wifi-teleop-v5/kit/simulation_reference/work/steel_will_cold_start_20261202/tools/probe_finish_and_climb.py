"""Replay the last climb and terminal brake from original physical snapshots."""

import argparse
from copy import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from miniduck_next_wave import configure, read
from probe_a9_handover import select_snapshot
from probe_valley_reentry import init_model


def restore(ev, actor, state, phase, actions, friction):
    import numpy as np
    from slope_preview import STATE

    if friction != 1.0:
        for geom in set(ev.A.feet) | set(ev.A.ground):
            ev.A.model.geom_friction[geom, 0] *= friction
    ev.mujoco.mj_setState(ev.A.model, ev.A.data, state, STATE)
    ev.mujoco.mj_forward(ev.A.model, ev.A.data)
    actor.reset()
    actor.phase = float(phase)
    actor.actions = actions.copy()
    actor.targets = np.asarray(ev.A.data.ctrl, dtype=np.float32).copy()


def native_tick(ev, actor, command=None, reference=None, rate=1., hold=None):
    import numpy as np

    data = ev.A.data
    actor.targets = np.asarray(data.ctrl, dtype=np.float32).copy()
    if command is not None:
        yaw = ev.A.heading()
        obs = actor.build(ev.A.sensor("gyro"), ev.A.sensor("accelerometer"),
                          np.asarray(command, dtype=np.float32), data.qpos[ev.A.qaddr],
                          data.qvel[ev.A.daddr], ev.A.contacts(), heading=yaw)
        if reference is not None and command[0] > .01 and command[2] == 0.:
            error = float(np.clip(ev.wrap(yaw - reference), -.40, .40))
            obs[-2:] = [math.sin(error), math.cos(error)]
        raw = actor.infer(obs)
        target = actor.target(raw)
        phase = actor.phase
        actor.commit(raw, target)
        actor.phase = (phase + rate) % actor.contract["phase_period_steps"]
    else:
        start, ticks = hold
        target = start + min(1., ticks * .02 / .45) * (actor.default - start)
    low, high = actor.limits.T
    bound = float(actor.contract["max_motor_velocity"] * actor.contract["dt"])
    target = np.clip(np.asarray(target, dtype=np.float32), low, high)
    delta = target - actor.targets if command is None else target - np.asarray(data.ctrl, np.float32)
    if np.any(np.abs(delta) > bound + 1e-6):
        target = np.asarray(data.ctrl, np.float32) + np.clip(delta, -bound, bound)
    data.ctrl[:] = np.clip(target, low, high)
    for _ in range(10):
        ev.mujoco.mj_step(ev.A.model, data)
    ev.mujoco.mj_forward(ev.A.model, data)
    tilt = math.degrees(math.acos(float(np.clip(data.site_xmat[ev.A.imu, 8], -1., 1.))))
    failed = tilt > 75. or data.qpos[2] < .05 or ev.A.wall_hit() or ev.A.body_ground_hit()
    return tilt, bool(failed)


def climb(ev, run):
    import numpy as np

    p = run / "precision"
    row, state, actions = select_snapshot(p, 1220.22)
    report = read(p / "report.json")
    event = next(e for e in report["events"] if abs(e["time_s"] - 1220.16) < .001)
    actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
    with np.load(p / "trace.npz", allow_pickle=False) as trace:
        path, qpos = trace["path"], trace["qpos"]
    rate, speed, heading = row[5], row[6], row[3]
    expiry = event["time_s"] + event["hold_s"]
    for horizon in (expiry, event["time_s"] + 1.26, event["time_s"] + 2.0):
        for friction in (1., .9):
            init_model(read(p / "layout.json"), ev)
            restore(ev, actor, state, row[4], actions, friction)
            peak, failed, errors = 0., False, []
            last_recorded = np.searchsorted(path[:, 0], row[0] + 1e-5)
            while ev.A.data.time < horizon - .001:
                tilt, failed = native_tick(ev, actor, [speed, 0., 0.], heading, rate)
                peak = max(peak, tilt)
                if (last_recorded < len(path) and path[last_recorded, 0] <= ev.A.data.time + 1e-6
                        and ev.A.data.time <= expiry + 1e-6 and friction == 1.):
                    errors.append(float(np.max(np.abs(qpos[last_recorded] - ev.A.data.qpos))))
                    last_recorded += 1
                if failed:
                    break
            print(json.dumps(dict(kind="climb", friction=friction, requested_end=horizon,
                                  end_s=ev.A.data.time, peak_deg=peak, failed=failed,
                                  start_x=row[1], finish_x=ev.A.data.qpos[0],
                                  matched_frames=len(errors), max_pose_error=max(errors, default=None)),
                             allow_nan=False), flush=True)


def replay_terminal(ev, nav, actor, goal, line, nominal, predict_stop,
                    alignment_distance, terminal_metrics=None, heading_bias=0., physical_path=None):
    """Advance a finish approach in the active scratch simulation."""
    import numpy as np

    data = ev.A.data
    hold_start = None
    settled = False
    count, peak, failed, errors = 0, 0, False, []
    first_tick = round(data.time / .02)
    for n in range(750):
        t = (first_tick + n) * .02
        x, y = data.qpos[:2]
        dx = x - line
        dist = float(np.linalg.norm(data.qpos[:2] - goal))
        if hold_start is None and dist < .095 and t - nav.brake_time >= .055:
            nav.brake_time = t
            with patch.object(ev.A, "model", nominal):
                settled = predict_stop(goal)
        if settled or dx >= .020 or hold_start is not None:
            if hold_start is None:
                hold_start = n
                origin = np.asarray(data.ctrl, dtype=np.float32).copy()
            tilt, failed = native_tick(ev, actor, hold=(origin, n - hold_start))
        else:
            desired = float(np.clip(2.1 * (goal[1] - y), -.20, .20))
            if alignment_distance is not None:
                blend = float(np.clip(-dx / alignment_distance, 0., 1.))
                desired *= blend
                if heading_bias:
                    desired += heading_bias * (1. - blend)
            cmd = nav.steer(ev.A.heading(), desired, min(.095, .029 + .12 * dist), 1.)
            cap = float(np.interp(-dx, (.08, .36), (.028, .070)))
            if cmd.vx > cap:
                nav.forward_command = cap
            tilt, failed = native_tick(ev, actor, [min(cmd.vx, cap), cmd.vy, cmd.yaw_rate],
                                       nav.heading_reference, nav.phase_rate)
        peak = max(peak, tilt)
        x, y = data.qpos[:2]
        yaw = ev.A.heading()
        if physical_path is not None:
            physical_path.append([float(x), float(y)])
        stable = (0. < x - line <= .020 and abs(yaw) < math.radians(3.)
                  and math.dist((x, y), goal) <= .05
                  and np.linalg.norm(data.qvel[:2]) < .02
                  and np.linalg.norm(data.qvel[3:6]) < .20)
        count = count + 1 if stable else 0
        j = first_tick + n
        if terminal_metrics is not None and j < len(terminal_metrics) and n < 40:
            errors.append(float(np.max(np.abs(terminal_metrics[j, 1:4] - [x, y, yaw]))))
        if failed or count >= 152:
            break
    return dict(max_error_early=max(errors, default=None), seconds=n*.02,
                line_mm=(x-line)*1000., y_m=y, yaw_deg=math.degrees(yaw),
                stable_s=count*.02, peak_deg=peak, failed=failed, planner_accepted=settled,
                hold_started_s=hold_start*.02 if hold_start is not None else None)


def terminal(ev, run, friction, compare_friction_guard=False, alignment_distance=None,
             brake_hypotheses=(.90,), verify_dance=False):
    import numpy as np
    from heading_nav import HeadingNavigator
    from miniduck_precision_wave import line_guard

    p = run / "precision"
    layout = read(p / "layout.json")
    goal = np.asarray(layout["goal_xy"])
    line = layout["finish_line_x"]
    actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
    factory = line_guard(lambda *a, **kw: object, layout, True)
    variants = ("aligned", "dual_guard") if compare_friction_guard else ("baseline", "aligned")
    if alignment_distance is not None:
        variants = ("alignment_probe",)
    if compare_friction_guard:
        from run_finish_friction_guard import with_friction_confirmation

        confirmed = with_friction_confirmation(factory, brake_hypotheses)()
    with np.load(p / "trace.npz", allow_pickle=False) as z:
        terminal_metrics = z["terminal_metrics"]
    with np.load(run / "finish_approach_start.npz", allow_pickle=False) as z:
        start = {k: z[k] for k in z.files}
    for variant in variants:
        init_model(layout, ev)
        nominal = ev.A.model
        restore(ev, actor, start["state"], start["phase"], start["actions"], friction)
        if friction != 1.:
            nominal = copy(ev.A.model)
            for geom in set(ev.A.feet) | set(ev.A.ground):
                nominal.geom_friction[geom, 0] /= friction
        nav = HeadingNavigator(goal, "auto")
        nav.walk_heading = float(start["walk_heading"])
        nav.forward_command = float(start["forward_command"])
        nav.actor = actor
        nav.brake_time = -math.inf
        nav.brake_data = None
        nav.event = lambda *a, **kw: None
        brake_type = confirmed if variant == "dual_guard" else factory()
        predict_stop = brake_type.predict_stop.__get__(nav)
        blend = {"baseline": None, "alignment_probe": alignment_distance}.get(variant, .20)
        path = [] if verify_dance else None
        result = replay_terminal(ev, nav, actor, goal, line, nominal, predict_stop,
                                 blend, terminal_metrics, physical_path=path)
        if verify_dance and not result["failed"] and result["stable_s"] >= 3.:
            from slope10_finish_celebration import celebrate

            pose = ev.A.data
            start_t = float(pose.time)
            dance = celebrate(actor, dict(path=path, seconds=len(path)*.02, strict_nav_success=True),
                              lambda *_: None, goal=tuple(goal), finish_line_x=line, amplitude=1.7,
                              exit_y_bounds=(goal[1]-.13, goal[1]+.13), sample_dt=.02)
            result["dance"] = dance
            result["same_live_state_object"] = pose is ev.A.data
            result["dance_live_elapsed_s"] = float(pose.time)-start_t
        print(json.dumps(dict(kind="terminal", variant=variant, friction=friction,
                              alignment_distance_m=alignment_distance, **result),
                         allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "assets", "classroom", "run"):
        parser.add_argument("--" + key, required=True, type=lambda v: Path(v).resolve())
    parser.add_argument("--test", choices=("climb", "terminal"), required=True)
    parser.add_argument("--friction", type=float, default=1.)
    parser.add_argument("--compare-friction-guard", action="store_true")
    parser.add_argument("--brake-hypotheses", nargs="+", type=float, default=(.90,))
    parser.add_argument("--verify-dance", action="store_true")
    parser.add_argument("--alignment-distance", type=float)
    args = parser.parse_args()
    if args.alignment_distance is not None and (args.alignment_distance <= 0. or args.compare_friction_guard):
        parser.error("Choose one positive alignment distance or the friction-guard comparison")
    if any(not .80 <= ratio < 1. for ratio in args.brake_hypotheses):
        parser.error("Brake friction hypotheses must be in [.80, 1.0)")
    configure(args.repo, args.classroom, args.assets)
    import evaluate as ev
    if args.test == "climb":
        climb(ev, args.run)
    else:
        terminal(ev, args.run, args.friction, args.compare_friction_guard, args.alignment_distance,
                 args.brake_hypotheses, args.verify_dance)


if __name__ == "__main__":
    main()
