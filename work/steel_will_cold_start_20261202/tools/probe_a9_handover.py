"""Compare two native closed-loop speed choices from recorded A9 descent states."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from miniduck_next_wave import configure, read
from probe_valley_reentry import init_model


def select_snapshot(folder, clock):
    import numpy as np

    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        metadata = trace["snapshot_metadata"]
        index = int(np.argmin(abs(metadata[:, 0] - clock)))
        if abs(metadata[index, 0] - clock) > .001:
            raise ValueError(f"Snapshot {clock:.2f} is unavailable")
        return metadata[index], trace["snapshot_state"][index], trace["snapshot_actions"][index]


def run_choices(folder, clock, stop_x, cap_start):
    import numpy as np
    import evaluate as ev
    from heading_nav import ground_height
    from slope10_pace_sequence import physics_step
    from slope_preview import STATE
    from steel_will_recovery import PlateauSlopeRecovery

    layout = read(folder / "layout.json")
    graph = read(folder / "network.json")
    lane_y = graph["nodes"]["A9_exit"][1]
    meta, state, actions = select_snapshot(folder, clock)
    init_model(layout, ev)
    data, model = ev.A.data, ev.A.model
    report = read(folder / "report.json")
    plan_times = [row["t_s"] for row in report["recovery"]["plateau_descent"]["events"]]
    previous_plan = max(t for t in plan_times if t <= meta[0] + .001)
    remaining = (6 - round((meta[0] - previous_plan) / .02)) % 6

    def rollout(cap, held=None, max_ticks=410):
        actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
        nav = SimpleNamespace(heading_reference=meta[3], phase_rate=meta[5])
        planner = PlateauSlopeRecovery(actor, nav, "down")
        ev.mujoco.mj_setState(model, data, state, STATE)
        ev.mujoco.mj_forward(model, data)
        actor.reset()
        actor.phase = meta[4]
        actor.actions = actions.copy()
        actor.targets = np.asarray(data.ctrl, dtype=np.float32)
        if held is not None:
            planner.residual = held
            planner.remaining = remaining
            planner.phase_rate = float(meta[5])
        onset = None
        peak, failed = 0., False
        toe_until = -math.inf
        for tick in range(max_ticks):
            # Use the same toe geometry as Pilot, independent of the test cap.
            time = float(data.time)
            x, y = data.qpos[:2]
            z = float(data.qpos[2]) + .35
            back, here, front, far, farthest = [ground_height(x + step, y, z)
                                               for step in (-.13, 0., .18, .38, .52)]
            if (None not in (back, here, front, far, farthest) and back - here > .004
                    and here - front > .006 and abs(farthest - far) < .003 and here - far > .013):
                toe_until = time + .68
            speed = min(cap, .034 if time < toe_until else .042) if time >= cap_start - 1.e-6 else .042
            if onset is None and time >= cap_start - 1.e-6:
                r = data.site_xmat[ev.A.imu].reshape(3, 3)
                onset = dict(speed_m_s=float(data.qvel[0]), lateral_m_s=float(data.qvel[1]),
                             contacts=list(map(int, ev.A.contacts())), phase=float(actor.phase),
                             roll_deg=math.degrees(math.atan2(r[2, 1], r[2, 2])),
                             pitch_deg=math.degrees(math.atan2(-r[2, 0], r[2, 2])))
            desired = math.atan2(lane_y - y, .35)
            step = float(np.clip(ev.wrap(desired - nav.heading_reference), -.012, .012))
            nav.heading_reference = ev.wrap(nav.heading_reference + step)
            nav.phase_rate = 1.
            yaw = ev.A.heading()
            obs = actor.build(ev.A.sensor("gyro"), ev.A.sensor("accelerometer"), [speed, 0., 0.],
                              data.qpos[ev.A.qaddr], data.qvel[ev.A.daddr], ev.A.contacts(), heading=yaw)
            heading_error = float(np.clip(ev.wrap(yaw - nav.heading_reference), -.40, .40))
            obs[-2:] = [math.sin(heading_error), math.cos(heading_error)]
            action = planner(obs)
            target = actor.target(action)
            phase = actor.phase
            actor.commit(action, target)
            actor.phase = (phase + nav.phase_rate) % actor.contract["phase_period_steps"]
            _, tilt, failed = physics_step(target)
            peak = max(peak, tilt)
            if failed or data.qpos[0] >= stop_x:
                break
        planner.close()
        return dict(run=folder.parent.name, snapshot_s=round(float(meta[0]), 2), cap_start_s=cap_start,
                    cap_m_s=cap, held_ticks=remaining, onset=onset, seconds=round((tick + 1) * .02, 2),
                    end_x=float(data.qpos[0]), peak_tilt_deg=peak, failed=bool(failed),
                    cleared=bool(not failed and data.qpos[0] >= stop_x))

    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        times = trace["path"][:, 0]
        candidates = np.flatnonzero((times > meta[0] + .001) & (times <= cap_start + .001))
        if not len(candidates):
            raise ValueError("The snapshot needs a recorded pose before the cap changes")
        index = int(candidates[0])
        replay_ticks = round((times[index] - meta[0]) / .02)
        expected_pose = trace["qpos"][index]
    held = None
    if remaining:
        actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
        planner = PlateauSlopeRecovery(actor, SimpleNamespace(), "down")
        moves = planner.moves
        planner.close()
        for delta in moves:
            rollout(.042, delta, replay_ticks)
            if np.array_equal(data.qpos, expected_pose):
                held = delta
                break
        if held is None:
            raise ValueError("The saved pose did not identify the held plan")
    rollout(.042, held, replay_ticks)
    if not np.array_equal(data.qpos, expected_pose):
        raise ValueError("The first recorded pose did not match exactly")
    for cap in (.042, .034):
        yield rollout(cap, held)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "assets", "classroom", "run"):
        parser.add_argument("--" + name, required=True, type=lambda v: Path(v).resolve())
    parser.add_argument("--snapshot", required=True, type=float)
    parser.add_argument("--cap-start", required=True, type=float)
    parser.add_argument("--stop-x", default=23.8, type=float)
    args = parser.parse_args()
    configure(args.repo, args.classroom, args.assets)
    for row in run_choices(args.run, args.snapshot, args.stop_x, args.cap_start):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
