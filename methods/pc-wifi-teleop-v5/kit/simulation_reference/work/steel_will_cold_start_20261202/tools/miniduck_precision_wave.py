"""Run a bounded native checkout of precision braking without changing the accepted actor."""

import argparse
import math
from pathlib import Path
import shutil
from unittest.mock import patch

from miniduck_next_wave import configure, load_module, read, save, sha256


FAST_BRAKE_FORECAST = False


def line_config(layout, mode, bound):
    x = layout["finish_line_x"]
    y = layout["goal_xy"][1]
    layout["celebration_finish"] = {
        "mode": "line", "start_xy": [x, y - .13], "end_xy": [x, y + .13],
        "approach_direction": [1., 0.], "position_bound_m": bound,
    }
    if mode == "predict":
        layout["goal_xy"] = [x + .032, y]


def line_guard(original_factory, layout, fine_brake):
    import numpy as np
    import evaluate as ev
    from control.mission_runner import DT

    x = layout["finish_line_x"]
    y = layout["goal_xy"][1]
    bound = layout["celebration_finish"]["position_bound_m"]
    # Require 2 mm of extra prediction margin on either end of the 2 cm band.
    low_x, high_x = x + bound + .002, x + .02 - bound - .002
    y_half_width = .13 - bound

    def factory(*args, **kwargs):
        class Guard(original_factory(*args, **kwargs)):
            def predict_stop(self, goal, goal_yaw=0., radius=.048, hold_ticks=150):
                physics = ev.mujoco
                fast = FAST_BRAKE_FORECAST
                model, live = ev.A.model, ev.A.data
                if self.brake_data is None:
                    self.brake_data = physics.MjData(model)
                state_type = physics.mjtState.mjSTATE_INTEGRATION
                state = getattr(self, "_brake_state", None) if fast else None
                if state is None:
                    state = np.empty(physics.mj_stateSize(model, state_type))
                    if fast:
                        self._brake_state = state
                physics.mj_getState(model, live, state, state_type)
                data = self.brake_data
                physics.mj_setState(model, data, state, state_type)
                physics.mj_forward(model, data)
                # Mirror the live mission runner's float32 targets and clock.
                command_at_brake = np.asarray(live.ctrl, dtype=np.float32).copy()
                previous_target = command_at_brake.copy()
                lower, upper = self.actor.limits.T
                slew = float(self.actor.contract["max_motor_velocity"] * self.actor.contract["dt"])
                substeps = round(DT / model.opt.timestep)
                initial_tick = round(float(live.time) / DT)
                brake_time = initial_tick * DT
                ground, feet = set(ev.A.ground), set(ev.A.feet)
                good_ticks = 0
                horizon = hold_ticks + 30
                for tick in range(horizon):
                    t = (initial_tick + tick) * DT
                    blend = min(1., (t - brake_time) / .45)
                    target = np.clip(command_at_brake + blend * (self.actor.default - command_at_brake),
                                     lower, upper).astype(np.float32, copy=False)
                    delta = target - previous_target
                    if np.any(np.abs(delta) > slew + 1e-6):
                        target = previous_target + np.clip(delta, -slew, slew)
                    previous_target = np.clip(target, lower, upper)
                    data.ctrl[:] = previous_target
                    if fast:
                        physics.mj_step(model, data, nstep=substeps)
                    else:
                        for _ in range(substeps):
                            physics.mj_step(model, data)
                    physics.mj_forward(model, data)
                    rotation = data.site_xmat[ev.A.imu].reshape(3, 3)
                    if rotation[2, 2] < .4 or any(
                        {c.geom1, c.geom2} & ev.A.robot_geoms and (
                            {c.geom1, c.geom2} & ev.A.walls or
                            ({c.geom1, c.geom2} & ground and not {c.geom1, c.geom2} & feet)
                        ) for c in data.contact
                    ):
                        if fine_brake:
                            self.brake_time = -math.inf
                        return False
                    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
                    settled = (low_x <= data.qpos[0] <= high_x
                               and abs(data.qpos[1] - y) <= y_half_width
                               and math.dist(goal, data.qpos[:2]) <= .05
                               and abs(ev.wrap(yaw - goal_yaw)) < math.radians(2.8)
                               and np.linalg.norm(data.qvel[:2]) < .02
                               and abs(data.qvel[5]) < .10
                               and np.linalg.norm(data.qvel[3:6]) < .20)
                    good_ticks = good_ticks + 1 if settled else 0
                    if good_ticks >= hold_ticks:
                        self.event("line_brake_forecast", float(live.time),
                                   (*live.qpos[:2], ev.A.heading()),
                                   forecast_depth_m=float(data.qpos[0] - x),
                                   forecast_stable_s=good_ticks * DT,
                                   forecast_sample_s=(initial_tick + tick + 1) * DT)
                        return True
                    if fast and good_ticks + horizon - tick - 1 < hold_ticks:
                        break
                if fine_brake:
                    # No admissible brake on this gait phase. Recheck at the
                    # next control tick instead of waiting for the legacy 60 ms.
                    self.brake_time = -math.inf
                return False

        return Guard

    return factory


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "classroom", "assets", "out"):
        cli.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--mode", choices=("gate_only", "predict"), required=True)
    cli.add_argument("--course", choices=("terminal", "full"), required=True)
    cli.add_argument("--blocked", action="store_true")
    cli.add_argument("--bound-m", type=float, default=0.)
    cli.add_argument("--fine-brake", action="store_true")
    args = cli.parse_args()
    if not .0 <= args.bound_m < .008 or args.blocked and args.course != "terminal":
        cli.error("Use a bound below 8 mm and use the barrier probe only in the terminal course")
    run(args)


def run(args):
    configure(args.repo, args.classroom, args.assets)
    from contextlib import nullcontext
    import numpy as np
    import evaluate as ev
    from steel_will import assemble
    import steel_will_curriculum as course
    from steel_will_memory_recheck_trial import run as route
    from steel_will_valley_support_trial import with_lateral_support
    import steel_will_recovery as recovery
    from miniduck_precise_finish_evidence import evidence_trial

    fixtures = args.repo / "results/steel-will-20261130/fixtures"
    before = fixtures / "level_10_codex_merge_20261130"
    root = fixtures / "level_10_choice_v3_native_swapped_sides_20261130"
    graph = read(root / "b_closed/network.json")
    layout = read(root / "b_closed/layout.json")
    graph.update(merge_slow=True, merge_lateral_m=.15, merge_speed_m_s=.055, merge_turn_lead_m=.10)
    true_line = layout["finish_line_x"]
    line_config(layout, args.mode, args.bound_m)
    full = args.course == "full"
    if not full:
        # A true native reset on the exact final stretch. Prior route events are
        # neither loaded nor credited here. A full run starts at the real start.
        start = [float(graph["nodes"]["J10"][0]) + .05, float(layout["goal_xy"][1])]
        layout["start_xy_yaw"] = [*start, 0.]
        graph["nodes"] = {"start": start, "finish": layout["goal_xy"]}
        graph["edges"] = [dict(a="start", b="finish", seconds=14.)]
        if args.blocked:
            layout["walls"].append(dict(name="new_finish_barrier",
                                        x_bounds=[true_line - .26, true_line - .20],
                                        y_bounds=[-.44, .44]))
    target = args.out
    inputs = target / "input"
    inputs.mkdir(parents=True)
    save(inputs / "layout.json", layout)
    save(inputs / "network.json", graph)
    for file in (Path(__file__), Path(__file__).with_name("miniduck_next_wave.py"),
                 Path(__file__).with_name("miniduck_precise_finish_evidence.py")):
        shutil.copy2(file, target / file.name)
    archived = load_module(before / "speed_gate/source/steel_will_dp6.py")
    early = load_module(before / "source/sample_seeds.py")
    guard_patch = (patch.object(course, "pilot_factory", line_guard(course.pilot_factory, layout, args.fine_brake))
                   if args.mode == "predict" else nullcontext())
    with patch.object(course, "make_pilot", archived.make_pilot), guard_patch:
        if not full:
            row, trace = course.trial(layout, graph, set(), [], assemble(layout, ev.build_world),
                                      args.seed, 48., target / "progress.jsonl")
            np.savez_compressed(target / "trace.npz", **trace)
            save(target / "report.json", row)
        else:
            memory = target / "memory_before.json"
            shutil.copyfile(getattr(args, "initial_memory", None) or root / "memory_before.json", memory)
            prior = {tuple(sorted(edge)) for edge in read(memory)["walls"]}
            factory = early.early_factory(graph)
            recovery_patch = (patch.object(recovery, "EarlyDescentRecovery", with_lateral_support(
                recovery, ev.A, ev.mujoco, np, "capture_transitions"
            )) if getattr(args, "use_valley_lateral", args.seed == 149053) else nullcontext())
            with patch.object(course, "make_pilot", factory), recovery_patch, patch.object(
                course, "trial", evidence_trial(course.trial, prior)
            ):
                route(("precision", inputs, target, args.classroom, args.seed, getattr(args, "horizon", 1200)), full_course=True)
            row = read(target / "precision/report.json")

    live = row.get("independent_memory_finish", {})
    result = {
        "scope": args.course, "seed": args.seed, "mode": args.mode, "barrier": args.blocked,
        "every_tick_brake_prediction": args.fine_brake,
        "actor_sha256": ev.sha(ev.BASE), "layout_sha256": sha256(inputs / "layout.json"),
        "runner_sha256": sha256(Path(__file__)), "stop_s": row["seconds"], "goal_reached": row["goal_reached"],
        "final_xy": row["final_xy"], "final_line_depth_m": row["final_xy"][0] - true_line,
        "precision": row.get("precision_finish"),
        "collision": row["collision"], "fell": row["fell"],
        "finish_events": [e for e in row["events"] if e["event"] in (
            "line_brake_forecast", "finish_corridor_blocked"
        )],
        "dance": live.get("dance", row.get("celebration")),
        "continuous_physics": live.get("continuity"),
        "full_route_and_dance_pass": live.get("passed"),
        "navigation_audit": row.get("full_course_audit"),
    }
    save(target / "result.json", result)
    print(f"{args.course} {args.seed} {args.mode}: depth={result['final_line_depth_m']:.4f} "
          f"precision={result['precision']} fell={row['fell']} hit={row['collision']}", flush=True)


if __name__ == "__main__":
    main()
