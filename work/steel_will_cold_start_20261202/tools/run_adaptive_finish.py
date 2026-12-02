"""Choose a finish-line approach using the current simulated physical state."""

import argparse
from copy import copy
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from miniduck_next_wave import configure, read, save
from miniduck_precision_wave import line_guard
from probe_finish_and_climb import replay_terminal, restore
from probe_valley_reentry import init_model
import run_steep_finish_repair as finish
import run_support_recovery


def snapshot(ev, nav):
    import numpy as np

    model, data = ev.A.model, ev.A.data
    kind = ev.mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(ev.mujoco.mj_stateSize(model, kind))
    ev.mujoco.mj_getState(model, data, state, kind)
    return dict(state=state, phase=nav.actor.phase, actions=nav.actor.actions.copy(),
                walk_heading=nav.walk_heading, forward_command=nav.forward_command,
                pivoting=nav.pivoting)


class ApproachForecast:
    friction_tests = (1., .90)
    brake_hypotheses = ()

    def __init__(self, ev, layout):
        import numpy as np
        from heading_nav import HeadingNavigator

        self.ev = ev
        self.goal = np.asarray(layout["goal_xy"])
        self.line = layout["finish_line_x"]
        self.actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
        self.actor.warmup()
        # Distinct identities keep the evaluator's blinded live-physics
        # substitution away from scratch simulations.
        self.nominal = copy(ev.A.model)
        self.models = {1.: self.nominal}
        for ratio in self.friction_tests:
            if ratio == 1.:
                continue
            model = copy(self.nominal)
            for geom in set(ev.A.feet) | set(ev.A.ground):
                model.geom_friction[geom, 0] *= ratio
            self.models[ratio] = model
        self.data = ev.mujoco.MjData(self.nominal)
        self.navigator = line_guard(lambda *_a, **_k: HeadingNavigator, layout, True)()
        self.brake_guard = self.navigator
        if self.brake_hypotheses:
            from run_finish_friction_guard import with_friction_confirmation

            self.brake_guard = with_friction_confirmation(lambda: self.navigator, self.brake_hypotheses)()

    def rollout(self, start, distance, ratio, heading_bias=0.):
        ev = self.ev
        model = self.models[ratio]
        nav = self.navigator(self.goal, "auto")
        nav.walk_heading = start["walk_heading"]
        nav.forward_command = start["forward_command"]
        nav.pivoting = start["pivoting"]
        nav.actor = self.actor
        nav.brake_time = -math.inf
        nav.brake_data = None
        nav.event = lambda *_a, **_k: None
        with patch.object(ev.A, "data", self.data), patch.object(ev.A, "model", model):
            restore(ev, self.actor, start["state"], start["phase"], start["actions"], 1.)
            result = replay_terminal(ev, nav, self.actor, self.goal, self.line, self.nominal,
                                     self.brake_guard.predict_stop.__get__(nav), distance, heading_bias=heading_bias)
        result["safe"] = bool(not result["failed"] and result["stable_s"] >= 3.)
        return dict(friction_ratio=ratio, **result)

    def choose(self, start, default, *, compare_all=False):
        started = perf_counter()
        trials = {}
        selected = default
        for distance in (default, .20):
            if distance in trials:
                continue
            trials[distance] = [self.rollout(start, distance, ratio) for ratio in self.friction_tests]
            if all(row["safe"] for row in trials[distance]):
                if not compare_all:
                    selected = distance
                    break
        if compare_all and not all(row["safe"] for row in trials[default]):
            if all(row["safe"] for row in trials[.20]):
                selected = .20
        return selected, trials, perf_counter() - started

    def heading_fallback(self, start):
        """Try a small heading correction for shared predicted brake drift."""
        distance = .12
        rows = [self.rollout(start, distance, ratio) for ratio in self.friction_tests]
        trials = [dict(alignment_distance_m=distance, heading_bias_rad=0., results=rows)]
        if all(row["safe"] for row in rows):
            return (distance, 0.), trials
        errors = [row["yaw_deg"] for row in rows]
        if any(row["failed"] for row in rows) or min(errors)*max(errors) <= 0.:
            return None, trials
        offset_deg = max(-3., min(3., -.8 * sum(errors)/len(errors)))
        bias = math.radians(offset_deg)
        forecast = [self.rollout(start, distance, ratio, heading_bias=bias) for ratio in self.friction_tests]
        trials.append(dict(alignment_distance_m=distance, heading_bias_rad=bias, results=forecast))
        selected = (distance, bias) if all(row["safe"] for row in forecast) else None
        return selected, trials


def install(nav, ev, _line, distance_m=.42):
    steer = nav.steer
    selected = distance_m
    bias = 0.
    planned = False

    def command(yaw, desired, speed, rate=1., turn_limit=None):
        nonlocal planned, selected, bias
        if len(nav.path) == 2 and nav.path[1] == "finish" and nav.return_to is None:
            layout = nav.finish_forecast_layout
            x, y = map(float, ev.A.data.qpos[:2])
            remaining = layout["finish_line_x"] - x
            if not planned and remaining <= .36:
                planned = True
                start = snapshot(ev, nav)
                forecaster = ApproachForecast(ev, layout)
                selected, trials, elapsed = forecaster.choose(start, distance_m)
                extra = []
                if (getattr(nav, "finish_yaw_fallback", False) and
                        not all(row["safe"] for row in trials[selected])):
                    started = perf_counter()
                    override, extra = forecaster.heading_fallback(start)
                    elapsed += perf_counter() - started
                    if override is not None:
                        selected, bias = override
                nav.event("adaptive_finish_choice", round(float(ev.A.data.time), 2), (x, y, yaw),
                          alignment_distance_m=selected, trials=trials, forecast_wall_s=elapsed,
                          contacts=list(map(int, ev.A.contacts())), gait_phase=float(start["phase"]),
                          heading_bias_rad=bias, fallback_trials=extra)
            blend = min(1., max(0., remaining / selected))
            desired *= blend
            if bias:
                desired += bias * (1.-blend)
        return steer(yaw, desired, speed, rate, turn_limit)

    nav.steer = command


def screen(args):
    import numpy as np

    configure(args.repo, args.classroom, args.assets)
    import evaluate as ev

    rows = {}
    for run in args.runs:
        layout = read(run / "precision/layout.json")
        init_model(layout, ev)
        with np.load(run / "finish_approach_start.npz", allow_pickle=False) as fields:
            start = {key: fields[key] for key in fields.files}
        ref = float(start["walk_heading"])
        start["walk_heading"] = ref if math.isfinite(ref) else None
        start.update(phase=float(start["phase"]), forward_command=float(start["forward_command"]),
                     pivoting=False)
        choice, trials, elapsed = ApproachForecast(ev, layout).choose(start, .42, compare_all=True)
        rows[run.name] = dict(source=str(run), selected=choice, trials=trials, forecast_wall_s=elapsed)
        print(run.name, choice, {d: [(r["safe"], round(r["line_mm"], 2), round(r["yaw_deg"], 2))
                                     for r in values] for d, values in trials.items()}, round(elapsed, 2),
              flush=True)
    save(args.out, rows)


def main():
    import sys
    if "--runs" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("repo", "classroom", "assets", "out"):
            parser.add_argument("--" + name, required=True, type=lambda v: Path(v).resolve())
        parser.add_argument("--runs", nargs="+", required=True, type=lambda v: Path(v).resolve())
        screen(parser.parse_args())
        return
    import run_transition
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--finish-yaw-fallback", action="store_true")
    settings, remaining = parser.parse_known_args()

    original = run_transition.add_transition_control

    def capture_layout(nav, ev, nodes, args, expected, evidence):
        original(nav, ev, nodes, args, expected, evidence)
        nav.finish_forecast_layout = read(args.out / "input/layout.json")
        nav.finish_yaw_fallback = settings.finish_yaw_fallback
        return nav

    with (patch.object(run_transition, "add_transition_control", capture_layout),
          patch.object(finish, "align_finish", install),
          patch.object(sys, "argv", [sys.argv[0], *remaining])):
        run_support_recovery.main()


if __name__ == "__main__":
    main()
