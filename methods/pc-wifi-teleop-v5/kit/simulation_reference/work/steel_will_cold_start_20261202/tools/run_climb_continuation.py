"""Continue a stalled steep climb only after a paired physical forecast."""

import argparse
from copy import copy
from dataclasses import replace
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from miniduck_next_wave import configure, read, save
from probe_a9_handover import select_snapshot
from probe_finish_and_climb import native_tick, restore
from probe_support_recovery import SupportRecovery
from probe_valley_reentry import init_model
import run_adaptive_finish
import run_support_recovery as support


CLIMB_ADVANCE_M = .24
CLIMB_HORIZON_S = 6.


def select_pulse(solver, command, heading, rate):
    solver.save_state()
    baseline = solver.assess(command, heading, rate, solver.zero)
    if solver.needs_recovery(baseline):
        proposals = solver.proposals(command, heading, rate)
        if proposals:
            _, name, pulse, estimates = proposals[0]
            return pulse, {"pulse": name, "baseline": baseline, "selected": estimates}
    return solver.zero, None


class ClimbForecast:
    def __init__(self, ev):
        from slope_preview import BalancePreview

        self.ev = ev
        self.actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
        self.actor.warmup()
        self.baseline_infer = self.actor.infer
        # Even the nominal model has a distinct identity from the live one.
        nominal = copy(ev.A.model)
        self.data = ev.mujoco.MjData(nominal)
        with patch.object(ev.A, "model", nominal):
            self.preview = BalancePreview(self.actor, SimpleNamespace())
            self.preview.initialize()
            self.solver = SupportRecovery(ev, self.preview)

    def rollout(self, state, phase, actions, parameters, ratio, *, corrective,
                horizon_s=CLIMB_HORIZON_S, advance_m=CLIMB_ADVANCE_M,
                max_tilt_deg=40., max_lateral_m=.14):
        import numpy as np

        ev, actor = self.ev, self.actor
        speed, lateral, rate, heading = parameters
        command = np.array([speed, lateral, 0.], dtype=np.float32)
        models = getattr(self, "friction_models", None)
        model = models[ratio] if models is not None else self.solver.models[0 if ratio == 1. else 1]
        with patch.object(ev.A, "data", self.data), patch.object(ev.A, "model", model):
            restore(ev, actor, state, phase, actions, 1.)
            x0, y0 = self.data.qpos[:2].copy()
            peak, side_peak = 0., 0.
            pulse = self.solver.zero
            pulses = []
            for tick in range(round(horizon_s / .02)):
                if corrective and tick % self.solver.pulse_ticks == 0:
                    pulse, detail = select_pulse(self.solver, command, heading, rate)
                    if detail:
                        pulses.append(dict(tick=tick, **detail))
                with patch.object(actor, "infer",
                                  lambda obs: np.clip(self.baseline_infer(obs) + pulse, -1., 1.)):
                    tilt, failed = native_tick(ev, actor, command, heading, rate)
                peak = max(peak, tilt)
                x, y = self.data.qpos[:2]
                side_peak = max(side_peak, abs(y-y0))
                if failed or peak > max_tilt_deg or side_peak > max_lateral_m or x-x0 >= advance_m:
                    break
        return dict(friction_ratio=ratio, corrective=corrective, advance_m=float(x-x0),
                    peak_deg=float(peak), max_lateral_m=float(side_peak), failed=failed,
                    passed=bool(not failed and peak <= max_tilt_deg and side_peak <= max_lateral_m
                                and x-x0 >= advance_m),
                    seconds=(tick+1)*.02, pulse_count=len(pulses), pulses=pulses)

    def pair(self, state, phase, actions, parameters, *, corrective):
        return [self.rollout(state, phase, actions, parameters, ratio, corrective=corrective)
                for ratio in (1., .90)]


class ContinuationPlanner(support.SupportAwarePlanner):
    def __init__(self, nav, ev, preview_type, state_type):
        super().__init__(nav, ev, preview_type, state_type)
        self.rejected = False
        self.attempted = set()
        self.continuation = None

    def plan_step(self, cmd, heading, previous):
        result = super().plan_step(cmd, heading, previous)
        self.rejected = result is None
        return result

    def uphill_command(self, cmd, pose, time):
        import numpy as np

        nav, ev = self.nav, self.ev
        grade = self.standing_grade(pose, 0.)
        edge = tuple(nav.path[:2])
        if self.continuation:
            hold = self.continuation
            reached = pose[0] >= hold["target_x"]
            upright = ev.A.data.site_xmat[ev.A.imu, 8] >= math.cos(math.radians(40.))
            in_lane = abs(pose[1]-hold["start_y"]) <= .14
            if edge != hold["edge"] or reached or grade < 3. or time >= hold["end"] or not (upright and in_lane):
                nav.event("climb_continuation_end", time, pose, reached=reached,
                          grade_deg=grade, edge=list(edge), upright=bool(upright), in_lane=bool(in_lane))
                self.pulse = self.continuation = None
        if (self.continuation is None and self.rejected and edge not in self.attempted
                and grade >= 9.25 and nav.surface == "up" and self.pulse is None):
            self.attempted.add(edge)
            state = run_adaptive_finish.snapshot(ev, nav)
            parameters = cmd.vx, cmd.vy, nav.phase_rate, nav.heading_reference
            started = perf_counter()
            forecaster = ClimbForecast(ev)
            args = state["state"], state["phase"], state["actions"], parameters
            original = forecaster.pair(*args, corrective=False)
            corrected = []
            if not all(row["passed"] for row in original):
                corrected = forecaster.pair(*args, corrective=True)
            recover = bool(corrected and all(row["passed"] for row in corrected))
            nav.event("climb_continuation_forecast", time, pose, edge=list(edge), grade_deg=grade,
                      admitted=recover, original=original, corrected=corrected,
                      parameters=list(parameters), forecast_wall_s=perf_counter()-started)
            if recover:
                self.continuation = dict(parameters=parameters, edge=edge, target_x=pose[0]+CLIMB_ADVANCE_M,
                                         start_y=pose[1], end=time+CLIMB_HORIZON_S, first_tick=round(time/.02))
        if self.continuation is None:
            return super().uphill_command(cmd, pose, time)
        hold = self.continuation
        speed, lateral, rate, heading = hold["parameters"]
        if (round(time/.02)-hold["first_tick"]) % SupportRecovery.pulse_ticks == 0:
            solver = self.support_solver()
            pulse, detail = select_pulse(solver, np.array([speed, lateral, 0.], dtype=np.float32),
                                         heading, rate)
            self.pulse = pulse, speed, lateral, rate, heading, time+.12
            if detail:
                nav.event("climb_continuation_pulse", time, pose, **detail)
        nav.phase_rate, nav.heading_reference = rate, heading
        nav.toe_manages_pace = True
        return replace(cmd, vx=speed, vy=lateral, yaw_rate=0.)

    def command(self, pose, time, hits=None):
        self.rejected = False
        cmd = super().command(pose, time, hits)
        if self.continuation and (self.pulse is None or self.nav.surface == "down"):
            self.continuation = None
        return cmd


def screen(args):
    import numpy as np

    configure(args.repo, args.classroom, args.assets)
    import evaluate as ev
    from slope_preview import STATE

    folder = args.run / "precision"
    init_model(read(folder / "layout.json"), ev)
    clock, target = args.snapshot_clock, args.trigger_clock
    row, state, actions = select_snapshot(folder, clock)
    forecaster = ClimbForecast(ev)
    control = tuple(args.command)
    errors = []
    if target > clock:
        report = read(folder / "report.json")
        event = next(e for e in report["events"] if e["time_s"] == clock
                     and e["event"] == "steep_progress_planner_step")
        with np.load(folder / "trace.npz", allow_pickle=False) as trace:
            path, qpos = trace["path"], trace["qpos"]
        with patch.object(ev.A, "data", forecaster.data), patch.object(ev.A, "model", forecaster.solver.models[1]):
            restore(ev, forecaster.actor, state, row[4], actions, 1.)
            for tick in range(1, round((target-clock)/.02)+1):
                native_tick(ev, forecaster.actor, [event["speed_m_s"], 0., 0.],
                            event["heading_rad"], event["phase_rate"])
                time = clock + .02*tick
                i = int(np.argmin(abs(path[:, 0]-time)))
                if abs(path[i, 0]-time) < .001:
                    errors.append(float(np.max(abs(qpos[i]-forecaster.data.qpos))))
            ev.mujoco.mj_getState(ev.A.model, forecaster.data, state, STATE)
            phase, actions = forecaster.actor.phase, forecaster.actor.actions.copy()
        assert errors and max(errors) < 1e-7, errors
    else:
        phase = row[4]
    baseline = forecaster.pair(state, phase, actions, control, corrective=False)
    corrected = forecaster.pair(state, phase, actions, control, corrective=True)
    save(args.out, dict(snapshot_clock=clock, trigger_clock=target, matched_qpos_errors=errors,
                        parameters=control, original=baseline, corrected=corrected))
    for item in (*baseline, *corrected):
        print(item["friction_ratio"], item["corrective"], item["passed"],
              round(item["advance_m"], 5), round(item["peak_deg"], 2), item["pulse_count"], flush=True)


def main():
    import sys

    if "--screen" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--screen", action="store_true")
        for name in ("repo", "classroom", "assets", "run", "out"):
            parser.add_argument("--" + name, required=True, type=lambda v: Path(v).resolve())
        parser.add_argument("--snapshot-clock", type=float, required=True)
        parser.add_argument("--trigger-clock", type=float, required=True)
        parser.add_argument("--command", type=float, nargs=4, required=True)
        screen(parser.parse_args())
        return
    with patch.object(support, "SupportAwarePlanner", ContinuationPlanner):
        run_adaptive_finish.main()


if __name__ == "__main__":
    main()
