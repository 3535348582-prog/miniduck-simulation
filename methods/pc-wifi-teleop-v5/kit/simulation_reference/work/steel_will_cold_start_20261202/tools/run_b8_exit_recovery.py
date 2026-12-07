"""Test a local foothold handover at the B8 depression exit."""

from collections import deque
from dataclasses import replace
import sys
from unittest.mock import patch

import run_climb_continuation
import run_three_rounds


class DepressionExitRecovery(run_climb_continuation.ContinuationPlanner):
    def __init__(self, nav, ev, preview_type, state_type):
        super().__init__(nav, ev, preview_type, state_type)
        self.exit_samples = deque()
        self.exit_plan = None
        self.exit_probe_at = -1.
        self.exit_geometry = None

    def forecast(self, cmd, heading, speed, rate):
        import numpy as np

        actor_command = np.asarray([speed, cmd.vy, cmd.yaw_rate], dtype=np.float32)
        runtime = self.ev.A
        results = []
        for model in self.models:
            with patch.object(runtime, "model", model):
                cost, tilt = self.preview.evaluate(actor_command, heading, np.zeros(10, dtype=np.float32),
                                                   83, rate=rate, steady_rate=rate)
            dx, dy = self.preview.data.qpos[:2] - runtime.data.qpos[:2]
            results.append(dict(tilt=float(tilt), advance=float(dx), lateral=float(dy), cost=float(cost)))
        return results

    def choose_exit(self, cmd, heading, rate):
        runtime = self.ev.A
        if self.models is None:
            self.initialize()
        runtime.mujoco.mj_getState(runtime.model, runtime.data, self.preview.state, self.state_type)
        baseline = self.forecast(cmd, heading, cmd.vx, rate)
        if all(row["tilt"] < 47. and row["advance"] >= .024 for row in baseline):
            return baseline, None
        choices = []
        for speed in (.040, .049, .055, .062):
            for cadence in (1., 1.12, 1.24):
                results = self.forecast(cmd, heading, speed, cadence)
                if all(row["tilt"] <= 47. and row["advance"] >= .025
                       and abs(row["lateral"]) <= .085 for row in results):
                    score = max(row["cost"] for row in results)
                    choices.append((score, speed, cadence, results))
        return baseline, min(choices, default=None)

    def command(self, pose, time, hits=None):
        cmd = super().command(pose, time, hits)
        nav = self.nav
        if (tuple(nav.path[:2]) != ("B8_cross", "B8_exit") or nav.return_to is not None
                or cmd.vx <= .022 or abs(cmd.yaw_rate) >= .005 or nav.heading_reference is None):
            self.exit_samples.clear()
            self.exit_plan = None
            return cmd
        if self.exit_geometry is None:
            pit = next(p for p in nav.finish_forecast_layout["terrain"]["pits"] if p["zone"] == 8)
            self.exit_geometry = pit["x"], pit["x"] + pit["length"] / 2.
        x, right_edge = self.exit_geometry
        if not x < pose[0] < right_edge + .025:
            self.exit_samples.clear()
            self.exit_plan = None
            return cmd
        self.exit_samples.append((time, pose[0]))
        while self.exit_samples[0][0] < time - .34:
            self.exit_samples.popleft()
        start, old_x = self.exit_samples[0]
        duration = time - start
        stalled = duration >= .28 and pose[0] - old_x < .030 * duration
        if time + 1e-8 >= self.exit_probe_at:
            self.exit_plan = None
            if stalled:
                self.exit_probe_at = time + .14
                heading = nav.heading_reference
                baseline, choice = self.choose_exit(cmd, heading, nav.phase_rate)
                if choice is not None:
                    _, speed, cadence, results = choice
                    self.exit_plan = speed, cadence, heading
                    nav.event("depression_exit_recovery", time, pose, edge=list(nav.path[:2]),
                              measured_m_s=(pose[0] - old_x) / duration, planned_m_s=speed,
                              cadence=cadence, original=baseline, candidate=results)
        if self.exit_plan is None:
            return cmd
        speed, rate, heading = self.exit_plan
        nav.phase_rate, nav.heading_reference = rate, heading
        nav.toe_manages_pace = True
        return replace(cmd, vx=speed)


if __name__ == "__main__":
    with patch.object(run_climb_continuation, "ContinuationPlanner", DepressionExitRecovery):
        run_three_rounds.main()
