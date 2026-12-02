"""Exercise a short receding-horizon recovery when a steep climb stalls."""

from collections import deque
from dataclasses import replace
import math
from unittest.mock import patch

from run_confirmed_climb_release import ConfirmedClimbRelease
from run_valley_command_handover import ValleyCommandHandover
import run_steep_finish_repair as repair


class SteepProgressPlanner(ValleyCommandHandover):
    def __init__(self, nav, ev, preview_type, state_type):
        super().__init__(nav, ev, preview_type, state_type)
        self.samples = deque()
        self.uphill_edge = None
        self.planner_plan = None
        self.planner_until = -1.
        self.planner_step = -1.

    def choose(self, output, pose, time):
        # Preserve the confirmed release and valley guard. The separate
        # footing-only extension caused regressions on previously safe runs.
        ConfirmedClimbRelease.choose(self, output, pose, time)
        if self.plan is not None and time == self.plan_entered_at:
            self.recovery_surface = self.nav.surface
            self.already_confirmed = None

    def plan_step(self, cmd, heading, previous):
        runtime = self.ev.A
        if self.models is None:
            self.initialize()
        runtime.mujoco.mj_getState(runtime.model, runtime.data, self.preview.state, self.state_type)
        desired = min(.12, max(-.12, heading))
        prev_speed, prev_rate, _ = previous
        candidates = {(v, r, h) for v in (.040, .052, .062, .067)
                      for r in (.88, 1.05, 1.24, 1.32) for h in (0., desired)}
        candidates.add(previous)
        best = None
        for speed, rate, reference in sorted(candidates):
            estimates = self.evaluate(cmd, reference, speed, rate)
            advance = min(p for _, _, p in estimates)
            tilt = max(t for _, t, _ in estimates)
            if tilt > 45. or advance < .012:
                continue
            score = advance - .002 * max(0., tilt - 22.) - .10 * abs(speed - prev_speed)
            score -= .004 * abs(rate - prev_rate)
            candidate = (score, speed, rate, reference, estimates)
            if best is None or candidate[:4] > best[:4]:
                best = candidate
        return best

    def command(self, pose, time, hits=None):
        cmd = super().command(pose, time, hits)
        nav = self.nav
        edge = tuple(nav.path[:2])
        if edge != self.uphill_edge or nav.return_to is not None or cmd.vx <= .022 or abs(cmd.yaw_rate) >= .005:
            self.samples.clear()
            self.planner_plan = None
            self.uphill_edge = edge
            return cmd
        heading = nav.heading_reference
        if heading is None or (self.planner_plan is None and nav.surface != "up"):
            self.samples.clear()
            return cmd
        grade = self.standing_grade(pose, 0.)
        if grade < 3.:
            self.samples.clear()
            self.planner_plan = None
            return cmd
        self.samples.append((time, pose[0]))
        while self.samples[0][0] < time - .42:
            self.samples.popleft()
        t0, x0 = self.samples[0]
        if self.planner_plan is None:
            if grade < 9.25 or nav.surface != "up" or time - t0 < .35:
                return cmd
            if pose[0] - x0 >= .026 * (time - t0):
                return cmd
            self.planner_plan = (cmd.vx, nav.phase_rate, heading)
            self.planner_until, self.planner_step = time + 7., time
        if time >= self.planner_until:
            self.samples.clear()
            self.planner_plan = None
            return cmd
        if time >= self.planner_step:
            result = self.plan_step(cmd, heading, self.planner_plan)
            if result is None:
                self.samples.clear()
                self.planner_plan = None
                return cmd
            _, speed, rate, reference, estimates = result
            self.planner_plan = speed, rate, reference
            self.planner_step = time + .14
            nav.event("steep_progress_planner_step", time, pose, edge=list(edge),
                       speed_m_s=speed, phase_rate=rate, heading_rad=reference,
                       physical_grade_deg=grade, estimates=estimates)
        speed, rate, reference = self.planner_plan
        nav.phase_rate, nav.heading_reference = rate, reference
        nav.toe_manages_pace = True
        return replace(cmd, vx=speed)


if __name__ == "__main__":
    with patch.object(repair, "SteepClimbRecovery", SteepProgressPlanner):
        repair.main()
