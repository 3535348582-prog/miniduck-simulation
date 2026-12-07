"""Evaluate short joint corrections and a support-aware descent handover."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import sys
from unittest.mock import patch

from probe_support_recovery import SupportRecovery
from run_steep_progress_planner import SteepProgressPlanner
import run_steep_finish_repair as repair


class SupportAwarePlanner(SteepProgressPlanner):
    uphill_support = False
    descent_handover = False
    time_tolerance = 0.
    require_agreement = False

    def __init__(self, nav, ev, preview_type, state_type):
        super().__init__(nav, ev, preview_type, state_type)
        self.support = None
        self.pulse = None
        self.support_edge = None
        self.next_support_probe = -1.
        self.descent = None
        self.descent_deadline = -1.
        self.next_descent_probe = -1.

    def configure_policy(self, actor):
        import numpy as np

        super().configure_policy(actor)
        scheduled = actor.infer

        def infer(obs):
            if self.pulse is None:
                return scheduled(obs)
            delta = self.pulse[0]
            return np.clip(self.preview.baseline_infer(obs) + delta, -1., 1.)

        actor.infer = infer

    def support_solver(self):
        if self.support is None:
            if self.preview.state is None:
                self.preview.initialize()
            self.support = SupportRecovery(self.ev, self.preview)
        self.support.save_state()
        return self.support

    def descent_command(self, cmd, pose, time, prior, expired):
        import numpy as np

        nav, runtime = self.nav, self.ev.A
        if not self.descent_handover:
            return cmd
        grade = self.standing_grade(pose, 0.)
        if self.descent is not None and (time >= self.descent_deadline or grade > -2.):
            self.descent = None
        if self.descent is None:
            if not expired or prior is None or self.recovery_surface != "down" or grade > -6.:
                return cmd
            left, right = map(bool, runtime.contacts())
            if left == right or abs(runtime.data.qvel[1]) < .12:
                return cmd
            solver = self.support_solver()
            command = np.asarray([cmd.vx, cmd.vy, 0.], dtype=np.float32)
            baseline = solver.assess(command, nav.heading_reference, nav.phase_rate, solver.zero)
            held = solver.assess(command, prior[2], nav.phase_rate, solver.zero)
            old_tilt, new_tilt = (max(e["tilt"] for e in estimates) for estimates in (baseline, held))
            old_side, new_side = (max(abs(e["lateral"]) for e in estimates) for estimates in (baseline, held))
            # A small lateral improvement alone can disrupt an already safe
            # descent and move later contacts onto a different gait phase.
            if old_tilt < 44. or (old_tilt - new_tilt < 4. and old_side - new_side < .025):
                return cmd
            if not all(e["tilt"] <= 48. and e["advance"] >= .012 for e in held):
                return cmd
            self.descent = cmd.vx, nav.phase_rate, prior[2]
            self.descent_deadline = time + 3.2
            self.next_descent_probe = time + .14
            nav.event("descent_heading_handover", time, pose, edge=list(self.support_edge),
                       grade_deg=grade, baseline=baseline, continued=held,
                       phase_rate=nav.phase_rate, heading_rad=prior[2])
        speed, rate, reference = self.descent
        speed = min(speed, cmd.vx)
        if time >= self.next_descent_probe:
            solver = self.support_solver()
            estimates = solver.assess(np.asarray([speed, cmd.vy, 0.], np.float32), reference, rate, solver.zero)
            if not all(e["tilt"] <= 52. and e["advance"] >= .010 for e in estimates):
                self.descent = None
                return cmd
            self.next_descent_probe = time + .14
        nav.phase_rate, nav.heading_reference = rate, reference
        nav.toe_manages_pace = True
        return replace(cmd, vx=speed)

    def uphill_command(self, cmd, pose, time):
        import numpy as np

        nav = self.nav
        if not self.uphill_support or nav.surface != "up":
            self.pulse = None
            return cmd
        grade = self.standing_grade(pose, 0.)
        control_time = time + self.time_tolerance
        if self.pulse is not None and control_time >= self.pulse[-1]:
            self.pulse = None
        if self.pulse is None and control_time >= self.next_support_probe and grade >= 9.25:
            self.next_support_probe = time + .12
            solver = self.support_solver()
            command = np.asarray([cmd.vx, cmd.vy, cmd.yaw_rate], np.float32)
            heading, rate = nav.heading_reference, nav.phase_rate
            baseline = solver.assess(command, heading, rate, solver.zero)
            severe = any(e["tilt"] >= 55. or e["advance"] <= -.05 for e in baseline)
            stalled = all(e["advance"] < .010 for e in baseline)
            risk = (severe or stalled) if self.require_agreement else solver.needs_recovery(baseline)
            if risk:
                choices = solver.proposals(command, heading, rate)
                if choices:
                    _, name, delta, estimates = choices[0]
                    self.pulse = delta, cmd.vx, cmd.vy, rate, heading, time + .12
                    nav.event("uphill_joint_recovery", time, pose, edge=list(self.support_edge),
                               pulse=name, baseline=baseline, selected=estimates,
                               physical_grade_deg=grade, ticks=solver.pulse_ticks)
        if self.pulse is None:
            return cmd
        _, speed, lateral, rate, heading, _ = self.pulse
        nav.phase_rate, nav.heading_reference = rate, heading
        nav.toe_manages_pace = True
        return replace(cmd, vx=speed, vy=lateral)

    def command(self, pose, time, hits=None):
        prior, deadline = self.plan, self.next_probe
        cmd = super().command(pose, time, hits)
        nav = self.nav
        edge = tuple(nav.path[:2])
        if (edge != self.support_edge or nav.return_to is not None or cmd.vx <= .022
                or abs(cmd.yaw_rate) >= .005 or nav.heading_reference is None):
            self.support_edge = edge
            self.pulse = self.descent = None
            self.next_support_probe = time
            return cmd
        if self.descent is not None or nav.surface == "down":
            self.pulse = None
            return self.descent_command(cmd, pose, time, prior, time >= deadline and self.plan is None)
        return self.uphill_command(cmd, pose, time)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--uphill-support", action="store_true")
    parser.add_argument("--descent-handover", action="store_true")
    parser.add_argument("--exact-ticks", action="store_true")
    parser.add_argument("--require-agreement", action="store_true")
    args, remaining = parser.parse_known_args()
    if not args.uphill_support and not args.descent_handover:
        parser.error("Select at least one recovery behavior")
    with ExitStack() as stack:
        stack.enter_context(patch.object(SupportAwarePlanner, "uphill_support", args.uphill_support))
        stack.enter_context(patch.object(SupportAwarePlanner, "descent_handover", args.descent_handover))
        stack.enter_context(patch.object(SupportAwarePlanner, "require_agreement", args.require_agreement))
        if args.exact_ticks:
            stack.enter_context(patch.object(SupportAwarePlanner, "time_tolerance", 1e-8))
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], *remaining]))
        stack.enter_context(patch.object(repair, "SteepClimbRecovery", SupportAwarePlanner))
        repair.main()


if __name__ == "__main__":
    main()
