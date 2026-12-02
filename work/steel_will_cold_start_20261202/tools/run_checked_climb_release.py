"""Validate the handover between an uphill recovery and normal walking."""

from unittest.mock import patch

from run_dual_friction_handoff import DescentHandoff
import run_steep_finish_repair as repair


class CheckedClimbRelease(DescentHandoff):
    def __init__(self, nav, ev, preview_type, state_type):
        super().__init__(nav, ev, preview_type, state_type)
        self.previous_plan = None
        self.plan_entered_at = -1.
        self.allow_continuation = False
        self.baseline_estimates = None

    def command(self, pose, time, hits=None):
        self.previous_plan = self.plan if tuple(self.nav.path[:2]) == self.edge else None
        return super().command(pose, time, hits)

    def evaluate(self, command, reference, speed, rate):
        estimates = super().evaluate(command, reference, speed, rate)
        if self.baseline_estimates is None:
            self.baseline_estimates = estimates
        return estimates

    def choose(self, output, pose, time):
        self.baseline_estimates = None
        super().choose(output, pose, time)
        if self.plan is not None:
            self.plan_entered_at = time
            self.allow_continuation = self.nav.surface == "up" and self.nav.near_grade >= 9.25
            return

        deadline = self.plan_entered_at + 63 * self.preview.actor.contract["dt"]
        if (not self.allow_continuation or self.previous_plan is None or self.nav.surface != "up"
                or time >= deadline):
            return
        if all(tilt < 51. and progress >= -.015 for _, tilt, progress in self.baseline_estimates):
            return

        speed, rate, heading = self.previous_plan
        estimates = self.evaluate(output, heading, speed, rate)
        if not all(tilt <= 45. and progress >= -.035 for _, tilt, progress in estimates):
            return
        self.plan = self.previous_plan
        self.next_probe = min(time + .14, deadline)
        self.nav.event("steep_uphill_release_checked", time, pose, edge=list(self.edge),
                       speed_m_s=speed, phase_rate=rate, heading_rad=heading,
                       hold_s=self.next_probe - time, baseline=self.baseline_estimates, estimates=estimates)


if __name__ == "__main__":
    with patch.object(repair, "SteepClimbRecovery", CheckedClimbRelease):
        repair.main()
