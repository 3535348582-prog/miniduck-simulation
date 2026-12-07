"""Require continued forward progress before leaving recovery on steep footing."""

import math
from unittest.mock import patch

from run_confirmed_climb_release import ConfirmedClimbRelease
import run_steep_finish_repair as repair


class ClimbProgressRelease(ConfirmedClimbRelease):
    def __init__(self, nav, ev, preview_type, state_type):
        super().__init__(nav, ev, preview_type, state_type)
        self.steep_footing = False

    def standing_grade(self, pose, heading):
        from heading_nav import ground_height

        x, y, _ = pose
        z = float(self.ev.A.data.qpos[2]) + .35
        dx, dy = .07 * math.cos(heading), .07 * math.sin(heading)
        rear = ground_height(x - dx, y - dy, z)
        front = ground_height(x + dx, y + dy, z)
        if rear is None or front is None:
            return 0.
        return math.degrees(math.atan2(front - rear, .14))

    def choose(self, output, pose, time):
        super().choose(output, pose, time)
        if self.nav.surface != "up":
            return
        if self.plan is not None:
            if time == self.plan_entered_at:
                self.steep_footing = self.standing_grade(pose, self.plan[2]) >= 9.25
            return

        end = self.plan_entered_at + 63 * self.preview.actor.contract["dt"]
        if not self.steep_footing or self.previous_plan is None or time >= end:
            return
        if self.standing_grade(pose, self.previous_plan[2]) < 9.25:
            return
        # An upright forecast can still stall partway up a steep climb.
        # Require the same minimum advance used for candidate admission.
        if not any(progress < .012 for _, _, progress in self.baseline_estimates):
            return
        speed, rate, heading = self.previous_plan
        estimates = self.evaluate(output, heading, speed, rate)
        if not all(tilt <= 45. and progress >= .012 for _, tilt, progress in estimates):
            return
        self.plan = self.previous_plan
        self.next_probe = end
        self.nav.event("steep_footing_progress_release_checked", time, pose,
                       edge=list(self.edge), speed_m_s=speed, phase_rate=rate,
                       heading_rad=heading, hold_s=end - time,
                       baseline=self.baseline_estimates, estimates=estimates)


if __name__ == "__main__":
    with patch.object(repair, "SteepClimbRecovery", ClimbProgressRelease):
        repair.main()
