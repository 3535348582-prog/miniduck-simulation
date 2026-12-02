"""Let a verified downhill recovery settle before executing a new turn."""

from dataclasses import replace
from unittest.mock import patch

from run_climb_progress_release import ClimbProgressRelease
import run_steep_finish_repair as repair


class ValleyCommandHandover(ClimbProgressRelease):
    def __init__(self, nav, ev, preview_type, state_type):
        super().__init__(nav, ev, preview_type, state_type)
        self.original_course_command = self.nominal_command
        self.nominal_command = self.finish_recovery_before_turn
        self.recovery_surface = None
        self.already_confirmed = None

    def choose(self, output, pose, time):
        super().choose(output, pose, time)
        if self.plan is not None and time == self.plan_entered_at:
            self.recovery_surface = self.nav.surface
            self.already_confirmed = None

    def finish_recovery_before_turn(self, pose, time, hits):
        cmd = self.original_course_command(pose, time, hits)
        nav = self.nav
        if (self.plan is None or self.recovery_surface != "down"
                or tuple(nav.path[:2]) != self.edge or nav.return_to is not None
                or cmd.mode not in ("p070", "turn")):
            return cmd
        if cmd.vx > .022 and abs(cmd.yaw_rate) < .005:
            return cmd
        end = self.plan_entered_at + 63 * self.preview.actor.contract["dt"]
        if time >= end:
            return cmd
        speed, rate, heading = self.plan
        held = replace(cmd, vx=speed, vy=0., yaw_rate=0., mode="p070")
        if self.already_confirmed != self.plan_entered_at:
            runtime = self.ev.A
            runtime.mujoco.mj_getState(runtime.model, runtime.data, self.preview.state, self.state_type)
            estimates = self.evaluate(held, heading, speed, rate)
            if not all(tilt <= 50. and advance >= .012 for _, tilt, advance in estimates):
                return cmd
            self.already_confirmed = self.plan_entered_at
            self.next_probe = end
            nav.event("valley_command_handover", time, pose, edge=list(self.edge),
                      speed_m_s=speed, phase_rate=rate, heading_rad=heading,
                      requested_vx=cmd.vx, requested_yaw_rate=cmd.yaw_rate,
                      hold_s=end - time, estimates=estimates)
        return held


if __name__ == "__main__":
    with patch.object(repair, "SteepClimbRecovery", ValleyCommandHandover):
        repair.main()
