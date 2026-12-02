"""Evaluate a bounded speed handoff at the end of a descent."""

from dataclasses import replace
from unittest.mock import patch

import run_dual_friction_recovery as recovery


class DescentHandoff(recovery.DualFrictionRecovery):
    def __init__(self, nav, ev, preview_type, state_type):
        super().__init__(nav, ev, preview_type, state_type)
        self.route_command = self.nominal_command
        self.nominal_command = self.handoff_command
        self.previous_surface = None
        self.previous_speed = 0.
        self.previous_time = None
        self.release_speed = None

    def handoff_command(self, pose, time, hits):
        cmd = self.route_command(pose, time, hits)
        nav = self.nav
        edge = tuple(nav.path[:2])
        surface = getattr(nav, "surface", None)
        straight = nav.return_to is None and abs(cmd.yaw_rate) < .005 and cmd.vx > .022
        if (straight and edge == self.edge and self.plan is not None and surface == "down"
                and time < getattr(nav, "toe_until", -1.) and cmd.vx < self.plan[0] - .005):
            nav.event("descent_toe_plan_rechecked", time, pose, edge=list(edge),
                      cap_m_s=cmd.vx, previous_plan_m_s=self.plan[0])
            self.next_probe = time
            self.plan = None

        if not straight or edge != self.edge or surface != "flat":
            self.release_speed = None
        elif self.previous_surface == "down":
            self.release_speed = min(.062, self.previous_speed)
        if self.release_speed is not None:
            elapsed = time - self.previous_time
            self.release_speed = min(cmd.vx, self.release_speed + .035 * elapsed)
            if self.release_speed < cmd.vx:
                if self.previous_surface == "down":
                    nav.event("descent_flat_speed_handoff", time, pose, edge=list(edge),
                              requested_m_s=cmd.vx, applied_m_s=self.release_speed,
                              rise_limit_m_s2=.035)
                cmd = replace(cmd, vx=self.release_speed)
            else:
                self.release_speed = None
        self.previous_surface, self.previous_speed, self.previous_time = surface, cmd.vx, time
        return cmd


if __name__ == "__main__":
    with patch.object(recovery, "DualFrictionRecovery", DescentHandoff):
        recovery.main()
