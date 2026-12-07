"""Isolate a terrain-sensed speed cap across the required B2 depression."""

import argparse
from dataclasses import replace
import math
import sys
from unittest.mock import patch

import run_a9_crest_guard
import run_transition


class PitExitGuard:
    def __init__(self, navigator, ev, nodes, edge, cap, cadence, plan_footholds, risk_gate=False):
        import numpy as np

        self.nav, self.ev, self.edge = navigator, ev, edge
        self.cap, self.cadence = cap, cadence
        self.plan_footholds = plan_footholds
        self.risk_gate = risk_gate
        self.command_before_guard = navigator.command
        direction = np.asarray(nodes[edge[1]]) - np.asarray(nodes[edge[0]])
        self.direction = direction / np.linalg.norm(direction)
        self.approach_height = None
        self.depth = None
        self.engaged = False
        self.risky_since = None
        self.entered = False
        self.on_exit_profile = False
        self.recovered_at = None
        self.cleared = False

    def engage(self, pose, time, **risk):
        self.engaged = True
        self.nav.event("pit_exit_pace_cap_started", time, pose, edge=list(self.edge),
                       measured_depth_m=self.depth, cap_m_s=self.cap, cadence=self.cadence,
                       plan_footholds=self.plan_footholds, **risk)

    def check_support_risk(self, pose, time):
        from steel_will_recovery import SlopeRecovery

        data = self.ev.A.data
        speed = float(data.qvel[:2] @ self.direction)
        front_margin = SlopeRecovery.back_margin(None, data, *(-self.direction))
        risk = speed >= .14 and front_margin is not None and front_margin <= -.022
        if not risk:
            self.risky_since = None
            return
        if self.risky_since is None:
            self.risky_since = time
        if time - self.risky_since >= .019:
            self.engage(pose, time, estimated_front_margin_m=front_margin, measured_speed_m_s=speed)

    def observe(self, pose, time):
        import numpy as np
        from heading_nav import ground_height

        position = np.asarray(pose[:2])
        z = float(self.ev.A.data.qpos[2]) + .35
        offsets = (-.20, 0., .08, .16, .24, .32, .40)
        heights = [ground_height(*(position + k * self.direction), z) for k in offsets]
        if None in heights:
            self.recovered_at = None
            self.on_exit_profile = False
            return
        rear, under, near, *ahead = heights
        if self.approach_height is None:
            depth = under - min(ahead[:-1])
            if abs(rear - under) < .004 and abs(near - under) < .004 and .010 <= depth <= .023:
                if abs(ahead[-1] - under) < .004:
                    self.approach_height = under
                    self.depth = float(depth)
                    if not self.risk_gate:
                        self.engage(pose, time)
        if self.approach_height is None:
            return
        home = self.approach_height
        self.entered |= home - min(under, rear) >= .008
        self.on_exit_profile = home - under >= .004 and max(ahead) >= home - .004
        recovered = self.entered and all(abs(h - home) <= .004 for h in heights)
        if not recovered:
            self.recovered_at = None
            return
        if self.recovered_at is None:
            self.recovered_at = time
        if (time - self.recovered_at >= .19 and any(self.ev.A.contacts())
                and self.ev.A.data.site_xmat[self.ev.A.imu, 8] >= math.cos(math.radians(36.))):
            self.cleared = True
            if self.engaged:
                self.nav.event("pit_exit_pace_cap_released", time, pose, edge=list(self.edge))

    def command(self, pose, time, hits=None):
        command = self.command_before_guard(pose, time, hits)
        nav = self.nav
        if (self.cleared or tuple(nav.path[:2]) != self.edge or nav.return_to is not None
                or command.vx <= .02 or abs(command.yaw_rate) >= .005):
            return command
        if hits is not None:
            self.observe(pose, time)
        if self.approach_height is None or self.cleared:
            return command
        if not self.engaged:
            if self.entered and self.on_exit_profile:
                self.check_support_risk(pose, time)
            else:
                self.risky_since = None
            if not self.engaged:
                return command
        if self.cadence is not None:
            nav.phase_rate = self.cadence
        if self.plan_footholds:
            nav.depression_plan_active = True
            nav.toe_manages_pace = False
        nav.forward_command = min(nav.forward_command, self.cap)
        return replace(command, vx=min(self.cap, command.vx))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pit-cap", type=float, required=True)
    parser.add_argument("--pit-cadence", type=float)
    parser.add_argument("--pit-foothold-planner", action="store_true")
    parser.add_argument("--pit-risk-gate", action="store_true")
    parser.add_argument("--pit-edge", nargs=2, default=("B2_cross", "B2_exit"))
    settings, remaining = parser.parse_known_args()
    if not .028 <= settings.pit_cap <= .055:
        parser.error("--pit-cap must be in [0.028, 0.055] m/s")
    if settings.pit_cadence is not None and not .85 <= settings.pit_cadence <= 1.20:
        parser.error("--pit-cadence must be in [0.85, 1.20]")
    if settings.pit_foothold_planner and settings.pit_cadence is not None:
        parser.error("The foothold planner selects cadence itself")
    if settings.pit_risk_gate and not settings.pit_foothold_planner:
        parser.error("The risk gate is for conditional foothold planning")
    previous = run_transition.add_transition_control

    def install(nav, ev, nodes, args, expected, evidence):
        previous(nav, ev, nodes, args, expected, evidence)
        guard = PitExitGuard(nav, ev, nodes, tuple(settings.pit_edge), settings.pit_cap, settings.pit_cadence,
                             settings.pit_foothold_planner, settings.pit_risk_gate)
        nav.command = guard.command
        return nav

    with (patch.object(run_transition, "add_transition_control", install),
          patch.object(sys, "argv", [sys.argv[0], *remaining])):
        run_a9_crest_guard.main()


if __name__ == "__main__":
    main()
