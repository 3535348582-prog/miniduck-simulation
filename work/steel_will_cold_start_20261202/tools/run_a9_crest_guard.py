"""Test terrain-triggered pace control at the crest before the A9 descent."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import math
import sys
from unittest.mock import patch

import run_b5_toe_guard
import run_transition


def soften_last_bounce(build_template, scale):
    def build(config):
        import numpy as np

        template = build_template(config)
        sample = template.sample

        def softened(t):
            frame = sample(t)
            if frame.phase != "three_bounces" or t < 8.0:
                return frame
            target = template.default + scale * (np.asarray(frame.target) - template.default)
            return replace(frame, target=tuple(target))

        template.sample = softened
        return template

    return build


class CrestGuard:
    def __init__(self, navigator, ev, nodes, edge, mode, roll_gate_deg=None, cap_fast_lateral=False):
        import numpy as np

        self.nav, self.ev, self.edge, self.mode = navigator, ev, edge, mode
        self.roll_gate_deg = roll_gate_deg
        self.cap_fast_lateral = cap_fast_lateral
        self.previous = navigator.command
        vec = np.asarray(nodes[edge[1]]) - np.asarray(nodes[edge[0]])
        self.direction = vec / np.linalg.norm(vec)
        self.active = False
        self.downhill = False
        self.keep_descent_cap = mode == "crest-and-down"
        self.completed = False
        self.saw_flat_exit = None

    def readings(self, xy):
        import numpy as np
        from heading_nav import ground_height

        z = float(self.ev.A.data.qpos[2]) + .35
        xy = np.asarray(xy, dtype=float)
        return [ground_height(*(xy + s * self.direction), z) for s in (-.14, 0., .08, .20, .38)]

    def command(self, pose, time, hits=None):
        cmd = self.previous(pose, time, hits)
        if (self.completed or tuple(self.nav.path[:2]) != self.edge or self.nav.return_to is not None
                or cmd.vx <= .02 or abs(cmd.yaw_rate) >= .005):
            return cmd
        if hits is not None:
            h = self.readings(pose[:2])
            if None not in h:
                flat_under = max(h[:3]) - min(h[:3]) <= .006
                drop = h[1] - h[-1]
                if not self.active and flat_under and drop >= .015:
                    self.active = True
                    self.nav.event("crest_approach_capped", time, pose, edge=list(self.edge), ahead_drop_m=float(drop))
                if self.active and not self.downhill and h[0] - h[2] >= .010:
                    self.downhill = True
                    self.nav.event("crest_downhill_contact_window", time, pose, edge=list(self.edge))
                    if self.mode == "crest-support":
                        left, right = map(bool, self.ev.A.contacts())
                        vx, vy = self.ev.A.data.qvel[:2]
                        lateral = float(self.direction[0] * vy - self.direction[1] * vx)
                        away = -lateral if left and not right else lateral if right and not left else 0.
                        rotation = self.ev.A.data.site_xmat[self.ev.A.imu]
                        roll = math.degrees(math.atan2(rotation[7], rotation[8]))
                        tilted_on_one_foot = (self.roll_gate_deg is not None and left != right
                                              and abs(roll) >= self.roll_gate_deg)
                        fast_lateral = self.cap_fast_lateral and left != right and abs(lateral) >= .12
                        self.keep_descent_cap = away >= .12 or tilted_on_one_foot or fast_lateral
                        self.nav.event("crest_descent_speed_choice", time, pose, edge=list(self.edge),
                                       support=[left, right], lateral_m_s=lateral,
                                       speed_away_from_support_m_s=away,
                                       roll_deg=roll, roll_gate_applied=tilted_on_one_foot,
                                       fast_lateral_gate_applied=fast_lateral,
                                       kept_descent_cap=self.keep_descent_cap)
                flat_again = self.downhill and max(h) - min(h) <= .006
                self.saw_flat_exit = (self.saw_flat_exit if self.saw_flat_exit is not None else time) if flat_again else None
        if self.saw_flat_exit is not None and time - self.saw_flat_exit >= .20:
            imu_up = float(self.ev.A.data.site_xmat[self.ev.A.imu, 8]) > math.cos(math.radians(38.))
            if imu_up and any(self.ev.A.contacts()):
                self.completed = True
                self.nav.event("crest_descent_cleared", time, pose, edge=list(self.edge))
        if not self.active or self.completed or (self.downhill and not self.keep_descent_cap):
            return cmd
        cap = .034 if self.downhill else .044
        self.nav.forward_command = min(self.nav.forward_command, cap)
        return replace(cmd, vx=min(cmd.vx, cap))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--approach-mode", choices=("crest", "crest-and-down", "crest-support"), required=True)
    parser.add_argument("--crest-edge", nargs=2, default=("A9_cross", "A9_exit"))
    parser.add_argument("--crest-roll-gate-deg", type=float)
    parser.add_argument("--crest-cap-fast-lateral", action="store_true")
    parser.add_argument("--last-bounce-scale", type=float, default=1.)
    args, remaining = parser.parse_known_args()
    if not .5 <= args.last_bounce_scale <= 1.:
        parser.error("--last-bounce-scale must be between 0.5 and 1.0")
    if args.crest_roll_gate_deg is not None and (
            args.approach_mode != "crest-support" or not 10. <= args.crest_roll_gate_deg <= 25.):
        parser.error("--crest-roll-gate-deg requires crest-support and a threshold from 10 to 25 degrees")
    if args.crest_cap_fast_lateral and args.approach_mode != "crest-support":
        parser.error("--crest-cap-fast-lateral requires crest-support")
    existing = run_transition.add_transition_control

    def with_crest(navigator, ev, nodes, config, expected, evidence):
        existing(navigator, ev, nodes, config, expected, evidence)
        guard = CrestGuard(navigator, ev, nodes, tuple(args.crest_edge), args.approach_mode,
                           args.crest_roll_gate_deg, args.crest_cap_fast_lateral)
        navigator.command = guard.command
        return navigator

    with ExitStack() as stack:
        stack.enter_context(patch.object(run_transition, "add_transition_control", with_crest))
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], *remaining]))
        if args.last_bounce_scale < 1.:
            configure = run_transition.configure

            def with_dance(*values):
                configure(*values)
                import evaluate as ev
                import slope10_finish_celebration as victory

                if victory.A is not ev.A:
                    raise RuntimeError("Navigation and dance must use the same native runtime")
                stack.enter_context(patch.object(
                    victory, "_dance_template", soften_last_bounce(victory._dance_template, args.last_bounce_scale)
                ))

            stack.enter_context(patch.object(run_transition, "configure", with_dance))
        run_b5_toe_guard.main()


if __name__ == "__main__":
    main()
