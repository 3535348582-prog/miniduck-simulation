"""Native experiment for early, forecast-gated support in a measured wave valley."""

import argparse
from dataclasses import replace
import sys
from unittest.mock import patch

import run_transition


class ValleyPaceGuard:
    def __init__(self, navigator, ev, edge, exit_direction=None):
        self.nav, self.ev, self.edge = navigator, ev, edge
        self.exit_direction = exit_direction
        self.preview = None
        self.next_scan = -1.
        self.selection = None
        self.exit_engaged = False
        self.original_setup = navigator.configure_policy
        self.original_command = navigator.command

    def configure_policy(self, actor):
        from slope_preview import BalancePreview

        self.preview = BalancePreview(actor, self.nav)
        self.original_setup(actor)

    def forecast(self, cmd, speed, rate):
        import numpy as np

        command = np.array((speed, cmd.vy, cmd.yaw_rate), dtype=np.float32)
        return self.preview.evaluate(command, self.nav.heading_reference, np.zeros(10, dtype=np.float32),
                                     63, rate=rate, steady_rate=rate)

    def exit_window(self, position):
        if self.exit_direction is None or self.exit_engaged:
            return True
        import numpy as np
        from heading_nav import ground_height

        pos = np.asarray(position)
        z = float(self.ev.A.data.qpos[2]) + .35
        under, near, far = [ground_height(*(pos + step * self.exit_direction), z) for step in (0., .12, .40)]
        return (None not in (under, near, far) and under - near >= .010
                and .004 <= far - under <= .013)

    def command(self, pose, time, hits=None):
        import math
        from slope_preview import STATE

        cmd = self.original_command(pose, time, hits)
        nav, ev = self.nav, self.ev
        if tuple(nav.path[:2]) != self.edge or time >= nav.valley_until:
            self.exit_engaged = False
        if (tuple(nav.path[:2]) != self.edge or time >= nav.valley_until or nav.return_to is not None
                or cmd.vx <= .024 or abs(cmd.yaw_rate) >= .005 or nav.heading_reference is None):
            self.selection = None
            return cmd
        imu = ev.A.data.site_xmat[ev.A.imu].reshape(3, 3)
        pitch = math.degrees(math.atan2(-imu[2, 0], imu[2, 2]))
        if time >= self.next_scan:
            self.next_scan = time + .14
            self.selection = None
            if pitch >= 32. and self.exit_window(pose[:2]):
                preview = self.preview
                if preview.state is None:
                    preview.initialize()
                ev.mujoco.mj_getState(ev.A.model, ev.A.data, preview.state, STATE)
                base_cost, base_peak = self.forecast(cmd, cmd.vx, nav.phase_rate)
                if base_peak >= 53.:
                    candidates = [(min(cmd.vx, cap), rate) for cap in (.040, .032) for rate in (1.05, 1.24, .88)]
                    results = [(self.forecast(cmd, *choice), choice) for choice in dict.fromkeys(candidates)]
                    safe = [(cost, peak, choice) for (cost, peak), choice in results
                            if peak <= min(50., base_peak - 4.) and cost < base_cost - .1]
                    if safe:
                        _, peak, self.selection = min(safe, key=lambda r: r[0] + .045 * max(0., r[1] - 39.))
                        self.exit_engaged = True
                        nav.event("early_valley_pace_guard", time, pose, edge=list(self.edge),
                                  original_forecast_deg=base_peak, corrected_forecast_deg=peak,
                                  speed=self.selection[0], phase_rate=self.selection[1])
        if self.selection is None:
            return cmd
        speed, rate = self.selection
        nav.toe_manages_pace = True
        nav.phase_rate = rate
        return replace(cmd, vx=min(speed, cmd.vx))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--also-valley-edge", nargs=2, action="append", default=[])
    parser.add_argument("--valley-exit-gate", nargs=2)
    options, remaining = parser.parse_known_args()
    previous = run_transition.add_transition_control

    def install(navigator, ev, nodes, args, expected, evidence):
        if not args.test_edge or args.ablation != "none":
            raise ValueError("Use --test-edge to isolate the pace guard with all old ablation options off")
        previous(navigator, ev, nodes, args, expected, evidence)
        edges = dict.fromkeys(tuple(edge) for edge in (args.test_edge, *options.also_valley_edge))
        gated_edge = tuple(options.valley_exit_gate) if options.valley_exit_gate else None
        if gated_edge is not None and gated_edge not in edges:
            raise ValueError("The exit gate must target an enabled valley edge")
        for edge in edges:
            direction = None
            if edge == gated_edge:
                import numpy as np

                delta = np.asarray(nodes[edge[1]]) - np.asarray(nodes[edge[0]])
                direction = delta / np.linalg.norm(delta)
            guard = ValleyPaceGuard(navigator, ev, edge, direction)
            navigator.configure_policy = guard.configure_policy
            navigator.command = guard.command
        return navigator

    with (patch.object(run_transition, "add_transition_control", install),
          patch.object(sys, "argv", [sys.argv[0], *remaining])):
        run_transition.main()


if __name__ == "__main__":
    main()
