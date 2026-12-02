"""Exercise one state-based recovery rule with two friction hypotheses."""

import argparse
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
import math
import sys
from unittest.mock import patch

import run_combined_recovery
import run_transition
import run_unmodeled_sliding


class DualFrictionRecovery:
    def __init__(self, nav, ev, preview_type, state_type):
        self.nav, self.ev = nav, ev
        self.preview_type, self.state_type = preview_type, state_type
        self.setup, self.nominal_command = nav.configure_policy, nav.command
        self.preview = None
        self.models = None
        self.next_probe = -1.
        self.edge = None
        self.plan = None

    def configure_policy(self, actor):
        self.preview = self.preview_type(actor, self.nav)
        self.setup(actor)

    def initialize(self):
        runtime = self.ev.A
        self.preview.initialize()
        smooth = copy(runtime.model)
        for geom in set(runtime.feet) | set(runtime.ground):
            smooth.geom_friction[geom, 0] *= .90
        self.models = (runtime.model, smooth)

    def evaluate(self, command, reference, speed, rate):
        import numpy as np

        actor_command = np.array((speed, command.vy, command.yaw_rate), dtype=np.float32)
        runtime = self.ev.A
        start = runtime.data.qpos[:2]
        direction = np.array([math.cos(reference), math.sin(reference)])
        estimates = []
        for model in self.models:
            with patch.object(runtime, "model", model):
                cost, tilt = self.preview.evaluate(actor_command, reference, np.zeros(10, dtype=np.float32),
                                                   63, rate=rate, steady_rate=rate)
            advance = float((self.preview.data.qpos[:2] - start) @ direction)
            estimates.append((float(cost), float(tilt), advance))
        return estimates

    def command(self, pose, time, hits=None):
        output = self.nominal_command(pose, time, hits)
        nav, runtime = self.nav, self.ev.A
        edge = tuple(nav.path[:2])
        if edge != self.edge:
            self.plan = None
            self.edge, self.next_probe = edge, time
        if (nav.return_to is not None or output.vx <= .022 or abs(output.yaw_rate) >= .005
                or nav.heading_reference is None or not hasattr(nav, "surface")):
            self.plan = None
            return output
        if time >= self.next_probe:
            self.next_probe = time + .14
            self.plan = None
            if nav.surface in ("up", "down"):
                self.choose(output, pose, time)
        if self.plan is None:
            return output
        speed, rate, heading = self.plan
        nav.phase_rate = rate
        nav.heading_reference = heading
        nav.toe_manages_pace = True
        return replace(output, vx=speed)

    def choose(self, output, pose, time):
        nav, runtime = self.nav, self.ev.A
        if self.models is None:
            self.initialize()
        runtime.mujoco.mj_getState(runtime.model, runtime.data, self.preview.state, self.state_type)
        heading = nav.heading_reference
        baseline = self.evaluate(output, heading, output.vx, nav.phase_rate)
        if all(tilt < 51. and progress >= -.015 for _, tilt, progress in baseline):
            return
        upper = max(output.vx, .062) if nav.surface == "up" else output.vx
        speeds = dict.fromkeys(min(upper, value) for value in (.032, .040, .052, .062))
        safe = []
        for speed in speeds:
            for rate in (.88, 1.05, 1.24):
                estimates = self.evaluate(output, heading, speed, rate)
                if all(tilt <= 50. and progress >= .012 for _, tilt, progress in estimates):
                    penalty = max(cost + .045 * max(0., tilt - 39.) for cost, tilt, _ in estimates)
                    safe.append((penalty, speed, rate, estimates))
        if not safe:
            return
        _, speed, rate, estimates = min(safe)
        self.plan = speed, rate, heading
        frame = self.preview.actor.contract
        duration = frame["dt"] * frame["phase_period_steps"] / rate
        self.next_probe = time + duration
        nav.event("dual_friction_recovery", time, pose, edge=list(self.edge), speed_m_s=speed,
                  phase_rate=rate, heading_rad=heading, hold_s=duration,
                  baseline=baseline, estimates=estimates)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--friction-reference")
    args, _ = parser.parse_known_args()
    configure = run_transition.configure

    with ExitStack() as patches:
        def install(*paths):
            configure(*paths)
            import evaluate as ev
            from slope_preview import BalancePreview, STATE

            run_case = ev.run_case

            def with_recovery(*args, **kwargs):
                factory = kwargs["navigator_type"]

                def create(*args, **kwargs):
                    nav = factory(*args, **kwargs)
                    guard = DualFrictionRecovery(nav, ev, BalancePreview, STATE)
                    nav.configure_policy, nav.command = guard.configure_policy, guard.command
                    return nav

                return run_case(*args, **{**kwargs, "navigator_type": create})

            patches.enter_context(patch.object(ev, "run_case", with_recovery))

        patches.enter_context(patch.object(run_transition, "configure", install))
        if args.friction_reference:
            run_unmodeled_sliding.main()
        else:
            run_combined_recovery.main()


if __name__ == "__main__":
    main()
