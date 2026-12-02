"""Test a complete uphill recovery and line-aligned final approach."""

import argparse
from contextlib import ExitStack
import sys
from unittest.mock import patch

from miniduck_next_wave import read
import run_dual_friction_recovery as recovery
from run_dual_friction_handoff import DescentHandoff
import run_transition


class SteepClimbRecovery(DescentHandoff):
    def choose(self, output, pose, time):
        previous_events = len(self.nav.events)
        super().choose(output, pose, time)
        if self.plan is None or self.nav.surface != "up" or self.nav.near_grade < 9.25:
            return
        event = self.nav.events[previous_events]
        if any(progress > -.06 for _, _, progress in event["baseline"]):
            return
        # Both friction hypotheses predict substantial rollback. The branch
        # was validated at a constant command for 63 ticks. Expiring after
        # a single cycle would discard half the validated command sequence.
        duration = 63 * self.preview.actor.contract["dt"]
        self.next_probe = time + duration
        event["hold_s"] = duration
        event["extended_for_rollback"] = True


def align_finish(navigator, ev, line, distance_m=.20):
    steer = navigator.steer

    def command(yaw, desired, speed, rate=1., turn_limit=None):
        if (len(navigator.path) == 2 and navigator.path[1] == "finish"
                and navigator.return_to is None):
            remaining = line - ev.A.data.qpos[0]
            # Keep lateral tracking along most of the approach, then hand
            # heading over to the finish-line normal before braking.
            desired *= min(1., max(0., remaining / distance_m))
        return steer(yaw, desired, speed, rate, turn_limit)

    navigator.steer = command


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--align-finish", action="store_true")
    parser.add_argument("--finish-align-distance", type=float, default=.20)
    args, remaining = parser.parse_known_args()
    if args.finish_align_distance <= 0.:
        parser.error("Finish alignment distance must be positive")
    install = run_transition.add_transition_control

    def with_alignment(navigator, ev, nodes, cfg, expected, evidence):
        install(navigator, ev, nodes, cfg, expected, evidence)
        layout = read(cfg.out / "input/layout.json")
        align_finish(navigator, ev, layout["finish_line_x"], args.finish_align_distance)
        return navigator

    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], *remaining]))
        stack.enter_context(patch.object(recovery, "DualFrictionRecovery", SteepClimbRecovery))
        if args.align_finish:
            stack.enter_context(patch.object(run_transition, "add_transition_control", with_alignment))
        recovery.main()


if __name__ == "__main__":
    main()
