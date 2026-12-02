"""Test whether A3 loses a valid foothold sequence by replanning too early."""

import argparse
import sys
from unittest.mock import patch

import run_contact_stress
import run_valley_reentry


def main(run=run_contact_stress.main):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--a3-hold", choices=("cycle", "forecast"), required=True)
    parser.add_argument("--match-heading", action="store_true")
    options, remaining = parser.parse_known_args()
    base = run_valley_reentry.ValleyPaceGuard

    class ContinuedValleyRecovery(base):
        held_heading = None
        heading_until = -1.

        def command(self, pose, time, hits=None):
            start = len(self.nav.events)
            command = super().command(pose, time, hits)
            if self.edge == ("A3_cross", "A3_exit") and self.selection is not None:
                for event in self.nav.events[start:]:
                    if event["event"] == "early_valley_pace_guard" and event["original_forecast_deg"] >= 75.:
                        contract = self.preview.actor.contract
                        step = contract["dt"]
                        period = (contract["phase_period_steps"] * step / self.selection[1]
                                  if options.a3_hold == "cycle" else 63 * step)
                        self.next_scan = time + period
                        event["a3_hold_s"] = period
                        if options.match_heading:
                            self.held_heading = self.nav.heading_reference
                            self.heading_until = self.next_scan
                            event["a3_held_heading_rad"] = self.held_heading
                if time < self.heading_until:
                    self.nav.heading_reference = self.held_heading
            return command

    with (patch.object(run_valley_reentry, "ValleyPaceGuard", ContinuedValleyRecovery),
          patch.object(sys, "argv", [sys.argv[0], *remaining])):
        run()


if __name__ == "__main__":
    main()
