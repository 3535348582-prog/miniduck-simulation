"""Honor the safe remainder of a confirmed steep-climb recovery."""

from unittest.mock import patch

from run_checked_climb_release import CheckedClimbRelease
import run_steep_finish_repair as repair


class ConfirmedClimbRelease(CheckedClimbRelease):
    def choose(self, output, pose, time):
        previous_events = len(self.nav.events)
        super().choose(output, pose, time)
        if len(self.nav.events) == previous_events:
            return
        event = self.nav.events[-1]
        if event["event"] != "steep_uphill_release_checked":
            return
        self.next_probe = self.plan_entered_at + 63 * self.preview.actor.contract["dt"]
        event["hold_s"] = self.next_probe - time
        event["confirmed_remaining_horizon"] = True


if __name__ == "__main__":
    with patch.object(repair, "SteepClimbRecovery", ConfirmedClimbRelease):
        repair.main()
