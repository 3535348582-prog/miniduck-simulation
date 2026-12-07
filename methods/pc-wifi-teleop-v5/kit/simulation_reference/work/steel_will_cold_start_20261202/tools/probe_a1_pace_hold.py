"""Diagnostic for extending a successful A1 uphill recovery through one gait cycle."""

import argparse
from collections import deque
from contextlib import ExitStack
import sys
from unittest.mock import patch

import run_b2_exit_guard
import run_transition


def main(run=run_b2_exit_guard.main):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--first-alert-only", action="store_true")
    parser.add_argument("--low-progress-only", action="store_true")
    options, remaining = parser.parse_known_args()
    if options.low_progress_only and not options.first_alert_only:
        parser.error("--low-progress-only requires --first-alert-only")
    configure = run_transition.configure
    with ExitStack() as patches:
        def configure_probe(*paths):
            configure(*paths)
            import evaluate as ev
            import steel_will_recovery as recovery

            previous = recovery.ToePacePreview.command
            first_a1_recovery_severe = None
            history = deque()

            if options.low_progress_only:
                run_case = ev.run_case

                def measure_progress(*args, **kwargs):
                    observe = kwargs["physical_observer"]

                    def record(frame):
                        observe(frame)
                        now = frame["t"]
                        history.append((now, frame["data"].qpos[0]))
                        while len(history) > 1 and history[1][0] <= now - .80 + 1e-6:
                            history.popleft()

                    return run_case(*args, **{**kwargs, "physical_observer": record})

                patches.enter_context(patch.object(ev, "run_case", measure_progress))

            def hold_one_cycle(planner, command, *args, **kwargs):
                nonlocal first_a1_recovery_severe
                count = len(planner.log)
                result = previous(planner, command, *args, **kwargs)
                nav = planner.nav
                if (len(planner.log) > count and tuple(nav.path[:2]) == ("A1_cross", "A1_exit")
                        and nav.surface == "up"):
                    row = planner.log[-1]
                    severe = row["baseline_tilt"] >= 75.
                    if first_a1_recovery_severe is None:
                        first_a1_recovery_severe = severe
                        if options.low_progress_only:
                            elapsed = row["t_s"] - history[0][0] if history else 0.
                            progress = (float(ev.A.data.qpos[0] - history[0][1]) / elapsed
                                        if elapsed >= .79 else None)
                            first_a1_recovery_severe &= progress is not None and progress < .60 * command.vx
                            row["first_a1_forward_m_s"] = progress
                            row["first_a1_command_m_s"] = command.vx
                    if severe and (not options.first_alert_only or first_a1_recovery_severe):
                        contract = planner.actor.contract
                        period = contract["phase_period_steps"] * contract["dt"] / row["cadence"]
                        planner.until = row["t_s"] + period
                        row["probe_hold_s"] = period
                return result

            patches.enter_context(patch.object(recovery.ToePacePreview, "command", hold_one_cycle))

        patches.enter_context(patch.object(run_transition, "configure", configure_probe))
        patches.enter_context(patch.object(sys, "argv", [sys.argv[0], *remaining]))
        run()


if __name__ == "__main__":
    main()
