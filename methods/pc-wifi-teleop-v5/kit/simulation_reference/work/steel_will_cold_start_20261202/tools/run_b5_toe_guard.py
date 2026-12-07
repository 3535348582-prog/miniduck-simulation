"""Isolate B5 toe pace selection on the faster observed route."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import sys
from unittest.mock import patch

import run_observed_route_cost
import run_transition


def guarded_preview(Base, mode, edge):
    from evaluate import A, mujoco
    from slope_preview import STATE

    class GuardedToe(Base):
        def __init__(self, actor, navigator):
            super().__init__(actor, navigator)
            self.toe_active = False

        def command(self, command, max_vx=None, minimum_forecast_tilt=39.):
            now = float(A.data.time)
            scope = (tuple(self.nav.path[:2]) == edge and now < self.nav.toe_until + .28
                     and command.vx > .02 and abs(command.yaw_rate) < .005 and self.nav.heading_reference is not None)
            if not scope:
                if self.toe_active:
                    self.selection = None
                    self.until = now
                self.toe_active = False
                return super().command(command, max_vx, minimum_forecast_tilt)
            if not self.toe_active:
                self.toe_active = True
                self.until = now
                self.selection = None
            if mode == "cap":
                return command
            if now >= self.until:
                self.until = now + .20
                self.selection = None
                if self.state is None:
                    self.initialize()
                mujoco.mj_getState(A.model, A.data, self.state, STATE)
                heading = self.nav.heading_reference
                nominal = (command.vx, command.vy, command.yaw_rate, heading, self.nav.phase_rate)
                with patch.object(self, "horizon", 83):
                    _, base_tilt = self.forecast_pace(nominal)
                    self.forecasts += 1
                    if base_tilt >= 40.:
                        limit = min(.044, max_vx) if max_vx is not None else .044
                        speeds = tuple(dict.fromkeys(min(v, limit) for v in (.028, .034, command.vx, .044)))
                        jobs = [(v, command.vy, command.yaw_rate, heading, rate)
                                for v in speeds for rate in (.88, 1., 1.24)]
                        fits = [(self.forecast_pace(job), job) for job in jobs]
                        self.candidate_evaluations += len(fits)
                        valid = [((cost, peak), job) for (cost, peak), job in fits
                                 if peak < 49. and peak <= base_tilt - 1.5]
                        if valid:
                            (_, peak), job = min(valid, key=lambda r: (r[0][1] > 42., r[0][0] + .09 * max(0., r[0][1] - 38.)))
                            self.selection = job[0], job[4], job[3]
                            self.log.append(dict(t_s=now, x_m=float(A.data.qpos[0]), baseline_tilt=base_tilt,
                                                 selected_tilt=peak, vx_m_s=job[0], cadence=job[4]))
            if self.selection is None:
                return command
            speed, rate, heading = self.selection
            self.nav.phase_rate, self.nav.heading_reference = rate, heading
            self.applied += 1
            return replace(command, vx=min(speed, max_vx) if max_vx is not None else speed)

    return GuardedToe


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--toe-mode", choices=("cap", "safer"), required=True)
    parser.add_argument("--toe-edge", nargs=2, default=("B5_cross", "B5_exit"))
    parser.add_argument("--reference-route", action="store_true")
    args, remaining = parser.parse_known_args()
    configure = run_transition.configure
    with ExitStack() as stack:
        def install(*values):
            configure(*values)
            import steel_will_recovery as recovery

            new = guarded_preview(recovery.ToePacePreview, args.toe_mode, tuple(args.toe_edge))
            stack.enter_context(patch.object(recovery, "ToePacePreview", new))

        stack.enter_context(patch.object(run_transition, "configure", install))
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], *remaining]))
        if args.reference_route:
            run_transition.main()
        else:
            run_observed_route_cost.main()


if __name__ == "__main__":
    main()
