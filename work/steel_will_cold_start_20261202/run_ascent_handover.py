"""Try retaining a certified gait profile when an ascent command changes abruptly."""

import argparse
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch


def main():
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--tools", type=lambda p: Path(p).resolve(), required=True)
    cli.add_argument("--toe-hold", action="store_true")
    cli.add_argument("--toe-support", action="store_true")
    cli.add_argument("--toe-support-min-grade", type=float, default=9.1)
    cli.add_argument("--valley-support", action="store_true")
    cli.add_argument("--valley-continuation", action="store_true")
    cli.add_argument("--early-valley-continuation", action="store_true")
    cli.add_argument("--ascent-release-check", action="store_true")
    cli.add_argument("--guarded-optional-pits", action="store_true")
    cli.add_argument("--robust-finish-brake", action="store_true")
    cli.add_argument("--observed-route-cost", choices=("price-only", "shallow-fallback", "shallow-cost"))
    cli.add_argument("--route-cost-after", nargs=2, metavar=("ENTRY", "EXIT"))
    cli.add_argument("--friction-reference", type=lambda p: Path(p).resolve())
    cli.add_argument("--out", type=lambda p: Path(p).resolve(), required=True)
    args, remaining = cli.parse_known_args()
    if not 8. <= args.toe_support_min_grade <= 10.:
        cli.error("Toe support needs a minimum descent grade in [8, 10] degrees")
    if args.route_cost_after and not args.observed_route_cost:
        cli.error("--route-cost-after requires --observed-route-cost")
    if args.valley_continuation and not args.valley_support:
        cli.error("--valley-continuation requires --valley-support")
    if args.early_valley_continuation and not args.valley_continuation:
        cli.error("--early-valley-continuation requires --valley-continuation")
    if args.guarded_optional_pits and args.observed_route_cost != "shallow-cost":
        cli.error("--guarded-optional-pits requires --observed-route-cost shallow-cost")
    remaining.extend(("--out", str(args.out)))
    if args.friction_reference:
        remaining.extend(("--friction-reference", str(args.friction_reference)))
    sys.path.insert(0, str(args.tools))
    import numpy as np
    from probe_finish_and_climb import native_tick, restore
    import run_climb_continuation as climb
    import run_three_rounds

    class AscentHandover(climb.ContinuationPlanner):
        def __init__(self, *args):
            super().__init__(*args)
            self.previous_profile = None
            self.profile_edge = None
            self.hold = None
            self.last_attempt = -1.
            self.toe_walk = None
            self.toe_recovery_edge = None
            self.toe_next_probe = -1.
            self.valley_attempts = set()

        def forecast(self, old, new, transition, *, toe=False):
            from slope_preview import STATE

            ev = self.ev
            forecaster = climb.ClimbForecast(ev)
            nominal = forecaster.solver.models[0]
            lower = copy(nominal)
            for index in set(ev.A.feet) | set(ev.A.ground):
                lower.geom_friction[index, 0] *= .92
            forecaster.solver.models = (nominal, lower)
            state = np.empty(ev.mujoco.mj_stateSize(ev.A.model, STATE))
            ev.mujoco.mj_getState(ev.A.model, ev.A.data, state, STATE)
            actor = self.preview.actor
            pre = (state, actor.phase, actor.actions.copy())

            def descent_rollout(command, model, ratio):
                speed, lateral, rate, heading = command
                with patch.object(ev.A, "model", model), patch.object(ev.A, "data", forecaster.data):
                    restore(ev, forecaster.actor, *pre, 1.)
                    data = forecaster.data
                    x, y = data.qpos[:2]
                    peak, side = 0., 0.
                    for tick in range(300):
                        fraction = min(1., (tick+1)*.02/.65)
                        requested_speed = new[0]+fraction*(speed-new[0])
                        tilt, failed = native_tick(ev, forecaster.actor, [requested_speed, lateral, 0.], heading, rate)
                        peak = max(peak, tilt)
                        side = max(side, abs(data.qpos[1]-y))
                        distance = data.qpos[0]-x
                        if failed or peak > 45. or side > .14 or distance >= .24:
                            break
                return dict(friction_ratio=ratio, advance_m=float(distance), peak_deg=peak,
                            seconds=(tick+1)*.02, max_lateral_m=float(side), failed=failed,
                            passed=bool(not failed and distance >= .24 and peak <= 45. and side <= .14))

            def check(command):
                if transition:
                    return [descent_rollout(command, model, ratio)
                            for model, ratio in zip(forecaster.solver.models, (1., .92))]
                return [forecaster.rollout(*pre, command, ratio, corrective=False) for ratio in (1., .92)]

            before, after = check(old), check(new)
            if toe and all(row["passed"] for row in before):
                return before, after, old, before
            if all(row["passed"] for row in after):
                return before, after, None, []
            if all(row["passed"] for row in before):
                return before, after, old, before
            options = ((.046, 1.24), (.040, 1.24), (.036, 1.05), (.044, 1.12), (.048, 1.24)) if transition else (
                (.062, 1.24), (.067, 1.24), (.062, 1.32), (.052, 1.24), (.052, 1.10))
            for speed, rate in options:
                for heading in dict.fromkeys((0., float(old[3]), float(new[3]))):
                    command = (speed, 0., rate, heading)
                    if command in (old, new):
                        continue
                    rows = check(command)
                    if all(row["passed"] for row in rows):
                        return before, after, command, rows
            return before, after, None, []

        def check_support_continuation(self, pose, time, edge, profile, *, valley):
            from slope_preview import BalancePreview, STATE
            from types import SimpleNamespace
            from probe_support_recovery import SupportRecovery

            ev, nav = self.ev, self.nav
            forecaster = climb.ClimbForecast(ev)
            nominal, reduced = forecaster.solver.models
            intermediate = copy(nominal)
            for index in set(ev.A.feet) | set(ev.A.ground):
                intermediate.geom_friction[index, 0] *= .92
            worlds = forecaster.friction_models = {1.: nominal, .92: intermediate, .90: reduced}
            forecaster.solver.models = tuple(worlds.values())
            state = np.empty(ev.mujoco.mj_stateSize(ev.A.model, STATE))
            ev.mujoco.mj_getState(ev.A.model, ev.A.data, state, STATE)
            actor = self.preview.actor
            settings = dict(horizon_s=11., advance_m=.34 if valley else .30,
                            max_tilt_deg=49., max_lateral_m=.16)
            forecasts = [forecaster.rollout(state, actor.phase, actor.actions.copy(), profile, ratio,
                                            corrective=True, **settings) for ratio in (.92, 1., .90)]
            accepted = all(row["passed"] for row in forecasts)
            event = "valley_continuation_forecast" if valley else "ascent_release_forecast"
            nav.event(event, time, pose, edge=list(edge), profile=list(profile),
                      admitted=accepted, rollouts=forecasts)
            if not accepted:
                return None
            preview = BalancePreview(actor, SimpleNamespace())
            preview.baseline_infer = self.preview.baseline_infer
            preview.initialize()
            solver = SupportRecovery(ev, preview)
            solver.models = tuple(worlds.values())
            return solver

        def toe_support(self, cmd, pose, time, grade, edge, prior_profile):
            from heading_nav import ground_height

            nav, ev = self.nav, self.ev
            if (len(edge) != 2 or nav.return_to is not None or cmd.vx <= .025 or
                    abs(cmd.yaw_rate) >= .005 or nav.heading_reference is None):
                self.toe_walk = None
                return cmd
            if self.toe_recovery_edge != edge:
                self.toe_walk, self.toe_recovery_edge = None, edge
                self.toe_next_probe = time
            x, y, z = ev.A.data.qpos[:3]
            walk = self.toe_walk
            valley = walk["valley"] if walk is not None else False
            if walk is not None:
                upright = ev.A.data.site_xmat[ev.A.imu, 8] >= .80
                points = [ground_height(x + offset, y, z+.35) for offset in (-.14, 0., .14)]
                flat = None not in points and max(points)-min(points) <= .004
                valley_advance = .34 if walk.get("solver") else .28
                clear = upright and (flat and x-walk["x"] >= .45
                                     or valley and grade >= 3. and x-walk["x"] >= valley_advance
                                     or walk.get("uphill", False) and x-walk["x"] >= .30)
                if clear or time >= walk["deadline"] or abs(y-walk["y"]) > .18:
                    nav.event("steep_toe_support_exit", time, pose, edge=list(edge), flat=bool(flat),
                              clear=bool(clear), advance_m=float(x-walk["x"]))
                    self.toe_walk = None
                    return cmd
            else:
                if nav.surface != "down" or abs(ev.wrap(pose[2])) >= .28:
                    return cmd
                early_valley = False
                if args.early_valley_continuation and time < nav.valley_until:
                    heights = [ground_height(x + offset, y, z+.35) for offset in (0., .16, .32, .52)]
                    if None not in heights:
                        under, trough, rise, far = heights
                        early_valley = (.007 <= under-trough <= .014 and .008 <= rise-under <= .018
                                        and far-rise >= .020)
                if args.valley_support:
                    valley = early_valley or any(event["event"] == "early_valley_pace_guard"
                                 and tuple(event["edge"]) == edge and 0. <= time-event["time_s"] <= .16
                                 and event["original_forecast_deg"] >= 75.
                                 for event in nav.events[-6:])
                if not valley and (not args.toe_support or not -10.7 <= grade <= -args.toe_support_min_grade):
                    return cmd
                if not valley:
                    points = [ground_height(x + offset, y, z+.35) for offset in (0., .40, .54, .68)]
                    if None in points or points[0]-points[-1] < .018 or abs(points[-1]-points[-2]) > .005:
                        return cmd

                attempt = edge, early_valley
                if args.valley_continuation and valley and prior_profile and attempt not in self.valley_attempts:
                    old_speed, old_lateral, old_rate, old_heading = prior_profile
                    if abs(ev.wrap(pose[2]-old_heading)) <= .18:
                        self.valley_attempts.add(attempt)
                        profile = min(cmd.vx, old_speed), old_lateral, old_rate, old_heading
                        solver = self.check_support_continuation(pose, time, edge, profile, valley=True)
                        if solver:
                            walk = self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+11.,
                                                        valley=True, solver=solver)
                            self.toe_next_probe = time

            speed, lateral, rate, heading = (walk["profile"] if walk else
                                               (cmd.vx, cmd.vy, nav.phase_rate, nav.heading_reference))
            if time + 1.e-8 >= self.toe_next_probe:
                self.toe_next_probe = time + .12
                solver = walk.get("solver") if walk else None
                if solver is None:
                    solver = self.support_solver()
                pulse, evidence = climb.select_pulse(solver, np.array([speed, lateral, 0.], dtype=np.float32),
                                                     heading, rate)
                checked = [[speed, lateral, rate, heading]]
                if valley and walk is None and not evidence and prior_profile:
                    old_speed, old_lateral, old_rate, old_heading = prior_profile
                    prior = min(speed, old_speed), old_lateral, old_rate, old_heading
                    if prior != tuple(checked[0]) and abs(ev.wrap(pose[2]-old_heading)) <= .18:
                        checked.append(list(prior))
                        prior_pulse, prior_evidence = climb.select_pulse(
                            solver, np.array([prior[0], prior[1], 0.], dtype=np.float32), old_heading, old_rate
                        )
                        if prior_evidence:
                            speed, lateral, rate, heading = prior
                            pulse, evidence = prior_pulse, prior_evidence
                if valley and walk is None:
                    nav.event("valley_support_review", time, pose, edge=list(edge),
                              tested_profiles=checked, applied_profile=[speed, lateral, rate, heading],
                              admitted=bool(evidence))
                if evidence:
                    if walk is None:
                        walk = self.toe_walk = dict(profile=(speed, lateral, rate, heading),
                                                    x=x, y=y, deadline=time+12., valley=valley)
                    nav.event("steep_toe_support_pulse", time, pose, edge=list(edge),
                              grade_deg=grade, valley=valley, applied_profile=list(walk["profile"]), **evidence)
                if walk is not None:
                    walk["pulse"], walk["until"] = pulse, time + .12
            if walk is None:
                return cmd
            self.pulse = walk["pulse"], speed, lateral, rate, heading, walk["until"]
            nav.phase_rate, nav.heading_reference, nav.toe_manages_pace = rate, heading, True
            return replace(cmd, vx=speed, vy=lateral, yaw_rate=0.)

        def command(self, pose, time, hits=None):
            from heading_nav import ground_height

            prior_profile = self.previous_profile
            cmd = super().command(pose, time, hits)
            nav = self.nav
            edge = tuple(nav.path[:2])
            desired = (cmd.vx, cmd.vy, nav.phase_rate, nav.heading_reference)
            active = (edge == self.profile_edge and nav.return_to is None and len(edge) == 2
                      and cmd.vx > .025 and abs(cmd.yaw_rate) < .005 and desired[3] is not None)
            grade = self.standing_grade(pose, 0.) if active else 0.
            descending = active and nav.surface == "down" and -10.5 <= grade <= -5.
            valley = active and time < nav.valley_until and -9. <= grade <= 6.
            hold = self.hold
            if (args.ascent_release_check and hold and hold.get("uphill") and not self.toe_walk
                    and active and nav.surface == "up" and 5. <= grade <= 9.25
                    and -.006 <= hold["target"]-pose[0] <= .018
                    and time >= hold.get("next_check", -1.) and hold.get("checks", 0) < 2):
                hold["next_check"], hold["checks"] = time+.16, hold.get("checks", 0)+1
                nodes = getattr(nav, "ascent_release_nodes", {})
                solver = None
                if all(node in nodes for node in edge):
                    a, b = (np.asarray(nodes[node]) for node in edge)
                    delta = b-a
                    length = np.linalg.norm(delta)
                    if length > 1.e-6:
                        normal = np.asarray([-delta[1], delta[0]]) / length
                        offset = float((np.asarray(pose[:2])-a) @ normal)
                        lateral = float(self.ev.A.data.qvel[:2] @ normal)
                        outward = max(0., np.sign(offset) * lateral)
                        # Use the same six-tick interval as one support correction.
                        predicted_offset = abs(offset) + .12 * outward
                        nav.event("ascent_release_risk", time, pose, edge=list(edge), offset_m=offset,
                                  outward_speed_m_s=float(outward), predicted_offset_m=float(predicted_offset))
                        if predicted_offset >= .078:
                            solver = self.check_support_continuation(pose, time, edge, hold["profile"], valley=False)
                if solver:
                    self.toe_walk = dict(profile=hold["profile"], x=pose[0], y=pose[1], deadline=time+11.,
                                         valley=False, uphill=True, solver=solver)
                    self.toe_next_probe, self.hold = time, None
            toe = False
            if args.toe_hold and descending and self.hold is None:
                x, y, z = self.ev.A.data.qpos[:3]
                heights = [ground_height(x + dx, y, z+.35) for dx in (0., .14, .29, .45)]
                if None not in heights:
                    here, near, far, farther = heights
                    toe = here-near >= .010 and here-far >= .013 and abs(farther-far) <= .004
            crossing_toe = self.hold and self.hold["toe"] and grade < 4.
            if not active or (not (descending or valley or crossing_toe) and grade < 3.):
                self.hold = None
            if self.hold and (pose[0] >= self.hold["target"] or time >= self.hold["deadline"]):
                self.hold = None
            phase_change = (self.previous_profile[2] - desired[2]) if self.previous_profile else 0.
            uphill_change = 5. <= grade <= 10.5 and phase_change >= .16
            descent_change = (descending or valley) and abs(phase_change) >= .16
            if (active and self.hold is None and not (self.toe_walk and self.toe_walk.get("uphill"))
                    and self.previous_profile and (uphill_change or descent_change)
                    and self.pulse is None and time >= self.last_attempt+.25
                    and abs(self.ev.wrap(pose[2]-self.previous_profile[3])) <= .18):
                self.last_attempt = time
                before, after, selected, evidence = self.forecast(self.previous_profile, desired, descent_change,
                                                                  toe=toe)
                nav.event("ascent_handover_test", time, pose, grade_deg=grade, old=list(self.previous_profile),
                          new=list(desired), at_valley=bool(valley), at_toe=bool(toe),
                          selected=list(selected) if selected else None,
                          old_rollouts=before, new_rollouts=after, selected_rollouts=evidence)
                if selected:
                    self.hold = dict(profile=selected, target=pose[0]+.24, deadline=time+6.,
                                     toe=toe, uphill=uphill_change,
                                     started=time, start_speed=desired[0] if descent_change else selected[0])
            self.profile_edge = edge
            self.previous_profile = desired if desired[3] is not None and cmd.vx > .025 else None
            if self.hold:
                speed, lateral, rate, heading = self.hold["profile"]
                fraction = min(1., (time - self.hold["started"] + .02) / .65)
                speed = self.hold["start_speed"] + fraction * (speed - self.hold["start_speed"])
                self.previous_profile = speed, lateral, rate, heading
                nav.phase_rate, nav.heading_reference = rate, heading
                nav.toe_manages_pace = True
                cmd = replace(cmd, vx=speed, vy=lateral, yaw_rate=0.)
            if args.toe_support or args.valley_support or args.ascent_release_check:
                cmd = self.toe_support(cmd, pose, time, grade, edge, prior_profile if active else None)
            return cmd

    with ExitStack() as patches:
        patches.enter_context(patch.object(sys, "argv", [sys.argv[0], *remaining]))
        patches.enter_context(patch.object(climb, "ContinuationPlanner", AscentHandover))
        if args.ascent_release_check:
            import run_transition

            install = run_transition.add_transition_control

            def with_release_nodes(nav, ev, nodes, config, expected, evidence):
                nav.ascent_release_nodes = nodes
                return install(nav, ev, nodes, config, expected, evidence)

            patches.enter_context(patch.object(run_transition, "add_transition_control", with_release_nodes))
        if args.robust_finish_brake:
            import miniduck_precision_wave as precision
            from run_adaptive_finish import ApproachForecast
            from run_finish_friction_guard import with_friction_confirmation

            make_guard = precision.line_guard
            ratios = (.92, .90)

            def robust_guard(*positional, **keywords):
                return with_friction_confirmation(make_guard(*positional, **keywords), ratios)

            patches.enter_context(patch.object(precision, "line_guard", robust_guard))
            patches.enter_context(patch.object(ApproachForecast, "friction_tests", (1., *ratios)))
            patches.enter_context(patch.object(ApproachForecast, "brake_hypotheses", ratios))
        if args.observed_route_cost:
            import miniduck_precision_wave as precision
            from run_observed_route_cost import add_trip_policy

            load_module = precision.load_module

            def load_with_trip_cost(path):
                module = load_module(path)
                if path.name == "steel_will_dp6.py":
                    add_trip_policy(module, reconsider_shallow=args.observed_route_cost != "price-only",
                                    activate_after=tuple(args.route_cost_after) if args.route_cost_after else None,
                                    compare_shallow_cost=args.observed_route_cost == "shallow-cost",
                                    guard_optional_pits=args.guarded_optional_pits)
                return module

            patches.enter_context(patch.object(precision, "load_module", load_with_trip_cost))
        return run_three_rounds.main()


if __name__ == "__main__":
    main()
