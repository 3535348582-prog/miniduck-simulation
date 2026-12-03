"""Try retaining a certified gait profile when an ascent command changes abruptly."""

import argparse
from collections import deque
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch


def with_dance_rehearsal(original_factory):
    def factory(*args, **kwargs):
        import slope10_finish_celebration as victory

        run_dance = victory.celebrate
        step = victory.physics_step

        def select_amplitude(actor, mission_row, observe, **options):
            if not mission_row["strict_nav_success"]:
                return run_dance(actor, mission_row, observe, **options)
            requested = options.get("amplitude", 2.)
            choices = [requested, *(x for x in (1.6, 1.55, 1.5, 1.4, 1.3) if x < requested)]
            selected = requested
            previews = []
            for amplitude in choices:
                scratch = copy(victory.A.data)
                with patch.object(victory.A, "data", scratch), patch.object(victory, "physics_step", step):
                    preview = run_dance(actor, mission_row, lambda *_: None, **dict(options, amplitude=amplitude))
                previews.append({name: preview.get(name) for name in (
                    "amplitude", "pass", "dance_ticks", "peak_tilt_deg", "post_dance_hold_s",
                    "max_arrival_distance_m",
                )})
                if preview["pass"]:
                    selected = amplitude
                    break
            result = run_dance(actor, mission_row, observe, **dict(options, amplitude=selected))
            result["amplitude_selection"] = dict(requested=requested, selected=selected, previews=previews)
            return result

        with patch.object(victory, "celebrate", select_amplitude):
            return original_factory(*args, **kwargs)
    return factory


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
    cli.add_argument("--crest-support", action="store_true")
    cli.add_argument("--wave-valley-support", action="store_true")
    cli.add_argument("--review-valley-release", action="store_true")
    cli.add_argument("--review-wave-handoff", action="store_true")
    cli.add_argument("--review-crest-release", action="store_true")
    cli.add_argument("--review-signed-wave-release", action="store_true")
    cli.add_argument("--guard-wave-toe", action="store_true")
    cli.add_argument("--guard-wave-runout", action="store_true")
    cli.add_argument("--early-plateau-support", action="store_true")
    cli.add_argument("--early-plateau-friction-check", action="store_true")
    cli.add_argument("--guard-pit-exit", action="store_true")
    cli.add_argument("--guard-optional-pit-forecast", action="store_true")
    cli.add_argument("--rgb-first-forks-model", type=lambda p: Path(p).resolve())
    cli.add_argument("--pit-stall-window", type=float, default=.60)
    cli.add_argument("--pit-directed-cadence", action="store_true")
    cli.add_argument("--review-moving-pit", action="store_true")
    cli.add_argument("--require-pit-runout", action="store_true")
    cli.add_argument("--review-pit-lateral-slip", action="store_true")
    cli.add_argument("--review-shallow-exit", action="store_true")
    cli.add_argument("--shallow-retain-heading", action="store_true")
    cli.add_argument("--review-shallow-rise", action="store_true")
    cli.add_argument("--anticipate-steep-toe", action="store_true")
    cli.add_argument("--review-steep-ramp-entry", action="store_true")
    cli.add_argument("--stable-ramp-continuation", action="store_true")
    cli.add_argument("--review-stalled-ramp-entry", action="store_true")
    cli.add_argument("--restrict-ramp-approach", action="store_true")
    cli.add_argument("--review-slow-climb", action="store_true")
    cli.add_argument("--confirm-early-descent-risk", action="store_true")
    cli.add_argument("--review-yaw-handoff", action="store_true")
    cli.add_argument("--early-descent-failures", type=int, choices=(1, 2), default=2)
    cli.add_argument("--guarded-optional-pits", action="store_true")
    cli.add_argument("--record-roll-retreat", action="store_true")
    cli.add_argument("--require-connector-after", nargs=3, metavar=("JUNCTION", "ENTRY", "EXIT"))
    cli.add_argument("--robust-finish-brake", action="store_true")
    cli.add_argument("--observed-route-cost", choices=("price-only", "shallow-fallback", "shallow-cost"))
    cli.add_argument("--route-cost-after", nargs=2, metavar=("ENTRY", "EXIT"))
    cli.add_argument("--friction-reference", type=lambda p: Path(p).resolve())
    cli.add_argument("--out", type=lambda p: Path(p).resolve(), required=True)
    args, remaining = cli.parse_known_args()
    if args.review_crest_release and not args.review_wave_handoff:
        cli.error("Crest release review requires wave handoff review")
    if args.review_signed_wave_release and not args.review_wave_handoff:
        cli.error("Signed wave release review requires wave handoff review")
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
    if args.record_roll_retreat and not args.guarded_optional_pits:
        cli.error("--record-roll-retreat requires --guarded-optional-pits")
    if not .60 <= args.pit_stall_window <= 1.20:
        cli.error("The pit stall window must be between 0.60 and 1.20 seconds")
    if args.pit_directed_cadence and not args.guard_pit_exit:
        cli.error("The pit cadence fallback requires pit-exit support")
    if args.review_moving_pit and not args.guard_pit_exit:
        cli.error("Moving-pit review requires pit-exit support")
    if args.require_pit_runout and not args.review_moving_pit:
        cli.error("The pit runout filter requires moving-pit review")
    if args.review_pit_lateral_slip and not args.require_pit_runout:
        cli.error("Pit slip review requires the runout filter")
    if args.review_shallow_exit and not args.require_pit_runout:
        cli.error("Shallow exit review requires the runout filter")
    if args.review_shallow_rise and not args.review_shallow_exit:
        cli.error("Shallow rise review requires shallow exit review")
    if args.guard_optional_pit_forecast and not args.guarded_optional_pits:
        cli.error("The optional pit forecast requires the existing route guard")
    if args.rgb_first_forks_model and not args.observed_route_cost:
        cli.error("The first-forks RGB experiment requires the route-cost pilot")
    if args.review_stalled_ramp_entry and not args.stable_ramp_continuation:
        cli.error("Stalled ramp review requires ramp continuation")
    if args.restrict_ramp_approach and not args.stable_ramp_continuation:
        cli.error("The uphill filter requires ramp continuation")
    if args.review_slow_climb and not args.restrict_ramp_approach:
        cli.error("Slow-climb review requires the uphill filter")
    if args.confirm_early_descent_risk and not args.stable_ramp_continuation:
        cli.error("The descent risk filter requires ramp continuation")
    if args.review_yaw_handoff and not args.confirm_early_descent_risk:
        cli.error("Yaw handoff review requires the descent risk filter")
    if args.early_plateau_friction_check and not args.early_plateau_support:
        cli.error("Friction agreement requires early plateau support")
    if args.require_connector_after and not args.observed_route_cost:
        cli.error("--require-connector-after requires --observed-route-cost")
    remaining.extend(("--out", str(args.out)))
    if args.friction_reference:
        remaining.extend(("--friction-reference", str(args.friction_reference)))
    sys.path.insert(0, str(args.tools))
    import numpy as np
    from probe_finish_and_climb import native_tick, restore
    import run_climb_continuation as climb
    import run_three_rounds

    class AscentHandover(climb.ContinuationPlanner):
        def __init__(self, *planner_args):
            super().__init__(*planner_args)
            self.previous_profile = None
            self.profile_edge = None
            self.hold = None
            self.last_attempt = -1.
            self.toe_walk = None
            self.toe_recovery_edge = None
            self.toe_next_probe = -1.
            self.valley_attempts = set()
            self.crest_history = deque(maxlen=31)
            self.crest_checked = -1.
            self.wave_entry_edge = None
            self.wave_valley_used = False
            self.wave_valley_next = -1.
            self.independent_valley_next = -1.
            self.cadence_dip_next = -1.
            self.independent_valley_used = set()
            self.released_valley = None
            self.repaired_valley_edge = None
            self.wave_handoff_review_at = -1.
            self.intake_handoff_positions = deque(maxlen=31)
            self.intake_crest_helped = set()
            self.intake_crest_next = -1.
            self.low_crest_probe_at = -1.
            self.long_crest_probe_at = -1.
            self.wave_release_context = None
            self.followup_toe_checked = set()
            self.wave_toe_next = -1.
            self.wave_runout_checked = set()
            self.wave_runout_helped = set()
            self.wave_runout_late_next = -1.
            self.pit_samples = deque(maxlen=round(args.pit_stall_window/.02)+1)
            self.pit_cadence_samples = deque(maxlen=76)
            self.pit_probe_at = -1.
            self.pit_repairs = set()
            self.moving_pit_probe_at = -1.
            self.shallow_rise_probe_at = -1.
            self.late_lip_next = -1.
            self.initial_lip_next = -1.
            self.pit_runout = None
            self.optional_pit_checked = set()
            self.steep_toe_reviews = set()
            self.descent_handoff_next = -1.
            self.steep_descent_roll_next = -1.
            self.slope_runout_probe_at = -1.
            self.slope_runout_completed = set()
            self.descent_contact_review_at = 0.
            self.valley_bridge_checked: set[tuple[str, str]] = set()
            self.valley_bridge_next = 0.
            self.descent_contact_bridged = set()
            self.rough_exit_probe_at = 0.
            self.steep_intake_probe_at = 0.
            self.steep_intake_bridged = set()
            self.rounded_crest_progress = {}
            self.descent_forecaster = None
            self.planned_transition = None
            self.support_forecasters = {}
            self.support_plan_reviews = set()
            self.descent_reviews = {}
            self.flat_heading_hold = None
            self.flat_runout_hold = None
            self.flat_runout_reviewed = set()
            self.flat_heading_review_at = 0.
            self.steep_entry_next = -1.
            self.stable_ramp_checks = set()
            self.climb_release = None
            self.uphill_reviews = {}
            self.steep_stall_history = deque(maxlen=31)
            self.steep_stall_probe_at = -1.
            self.applied_phase_sample = None
            self.applied_cadence = None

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

        def continuation_state(self):
            from slope_preview import STATE

            ev = self.ev
            forecaster = climb.ClimbForecast(ev)
            nominal, reduced = forecaster.solver.models
            intermediate = copy(nominal)
            for index in set(ev.A.feet) | set(ev.A.ground):
                intermediate.geom_friction[index, 0] *= .92
            worlds = forecaster.friction_models = {1.: nominal, .92: intermediate, .90: reduced}
            forecaster.solver.models = tuple(worlds.values())
            state = np.empty(ev.mujoco.mj_stateSize(ev.A.model, STATE))
            ev.mujoco.mj_getState(ev.A.model, ev.A.data, state, STATE)
            return forecaster, worlds, state, self.preview.actor

        def check_support_continuation(self, pose, time, edge, profile, *, valley, summit=None,
                                       early_plateau=False, fallback_profile=None,
                                       continuity_advance=None, correction_profile=None,
                                       early_descent_limit=None, tilt_risk_advance=None, imminent_s=None):
            from slope_preview import BalancePreview
            from types import SimpleNamespace
            from probe_support_recovery import SupportRecovery

            ev, nav = self.ev, self.nav
            forecaster, worlds, state, actor = self.continuation_state()
            settings = dict(horizon_s=11., advance_m=.34 if valley else .30,
                            max_tilt_deg=49., max_lateral_m=.16)
            if summit:
                settings.update(horizon_s=8., advance_m=.27, max_tilt_deg=45., max_lateral_m=.14)
                if summit == "wave_toe":
                    settings["advance_m"] = .34
                if summit == "wave_runout":
                    settings.update(horizon_s=12., advance_m=.52)
                if summit == "wave_runout_late":
                    settings.update(horizon_s=10., advance_m=.37, max_tilt_deg=46.)
                if summit == "steep_descent":
                    settings.update(horizon_s=9., advance_m=.30, max_tilt_deg=44.)
                if summit in ("moving_pit", "wave_handoff"):
                    settings.update(horizon_s=10., advance_m=.30)
                if summit == "shallow_exit":
                    settings.update(horizon_s=10., advance_m=.35)
                if summit == "intake_toe":
                    settings.update(horizon_s=10., advance_m=.30)
                if summit == "late_valley_handoff":
                    settings.update(horizon_s=11., advance_m=.33)
                if summit == "cadence_dip":
                    settings.update(horizon_s=10., advance_m=.33)
                if summit == "valley_yaw_transition":
                    settings.update(horizon_s=11., advance_m=.30)
                if summit == "same_rate_valley_yaw":
                    settings.update(horizon_s=11., advance_m=.31)
                if summit == "climb_crest_handoff":
                    settings.update(horizon_s=11., advance_m=.29, max_lateral_m=.135)
                if summit == "independent_valley":
                    settings.update(horizon_s=11., advance_m=.36)
                if summit == "shallow_rise":
                    settings.update(horizon_s=10., advance_m=.25)
                if summit == "steep_entry":
                    settings.update(horizon_s=11., advance_m=.38)
                if continuity_advance is not None:
                    settings.update(horizon_s=13., advance_m=continuity_advance, max_tilt_deg=46.)
                unchanged = [forecaster.rollout(state, actor.phase, actor.actions.copy(), profile, ratio,
                                                corrective=False, **settings) for ratio in (.92, 1., .90)]
                if early_plateau and args.early_plateau_friction_check:
                    nominal_result, reduced_results = unchanged[1], (unchanged[0], unchanged[2])
                    if not nominal_result["passed"] or any(row["passed"] for row in reduced_results):
                        nav.event("early_plateau_friction_rejected", time, pose, edge=list(edge),
                                  nominal_passed=nominal_result["passed"],
                                  reduced_passed=[row["passed"] for row in reduced_results])
                        return None
                if all(row["passed"] for row in unchanged):
                    return None
                if imminent_s is not None and any(row["seconds"] > imminent_s for row in unchanged[:2]):
                    return None
                if (summit == "shallow_exit" and args.shallow_retain_heading
                        and sum(r["advance_m"] <= .10 for r in unchanged) < 2):
                    return None
                if summit == "cadence_dip":
                    short_fail = [not r["passed"] and r["advance_m"] < .11 for r in unchanged]
                    if not short_fail[0] or sum(short_fail) < 2:
                        return None
                if (summit == "intake_toe" and (unchanged[0]["passed"]
                        or sum(not r["passed"] for r in unchanged) < 2)):
                    return None
                if summit == "shallow_rise":
                    reduced_roll_back = all(
                        not unchanged[i]["passed"] and unchanged[i]["advance_m"] < 0. for i in (0, 2)
                    )
                    if not unchanged[1]["passed"] or not reduced_roll_back:
                        return None
                if summit in ("wave_runout", "wave_runout_late") and (
                        unchanged[0]["passed"] or sum(not row["passed"] for row in unchanged) < 2):
                    return None
                failures_needed = 1 if summit == "descent_contact_toe" else 2
                if continuity_advance is not None and (unchanged[0]["passed"]
                        or sum(not row["passed"] for row in unchanged) < failures_needed):
                    return None
                if early_descent_limit is not None:
                    early_failures = sum(
                        row["advance_m"] <= early_descent_limit and (
                            row["failed"] or row["peak_deg"] > settings["max_tilt_deg"]
                            or row["max_lateral_m"] > settings["max_lateral_m"])
                        for row in unchanged
                    )
                    if early_failures < args.early_descent_failures:
                        return None
                if tilt_risk_advance is not None and not all(
                    row["advance_m"] <= tilt_risk_advance
                    and (row["failed"] or row["peak_deg"] > settings["max_tilt_deg"])
                    for row in unchanged
                ):
                    return None
            baseline_profile = profile
            if correction_profile is not None:
                profile = correction_profile
            forecasts = [forecaster.rollout(state, actor.phase, actor.actions.copy(), profile, ratio,
                                            corrective=True, **settings) for ratio in (.92, 1., .90)]
            accepted = all(row["passed"] for row in forecasts)
            if summit:
                nav.event(f"{summit}_support_forecast", time, pose, edge=list(edge), profile=list(profile),
                          **({"baseline_profile": list(baseline_profile)} if continuity_advance is not None else {}),
                          admitted=accepted,
                          baseline=[{k: v for k, v in row.items() if k != "pulses"} for row in unchanged],
                          corrected=[{k: v for k, v in row.items() if k != "pulses"} for row in forecasts])
            event = "valley_continuation_forecast" if valley else "ascent_release_forecast"
            if not summit:
                nav.event(event, time, pose, edge=list(edge), profile=list(profile),
                          admitted=accepted, rollouts=forecasts)
            if not accepted and fallback_profile is not None:
                forecasts = [forecaster.rollout(state, actor.phase, actor.actions.copy(), fallback_profile, ratio,
                                                corrective=True, **settings) for ratio in (.92, 1., .90)]
                accepted = all(row["passed"] for row in forecasts)
                nav.event(f"{summit}_cadence_forecast", time, pose, edge=list(edge),
                          profile=list(fallback_profile), admitted=accepted,
                          corrected=[{k: v for k, v in row.items() if k != "pulses"} for row in forecasts])
                profile = fallback_profile
            if not accepted:
                return None
            preview = BalancePreview(actor, SimpleNamespace())
            preview.baseline_infer = self.preview.baseline_infer
            preview.initialize()
            solver = SupportRecovery(ev, preview)
            solver.models = tuple(worlds.values())
            solver.selected_profile = profile
            return solver

        def review_crest(self, pose, time, edge, profile, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            summit = "crest" if grade >= 8.75 else "wave_entry"
            if not active or nav.surface != "up" or not 8.0 <= grade < 9.25:
                self.crest_history.clear()
                return
            self.crest_history.append((time, float(pose[0])))
            since, start_x = self.crest_history[0]
            min_advance = .017 if summit == "crest" else .012
            if self.toe_walk or self.hold or self.pulse is not None or time < self.crest_checked+.18:
                return
            stalled = time-since >= .59 and pose[0]-start_x < min_advance
            recent_recovery = (args.early_plateau_support and summit == "crest"
                               and any(event["event"] == "dual_friction_recovery"
                                       and abs(event["time_s"]-time) < .001
                                       for event in nav.events[-4:]))
            if not stalled and not recent_recovery:
                return
            x, y, z = map(float, data.qpos[:3])
            if summit == "crest":
                if recent_recovery and stalled and args.early_plateau_friction_check:
                    near, far = (ground_height(x+offset, y, z+.35) for offset in (.17, .37))
                    if near is not None and far is not None and abs(far-near) <= .002:
                        recent_recovery = False
                offsets = (.27, .44) if recent_recovery else (.17, .37)
                near, far = (ground_height(x+offset, y, z+.35) for offset in offsets)
                if near is None or far is None or abs(far-near) > .002:
                    return
            else:
                rise, top, fall = (ground_height(x+offset, y, z+.35) for offset in (.12, .27, .47))
                if None in (rise, top, fall) or min(top-rise, top-fall) < .008:
                    return
            self.crest_checked = time
            solver = self.check_support_continuation(pose, time, edge, profile, valley=False, summit=summit,
                                                      early_plateau=recent_recovery)
            if not solver:
                return
            self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+8., valley=False,
                                 uphill=True, crest=True, solver=solver)
            self.toe_next_probe = time
            if summit == "wave_entry":
                self.wave_entry_edge = edge
                self.wave_valley_used = False
                self.wave_valley_next = time
            nav.event(f"{summit}_support_begin", time, pose, edge=list(edge), grade_deg=grade,
                      rolling_advance_m=float(x-start_x), profile=list(profile),
                      trigger="recent_recovery" if recent_recovery else "slow_progress")

        def review_wave_valley(self, pose, time, edge, profile, active, grade):
            from heading_nav import ground_height

            nav = self.nav
            if (not active or edge != self.wave_entry_edge or self.wave_valley_used or self.toe_walk
                    or self.hold or self.pulse is not None or nav.surface != "down"
                    or not -9. <= grade <= -3. or time < self.wave_valley_next):
                return
            x, y, z = map(float, self.ev.A.data.qpos[:3])
            under, near, trough, rebound, far = [
                ground_height(x+offset, y, z+.35) for offset in (0., .12, .24, .36, .52)
            ]
            if None in (under, near, trough, rebound, far):
                return
            low = min(near, trough)
            if under-low < .009 or rebound-under < .003 or far-low < .030:
                return
            self.wave_valley_next = time+.12
            solver = self.check_support_continuation(pose, time, edge, profile, valley=False, summit="wave_valley")
            if not solver:
                return
            self.wave_valley_used = True
            self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+8., valley=False,
                                 uphill=True, crest=True, solver=solver)
            self.toe_next_probe = time
            nav.event("wave_valley_support_begin", time, pose, edge=list(edge), grade_deg=grade,
                      observed_valley_m=float(under-low), profile=list(profile))

        def review_independent_valley(self, pose, time, edge, profile, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or edge in self.independent_valley_used or self.toe_walk
                    or time < self.independent_valley_next or nav.surface != "down"
                    or not -9. <= grade <= -2.):
                return
            nodes = getattr(nav, "ascent_release_nodes", {})
            if not all(node in nodes for node in edge):
                return
            a, b = (np.asarray(nodes[node]) for node in edge)
            delta = b-a
            center = float(np.arctan2(delta[1], delta[0]))
            side = np.asarray((-np.sin(center), np.cos(center)))
            offset = float((np.asarray(pose[:2])-a) @ side)
            x, y, z = map(float, data.qpos[:3])
            under, near, trough, farther, rise = [
                ground_height(x+step*np.cos(center), y+step*np.sin(center), z+.35)
                for step in (0., .10, .23, .31, .56)
            ]
            if None in (under, near, trough, farther, rise):
                return
            floor = min(trough, farther)
            entry = (self.hold is None and under-near >= .012 and under-floor >= .023
                     and rise-floor >= .026 and rise-under >= -.008)
            late = (self.hold and self.previous_profile and -.003 <= self.hold["target"]-pose[0] <= .028
                    and self.hold["profile"][2]-profile[2] >= .16 and rise-under >= .032)
            heading_error = abs(self.ev.wrap(pose[2]-center))
            recent = next((e for e in reversed(nav.events[-12:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge) and 0. <= time-e["time_s"] <= .60), None)
            turning = heading_error >= .14 or (heading_error >= .095 and abs(float(data.qvel[5])) >= .85)
            corrective_margin = recent is not None and any(row[1] >= 44. for row in recent["estimates"])
            unstable = abs(offset) >= .040 or turning and corrective_margin
            if not (late or entry and unstable):
                return
            self.independent_valley_next = time+.14
            live = profile if late or not self.previous_profile else self.previous_profile
            if not late and self.applied_cadence is not None:
                live = live[:2]+(self.applied_cadence, live[3])
            correction = min(live[0], .04), 0., 1.24, center
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="independent_valley",
                correction_profile=correction, tilt_risk_advance=.14, imminent_s=None if late else .68,
            )
            if not solver:
                return
            self.hold = None
            self.independent_valley_used.add(edge)
            self.toe_walk = dict(profile=correction, x=x, y=y, deadline=time+11., valley=False,
                                 uphill=True, crest=True, exit_advance=.36, solver=solver,
                                 review_valley_exit=bool(late), recheck_ascent_exit=not late)
            self.toe_next_probe = time
            nav.event("independent_valley_support_begin", time, pose, edge=list(edge),
                      late_release=bool(late), profile=list(correction),
                      offset_m=offset, grade_deg=grade)

        def review_valley_support_duration(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            walk = self.toe_walk
            prior = walk["profile"] if walk else self.previous_profile
            if (not active or edge != self.toe_recovery_edge or edge in self.valley_bridge_checked
                    or time < self.valley_bridge_next or not prior):
                return
            x, y, z = map(float, data.qpos[:3])
            lateral = float(data.qvel[1])
            roll_rate = float(data.qvel[3])
            contacts = sum(map(bool, self.ev.A.contacts()))
            centered = abs(prior[3]) <= .03 and 1.19 <= prior[2] <= 1.29
            angled = (not walk and .13 <= abs(prior[3]) <= .20
                      and self.applied_cadence is not None and 1.01 <= self.applied_cadence <= 1.09
                      and .08 <= data.qvel[0] <= .125 and .065 <= abs(lateral) <= .13
                      and lateral*prior[3] < -.010 and contacts == 1)
            hold = self.hold
            held_trough = (
                not walk and hold and not hold["uphill"]
                and .02 <= hold["target"]-x <= .06
                and .041 <= prior[0] <= .048 and abs(prior[3]) <= .03
                and self.applied_cadence is not None and 1.08 <= self.applied_cadence <= 1.16
                and contacts == 1 and .095 <= data.qvel[0] <= .145
                and .025 <= abs(lateral) <= .095 and data.qvel[4] <= -.22
            )
            release_near_trough = False
            if walk:
                # The trough can still lie ahead after the crest support block.
                if not centered or not walk.get("wave_handoff") or not walk.get("solver") or contacts != 1:
                    return
                advance = x-walk["x"]
                fast_crest = (.058 <= prior[0] <= .065 and .295 <= advance <= .325
                              and .13 <= data.qvel[0] <= .19)
                release_near_trough = (.039 <= prior[0] <= .045 and .322 <= advance <= .35
                                       and .068 <= data.qvel[0] <= .12 and .055 <= abs(lateral) <= .13
                                       and .038 <= desired[0] <= .046 and .84 <= desired[2] <= 1.11)
                settling_contact = (.039 <= prior[0] <= .045 and .312 <= advance <= .333
                                    and .038 <= data.qvel[0] <= .066 and .12 <= abs(lateral) <= .176
                                    and lateral*roll_rate <= -.10 and .035 <= data.qvel[2] <= .080)
                if not (fast_crest or release_near_trough or settling_contact):
                    return
            elif not held_trough and (not .039 <= prior[0] <= .043 or (not angled and (
                    not centered or not .035 <= data.qvel[0] <= .10 or abs(lateral) < .22
                    or abs(roll_rate) < 1.35 or lateral*roll_rate > -.29 or contacts != 2))):
                return
            under, near, low1, low2, rise = [
                ground_height(x+d, y, z+.35) for d in (0., .10, .23, .31, .48)
            ]
            if None in (under, near, low1, low2, rise):
                return
            floor = min(low1, low2)
            if not .013 <= under-near <= .017:
                return
            if held_trough:
                if not (.015 <= under-floor <= .028 and .024 <= rise-floor <= .041):
                    return
                prior = prior[:2] + (self.applied_cadence, prior[3])
                corrected = prior
            elif angled:
                if not (.033 <= under-floor <= .043 and .013 <= rise-floor <= .023):
                    return
                prior = prior[:2] + (self.applied_cadence, prior[3])
                corrected = (.042, 0., 1.24, 0.)
            else:
                if not (.018 <= under-floor <= .037 and .016 <= rise-floor <= .043):
                    return
                corrected = prior
            self.valley_bridge_next = time + (.02 if held_trough else .08)
            unassisted = desired if release_near_trough else prior
            advance = .32 if held_trough else .45
            summit = "valley_hold_trough" if held_trough else "valley_support_duration"
            solver = self.check_support_continuation(
                pose, time, edge, unassisted, valley=True, summit=summit,
                correction_profile=corrected, continuity_advance=advance,
            )
            if not solver:
                return
            self.valley_bridge_checked.add(edge)
            self.hold = None
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13.,
                                 valley=False, uphill=True, crest=True, exit_advance=advance,
                                 solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event(f"{summit}_begin", time, pose, edge=list(edge),
                      profile=list(solver.selected_profile), replaced_active_support=bool(walk),
                      terrain_drop_m=float(under-floor))

        def review_wave_valley_intake(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            prior = self.previous_profile
            if (not active or self.toe_walk or edge in self.intake_crest_helped or not prior
                    or time < self.intake_crest_next or not .039 <= prior[0] <= .046
                    or not .96 <= prior[2] <= 1.06 or not .14 <= data.qvel[0] <= .23
                    or not .24 <= abs(data.qvel[1]) <= .40 or abs(data.qvel[3]) < 1.30
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            opening = next((e for e in reversed(nav.events[-12:]) if e["event"] == "wave_valley_pace"), None)
            if opening is None or not .13 <= time-opening["time_s"] <= .33:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, trough, exit_h, climb_h = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .16, .32, .48)
            ]
            if (None in (rear, under, trough, exit_h, climb_h) or not .018 <= rear-under <= .026
                    or not .019 <= under-trough <= .026 or abs(exit_h-trough) > .007
                    or not .019 <= climb_h-exit_h <= .028):
                return
            self.intake_crest_next = time+.04
            bridge = .042, 0., 1.24, 0.
            solver = self.check_support_continuation(
                pose, time, edge, prior, valley=True, summit="wave_valley_intake",
                continuity_advance=.34, correction_profile=bridge,
            )
            if not solver:
                return
            self.intake_crest_helped.add(edge)
            self.hold = None
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.34, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("wave_valley_intake_begin", time, pose, edge=list(edge), profile=list(bridge),
                      lateral_velocity_m_s=float(data.qvel[1]))

        def review_low_rate_valley_support(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            rate = self.applied_cadence
            if (not active or edge != self.toe_recovery_edge or self.toe_walk
                    or edge in self.independent_valley_used or time < self.cadence_dip_next
                    or rate is None or not .85 <= rate <= .91
                    or sum(map(bool,self.ev.A.contacts())) != 1):
                return
            vx, vy, vz, roll, pitch, yaw = map(float, data.qvel[:6])
            side_load = .025 <= vx <= .06 and .25 <= abs(vy) <= .37 and vz <= -.075 and vy*roll <= -.35
            forward_load = .12 <= vx <= .18 and abs(vy) <= .07 and .02 <= vz <= .075 and pitch >= .40 and abs(yaw) >= .55
            if not (side_load or forward_load):
                return
            recent = next((e for e in reversed(nav.events[-10:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge)
                           and ((forward_load and .032 <= e["speed_m_s"] <= .041
                                 and .85 <= e["phase_rate"] <= .91 and abs(e["heading_rad"]) <= .08)
                                or (side_load and .037 <= e["speed_m_s"] <= .043
                                    and .06 <= abs(e["heading_rad"]) <= .12))), None)
            if recent is None or not .045 <= time-recent["time_s"] <= .14:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, floor, rise = [
                ground_height(x+d,y,z+.35) for d in (-.16, 0., .10, .23, .48)
            ]
            if None in (rear, under, near, floor, rise):
                return
            if forward_load:
                if (not .016 <= rear-under <= .029 or not .012 <= under-near <= .019
                        or not .022 <= under-floor <= .035 or not .018 <= rise-floor <= .035):
                    return
                correction, fallback = (.036, 0., 1.12, 0.), (.036, 0., 1.05, 0.)
                advance, summit = .32, "forward_momentum_valley"
            else:
                if (not .020 <= rear-under <= .027 or not .010 <= under-near <= .016
                        or not .009 <= under-floor <= .018 or not .028 <= rise-floor <= .043):
                    return
                correction, fallback = (.042, 0., 1.24, 0.), (.042, 0., 1.05, 0.)
                advance, summit = .34, "low_rate_valley"
            self.cadence_dip_next = time + (.02 if forward_load else .08)
            live = (recent["speed_m_s"], 0., rate, recent["heading_rad"])
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit=summit,
                correction_profile=correction, fallback_profile=fallback, continuity_advance=advance,
            )
            if not solver:
                return
            self.independent_valley_used.add(edge)
            self.hold = None
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13.,
                                 valley=False, uphill=True, crest=True, exit_advance=advance,
                                 solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event(f"{summit}_support_begin", time, pose, edge=list(edge),
                      previous=list(live), profile=list(solver.selected_profile))

        def review_valley_cadence_dip(self, pose, time, edge, desired, active, grade):
            from heading_nav import ground_height

            nav = self.nav
            if (not active or self.toe_walk or self.hold or edge in self.independent_valley_used
                    or time < self.cadence_dip_next or nav.surface != "down"
                    or not -8.2 <= grade <= -4.5 or self.applied_cadence is None
                    or self.applied_cadence >= .96 or desired[0] > .048):
                return
            recent = next((e for e in reversed(nav.events[-10:]) if e["event"] == "wave_valley_pace"), None)
            if recent is None or not .18 <= time-recent["time_s"] <= 1.30:
                return
            x, y, z = map(float, self.ev.A.data.qpos[:3])
            here, near, valley, rising = [
                ground_height(x+step, y, z+.35) for step in (0., .10, .23, .56)
            ]
            if (None in (here, near, valley, rising) or not .011 <= here-valley <= .022
                    or here-near < .008 or rising-here < .014):
                return
            self.cadence_dip_next = time+.08
            prev = self.previous_profile or desired
            live = (*prev[:2], self.applied_cadence, prev[3])
            steady = (*prev[:2], 1., prev[3])
            supported = (*prev[:2], 1.24, prev[3])
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="cadence_dip",
                correction_profile=steady, fallback_profile=supported,
            )
            if not solver:
                return
            self.independent_valley_used.add(edge)
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+10.,
                                 valley=False, uphill=True, crest=True, exit_advance=.33, solver=solver)
            self.toe_next_probe = time
            nav.event("valley_cadence_dip_support_begin", time, pose, edge=list(edge),
                      measured_rate=self.applied_cadence, profile=list(solver.selected_profile))

        def review_valley_release(self, pose, time, edge, active, grade):
            release = self.released_valley
            hold = self.hold
            if not release or not hold or self.toe_walk or not active or self.nav.surface != "up":
                return
            when, source, next_probe = release
            if source != edge or time-when > 3.:
                self.released_valley = None
                return
            if not (when+.30 <= time and time >= next_probe and 5. <= grade <= 8.75):
                return
            self.released_valley = when, edge, time+.22
            solver = self.check_support_continuation(pose, time, edge, hold["profile"],
                                                      valley=False, summit="valley_release")
            if not solver:
                return
            profile = hold["profile"]
            self.hold = self.released_valley = None
            self.repaired_valley_edge = edge
            self.toe_walk = dict(profile=profile, x=pose[0], y=pose[1], deadline=time+8., valley=False,
                                 uphill=True, crest=True, solver=solver)
            self.toe_next_probe = time
            self.nav.event("valley_release_support_begin", time, pose, edge=list(edge),
                           grade_deg=grade, profile=list(profile), released_at_s=when)

        def review_wave_handoff(self, pose, time, edge, desired, active, grade):
            from heading_nav import ground_height

            hold, nav = self.hold, self.nav
            intake = bool(getattr(nav, "transition_valley_enabled", False))
            if intake and active and nav.surface == "up":
                self.intake_handoff_positions.append((time, float(pose[0]), edge))
            else:
                self.intake_handoff_positions.clear()
            if not active or not hold or self.toe_walk or nav.surface != "up" or not 6. <= grade < 8.75:
                return
            remaining = hold["target"]-pose[0]
            if not -.005 <= remaining <= .028 or (remaining > .012 and time < self.wave_handoff_review_at):
                return
            retained = hold["profile"]
            if retained[2] < 1.20:
                return
            x, y, z = map(float, self.ev.A.data.qpos[:3])
            near_crest = (args.review_crest_release or args.review_signed_wave_release
                          ) and hold["uphill"] and retained[0] >= .050
            correction = retained
            fallback = None
            if near_crest:
                under, near, crest, downhill = [
                    ground_height(x+offset, y, z+.35) for offset in (0., .10, .20, .45)
                ]
                if None in (under, near, crest, downhill):
                    return
                peak = max(near, crest)
                if args.review_signed_wave_release:
                    if intake:
                        since, start, start_edge = self.intake_handoff_positions[0]
                        if (start_edge != edge or time-since < .59 or pose[0]-start > .031
                                or not (.005 <= peak-under <= .026 and peak-downhill >= .020)):
                            return
                        nodes = getattr(nav, "ascent_release_nodes", {})
                        if not all(node in nodes for node in edge):
                            return
                        a, b = (np.asarray(nodes[node]) for node in edge)
                        dx, dy = b-a
                        normal = np.asarray((-dy, dx)) / np.hypot(dx, dy)
                        offset = float((np.asarray(pose[:2])-a) @ normal)
                        outward = max(0., float(np.sign(offset) * (self.ev.A.data.qvel[:2] @ normal)))
                        if abs(offset)+.12*outward < .056:
                            return
                        fallback = (.042, retained[1], retained[2], retained[3])
                    else:
                        if not (6. <= grade < 8.2 and .005 <= peak-under <= .013
                                and downhill < under-.026):
                            return
                        correction = (.042, retained[1], retained[2], retained[3])
                        fallback = retained
                elif peak-under < .007 or peak-downhill < .020:
                    return
                release = (.042, desired[1], 1., desired[3])
            else:
                if desired[0]-retained[0] < .015:
                    return
                if (args.review_signed_wave_release
                        and abs(self.ev.wrap(desired[3]-retained[3])) < .17):
                    return
                under, crest, downhill = [ground_height(x+offset, y, z+.35) for offset in (0., .30, .50)]
                if None in (under, crest, downhill) or crest-under < .020 or crest-downhill < .010:
                    return
                # The last assisted tick still uses the valley cadence.
                release = (.067, desired[1], 1.005, desired[3])
            self.wave_handoff_review_at = time+.10
            nav.event("wave_handoff_risk_check", time, pose, edge=list(edge), grade_deg=grade,
                      released_profile=list(release), retained_profile=list(retained))
            solver = self.check_support_continuation(
                pose, time, edge, release, valley=False, summit="wave_handoff",
                correction_profile=correction, fallback_profile=fallback, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.hold = None
            if intake:
                self.intake_crest_helped.add(edge)
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+10.,
                                 valley=False, uphill=True, crest=True, exit_advance=.30, solver=solver,
                                 wave_handoff=True)
            self.toe_next_probe = time
            nav.event("wave_handoff_support_begin", time, pose, edge=list(edge),
                      grade_deg=grade, released_profile=list(release), retained_profile=list(retained),
                      intake_stall=intake)

        def review_unheld_intake_crest(self, pose, time, edge, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            prior = self.previous_profile
            if (not active or self.hold or self.toe_walk or not prior or edge in self.intake_crest_helped
                    or not getattr(nav, "transition_valley_enabled", False)
                    or time < self.intake_crest_next or nav.surface != "up" or not 6. <= grade <= 8.75
                    or prior[0] < .050 or self.applied_cadence is None or self.applied_cadence < 1.18
                    or data.qvel[0] > .05 or abs(data.qvel[1]) < .20):
                return
            adopted = any(e["event"] == "ascent_handover_test" and e.get("selected")
                          and 0. <= time-e["time_s"] <= 8. and 0. <= pose[0]-e["pose"][0] <= .40
                          for e in nav.events[-20:])
            if adopted:
                return
            x, y, z = map(float, data.qpos[:3])
            under, front, crest, downslope = [
                ground_height(x+step, y, z+.35) for step in (0., .10, .20, .45)
            ]
            if (None in (under, front, crest, downslope)
                    or not .004 <= max(front, crest)-under <= .015 or downslope >= under-.020):
                return
            self.intake_crest_next = time+.10
            live = (*prior[:2], self.applied_cadence, prior[3])
            pace = (.042, prior[1], 1.24, prior[3])
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="wave_handoff",
                correction_profile=pace, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.intake_crest_helped.add(edge)
            self.toe_walk = dict(profile=pace, x=x, y=y, deadline=time+10., valley=False,
                                 uphill=True, crest=True, exit_advance=.30, solver=solver, wave_handoff=True)
            self.toe_next_probe = time
            nav.event("unheld_intake_crest_support_begin", time, pose, edge=list(edge), profile=list(pace))

        def review_intake_precrest_stall(self, pose, time, edge, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or self.hold or self.toe_walk or edge in self.intake_crest_helped
                    or not getattr(nav, "transition_valley_enabled", False)
                    or time < self.intake_crest_next or nav.surface != "up" or not 7.5 <= grade < 8.75
                    or data.qvel[0] > .025 or abs(data.qvel[1]) < .19):
                return
            recent = next((e for e in reversed(nav.events[-9:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge)), None)
            if (recent is None or not .08 <= time-recent["time_s"] <= .36
                    or recent["hold_s"] <= time-recent["time_s"]
                    or not .028 <= recent["speed_m_s"] <= .036 or recent["phase_rate"] < 1.18):
                return
            x, y, z = map(float, data.qpos[:3])
            under, near, crest, farther = [
                ground_height(x+step, y, z+.35) for step in (0., .10, .32, .45)
            ]
            if (None in (under, near, crest, farther) or not .010 <= near-under <= .018
                    or not .033 <= crest-under <= .048 or crest-farther < .007):
                return
            self.intake_crest_next = time+.10
            live = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            pace = (.042, 0., live[2], live[3])
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="wave_handoff",
                correction_profile=pace, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.intake_crest_helped.add(edge)
            self.toe_walk = dict(profile=pace, x=x, y=y, deadline=time+10., valley=False,
                                 uphill=True, crest=True, exit_advance=.30, solver=solver, wave_handoff=True)
            self.toe_next_probe = time
            nav.event("intake_precrest_support_begin", time, pose, edge=list(edge), profile=list(pace))

        def review_precrest_heading_reversal(self, pose, time, edge, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or self.toe_walk or self.hold or edge in self.intake_crest_helped
                    or not getattr(nav, "transition_valley_enabled", False) or nav.surface != "up"
                    or time < self.intake_crest_next or not 7.7 <= grade <= 8.75
                    or not .036 <= data.qvel[0] <= .067 or abs(data.qvel[1]) > .14
                    or abs(data.qvel[5]) < .45 or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            history = [e for e in nav.events[-13:] if e["event"] == "dual_friction_recovery"
                       and e.get("edge") == list(edge)]
            if len(history) < 2:
                return
            old, new = history[-2:]
            reversal = abs(self.ev.wrap(new["heading_rad"]-old["heading_rad"]))
            if (not .039 <= time-new["time_s"] <= .16 or new["hold_s"] < time-new["time_s"]
                    or not .028 <= new["speed_m_s"] <= .036 or new["phase_rate"] < 1.18
                    or old["speed_m_s"] < .053 or reversal < .145):
                return
            x, y, z = map(float, data.qpos[:3])
            under, near, summit, fall = [
                ground_height(x+d, y, z+.35) for d in (0., .10, .32, .58)
            ]
            if (None in (under, near, summit, fall) or not .012 <= near-under <= .017
                    or not .034 <= summit-under <= .050 or not .014 <= summit-fall <= .030):
                return
            self.intake_crest_next = time+.06
            live = new["speed_m_s"], 0., new["phase_rate"], new["heading_rad"]
            bridge = .042, 0., live[2], live[3]
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="precrest_heading_reversal",
                continuity_advance=.36, correction_profile=bridge, early_descent_limit=.12,
            )
            if not solver:
                return
            self.intake_crest_helped.add(edge)
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.36, solver=solver, wave_handoff=True)
            self.toe_next_probe = time
            nav.event("precrest_heading_reversal_support_begin", time, pose, edge=list(edge),
                      profile=list(bridge), heading_step_rad=float(reversal))

        def review_uphill_cadence_release(self, pose, time, edge, desired, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or self.toe_walk or self.hold or self.continuation
                    or edge in self.intake_crest_helped or time < self.intake_crest_next
                    or not 7.7 <= grade <= 9.0 or nav.surface != "up"
                    or not .048 <= desired[0] <= .056 or not 1.17 <= desired[2] <= 1.28
                    or not .042 <= data.qvel[0] <= .078 or not .08 <= abs(data.qvel[1]) <= .17
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            history = [e for e in nav.events[-10:] if e["event"] == "dual_friction_recovery"
                       and e.get("edge") == list(edge)]
            if len(history) < 2:
                return
            older, latest = history[-2:]
            remaining = latest["time_s"]+latest["hold_s"]-time
            turning = abs(self.ev.wrap(latest["heading_rad"]-older["heading_rad"]))
            if (not .045 <= remaining <= .11 or turning < .145
                    or not .048 <= latest["speed_m_s"] <= .056 or older["speed_m_s"] < .058):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, crest, decline = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .16, .32, .48)
            ]
            if (None in (rear, under, near, crest, decline) or not .015 <= under-rear <= .022
                    or not .020 <= near-under <= .028 or not .011 <= crest-near <= .021
                    or not .009 <= crest-decline <= .020):
                return
            self.intake_crest_next = time+.04
            release = latest["speed_m_s"], 0., .84, older["heading_rad"]
            bridge = latest["speed_m_s"], 0., latest["phase_rate"], latest["heading_rad"]
            solver = self.check_support_continuation(
                pose, time, edge, release, valley=False, summit="uphill_cadence_release",
                continuity_advance=.36, correction_profile=bridge, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.intake_crest_helped.add(edge)
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.36, solver=solver, ramp_lock=True,
                                 wave_handoff=True)
            self.toe_next_probe = time
            nav.event("uphill_cadence_release_begin", time, pose, edge=list(edge), profile=list(bridge),
                      seconds_until_expiry=remaining, preceding_heading_change_rad=turning)

        def review_uphill_stall_support(self, pose, time, edge, desired, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or self.toe_walk or self.hold or self.continuation
                    or edge in self.intake_crest_helped or time < self.intake_crest_next
                    or not 7.8 <= grade <= 9.0 or nav.surface != "up"
                    or not .048 <= desired[0] <= .056 or not 1.18 <= desired[2] <= 1.29
                    or not -.015 <= data.qvel[0] <= .024 or data.qvel[2] < .070
                    or not .05 <= abs(data.qvel[1]) <= .17 or abs(data.qvel[5]) < .38
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            history = [e for e in nav.events[-10:] if e["event"] == "dual_friction_recovery"
                       and e.get("edge") == list(edge)]
            if len(history) < 2:
                return
            old, recent = history[-2:]
            if (not .075 <= time-recent["time_s"] <= .19 or old["speed_m_s"]-recent["speed_m_s"] < .007
                    or abs(recent["heading_rad"]) > .045 or not .048 <= recent["speed_m_s"] <= .056):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, crest, decline = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .16, .32, .48)
            ]
            if (None in (rear, under, near, crest, decline) or not .015 <= under-rear <= .023
                    or not .020 <= near-under <= .028 or not .011 <= crest-near <= .021
                    or not .009 <= crest-decline <= .020):
                return
            self.intake_crest_next = time+.04
            bridge = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            solver = self.check_support_continuation(
                pose, time, edge, bridge, valley=False, summit="uphill_stall",
                continuity_advance=.36, correction_profile=bridge, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.intake_crest_helped.add(edge)
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.36, solver=solver, ramp_lock=True,
                                 wave_handoff=True)
            self.toe_next_probe = time
            nav.event("uphill_stall_support_begin", time, pose, edge=list(edge), profile=list(bridge),
                      forward_velocity_m_s=float(data.qvel[0]), vertical_velocity_m_s=float(data.qvel[2]))

        def review_long_crest_low_pace(self, pose, time, edge, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or self.toe_walk or self.hold or nav.surface != "up"
                    or not 8.75 <= grade <= 9.28 or time < self.long_crest_probe_at
                    or data.qvel[0] > .036 or abs(data.qvel[1]) < .155
                    or data.qvel[1]*data.qvel[3] > -.12
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            recent = next((e for e in reversed(nav.events[-9:])
                           if e["event"] == "dual_friction_recovery" and e.get("edge") == list(edge)), None)
            if (recent is None or not .039 <= time-recent["time_s"] <= .26
                    or recent["hold_s"] < time-recent["time_s"]
                    or not .028 <= recent["speed_m_s"] <= .036 or recent["phase_rate"] < 1.18):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, top, flat, beyond = [
                ground_height(x+d, y, z+.35) for d in (-.18, 0., .10, .32, .45, .58)
            ]
            if (None in (rear, under, near, top, flat, beyond) or not .012 <= near-under <= .020
                    or not .039 <= top-under <= .055 or not .010 <= under-rear <= .025
                    or max(top, flat, beyond)-min(top, flat, beyond) > .004):
                return
            self.long_crest_probe_at = time+.06
            live = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            bridge = .042, 0., live[2], live[3]
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="long_crest_low_pace",
                continuity_advance=.40, correction_profile=bridge, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.40, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("long_crest_low_pace_support_begin", time, pose, edge=list(edge), profile=list(bridge),
                      previous_speed_m_s=live[0], measured_lateral_m_s=float(data.qvel[1]))

        def review_low_crest_slip(self, pose, time, edge, desired, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or self.toe_walk or self.hold or nav.surface != "up"
                    or time < self.low_crest_probe_at or not 6.4 <= grade <= 7.4
                    or desired[0] < .059 or desired[2] > 1.10
                    or not -.01 <= data.qvel[0] <= .05 or abs(data.qvel[1]) < .29
                    or data.qvel[1]*data.qvel[3] > -.36
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            x, y, z = map(float, data.qpos[:3])
            under, rise, top, end, after = [
                ground_height(x+offset, y, z+.35) for offset in (0., .10, .20, .32, .45)
            ]
            if (None in (under, rise, top, end, after) or not .010 <= rise-under <= .014
                    or not .018 <= top-under <= .029 or abs(top-end) > .003
                    or not .008 <= end-after <= .022):
                return
            self.low_crest_probe_at = time+.08
            profile = .042, 0., 1.24, float(np.clip(desired[3], -.025, .025))
            solver = self.check_support_continuation(
                pose, time, edge, desired, valley=False, summit="low_crest_slip",
                continuity_advance=.33, correction_profile=profile, early_descent_limit=.03,
            )
            if not solver:
                return
            self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.33, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("low_crest_slip_support_begin", time, pose, edge=list(edge), profile=list(profile),
                      lateral_velocity_m_s=float(data.qvel[1]), prior_profile=list(desired))

        def review_wave_followup(self, pose, time, edge, desired, active, grade):
            from heading_nav import ground_height

            nav, hold = self.nav, self.hold
            if not active or self.toe_walk or nav.surface != "down" or not -9. <= grade <= -4.:
                return
            context = self.wave_release_context
            valley = (not hold and context and context[0] == edge and .019 <= time-context[1] <= .16
                      and edge not in self.independent_valley_used)
            toe = (hold and edge in self.intake_crest_helped and edge not in self.followup_toe_checked
                   and .035 <= hold["target"]-pose[0] <= .085 and hold["profile"][2] >= 1.18)
            if not (valley or toe):
                return
            x, y, z = map(float, self.ev.A.data.qpos[:3])
            under, near, trough, exit_level, rising = [
                ground_height(x+step, y, z+.35) for step in (0., .10, .29, .42, .56)
            ]
            if None in (under, near, trough, exit_level, rising):
                return
            if valley and not (under-near >= .012 and under-trough >= .029
                               and rising-trough >= .025 and rising-under >= -.015):
                return
            if toe and not (under-near >= .009 and under-trough >= .015
                             and abs(rising-exit_level) <= .003):
                return
            if valley:
                self.wave_release_context = None
                live = desired
                correction = (.04, 0., 1.24, desired[3])
                solver = self.check_support_continuation(
                    pose, time, edge, live, valley=False, summit="independent_valley",
                    correction_profile=correction, tilt_risk_advance=.21,
                )
            else:
                self.followup_toe_checked.add(edge)
                live = correction = hold["profile"]
                solver = self.check_support_continuation(
                    pose, time, edge, live, valley=False, summit="intake_toe",
                )
            if not solver:
                return
            self.hold = None
            if valley:
                self.independent_valley_used.add(edge)
            advance = .36 if valley else .30
            self.toe_walk = dict(profile=correction, x=x, y=y, deadline=time+11., valley=False,
                                 uphill=True, crest=True, exit_advance=advance, solver=solver)
            self.toe_next_probe = time
            nav.event("wave_followup_support_begin", time, pose, edge=list(edge),
                      valley_after_handoff=bool(valley), profile=list(correction))

        def review_wave_toe(self, pose, time, edge, active, grade):
            from heading_nav import ground_height

            nav, walk = self.nav, self.toe_walk
            if (not active or self.repaired_valley_edge != edge or not walk or walk.get("solver")
                    or nav.surface != "down" or not -9.25 <= grade <= -5.
                    or time < self.wave_toe_next):
                return
            x, y, z = map(float, self.ev.A.data.qpos[:3])
            under, near, toe, far = [
                ground_height(x+offset, y, z+.35) for offset in (0., .15, .38, .52)
            ]
            if None in (under, near, toe, far) or near-toe < .008 or abs(toe-far) > .004:
                return
            self.wave_toe_next = time+.14
            profile = walk["profile"]
            solver = self.check_support_continuation(pose, time, edge, profile, valley=False, summit="wave_toe")
            if not solver:
                return
            self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+8., valley=False,
                                 uphill=True, crest=True, exit_advance=.34, solver=solver)
            self.toe_next_probe = time
            nav.event("wave_toe_support_begin", time, pose, edge=list(edge), grade_deg=grade,
                      remaining_drop_m=float(under-toe), profile=list(profile))

        def review_wave_runout(self, pose, time, edge, profile, active):
            from heading_nav import ground_height

            nav = self.nav
            if not active or nav.surface != "down":
                return
            toe_event = next((event for event in reversed(nav.events[-24:])
                              if event["event"] == "wave_toe_pace"), None)
            if toe_event is None or not 0. <= pose[0]-toe_event["pose"][0] <= .65:
                return
            elapsed = time-toe_event["time_s"]
            late = (bool(self.wave_runout_helped) and edge not in self.wave_runout_helped
                    and self.previous_profile is not None and 1.519 <= elapsed <= 2.35
                    and time >= self.wave_runout_late_next)
            if not late and not .099 <= elapsed <= .121:
                return
            if self.toe_walk and (not late or self.toe_walk.get("solver") is not None):
                return
            attempt = edge, late
            if attempt in self.wave_runout_checked:
                return
            x, y, z = map(float, self.ev.A.data.qpos[:3])
            offsets = (0., .09, .23, .38) if late else (0., .15, .38, .52)
            under, near, toe, far = [ground_height(x+offset, y, z+.35) for offset in offsets]
            if None in (under, near, toe, far):
                return
            grade = np.degrees(np.arctan2(near-under, offsets[1]))
            minimum_drop = .016 if late else .025
            if not (-8.9 <= grade <= -7.75 and minimum_drop <= under-toe <= .070 and abs(toe-far) <= .004):
                return
            if late or (self.hold and self.previous_profile is not None):
                profile = self.previous_profile
            if not late and profile[0] < .038:
                return
            if late:
                self.wave_runout_late_next = time+.18
                nav.event("wave_runout_late_review", time, pose, edge=list(edge),
                          drop_m=float(under-toe), grade_deg=float(grade), profile=list(profile))
            else:
                self.wave_runout_checked.add(attempt)
            summit = "wave_runout_late" if late else "wave_runout"
            solver = self.check_support_continuation(pose, time, edge, profile, valley=False, summit=summit)
            if solver:
                self.wave_runout_checked.add(attempt)
                self.hold = None
                self.wave_runout_helped.add(edge)
                advance = .37 if late else .52
                self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+12., valley=False,
                                     uphill=True, crest=True, exit_advance=advance, solver=solver)
                self.toe_next_probe = time
                nav.event(f"{summit}_support_begin", time, pose, edge=list(edge),
                          preview_grade_deg=float(grade), profile=list(profile), planned_advance_m=advance)

        def review_pit_exit(self, pose, time, edge, profile, active):
            from heading_nav import ground_height

            nav = self.nav
            if not active or not nav.depression_plan_active or not nav.required_rough_current:
                self.pit_samples.clear()
                self.pit_cadence_samples.clear()
                return
            self.pit_samples.append((time, float(pose[0])))
            fallback = None
            if args.pit_directed_cadence:
                self.pit_cadence_samples.append((time, float(pose[0])))
                cadence_since, cadence_start_x = self.pit_cadence_samples[0]
                stalled = time-cadence_since >= 1.49 and pose[0]-cadence_start_x < .025
                if stalled and abs(profile[2]-1.24) > 1.e-6:
                    fallback = profile[:2] + (1.24, profile[3])
            since, start_x = self.pit_samples[0]
            if (time-since < args.pit_stall_window-.01 or pose[0]-start_x >= .012
                    or self.toe_walk or self.hold
                    or self.pulse is not None or time < self.pit_probe_at or edge in self.pit_repairs):
                return
            x, y, z = map(float, self.ev.A.data.qpos[:3])
            rear, under, ahead, further = [
                ground_height(x+offset, y, z+.35) for offset in (-.12, 0., .12, .24)
            ]
            if None in (rear, under, ahead, further):
                return
            if not (.006 <= ahead-under <= .026 and abs(ahead-further) <= .003 and ahead-rear >= .008):
                return
            self.pit_probe_at = time+.18
            solver = self.check_support_continuation(pose, time, edge, profile, valley=False, summit="pit_exit",
                                                     fallback_profile=fallback)
            if not solver:
                return
            profile = solver.selected_profile
            self.pit_repairs.add(edge)
            self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+8., valley=False,
                                 uphill=True, crest=True, solver=solver)
            self.toe_next_probe = time
            nav.event("pit_exit_support_begin", time, pose, edge=list(edge),
                      rise_m=float(ahead-under), rolling_advance_m=float(x-start_x), profile=list(profile))

        def review_shallow_rise(self, pose, time, edge, profile):
            from heading_nav import ground_height

            ev, nav = self.ev, self.nav
            vx, vy = map(float, ev.A.data.qvel[:2])
            if (time < max(self.moving_pit_probe_at, self.shallow_rise_probe_at) or self.applied_cadence is None or self.applied_cadence < 1.30
                    or profile[0] > .045
                    or vx >= -.015 or abs(vy) < .23):
                return False
            x, y, z = map(float, ev.A.data.qpos[:3])
            rear, floor, lip, flat = [
                ground_height(x+offset, y, z+.35) for offset in (-.15, 0., .10, .20)
            ]
            if (None in (rear, floor, lip, flat) or rear-floor < .006
                    or not .008 <= lip-floor <= .024 or not 0. <= flat-lip <= .006):
                return False
            self.shallow_rise_probe_at = time+.08
            last_heading = self.previous_profile[3]
            current = (*profile[:2], self.applied_cadence, last_heading)
            correction = profile[0], profile[1], 1.24, last_heading
            solver = self.check_support_continuation(
                pose, time, edge, current, valley=False, summit="shallow_rise", correction_profile=correction,
            )
            if solver:
                self.moving_pit_probe_at = time+.08
                self.pit_repairs.add(edge)
                self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+10.,
                                     valley=False, uphill=True, crest=True, exit_advance=.25, solver=solver)
                self.toe_next_probe = time
                nav.event("shallow_rise_support_begin", time, pose, edge=list(edge),
                          observed_cadence=self.applied_cadence, profile=list(solver.selected_profile))
            return solver is not None

        def review_initial_shallow_lip(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or not nav.depression_plan_active or not nav.required_rough_current
                    or self.toe_walk or self.hold or edge in self.pit_repairs
                    or time < self.initial_lip_next or self.applied_cadence is None
                    or not .96 <= self.applied_cadence <= 1.11 or desired[0] > .046
                    or not .112 <= data.qvel[0] <= .19 or abs(data.qvel[1]) > .13
                    or abs(data.qvel[5]) < .52 or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            risk = next((e for e in reversed(nav.events[-7:])
                         if e["event"] == "shallow_exit_risk_check"
                         and e.get("edge") == list(edge)), None)
            if (risk is None or not .42 <= time-risk["time_s"] <= .73
                    or any(e["event"] == "depression_exit_pace" and e["time_s"] > risk["time_s"]
                           for e in nav.events[-7:])):
                return
            x, y, z = map(float, data.qpos[:3])
            ground, under, bottom, rising, flat = [
                ground_height(x+d, y, z+.35) for d in (-.10, 0., .10, .20, .32)
            ]
            if (None in (ground, under, bottom, rising, flat) or not .005 <= ground-under <= .011
                    or not .012 <= ground-bottom <= .021 or not .006 <= rising-bottom <= .013
                    or abs(ground-flat) > .003):
                return
            self.initial_lip_next = time+.06
            upcoming = .032, 0., 1.05, float(np.clip(desired[3], -.08, .08))
            bridge = .04, 0., 1.24, float(np.clip(desired[3], -.06, .06))
            solver = self.check_support_continuation(
                pose, time, edge, upcoming, valley=False, summit="initial_shallow_lip",
                continuity_advance=.38, correction_profile=bridge, early_descent_limit=.07,
            )
            if not solver:
                return
            self.pit_repairs.add(edge)
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.38, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("initial_shallow_lip_support_begin", time, pose, edge=list(edge), profile=list(bridge),
                      measured_forward_m_s=float(data.qvel[0]), sensed_depth_m=float(ground-bottom))

        def review_pit_entry_momentum(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or not nav.depression_plan_active or not nav.required_rough_current
                    or self.toe_walk or self.hold or edge in self.pit_repairs
                    or time < self.initial_lip_next or self.applied_cadence is None
                    or not .86 <= self.applied_cadence <= 1.02 or desired[0] > .046
                    or not .165 <= data.qvel[0] <= .25 or abs(data.qvel[1]) < .15
                    or data.qvel[1]*data.qvel[3] > -.12 or abs(data.qvel[5]) < .67
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            cap = next((e for e in reversed(nav.events[-16:]) if e["event"] == "pit_exit_pace_cap_started"
                        and e.get("edge") == list(edge)), None)
            if (cap is None or not 1.95 <= time-cap["time_s"] <= 2.7
                    or not .14 <= pose[0]-cap["pose"][0] <= .23):
                return
            x, y, z = map(float, data.qpos[:3])
            ground, under, bottom, level = [ground_height(x+d, y, z+.35) for d in (-.10, 0., .10, .32)]
            if (None in (ground, under, bottom, level) or not .003 <= ground-under <= .011
                    or not .012 <= ground-bottom <= .022 or abs(ground-level) > .003):
                return
            self.initial_lip_next = time+.06
            upcoming = .04, 0., .88, float(np.clip(1.2*desired[3], -.17, .17))
            bridge = .04, 0., 1.24, float(np.clip(desired[3], -.06, .06))
            solver = self.check_support_continuation(
                pose, time, edge, upcoming, valley=False, summit="pit_entry_momentum",
                continuity_advance=.38, correction_profile=bridge, early_descent_limit=.07,
            )
            if not solver:
                return
            self.pit_repairs.add(edge)
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.38, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("pit_entry_momentum_support_begin", time, pose, edge=list(edge), profile=list(bridge),
                      forward_m_s=float(data.qvel[0]), lateral_m_s=float(data.qvel[1]))

        def review_shallow_lip_momentum(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            prior = self.previous_profile
            rate = self.applied_cadence
            if (not active or edge != self.toe_recovery_edge or not nav.required_rough_current
                    or self.toe_walk or self.hold or edge in self.pit_repairs or time < self.late_lip_next
                    or not prior or not .039 <= prior[0] <= .045 or abs(prior[3]) > .06
                    or rate is None or not 1.18 <= rate <= 1.29
                    or not .19 <= data.qvel[0] <= .29 or not .27 <= abs(data.qvel[1]) <= .41
                    or data.qvel[2] > -.18 or data.qvel[1]*data.qvel[3] > -.49
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, floor, lip, flat = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .10, .23, .31)
            ]
            if (None in (rear, under, floor, lip, flat) or abs(under-rear) > .003
                    or not .012 <= under-floor <= .021 or not .008 <= flat-lip <= .014
                    or abs(flat-under) > .003):
                return
            self.late_lip_next = time+.04
            applied = prior[:2] + (rate, prior[3])
            solver = self.check_support_continuation(
                pose, time, edge, applied, valley=False, summit="shallow_lip_momentum",
                correction_profile=applied, continuity_advance=.34,
            )
            if not solver:
                return
            self.pit_repairs.add(edge)
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13.,
                                 valley=False, uphill=True, crest=True, exit_advance=.34,
                                 solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("shallow_lip_momentum_begin", time, pose, edge=list(edge), profile=list(applied),
                      depth_m=float(under-floor))

        def review_late_shallow_lip(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or self.toe_walk or self.hold or edge in self.pit_repairs
                    or time < self.late_lip_next or self.previous_profile is None
                    or desired[0] > .048 or data.qvel[0] > -.025 or abs(data.qvel[1]) < .31):
                return
            onset = next((event for event in reversed(nav.events[-12:])
                          if event["event"] == "depression_exit_pace"), None)
            if (onset is None or not .75 <= time-onset["time_s"] <= 3.
                    or not .075 <= pose[0]-onset["pose"][0] <= .24):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, floor, lip, next_ground = [
                ground_height(x+step, y, z+.35) for step in (-.20, 0., .10, .24)
            ]
            if (None in (rear, floor, lip, next_ground) or rear-floor < .008
                    or not .010 <= lip-floor <= .025 or abs(next_ground-lip) > .003):
                return
            self.late_lip_next = time+.10
            prior = self.previous_profile
            live = prior if self.applied_cadence is None else (*prior[:2], self.applied_cadence, prior[3])
            paced = min(live[0], .04), 0., 1.24, live[3]
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="late_shallow_lip",
                continuity_advance=.30, correction_profile=paced,
            )
            if not solver:
                return
            self.pit_repairs.add(edge)
            self.toe_walk = dict(profile=paced, x=x, y=y, deadline=time+11., valley=False,
                                 uphill=True, crest=True, exit_advance=.30, solver=solver)
            self.toe_next_probe = time
            nav.event("late_shallow_lip_support_begin", time, pose, edge=list(edge),
                      observed_cadence=self.applied_cadence, profile=list(paced),
                      rise_m=float(lip-floor))

        def review_moving_pit(self, pose, time, edge, profile, active):
            from heading_nav import ground_height

            nav = self.nav
            if not active:
                return
            x, y, z = map(float, self.ev.A.data.qpos[:3])
            shallow_exit = False
            if args.require_pit_runout:
                # The mandatory pit is recognized after leaving the slope.
                # Keep the measured descent on this connector beforehand.
                if nav.surface == "down":
                    before, after = [ground_height(x+offset, y, z+.35) for offset in (-.12, .12)]
                    if before is not None and after is not None and before-after >= .033:
                        self.pit_runout = edge, x
                followed_descent = (self.pit_runout is not None and self.pit_runout[0] == edge
                                     and .35 <= x-self.pit_runout[1] <= 1.8)
                shallow_exit = args.review_shallow_exit and not followed_descent
                if not followed_descent and not shallow_exit:
                    return
            if (not nav.required_rough_current or not nav.depression_plan_active
                    or self.toe_walk or self.hold or self.pulse is not None or edge in self.pit_repairs):
                return
            if (shallow_exit and args.review_shallow_rise and self.previous_profile is not None
                    and self.review_shallow_rise(pose, time, edge, profile)):
                return
            lateral_speed = abs(float(self.ev.A.data.qvel[1]))
            if shallow_exit:
                if (profile[0] > .035 or self.applied_cadence is None
                        or self.applied_cadence < 1.20 or lateral_speed < .18):
                    return
                profile = profile[:2] + (self.applied_cadence, profile[3])
            elif args.review_pit_lateral_slip:
                # The ordinary foothold planner can recover a transient slip.
                # Intervene when high lateral speed coincides with fast steps.
                if (self.applied_cadence is None or self.applied_cadence-profile[2] < .30
                        or lateral_speed < .25):
                    return
            if time < self.moving_pit_probe_at and not (args.review_pit_lateral_slip and lateral_speed >= .30):
                return
            rear, under, near, toe, flat = [
                ground_height(x + offset, y, z+.35) for offset in (-.12, 0., .10, .32, .42)
            ]
            if None in (rear, under, near, toe, flat):
                return
            if (abs(rear-under) > .003 or not .012 <= under-near <= .026
                    or max(abs(under-toe), abs(under-flat)) > .004):
                return
            self.moving_pit_probe_at = time+.10
            summit = "shallow_exit" if shallow_exit else "moving_pit"
            if args.review_pit_lateral_slip or shallow_exit:
                nav.event(f"{summit}_risk_check", time, pose, edge=list(edge),
                          lateral_speed_m_s=lateral_speed, applied_cadence=self.applied_cadence,
                          profile=list(profile))
            correction = None
            fallback = profile[:2] + (1.24, profile[3]) if args.require_pit_runout and profile[2] != 1.24 else None
            if shallow_exit:
                correction = (min(profile[0], .032), profile[1], 1.24, profile[3])
                fallback = None
                if not args.shallow_retain_heading:
                    nodes = getattr(nav, "ascent_release_nodes", {})
                    if all(node in nodes for node in edge):
                        delta = np.asarray(nodes[edge[1]])-np.asarray(nodes[edge[0]])
                        fallback = (*correction[:3], float(np.arctan2(delta[1], delta[0])))
            solver = self.check_support_continuation(
                pose, time, edge, profile, valley=False, summit=summit,
                tilt_risk_advance=.15 if shallow_exit else .135,
                correction_profile=correction, fallback_profile=fallback,
            )
            if not solver:
                return
            self.pit_repairs.add(edge)
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+10.,
                                 valley=False, uphill=True, crest=True,
                                 exit_advance=.35 if shallow_exit else .30, solver=solver)
            self.toe_next_probe = time
            nav.event(f"{summit}_support_begin", time, pose, edge=list(edge),
                      sensed_depth_m=float(under-near), profile=list(solver.selected_profile))

        def review_rough_exit_momentum(self, pose, time, edge, profile, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            lateral = float(data.qvel[1])
            if (not active or self.toe_walk or self.hold or edge in self.pit_repairs
                    or time < self.rough_exit_probe_at
                    or not .050 <= profile[0] <= .060 or not .95 <= profile[2] <= 1.10
                    or not .16 <= abs(lateral) <= .25 or not .06 <= data.qvel[0] <= .13
                    or abs(self.ev.wrap(pose[2])) < .105 or lateral*np.sin(pose[2]) <= 0.
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            approach = next((e for e in reversed(nav.events[-12:])
                             if e["event"] == "terminal_depression_plan"), None)
            if approach is None or not .50 <= time-approach["time_s"] <= 4.50:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, toe, flat = [
                ground_height(x+d, y, z+.35) for d in (-.10, 0., .10, .20, .32)
            ]
            if (None in (rear, under, near, toe, flat) or not .004 <= rear-under <= .009
                    or not .006 <= under-near <= .013 or not .005 <= toe-near <= .012
                    or abs(rear-flat) > .004):
                return
            self.rough_exit_probe_at = time+.04
            # At the floor entry the body is still moving sideways. Keep a forward
            # gait over the lip with a small heading bias opposite the drift.
            bridge = .038, 0., 1.24, -float(np.copysign(.04, lateral))
            solver = self.check_support_continuation(
                pose, time, edge, profile, valley=False, summit="rough_exit_momentum",
                correction_profile=bridge, continuity_advance=.32, tilt_risk_advance=.12,
            )
            if not solver:
                return
            self.pit_repairs.add(edge)
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.32, solver=solver,
                                 ramp_lock=True)
            self.toe_next_probe = time
            nav.event("rough_exit_momentum_begin", time, pose, edge=list(edge), profile=list(bridge),
                      lateral_velocity_m_s=lateral, sensed_depth_m=float(rear-near))

        def review_optional_pit(self, pose, time, edge, profile, active):
            from heading_nav import ground_height
            from run_observed_route_cost import family

            nav, ev = self.nav, self.ev
            if (not active or self.toe_walk or self.hold or self.pulse is not None
                    or edge in self.optional_pit_checked or edge in nav.rough_edges
                    or edge not in nav.shallow_route_commitments):
                return False
            x, y, z = map(float, ev.A.data.qpos[:3])
            offsets = (-.24, -.12, 0., .15, .24, .33, .42, .54, .65)
            heights = [ground_height(x+offset, y, z+.35) for offset in offsets]
            if None in heights:
                return False
            shoulder = heights[2]
            depth = shoulder-min(heights[4:8])
            if (not .014 <= depth <= .017 or max(abs(h-shoulder) for h in heights[:4]) > .003
                    or abs(heights[-1]-shoulder) > .003):
                return False

            nav.rough_edges.add(edge)
            try:
                alternative, _ = nav.ranked_path(edge[0])
            finally:
                nav.rough_edges.remove(edge)
            first_lane = next((lane for pair in zip(alternative, alternative[1:]) if (lane := family(pair))), None)
            if first_lane is None or nav.trip_evidence.penalty(first_lane) >= 18.:
                return False

            self.optional_pit_checked.add(edge)
            forecaster, worlds, state, actor = self.continuation_state()
            settings = dict(horizon_s=12., advance_m=.65, max_tilt_deg=45., max_lateral_m=.14)
            args = state, actor.phase, actor.actions.copy(), profile
            forecasts = [forecaster.rollout(*args, ratio, corrective=False, **settings) for ratio in worlds]
            severe = sum(row["failed"] or row["peak_deg"] > 45. or row["max_lateral_m"] > .14
                         for row in forecasts)
            nav.event("optional_pit_stability_forecast", time, pose, edge=list(edge), profile=list(profile),
                      severe=severe, estimates=forecasts)
            if severe < len(forecasts):
                return False
            nav.rough_edges.add(edge)
            nav.required_rough_edges.discard(edge)
            nav.shallow_route_commitments.discard(edge)
            nav.start_retreat(*edge)
            nav.event("depression_connector_bypassed", time, pose, edge=list(edge), alternative=alternative,
                      sensed_depth_m=float(depth), reason="three_friction_instability")
            return True

        def review_early_descent_handoff(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or nav.surface != "down" or self.toe_walk
                    or (edge, "down") in self.stable_ramp_checks or time < self.descent_handoff_next
                    or data.qvel[0] < .15 or abs(data.qvel[1]) < .10 or data.qvel[4] < 1.15):
                return
            recent = next((event for event in reversed(nav.events[-8:])
                           if event["event"] == "dual_friction_recovery"
                           and event.get("edge") == list(edge)), None)
            if (recent is None or not .38 <= time-recent["time_s"] <= .74
                    or not .028 <= recent["speed_m_s"] <= .035 or not 1. <= recent["phase_rate"] <= 1.10
                    or data.qvel[1]*recent["heading_rad"] > -.012
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            x, y, z = map(float, data.qpos[:3])
            before, beneath, nearby, level, beyond = [
                ground_height(x+offset, y, z+.35) for offset in (-.14, 0., .10, .50, .62)
            ]
            if (None in (before, beneath, nearby, level, beyond)
                    or not .014 <= beneath-nearby <= .017
                    or not .045 <= beneath-level <= .065 or abs(level-beyond) > .003
                    or not .003 <= before-beneath <= .015):
                return
            self.descent_handoff_next = time+.06
            live = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            profile = live[0], 0., 1.24, float(np.clip(live[3], -.05, .05))
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="early_descent_handoff",
                continuity_advance=.50, correction_profile=profile, early_descent_limit=.12,
            )
            if not solver:
                return
            self.stable_ramp_checks.add((edge, "down"))
            self.hold = None
            self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.50, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("early_descent_handoff_begin", time, pose, edge=list(edge), profile=list(profile),
                      toward_flat_drop_m=float(beneath-level), forward_m_s=float(data.qvel[0]))

        def review_steep_descent_roll(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or nav.surface != "down" or self.toe_walk or (edge, "down") in self.stable_ramp_checks
                    or time < self.steep_descent_roll_next or not .06 <= data.qvel[0] <= .15
                    or abs(data.qvel[1]) < .19 or data.qvel[1]*data.qvel[3] > -.21
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            recent = next((e for e in reversed(nav.events[-8:])
                           if e["event"] == "dual_friction_recovery" and e.get("edge") == list(edge)), None)
            if (recent is None or not .20 <= time-recent["time_s"] <= .50
                    or not .028 <= recent["speed_m_s"] <= .035 or not .98 <= recent["phase_rate"] <= 1.10
                    or data.qvel[1]*recent["heading_rad"] > -.014):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, flat, beyond = [
                ground_height(x+d, y, z+.35) for d in (-.14, 0., .10, .50, .62)
            ]
            if (None in (rear, under, near, flat, beyond) or not .0170 <= under-near <= .0195
                    or not .049 <= under-flat <= .067 or abs(flat-beyond) > .003
                    or not 0. <= rear-under <= .012):
                return
            self.steep_descent_roll_next = time+.06
            live = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            bridge = .034, 0., 1.24, 0.
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="steep_descent_roll",
                continuity_advance=.52, correction_profile=bridge, early_descent_limit=.17,
            )
            if not solver:
                return
            self.stable_ramp_checks.add((edge, "down"))
            self.hold = None
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.52, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("steep_descent_roll_support_begin", time, pose, edge=list(edge), profile=list(bridge),
                      lateral_velocity_m_s=float(data.qvel[1]), sensed_drop_m=float(under-flat))

        def review_descent_heading_margin(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            sideways = float(data.qvel[1])
            if (not active or nav.surface != "down" or self.toe_walk
                    or edge in self.descent_contact_bridged or time < self.descent_contact_review_at
                    or not .036 <= desired[0] <= .046 or not 1.19 <= desired[2] <= 1.29
                    or not .095 <= data.qvel[0] <= .15 or not .19 <= abs(sideways) <= .27
                    or sideways*desired[3] > -.026 or sideways*data.qvel[3] > -.19
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            recent = next((e for e in reversed(nav.events[-9:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge)), None)
            if recent is None or not .43 <= time-recent["time_s"] <= .64:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, toe, far, flat = [
                ground_height(x+d, y, z+.35) for d in (-.14, 0., .10, .32, .45, .55)
            ]
            if (None in (rear, under, near, toe, far, flat) or not .002 <= rear-under <= .009
                    or not .014 <= under-near <= .018 or not .052 <= under-flat <= .063
                    or not .006 <= toe-flat <= .014 or abs(far-flat) > .003):
                return
            self.descent_contact_review_at = time+.04
            bridge = .034, 0., 1.24, 0.
            solver = self.check_support_continuation(
                pose, time, edge, desired, valley=False, summit="descent_heading_margin",
                correction_profile=bridge, fallback_profile=(.034, 0., 1.05, 0.),
                continuity_advance=.40, early_descent_limit=.15,
            )
            if not solver:
                return
            self.descent_contact_bridged.add(edge)
            self.hold = None
            selected = solver.selected_profile
            self.toe_walk = dict(profile=selected, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.40, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("descent_heading_margin_begin", time, pose, edge=list(edge),
                      profile=list(selected), previous_profile=list(desired))

        def review_toe_rate_handoff(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            rate = self.applied_cadence
            if (not active or edge != self.toe_recovery_edge or self.toe_walk
                    or edge in self.descent_contact_bridged or time < self.descent_contact_review_at
                    or rate is None or not .85 <= rate <= .92 or not .10 <= data.qvel[0] <= .14
                    or not .036 <= abs(data.qvel[1]) <= .082 or abs(data.qvel[3]) > .40
                    or sum(map(bool,self.ev.A.contacts())) != 1):
                return
            toe = next((e for e in reversed(nav.events[-9:]) if e["event"] == "wave_toe_pace"), None)
            if toe is None or not -.001 <= time-toe["time_s"] <= .06:
                return
            recent = next((e for e in reversed(nav.events[-12:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge) and .037 <= e["speed_m_s"] <= .043
                           and .85 <= e["phase_rate"] <= .92 and .53 <= time-e["time_s"] <= .72), None)
            if recent is None:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, toe, flat = [
                ground_height(x+d,y,z+.35) for d in (-.16,0.,.10,.31,.48)
            ]
            if (None in (rear, under, near, toe, flat) or not .005 <= rear-under <= .010
                    or not .013 <= under-near <= .018 or not .050 <= under-flat <= .059
                    or not .005 <= toe-flat <= .011):
                return
            self.descent_contact_review_at = time+.04
            applied = (recent["speed_m_s"],0.,rate,recent["heading_rad"])
            solver = self.check_support_continuation(
                pose, time, edge, applied, valley=False, summit="toe_rate_handoff",
                correction_profile=(.034,0.,1.24,0.), fallback_profile=applied,
                continuity_advance=.34,
            )
            if not solver:
                return
            self.descent_contact_bridged.add(edge)
            self.hold = None
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13.,
                                 valley=False, uphill=True, crest=True, exit_advance=.34,
                                 solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("toe_rate_handoff_begin", time, pose, edge=list(edge),
                      profile=list(solver.selected_profile), previous=list(applied))

        def review_angled_toe_release(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            prior, rate = self.previous_profile, self.applied_cadence
            if (not active or edge != self.toe_recovery_edge or self.toe_walk
                    or edge in self.descent_contact_bridged or time < self.descent_contact_review_at
                    or not prior or not .043 <= prior[0] <= .049 or not .145 <= abs(prior[3]) <= .20
                    or rate is None or not 1.19 <= rate <= 1.29
                    or not .04 <= data.qvel[0] <= .082 or not .04 <= abs(data.qvel[1]) <= .084
                    or data.qvel[1]*prior[3] > -.007 or abs(data.qvel[5]) < .66
                    or sum(map(bool,self.ev.A.contacts())) != 1):
                return
            recent = next((e for e in reversed(nav.events[-12:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge)), None)
            if recent is None or not .06 <= time-recent["time_s"] <= .15:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, lip, flat = [
                ground_height(x+d,y,z+.35) for d in (-.16,0.,.10,.23,.48)
            ]
            if (None in (rear, under, near, lip, flat) or not .020 <= rear-under <= .027
                    or not .012 <= under-near <= .017 or not .025 <= under-flat <= .033
                    or abs(lip-flat) > .004):
                return
            self.descent_contact_review_at = time+.04
            solver = self.check_support_continuation(
                pose, time, edge, (.034,0.,1.,0.), valley=False, summit="angled_toe_release",
                correction_profile=(.034,0.,1.05,0.), fallback_profile=prior[:2]+(rate,prior[3]),
                continuity_advance=.34,
            )
            if not solver:
                return
            self.descent_contact_bridged.add(edge)
            self.hold = None
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13.,
                                 valley=False, uphill=True, crest=True, exit_advance=.34,
                                 solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("angled_toe_release_begin", time, pose, edge=list(edge),
                      profile=list(solver.selected_profile), previous=list(prior))

        def review_descent_contact_bridge(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or nav.surface != "down" or edge in self.descent_contact_bridged
                    or time < self.descent_contact_review_at):
                return
            contact = sum(map(bool, self.ev.A.contacts()))
            profile = desired
            walk = self.toe_walk
            previous = walk["profile"] if walk else self.previous_profile
            planted_toe = (
                contact == 2 and previous and .030 <= previous[0] <= .040 and abs(previous[3]) <= .075
                and self.applied_cadence is not None and .85 <= self.applied_cadence <= .92
                and .115 <= data.qvel[0] <= .18 and abs(data.qvel[1]) >= .27
                and data.qvel[2] <= -.15 and data.qvel[1]*data.qvel[3] <= -.36
                and abs(data.qvel[5]) >= .80
            )
            if walk and walk.get("solver") and not planted_toe:
                return
            hold = self.hold
            rate = self.applied_cadence
            loaded_toe = (
                contact == 1 and hold is not None and not hold["uphill"]
                and .042 <= hold["profile"][0] <= .051 and abs(hold["profile"][3]) <= .065
                and rate is not None and 1.18 <= rate <= 1.30
                and .095 <= data.qvel[0] <= .16 and abs(data.qvel[1]) >= .32
                and data.qvel[2] <= -.080 and data.qvel[1]*data.qvel[3] <= -.50
                and abs(data.qvel[5]) >= 1.05
            )
            if planted_toe:
                profile = previous[:2] + (self.applied_cadence, previous[3])
            elif loaded_toe:
                prior = hold["profile"]
                profile = prior[:2] + (rate, prior[3])
            elif contact == 2:
                if (not .026 <= desired[0] <= .037 or not .84 <= desired[2] <= .94
                        or not .150 <= data.qvel[0] <= .225 or not .10 <= abs(data.qvel[1]) <= .19
                        or data.qvel[4] < 1.20):
                    return
                toe = next((e for e in reversed(nav.events[-11:]) if e["event"] == "wave_toe_pace"), None)
                if toe is None or not .13 <= time-toe["time_s"] <= .24:
                    return
            elif contact == 1:
                # The navigator request can differ from the gait profile still active
                # at the feet. Compare against the last executed profile here.
                profile = self.previous_profile
                if (not profile or self.applied_cadence is None
                        or not .034 <= profile[0] <= .038 or not 1.00 <= self.applied_cadence <= 1.10
                        or not .055 <= data.qvel[0] <= .10 or not .05 <= abs(data.qvel[1]) <= .11
                        or abs(profile[3]) > .035
                        or abs(self.ev.wrap(desired[3]-profile[3])) < .105):
                    return
                profile = profile[:2] + (self.applied_cadence, profile[3])
            else:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, lip, flat = [
                ground_height(x+d, y, z+.35) for d in (-.14, 0., .10, .32, .45)
            ]
            if None in (rear, under, near, lip, flat) or not .011 <= under-near <= .018:
                return
            if planted_toe:
                if (not .018 <= under-flat <= .030 or not .018 <= rear-under <= .028
                        or abs(lip-flat) > .003):
                    return
                stage = "planted_descent_contact"
            elif contact == 2:
                if not .045 <= under-flat <= .058 or not .006 <= rear-under <= .015:
                    return
                stage = "descent_contact_entry"
            else:
                if (not .019 <= under-flat <= .029 or abs(lip-flat) > .003
                        or not .017 <= rear-under <= .025):
                    return
                stage = "loaded_descent_contact" if loaded_toe else "descent_contact_toe"
            self.descent_contact_review_at = time + (.02 if loaded_toe or planted_toe else .04)
            advance = .32 if loaded_toe or planted_toe else .35
            if planted_toe:
                bridge, risk = (.034, 0., 1.05, 0.), .13
            elif loaded_toe:
                bridge, risk = (.040, 0., 1.24, 0.), .105
            else:
                bridge, risk = (.034, 0., 1.24, 0.), .105
            solver = self.check_support_continuation(
                pose, time, edge, profile, valley=False, summit=stage,
                correction_profile=bridge, continuity_advance=advance, early_descent_limit=risk,
            )
            if not solver:
                return
            self.descent_contact_bridged.add(edge)
            self.hold = None
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+11., valley=False,
                                 uphill=True, crest=True, exit_advance=advance, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event(f"{stage}_begin", time, pose, edge=list(edge), profile=list(bridge),
                      previous_profile=list(profile), requested_profile=list(desired), contact_count=contact)

        def review_straight_descent_runout(self, pose, time, edge, cmd):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (len(edge) != 2 or nav.return_to is not None or cmd.vx <= .018
                    or abs(cmd.yaw_rate) >= .005 or edge in self.slope_runout_completed
                    or (self.toe_walk is not None and self.toe_walk.get("solver"))
                    or time + 1.e-8 < self.slope_runout_probe_at or not .085 <= data.qvel[0] <= .15
                    or abs(data.qvel[1]) > .10 or abs(data.qvel[3]) < .72
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            toe = next((e for e in reversed(nav.events[-13:]) if e["event"] == "wave_toe_pace"), None)
            recent = next((e for e in reversed(nav.events[-8:])
                           if e["event"] == "dual_friction_recovery" and e.get("edge") == list(edge)), None)
            if (toe is None or not 1.15 <= time-toe["time_s"] <= 2.10
                    or recent is None or not .10 <= time-recent["time_s"] <= .34
                    or not .028 <= recent["speed_m_s"] <= .035 or not .98 <= recent["phase_rate"] <= 1.11
                    or abs(recent["heading_rad"]) < .08):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, toe_ground, flat = [
                ground_height(x+d, y, z+.35) for d in (-.14, 0., .10, .32, .45)
            ]
            if (None in (rear, under, near, toe_ground, flat) or not .011 <= under-near <= .018
                    or not .023 <= under-flat <= .042 or not .015 <= rear-under <= .030
                    or abs(toe_ground-flat) > .004):
                return
            # Use local grade and contact. The navigation tag can already say
            # flat while the feet and torso have not cleared the ramp.
            # A single support foot can switch in two ticks. Recheck on the next tick.
            self.slope_runout_probe_at = time+.02
            diagnostic = args.out / "descent_runout_probes.jsonl"
            import json
            with diagnostic.open("a", encoding="utf-8") as file:
                file.write(json.dumps(dict(time_s=time, edge=edge, surface=nav.surface,
                                           requested_vx=cmd.vx, requested_yaw=cmd.yaw_rate,
                                           contact_count=sum(map(bool, self.ev.A.contacts())),
                                           unverified_toe_walk=self.toe_walk is not None,
                                           measured_heights=[rear, under, near, toe_ground, flat])) + "\n")
            live = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            bridge = .034, 0., 1.24, 0.
            solver = self.check_support_continuation(
                pose, time, edge, live, valley=False, summit="straight_descent_runout",
                continuity_advance=.41, correction_profile=bridge, early_descent_limit=.13,
            )
            if not solver:
                return
            self.stable_ramp_checks.add((edge, "down"))
            self.slope_runout_completed.add(edge)
            self.hold = None
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.41, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("straight_descent_runout_begin", time, pose, edge=list(edge), profile=list(bridge),
                      expected_drop_m=float(under-flat), rolled_speed_rad_s=float(data.qvel[3]))

        def review_steep_descent(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav = self.nav
            if not active or nav.surface != "down" or self.toe_walk or edge in self.steep_toe_reviews:
                return
            onset = next((event["time_s"] for event in reversed(nav.events[-5:])
                          if event["event"] == "wave_toe_pace"), None)
            if onset is None or not .059 <= time-onset <= .141:
                return
            x, y, z = map(float, self.ev.A.data.qpos[:3])
            here, ahead = (ground_height(x+offset, y, z+.35) for offset in (0., .12))
            if None in (here, ahead) or not -10.8 <= np.degrees(np.arctan2(ahead-here, .12)) <= -9.25:
                return
            self.steep_toe_reviews.add(edge)
            profile = (.034, 0., 1.05, 0.)
            solver = self.check_support_continuation(pose, time, edge, profile, valley=False,
                                                      summit="steep_descent")
            if not solver:
                return
            self.hold = None
            self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+9., valley=False,
                                 uphill=True, crest=True, exit_advance=.30, solver=solver, keep_forward_brake=True)
            self.toe_next_probe = time
            nav.event("steep_descent_support_begin", time, pose, edge=list(edge), profile=list(profile),
                      toe_detected_at_s=onset)

        def review_steep_ramp_entry(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            current = self.previous_profile
            data = self.ev.A.data
            if (not active or not current or self.toe_walk or self.hold or self.pulse is not None
                    or time < self.steep_entry_next or self.nav.surface not in ("flat", "rough", "up")
                    or current[0] < .058 or current[2] < 1.12
                    or abs(float(data.qvel[1])) < .30):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, rise0, rise1, end, beyond = [
                ground_height(x+offset, y, z+.35) for offset in (-.20, 0., .10, .18, .33, .48, .54)
            ]
            if None in (rear, under, near, rise0, rise1, end, beyond):
                return
            if not (abs(rear-under) <= .002 and .001 <= near-under <= .008
                    and .024 <= rise1-rise0 <= .030 and .049 <= beyond-under <= .067
                    and abs(end-beyond) <= .003):
                return
            self.steep_entry_next = time+.10
            profile = (min(desired[0], current[0]), *current[1:])
            solver = self.check_support_continuation(
                pose, time, edge, profile, valley=False, summit="steep_entry", tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+11., valley=False,
                                 uphill=True, crest=True, exit_advance=.38, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            self.nav.event("steep_entry_support_begin", time, pose, edge=list(edge), profile=list(profile),
                           lateral_speed_m_s=float(data.qvel[1]))

        def review_climb_crest_handoff(self, pose, time, edge, desired, active, climb_before):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if climb_before and not self.continuation and climb_before["edge"] == edge:
                reached = next((e for e in reversed(nav.events[-5:])
                                if e["event"] == "climb_continuation_end"
                                and e.get("edge") == list(edge) and e["time_s"] == round(time, 3)
                                and e["reached"] and e["upright"] and e["in_lane"]), None)
                if reached:
                    self.climb_release = edge, time, climb_before["parameters"]
            if not self.climb_release:
                return
            release_edge, released_at, retained = self.climb_release
            elapsed = time-released_at
            if elapsed > .14 or edge != release_edge:
                self.climb_release = None
                return
            if (not active or self.toe_walk or elapsed < .059 or abs(data.qvel[1]) < .24
                    or data.qvel[0] > .065 or abs(data.qvel[3]) < 1.
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            x, y, z = map(float, data.qpos[:3])
            before, beneath, nearby, level = [
                ground_height(x+offset, y, z+.35) for offset in (-.14, 0., .10, .30)
            ]
            if (None in (before, beneath, nearby, level) or not .016 <= beneath-before <= .033
                    or abs(beneath-nearby) > .007 or abs(nearby-level) > .003):
                return
            self.climb_release = None
            profile = retained
            lane_error = None
            nodes = getattr(nav, "ascent_release_nodes", {})
            if all(node in nodes for node in edge):
                start, end = (np.asarray(nodes[node]) for node in edge)
                delta = end-start
                length = np.linalg.norm(delta)
                if length > 1.e-6:
                    normal = np.array([-delta[1], delta[0]]) / length
                    lane_error = float((np.array([x, y])-start) @ normal)
                    if abs(lane_error) >= .015:
                        nominal_heading = np.arctan2(delta[1], delta[0])
                        heading = nominal_heading + np.clip(-3.*lane_error, -.05, .05)
                        profile = min(retained[0], .052), 0., 1.24, float(heading)
            solver = self.check_support_continuation(
                pose, time, edge, desired, valley=False, summit="climb_crest_handoff",
                correction_profile=profile, early_descent_limit=.12,
            )
            if not solver:
                return
            self.hold = None
            self.toe_walk = dict(profile=profile, x=x, y=y, deadline=time+11., valley=False,
                                 uphill=True, crest=True, exit_advance=.29, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("climb_crest_handoff_begin", time, pose, edge=list(edge), profile=list(profile),
                      lateral_velocity_m_s=float(data.qvel[1]), release_time_s=released_at, lane_error_m=lane_error)

        def review_steep_intake_bridge(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or self.toe_walk or self.hold or self.continuation
                    or edge in self.steep_intake_bridged or time < self.steep_intake_probe_at
                    or not .058 <= desired[0] <= .068 or not 1.18 <= desired[2] <= 1.34
                    or not .04 <= data.qvel[0] <= .095 or not .085 <= abs(data.qvel[1]) <= .18
                    or abs(data.qvel[5]) < .68 or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            recent = next((e for e in reversed(nav.events[-12:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge) and e["speed_m_s"] >= .058), None)
            if recent is None or not .46 <= time-recent["time_s"] <= .63:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, top, flat = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .16, .32, .48)
            ]
            if (None in (rear, under, near, top, flat) or not .011 <= under-rear <= .022
                    or not .026 <= near-under <= .032 or not .014 <= top-near <= .022
                    or abs(top-flat) > .004):
                return
            self.steep_intake_probe_at = time+.06
            bridge = .057, 0., 1.32, 0.
            solver = self.check_support_continuation(
                pose, time, edge, desired, valley=False, summit="steep_intake_bridge",
                correction_profile=bridge, continuity_advance=.34, tilt_risk_advance=.12,
            )
            if not solver:
                return
            self.steep_intake_bridged.add(edge)
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.34, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("steep_intake_bridge_begin", time, pose, edge=list(edge), profile=list(bridge),
                      velocity_m_s=float(data.qvel[0]), lateral_velocity_m_s=float(data.qvel[1]))

        def review_steep_crest_support(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            prior, rate = self.previous_profile, self.applied_cadence
            if (not active or edge != self.toe_recovery_edge or self.toe_walk or self.hold
                    or self.continuation or edge in self.steep_intake_bridged
                    or time < self.steep_intake_probe_at or not prior or not .063 <= prior[0] <= .071
                    or rate is None or not 1.02 <= rate <= 1.09 or abs(prior[3]) > .12
                    or not .029 <= data.qvel[0] <= .072 or not .32 <= abs(data.qvel[1]) <= .44
                    or data.qvel[2] > -.12 or data.qvel[1]*data.qvel[3] > -.72
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, top, level, beyond = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .10, .31, .56)
            ]
            if (None in (rear, under, top, level, beyond) or not .025 <= under-rear <= .032
                    or not .006 <= top-under <= .013 or abs(top-level) > .003
                    or not .010 <= level-beyond <= .018):
                return
            applied = prior[:2] + (rate, prior[3])
            self.steep_intake_probe_at = time+.04
            solver = self.check_support_continuation(
                pose, time, edge, applied, valley=False, summit="steep_crest_support",
                correction_profile=applied, continuity_advance=.32, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.steep_intake_bridged.add(edge)
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13.,
                                 valley=False, uphill=True, crest=True, exit_advance=.32,
                                 solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("steep_crest_support_begin", time, pose, edge=list(edge),
                      profile=list(solver.selected_profile))

        def review_wave_entry_support_duration(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            rate = self.applied_cadence
            if (not active or edge != self.toe_recovery_edge or self.toe_walk or self.continuation
                    or edge in self.steep_intake_bridged or time < self.steep_intake_probe_at
                    or rate is None or not 1.19 <= rate <= 1.29):
                return
            vx, vy, vz, roll = map(float,data.qvel[:4])
            contacts = sum(map(bool, self.ev.A.contacts()))
            slow = (-.015 <= vx <= .038 and .13 <= abs(vy) <= .22
                    and vy*roll <= -.045 and contacts == 2)
            previous = self.previous_profile
            turning = (previous and .059 <= previous[0] <= .065 and .09 <= abs(previous[3]) <= .13
                       and .045 <= vx <= .078 and .17 <= abs(vy) <= .27 and .05 <= vz <= .10
                       and vy*previous[3] <= -.017 and contacts == 1)
            rollback = (
                contacts == 1 and .025 <= vx <= .085 and .065 <= abs(vy) <= .17
                and vz >= .025 and data.qvel[4] <= -.35
            )
            lateral_load = (
                previous and contacts == 1 and .058 <= previous[0] <= .067
                and .085 <= abs(previous[3]) <= .16 and .08 <= vx <= .15
                and .15 <= abs(vy) <= .24 and vy*roll <= -.09 and vy*previous[3] <= -.017
            )
            if not (slow or turning or rollback or lateral_load):
                return
            recent = next((e for e in reversed(nav.events[-12:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge) and 1.19 <= e["phase_rate"] <= 1.29
                           and (lateral_load or abs(e["heading_rad"]) <= .06)), None)
            if recent is None:
                return
            age = time-recent["time_s"]
            if slow and not (.34 <= age <= .48 and .059 <= recent["speed_m_s"] <= .065):
                return
            if turning and not (.72 <= age <= .98 and .049 <= recent["speed_m_s"] <= .055):
                return
            if lateral_load and not (
                .15 <= age <= recent["hold_s"] and .058 <= recent["speed_m_s"] <= .067
            ):
                return
            if rollback and not (
                .34 <= age <= recent["hold_s"] and .059 <= recent["speed_m_s"] <= .065
            ):
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, farther, crest, beyond = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .10, .23, .31, .56)
            ]
            if (None in (rear, under, near, farther, crest, beyond) or not .011 <= under-rear <= .023
                    or not .013 <= near-under <= .017 or not .017 <= farther-near <= .023
                    or not .035 <= crest-under <= .049 or not .015 <= crest-beyond <= .031):
                return
            if turning or lateral_load:
                applied = previous[:2] + (rate, previous[3])
            else:
                applied = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            self.steep_intake_probe_at = time + (.02 if rollback or lateral_load else .04)
            # Different contact phases can lose support under only some friction models.
            if lateral_load:
                risk, summit = dict(early_descent_limit=.08), "wave_entry_lateral_support"
            elif rollback:
                risk, summit = dict(early_descent_limit=0.), "wave_entry_rollback"
            else:
                risk, summit = dict(tilt_risk_advance=0.), "wave_entry_support_duration"
            solver = self.check_support_continuation(
                pose, time, edge, applied, valley=False, summit=summit,
                correction_profile=applied, continuity_advance=.32, **risk,
            )
            if not solver:
                return
            self.steep_intake_bridged.add(edge)
            self.hold = None
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13.,
                                 valley=False, uphill=True, crest=True, exit_advance=.32,
                                 solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event(f"{summit}_begin", time, pose, edge=list(edge),
                      profile=list(solver.selected_profile))

        def review_steep_support_duration(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or edge != self.toe_recovery_edge or self.toe_walk or self.continuation
                    or edge in self.steep_intake_bridged or time < self.steep_intake_probe_at
                    or self.applied_cadence is None or not 1.19 <= self.applied_cadence <= 1.29
                    or not .04 <= data.qvel[0] <= .075 or not .116 <= abs(data.qvel[1]) <= .19
                    or data.qvel[1]*data.qvel[3] > -.09
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            recent = next((e for e in reversed(nav.events[-12:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge)
                           and .038 <= e["speed_m_s"] <= .042 and 1.19 <= e["phase_rate"] <= 1.29
                           and abs(e["heading_rad"]) < .055), None)
            if recent is None or not .49 <= time-recent["time_s"] <= .64:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, climb, crest, level = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .10, .23, .31, .48)
            ]
            if (None in (rear, under, near, climb, crest, level) or not .005 <= under-rear <= .011
                    or not .016 <= near-under <= .019 or not .021 <= climb-near <= .025
                    or not .047 <= crest-under <= .058 or abs(crest-level) > .003):
                return
            prior = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            self.steep_intake_probe_at = time+.04
            solver = self.check_support_continuation(
                pose, time, edge, prior, valley=False, summit="steep_support_duration",
                correction_profile=prior, fallback_profile=(.042, 0., 1.24, 0.),
                continuity_advance=.34, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.steep_intake_bridged.add(edge)
            self.hold = None
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13.,
                                 valley=False, uphill=True, crest=True, exit_advance=.34,
                                 solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("steep_support_duration_begin", time, pose, edge=list(edge),
                      profile=list(solver.selected_profile))

        def review_steep_entry_footing(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            if (not active or self.toe_walk or self.hold or self.continuation
                    or edge in self.steep_intake_bridged or time < self.steep_intake_probe_at
                    or not .049 <= desired[0] <= .056 or not 1.18 <= desired[2] <= 1.29
                    or not .045 <= data.qvel[0] <= .088 or not .19 <= abs(data.qvel[1]) <= .29
                    or abs(data.qvel[3]) < .58 or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            recent = next((e for e in reversed(nav.events[-10:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge) and .049 <= e["speed_m_s"] <= .056), None)
            if recent is None or not .32 <= time-recent["time_s"] <= .54:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, top, flat = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .16, .32, .48)
            ]
            if (None in (rear, under, near, top, flat) or not .003 <= under-rear <= .010
                    or not .026 <= near-under <= .031 or not .021 <= top-near <= .030
                    or abs(top-flat) > .003):
                return
            self.steep_intake_probe_at = time+.04
            bridge = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            solver = self.check_support_continuation(
                pose, time, edge, bridge, valley=False, summit="steep_entry_footing",
                correction_profile=bridge, continuity_advance=.35, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.steep_intake_bridged.add(edge)
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.35, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("steep_entry_footing_begin", time, pose, edge=list(edge), profile=list(bridge),
                      lateral_velocity_m_s=float(data.qvel[1]))

        def review_steep_lateral_support(self, pose, time, edge, active):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            prior, rate = self.previous_profile, self.applied_cadence
            if (not active or self.toe_walk or self.hold or self.continuation
                    or time < self.steep_intake_probe_at
                    or not prior or not .038 <= prior[0] <= .071 or abs(prior[3]) > .16
                    or rate is None or not 1.18 <= rate <= 1.37):
                return
            vx, vy, vz, roll, pitch = map(float, data.qvel[:5])
            contacts = sum(map(bool, self.ev.A.contacts()))
            single = contacts == 1 and -.04 <= vx <= .09 and abs(vy) >= .26 and vz <= -.08 and vy*roll <= -.35
            double = (contacts == 2 and .025 <= vx <= .080 and .17 <= abs(vy) <= .28
                      and vz <= .055 and pitch >= .42 and vy*roll <= -.24)
            yaw_crossing = (
                contacts == 1 and .045 <= vx <= .105 and .15 <= abs(vy) <= .25
                and vy*roll <= -.08 and data.qvel[5]*vy >= .10 and abs(data.qvel[5]) >= .68
                and .052 <= prior[0] <= .068
            )
            if not (single or double or yaw_crossing):
                return
            x, y, z = map(float, data.qpos[:3])
            behind, under, ahead, top, level = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .10, .31, .48)
            ]
            if None in (behind, under, ahead, top, level) or not .014 <= ahead-under <= .021:
                return
            plateau = (single and edge not in self.steep_intake_bridged and .003 <= under-behind <= .019
                       and .041 <= top-under <= .057 and abs(top-level) <= .004)
            rounded_crest = (
                x >= self.rounded_crest_progress.get(edge, -np.inf)+.60
                and .010 <= under-behind <= .027 and .028 <= top-under <= .052
                and .008 <= top-level <= .028 and (double or yaw_crossing or vy*roll < -.60)
            )
            if not (plateau or rounded_crest):
                return
            self.steep_intake_probe_at = time+.02
            applied = prior[:2] + (rate, prior[3])
            check = dict(early_descent_limit=.07 if yaw_crossing else 0.) if rounded_crest else dict(tilt_risk_advance=.055)
            summit = "rounded_crest_lateral_support" if rounded_crest else "steep_lateral_support"
            solver = self.check_support_continuation(
                pose, time, edge, applied, valley=False, summit=summit,
                correction_profile=applied, continuity_advance=.32, **check,
            )
            if not solver:
                return
            self.steep_intake_bridged.add(edge)
            if rounded_crest:
                self.rounded_crest_progress[edge] = x
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13.,
                                 valley=False, uphill=True, crest=True, exit_advance=.32,
                                 solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event(f"{summit}_begin", time, pose, edge=list(edge),
                      profile=list(solver.selected_profile))

        def review_stalled_steep_climb(self, pose, time, edge, desired, active, grade):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            samples = self.steep_stall_history
            if not active or nav.surface != "up" or not 9.35 <= grade <= 10.6:
                samples.clear()
                return
            samples.append((time, pose[0]))
            began, start_x = samples[0]
            if (self.toe_walk or self.hold or self.continuation or time < self.steep_stall_probe_at
                    or time-began < .55 or pose[0]-start_x > .018 or desired[0] < .064
                    or .08 < abs(data.qvel[1]) or not .01 <= data.qvel[0] <= .08
                    or abs(data.qvel[5]) < .72 or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            rejected = next((e for e in reversed(nav.events[-16:])
                             if e["event"] == "climb_continuation_forecast"
                             and e.get("edge") == list(edge) and not e["admitted"]), None)
            if rejected is None or not .85 <= time-rejected["time_s"] <= 3.8:
                return
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, top, flat = [
                ground_height(x+offset, y, z+.35) for offset in (-.18, 0., .10, .32, .45)
            ]
            if (None in (rear, under, near, top, flat) or not .014 <= near-under <= .021
                    or not .032 <= top-under <= .050 or under-rear < .015 or abs(top-flat) > .003):
                return
            self.steep_stall_probe_at = time+.06
            bridge = .062, 0., 1.24, 0.
            solver = self.check_support_continuation(
                pose, time, edge, desired, valley=False, summit="stalled_steep_climb",
                continuity_advance=.33, correction_profile=bridge, tilt_risk_advance=0.,
            )
            if not solver:
                return
            self.toe_walk = dict(profile=bridge, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.33, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("stalled_steep_climb_support_begin", time, pose, edge=list(edge), profile=list(bridge),
                      prior_rejection_s=rejected["time_s"], rolling_advance_m=float(x-start_x))

        def review_ramp_continuation(self, pose, time, edge, desired, active):
            from heading_nav import ground_height

            nav = self.nav
            direction = nav.surface
            if (not active or direction not in ("up", "down") or self.toe_walk
                    or (edge, direction) in self.stable_ramp_checks or self.previous_profile is None):
                return
            near_events = nav.events[-8:]
            yaw_handoff = stalled_entry = False
            if direction == "up":
                recovery = any(e["event"] == "dual_friction_recovery" and 0. <= time-e["time_s"] <= .021
                               for e in near_events)
                abrupt = self.previous_profile[2]-desired[2] >= .16
                if args.review_stalled_ramp_entry and self.crest_history:
                    since, start_x = self.crest_history[0]
                    stalled_entry = (
                        self.previous_profile[0] >= .058 and time-since >= .59
                        and pose[0]-start_x <= .028 and abs(float(self.ev.A.data.qvel[1])) >= .29
                    )
                if not (recovery or abrupt or stalled_entry):
                    return
            else:
                toe = next((e for e in reversed(near_events) if e["event"] == "wave_toe_pace"), None)
                if toe is None:
                    return
                elapsed = time-toe["time_s"]
                yaw_handoff = (
                    args.review_yaw_handoff and .019 <= elapsed < .099
                    and (edge, "yaw_down") not in self.stable_ramp_checks
                    and abs(self.ev.wrap(desired[3]-toe["pose"][2])) >= .10
                    and self.applied_cadence is not None
                    and self.applied_cadence-desired[2] >= .08
                )
                if not yaw_handoff and not .059 <= elapsed <= .121:
                    return

            x, y, z = map(float, self.ev.A.data.qpos[:3])
            offsets = (0., .10, .20, .30, .40, .50, .60)
            heights = [ground_height(x+offset, y, z+.35) for offset in offsets]
            if None in heights:
                return
            grade = float(np.degrees(np.arctan2(heights[1]-heights[0], .10)))
            current = self.previous_profile
            slow_climb = False
            if direction == "up":
                if not 8.65 <= grade <= 9.35:
                    return
                end = next((offsets[i] for i in range(2, len(heights)-1)
                            if heights[i]-heights[0] >= .012 and abs(heights[i]-heights[i+1]) <= .003), None)
                if end is None:
                    return
                if args.restrict_ramp_approach:
                    rear = ground_height(x-.24, y, z+.35)
                    slow_climb = args.review_slow_climb and .050 <= current[0] < .058
                    review = edge, slow_climb
                    retries, retry_after = self.uphill_reviews.get(review, (0, -1.))
                    if ((current[0] < .058 and not slow_climb) or rear is None or max(heights)-rear < .045
                            or retries >= 3 or time < retry_after):
                        return
                    self.uphill_reviews[review] = retries+1, time+.48
                advance = max(.24, end+.10)
                cap = min(current[0], .052)
                correction = cap, current[1], 1.24, current[3]
                fallback = cap, 0., 1.24, 0.
            else:
                if not -10.7 <= grade <= -8.65:
                    return
                yaw_handoff = yaw_handoff and grade > -9.4
                # Give the ten-degree transition the earliest reviewed tick.
                if not yaw_handoff and elapsed < (.099 if grade > -9.4 else .059):
                    return
                if heights[0]-heights[-2] < .025 or abs(heights[-2]-heights[-1]) > .004:
                    return
                advance = .54 if grade <= -9.4 else .50
                cap = min(current[0], .034)
                correction = cap, current[1], current[2], current[3]
                fallback = cap, current[1], 1.24, current[3]
                if yaw_handoff:
                    # The low-level support controller can change cadence after
                    # navigation sets its command. Keep the gait used last tick.
                    current = desired[0], desired[1], self.applied_cadence, current[3]
                    cap = min(current[0], .034)
                    correction = cap, current[1], current[2], current[3]
                    fallback = None
                    self.stable_ramp_checks.add((edge, "yaw_down"))
            if not yaw_handoff and not (args.restrict_ramp_approach and direction == "up"):
                self.stable_ramp_checks.add((edge, direction))
            solver = self.check_support_continuation(
                pose, time, edge, current, valley=False,
                summit="stable_ramp_yaw" if yaw_handoff else f"stable_ramp_{direction}",
                continuity_advance=advance, correction_profile=correction, fallback_profile=fallback,
                early_descent_limit=.12 if args.confirm_early_descent_risk and -9.4 < grade < 0.
                                          and not yaw_handoff else None,
                tilt_risk_advance=.16 if yaw_handoff else .10 if slow_climb else None,
            )
            if solver is None:
                return
            self.stable_ramp_checks.add((edge, direction))
            self.hold = None
            self.toe_walk = dict(profile=solver.selected_profile, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=advance, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("stable_ramp_continuation_begin", time, pose, edge=list(edge), direction=direction,
                      grade_deg=grade, planned_advance_m=advance, profile=list(solver.selected_profile),
                      stalled_entry=stalled_entry)

        def review_valley_yaw_transition(self, cmd, pose, time, grade, edge, walk):
            nav, data = self.nav, self.ev.A.data
            held = walk["profile"]
            advance = pose[0]-walk["x"]
            if (not walk["valley"] or not walk.get("solver") or not 6.5 <= grade <= 8.5
                    or not .333 <= advance <= .365 or time < walk.get("yaw_retry_at", -1.)
                    or not .95 <= held[2] <= 1.12 or nav.phase_rate > .94
                    or held[2]-nav.phase_rate < .12 or cmd.vx > .037 or nav.heading_reference is None
                    or abs(self.ev.wrap(nav.heading_reference-held[3])) < .27
                    or abs(data.qvel[0]) > .065 or sum(map(bool, self.ev.A.contacts())) != 1):
                return False
            walk["yaw_retry_at"] = time+.06
            released = cmd.vx, cmd.vy, nav.phase_rate, nav.heading_reference
            bridge = .042, 0., 1.24, float(np.clip(held[3], -.10, .10))
            solver = self.check_support_continuation(
                pose, time, edge, released, valley=False, summit="valley_yaw_transition",
                correction_profile=bridge, tilt_risk_advance=0.,
            )
            if not solver:
                return False
            walk.update(profile=bridge, valley=False, uphill=True, crest=True, solver=solver,
                        exit_advance=.30, x=pose[0], y=pose[1], deadline=time+11.)
            self.toe_next_probe = time
            nav.event("valley_yaw_transition_support_begin", time, pose, edge=list(edge), profile=list(bridge),
                      released_profile=list(released))
            return True

        def review_valley_hold_expiry(self, pose, time, grade, edge, desired, active):
            from heading_nav import ground_height

            nav, data, hold = self.nav, self.ev.A.data, self.hold
            if (not active or not hold or self.toe_walk or hold["uphill"] or hold["toe"]
                    or getattr(nav, "observed_descent_edge", None) != edge
                    or nav.surface != "up" or not 7.5 <= grade <= 9.1
                    or not -.007 <= hold["target"]-pose[0] <= .012
                    or time-hold["started"] < 4.
                    or time < hold.get("release_review_at", -1.)
                    or abs(data.qvel[1]) < .24 or sum(map(bool, self.ev.A.contacts())) != 1):
                return
            retained = hold["profile"]
            if abs(self.ev.wrap(desired[3]-retained[3])) < .15:
                return
            x, y, z = map(float, data.qpos[:3])
            ground, rise, top, far = [ground_height(x+d, y, z+.35) for d in (0., .10, .20, .30)]
            if (None in (ground, rise, top, far) or not .011 <= rise-ground <= .018
                    or not .019 <= top-ground <= .033 or abs(top-far) > .004):
                return
            hold["release_review_at"] = time+.04
            solver = self.check_support_continuation(
                pose, time, edge, desired, valley=False, summit="valley_hold_expiry",
                continuity_advance=.33, correction_profile=retained, early_descent_limit=.12,
            )
            if not solver:
                return
            self.hold = None
            self.toe_walk = dict(profile=retained, x=x, y=y, deadline=time+13., valley=False,
                                 uphill=True, crest=True, exit_advance=.33, solver=solver, ramp_lock=True)
            self.toe_next_probe = time
            nav.event("valley_hold_expiry_continued", time, pose, edge=list(edge), profile=list(retained),
                      desired_heading_rad=desired[3], lateral_velocity_m_s=float(data.qvel[1]))

        def review_same_rate_valley_yaw(self, cmd, pose, time, grade, edge, walk):
            nav, data = self.nav, self.ev.A.data
            held = walk["profile"]
            advance = pose[0]-walk["x"]
            if (not walk["valley"] or not walk.get("solver") or not self.hold or not 6.5 <= grade <= 8.5
                    or not .333 <= advance <= .354 or time < walk.get("yaw_retry_at", -1.)
                    or not 1.20 <= held[2] <= 1.28 or abs(held[2]-nav.phase_rate) > .04
                    or not .041 <= cmd.vx <= .051 or nav.heading_reference is None
                    or abs(held[3]) < .145 or nav.heading_reference * held[3] >= 0.
                    or abs(self.ev.wrap(nav.heading_reference-held[3])) < .20
                    or abs(data.qvel[0]) > .09 or not any(self.ev.A.contacts())):
                return False
            walk["yaw_retry_at"] = time+.06
            released = cmd.vx, cmd.vy, nav.phase_rate, nav.heading_reference
            bridge = .042, 0., 1.24, float(np.clip(held[3], -.10, .10))
            solver = self.check_support_continuation(
                pose, time, edge, released, valley=False, summit="same_rate_valley_yaw",
                correction_profile=bridge, tilt_risk_advance=0.,
            )
            if not solver:
                return False
            self.hold = None
            walk.update(profile=bridge, valley=False, uphill=True, crest=True, solver=solver,
                        exit_advance=.31, x=pose[0], y=pose[1], deadline=time+11.)
            self.toe_next_probe = time
            nav.event("same_rate_valley_yaw_begin", time, pose, edge=list(edge), profile=list(bridge),
                      released_profile=list(released))
            return True

        def review_slow_valley_release(self, pose, time, grade, edge, walk):
            nav, data = self.nav, self.ev.A.data
            held = walk["profile"]
            advance = pose[0]-walk["x"]
            if (not walk["valley"] or not walk.get("solver") or not 7.6 <= grade <= 8.9
                    or not .300 <= advance <= .346 or time < walk.get("slow_yaw_retry_at", -1.)
                    or not 1.0 <= held[2] <= 1.10 or abs(held[3]) > .08
                    or abs(data.qvel[1]) < .185 or not .015 <= data.qvel[0] <= .075
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return False
            recent = next((e for e in reversed(nav.events[-12:]) if e["event"] == "dual_friction_recovery"
                           and e.get("edge") == list(edge)), None)
            if (recent is None or not .08 <= time-recent["time_s"] <= .35
                    or not .034 <= recent["speed_m_s"] <= .048 or abs(recent["phase_rate"]-held[2]) > .05
                    or abs(recent["heading_rad"]-held[3]) < .22 or abs(recent["heading_rad"]) < .17):
                return False
            walk["slow_yaw_retry_at"] = time+.04
            release = recent["speed_m_s"], 0., recent["phase_rate"], recent["heading_rad"]
            bridge = .042, 0., 1.24, 0.
            solver = self.check_support_continuation(
                pose, time, edge, release, valley=False, summit="slow_valley_release",
                correction_profile=bridge, continuity_advance=.34, tilt_risk_advance=.06,
            )
            if not solver:
                return False
            self.hold = None
            walk.update(profile=bridge, valley=False, uphill=True, crest=True, solver=solver,
                        exit_advance=.34, x=pose[0], y=pose[1], deadline=time+11., ramp_lock=True)
            self.toe_next_probe = time
            nav.event("slow_valley_release_begin", time, pose, edge=list(edge), profile=list(bridge),
                      released_profile=list(release))
            return True

        def review_valley_speed_handoff(self, pose, time, grade, edge, walk):
            nav, data = self.nav, self.ev.A.data
            held = walk["profile"]
            if (not walk["valley"] or not walk.get("solver") or not self.hold
                    or not 8.1 <= grade <= 8.9 or not .305 <= pose[0]-walk["x"] <= .345
                    or time < walk.get("speed_handoff_retry_at", -1.)
                    or not .027 <= held[0] <= .036 or not 1.19 <= held[2] <= 1.28
                    or not .018 <= data.qvel[0] <= .085 or not .105 <= abs(data.qvel[1]) <= .22
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return False
            release = self.hold["profile"]
            if not .058 <= release[0] <= .065 or abs(release[2]-held[2]) > .05:
                return False
            walk["speed_handoff_retry_at"] = time+.04
            bridge = .042, 0., held[2], release[3]
            solver = self.check_support_continuation(
                pose, time, edge, release, valley=False, summit="valley_speed_handoff",
                correction_profile=bridge, continuity_advance=.34, tilt_risk_advance=0.,
            )
            if not solver:
                return False
            self.hold = None
            walk.update(profile=bridge, valley=False, uphill=True, crest=True, solver=solver,
                        exit_advance=.34, x=pose[0], y=pose[1], deadline=time+11., ramp_lock=True)
            self.toe_next_probe = time
            nav.event("valley_speed_handoff_begin", time, pose, edge=list(edge), profile=list(bridge),
                      released_profile=list(release))
            return True

        def review_wave_descent_release(self, pose, time, edge, walk):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            held = walk["profile"]
            if (not walk.get("solver") or walk.get("descent_release_checked") or walk["valley"]
                    or not .314 <= pose[0]-walk["x"] <= .332
                    or not .037 <= held[0] <= .043 or not 1.19 <= held[2] <= 1.29
                    or abs(held[3]) > .045 or not .08 <= data.qvel[0] <= .115
                    or abs(data.qvel[1]) > .07 or sum(map(bool, self.ev.A.contacts())) != 1):
                return False
            late = next((e for e in reversed(nav.events[-12:]) if e["event"] == "late_valley_exit_continued"
                         and e.get("edge") == list(edge)), None)
            if late is None or not 4.8 <= time-late["time_s"] <= 6.3:
                return False
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, toe, level = [ground_height(x+d,y,z+.35) for d in (-.16,0.,.10,.31,.48)]
            if (None in (rear, under, near, toe, level) or not .011 <= rear-under <= .018
                    or not .013 <= under-near <= .017 or not .044 <= under-level <= .052
                    or not .003 <= toe-level <= .009):
                return False
            walk["descent_release_checked"] = True
            accelerator = (.062, 0., held[2], held[3])
            controlled = (.034, 0., 1.05, held[3])
            solver = self.check_support_continuation(
                pose, time, edge, accelerator, valley=False, summit="wave_descent_release",
                correction_profile=controlled, fallback_profile=held, continuity_advance=.38,
            )
            if not solver:
                return False
            self.hold = None
            walk.update(profile=solver.selected_profile, valley=False, uphill=True, crest=True,
                        solver=solver, exit_advance=.38, x=x, y=y, deadline=time+13., ramp_lock=True)
            self.toe_next_probe = time
            nav.event("wave_descent_release_begin", time, pose, edge=list(edge),
                      profile=list(solver.selected_profile), accelerated_profile=list(accelerator))
            return True

        def review_second_ascent_release(self, pose, time, edge, walk):
            from heading_nav import ground_height

            data = self.ev.A.data
            held = walk["profile"]
            if (not walk["valley"] or not walk.get("solver") or self.hold is None
                    or time < walk.get("second_ascent_check_at", -1.)
                    or not .320 <= pose[0]-walk["x"] <= .344
                    or not .044 <= held[0] <= .049 or not 1.19 <= held[2] <= 1.29
                    or not .070 <= data.qvel[0] <= .115 or not .23 <= abs(data.qvel[1]) <= .36
                    or data.qvel[1]*data.qvel[3] > -.42
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return False
            released = self.hold["profile"]
            if abs(released[0]-held[0]) > .004 or abs(released[3]-held[3]) < .13:
                return False
            x, y, z = map(float, data.qpos[:3])
            under, near, crest, beyond = [ground_height(x+d, y, z+.35) for d in (0., .10, .31, .56)]
            if (None in (under, near, crest, beyond) or not .013 <= near-under <= .017
                    or not .034 <= crest-under <= .042 or not .020 <= crest-beyond <= .035):
                return False
            walk["second_ascent_check_at"] = time+.04
            solver = self.check_support_continuation(
                pose, time, edge, held, valley=False, summit="second_ascent_release",
                correction_profile=held[:3] + (released[3],), fallback_profile=held,
                continuity_advance=.34,
            )
            if not solver:
                return False
            self.hold = None
            walk.update(profile=solver.selected_profile, valley=False, uphill=True, crest=True,
                        solver=solver, exit_advance=.34, x=x, y=y, deadline=time+13., ramp_lock=True)
            self.toe_next_probe = time
            self.nav.event("second_ascent_release_begin", time, pose, edge=list(edge),
                           retained_profile=list(held), pending_profile=list(released))
            return True

        def review_wave_second_ascent_hold(self, pose, time, edge, walk):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            advance = pose[0]-walk["x"]
            held = walk["profile"]
            if (not walk.get("recheck_ascent_exit") or not walk.get("solver")
                    or not walk.get("uphill") or time < walk.get("second_ascent_check_at", -1.)
                    or not -.035 <= advance-walk["exit_advance"] <= .005
                    or not .037 <= held[0] <= .047 or not 1.18 <= held[2] <= 1.30):
                return False
            vx, vy, vz, roll = map(float, data.qvel[:4])
            if (not .02 <= vx <= .10 or abs(vy) < .20 or vz > -.045 or vy*roll > -.27
                    or sum(map(bool, self.ev.A.contacts())) != 1):
                return False
            release = next((e for e in reversed(nav.events[-10:]) if e["event"] == "dual_friction_recovery"
                            and e.get("edge") == list(edge) and 0. <= time-e["time_s"] <= .20
                            and .042 <= e["speed_m_s"] <= .062
                            and abs(self.ev.wrap(e["heading_rad"]-held[3])) >= .13), None)
            if not release:
                return False
            x, y, z = map(float, data.qpos[:3])
            under, near, crest, beyond = [ground_height(x+d, y, z+.35) for d in (0., .10, .31, .56)]
            if (None in (under, near, crest, beyond) or not .012 <= near-under <= .019
                    or not .032 <= crest-under <= .051 or not .013 <= crest-beyond <= .035):
                return False
            walk["second_ascent_check_at"] = time+.02
            pending = (release["speed_m_s"], held[1], release["phase_rate"], release["heading_rad"])
            solver = self.check_support_continuation(
                pose, time, edge, pending, valley=False, summit="wave_second_ascent_hold",
                correction_profile=held, continuity_advance=.32, early_descent_limit=0.,
            )
            if not solver:
                return False
            self.hold = None
            walk.update(profile=solver.selected_profile, valley=False, uphill=True, crest=True,
                        solver=solver, exit_advance=.32, x=x, y=y, deadline=time+13.,
                        ramp_lock=True, recheck_ascent_exit=False)
            self.toe_next_probe = time
            nav.event("wave_second_ascent_hold_begin", time, pose, edge=list(edge),
                      profile=list(solver.selected_profile), pending_profile=list(pending))
            return True

        def has_fresh_uphill_recovery(self, time, edge):
            recent = next((event for event in reversed(self.nav.events[-5:])
                           if event["event"] == "dual_friction_recovery"
                           and event.get("edge") == list(edge)), None)
            if recent is None or not 0. <= time-recent["time_s"] <= .061:
                return False
            estimates = recent["estimates"]
            return (recent["speed_m_s"] >= .058 and len(estimates) >= 2
                    and all(tilt <= 22. and advance >= .065 for _, tilt, advance in estimates))

        def toe_support(self, cmd, pose, time, grade, edge, prior_profile):
            from heading_nav import ground_height

            nav, ev = self.nav, self.ev
            same_edge = self.toe_recovery_edge == edge
            ramp_lock = self.toe_walk and self.toe_walk.get("ramp_lock") and same_edge
            descent_brake = (self.toe_walk and self.toe_walk.get("keep_forward_brake")
                             and same_edge and .012 <= cmd.vx <= .025 and abs(cmd.yaw_rate) < .005
                             and nav.heading_reference is not None and nav.surface in ("down", "rough", "flat")
                             and time < self.toe_walk["deadline"] and nav.return_to is None)
            if descent_brake and not self.toe_walk.get("logged_brake_hold"):
                self.toe_walk["logged_brake_hold"] = True
                nav.event("steep_descent_forward_brake_held", time, pose, edge=list(edge),
                          requested_speed_m_s=cmd.vx, held_profile=list(self.toe_walk["profile"]))
            if (len(edge) != 2 or nav.return_to is not None or (not (ramp_lock or descent_brake) and (
                    cmd.vx <= .025 or abs(cmd.yaw_rate) >= .005 or nav.heading_reference is None))):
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
                uphill_advance = walk.get("exit_advance", .27 if walk.get("crest") else .30)
                clear = upright and (flat and x-walk["x"] >= .45
                                     or valley and grade >= 3. and x-walk["x"] >= valley_advance
                                     or walk.get("uphill", False) and x-walk["x"] >= uphill_advance)
                if not flat and (self.review_valley_yaw_transition(cmd, pose, time, grade, edge, walk)
                                 or self.review_same_rate_valley_yaw(cmd, pose, time, grade, edge, walk)
                                 or self.review_slow_valley_release(pose, time, grade, edge, walk)
                                 or self.review_valley_speed_handoff(pose, time, grade, edge, walk)
                                 or self.review_second_ascent_release(pose, time, edge, walk)
                                 or self.review_wave_second_ascent_hold(pose, time, edge, walk)
                                 or self.review_wave_descent_release(pose, time, edge, walk)):
                    valley, clear = False, False
                if (clear and not flat and walk.pop("review_valley_exit", False)
                        and grade >= 5. and sum(map(bool, ev.A.contacts())) == 1
                        and not self.has_fresh_uphill_recovery(time, edge)):
                    held = walk["profile"]
                    heading = nav.heading_reference if nav.heading_reference is not None else held[3]
                    released = (.043, held[1], 1., heading)
                    refreshed = self.check_support_continuation(
                        pose, time, edge, released, valley=False, summit="late_valley_handoff",
                        correction_profile=held, tilt_risk_advance=.12,
                    )
                    if refreshed:
                        walk.update(x=float(x), y=float(y), deadline=time+11., exit_advance=.33,
                                    solver=refreshed)
                        self.toe_next_probe = time
                        clear = False
                        nav.event("late_valley_exit_continued", time, pose, edge=list(edge),
                                  grade_deg=grade, profile=list(held))
                if clear or time >= walk["deadline"] or abs(y-walk["y"]) > .18:
                    nav.event("steep_toe_support_exit", time, pose, edge=list(edge), flat=bool(flat),
                              clear=bool(clear), advance_m=float(x-walk["x"]))
                    if clear and walk.get("wave_handoff"):
                        self.wave_release_context = edge, time
                    if walk.get("crest"):
                        self.crest_history.clear()
                        self.pulse = None
                    if args.review_valley_release and clear and valley and walk.get("solver") and self.hold:
                        self.released_valley = time, edge, time+.30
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

        def new_heading_forecast(self, *, descent):
            from transition_forecast import TransitionForecast

            class HeadingForecast(TransitionForecast):
                def roll(self, state, phase, actions, proposal, friction, ticks, lane_y):
                    row, end, phase, actions = super().roll(
                        state, phase, actions, proposal, friction, ticks, lane_y
                    )
                    w, x, y, z = self.world_data[friction].qpos[3:7]
                    yaw = float(np.arctan2(2.*(w*z+x*y), 1.-2.*(y*y+z*z)))
                    row["yaw"] = yaw
                    row["score"] -= .04*abs(yaw) + .32*max(abs(yaw)-.34, 0.)
                    return row, end, phase, actions

            return HeadingForecast(self.ev, descent=descent)

        def preview_descent_plan(self, baseline, lane_y):
            from transition_forecast import RATIOS

            if self.descent_forecaster is None:
                self.descent_forecaster = self.new_heading_forecast(descent=True)
            forecaster = self.descent_forecaster
            source = self.preview.actor
            state, phase, actions = forecaster.snapshot(), float(source.phase), source.actions.copy()
            x0, y0 = map(float, self.ev.A.data.qpos[:2])
            forecasts = [
                forecaster.roll(state, phase, actions, baseline, ratio, 385, lane_y)[0] for ratio in RATIOS
            ]
            unsafe = [row for row in forecasts if row["failed"] and row["dx"] < .52]
            if len(unsafe) < 2:
                return None, forecasts
            previous, plan = baseline, []
            data = forecaster.world_data[.92]
            model = forecaster.world_models[.92]
            for _ in range(50):
                with patch.object(self.ev.A, "model", model), patch.object(self.ev.A, "data", data):
                    restore(self.ev, forecaster.actor, state, phase, actions, 1.)
                    proposals = forecaster.candidates(baseline, previous, data, lane_y)
                ranked = forecaster.rank(state, phase, actions, proposals, previous, 56, lane_y)
                _, chosen, _ = max(ranked, key=lambda row: row[0])
                live, state, phase, actions = forecaster.roll(state, phase, actions, chosen, .92, 10, lane_y)
                if (live["failed"] or live["peak"] > 53. or abs(live["y"]-y0) > .12
                        or abs(live["yaw"]) > .54):
                    return None, forecasts
                plan.append((chosen, live["x"], live["y"], live["yaw"]))
                previous = chosen
                if live["x"]-x0 >= .52:
                    return plan, forecasts
            return None, forecasts

        def preview_support_transition(self, pose, time, edge, cmd, desired):
            from heading_nav import ground_height
            from transition_forecast import RATIOS, TransitionForecast

            ev, data = self.ev, self.ev.A.data
            previous, rate = self.previous_profile, self.applied_cadence
            if (len(edge) != 2 or edge in self.support_plan_reviews or self.nav.return_to is not None
                    or cmd.vx < .042 or abs(cmd.yaw_rate) > .005 or desired[3] is None
                    or self.toe_walk or self.hold or self.continuation or previous is None
                    or rate is None or abs(previous[3]) > .07):
                return None
            vx, vy, vz, roll = map(float,data.qvel[:4])
            contacts = sum(map(bool, ev.A.contacts()))
            pit = (self.nav.required_rough_current and .051 <= previous[0] <= .058 and .97 <= rate <= 1.06
                   and .17 <= vx <= .24 and .18 <= abs(vy) <= .29 and vz >= .075
                   and vy*roll <= -.24 and contacts == 2)
            uphill = (.063 <= previous[0] <= .071 and 1.28 <= rate <= 1.37 and -.045 <= vx <= .008
                      and .30 <= abs(vy) <= .40 and vz <= -.13 and vy*roll <= -.65 and contacts == 1)
            if not (pit or uphill):
                return None
            x, y, z = map(float, data.qpos[:3])
            rear, under, near, rise, top, level = [
                ground_height(x+d, y, z+.35) for d in (-.16, 0., .10, .23, .31, .48)
            ]
            if None in (rear, under, near, rise, top, level):
                return None
            if pit:
                if (abs(rear-top) > .003 or not .002 <= top-under <= .006
                        or not .014 <= top-near <= .020 or not .003 <= top-rise <= .007):
                    return None
            elif (not .010 <= under-rear <= .016 or not .016 <= near-under <= .019
                  or not .020 <= rise-near <= .026 or not .045 <= top-under <= .055
                  or abs(top-level) > .003):
                return None
            kind = "pit" if pit else "ascent"
            self.support_plan_reviews.add(edge)
            forecast = self.support_forecasters.get(kind)
            if forecast is None:
                forecast = self.new_heading_forecast(descent=False) if pit else TransitionForecast(ev)
                self.support_forecasters[kind] = forecast
            actor = self.preview.actor
            state, phase, actions = forecast.snapshot(), float(actor.phase), actor.actions.copy()
            lane_y = float(np.rint(y))
            profile = previous[:2] + (rate, previous[3])
            baseline = [forecast.roll(state, phase, actions, profile, ratio, 150, lane_y)[0]
                        for ratio in RATIOS]
            if sum(row["dx"] < .37 and (row["failed"] or row["peak"] >= 53.)
                   for row in baseline) < 2:
                return None
            world = forecast.world_models[.92]
            scratch = forecast.world_data[.92]
            candidate, plan = profile, []
            for _ in range(50):
                with patch.object(ev.A, "model", world), patch.object(ev.A, "data", scratch):
                    restore(ev, forecast.actor, state, phase, actions, 1.)
                    proposals = forecast.candidates(profile, candidate, scratch, lane_y)
                rows = forecast.rank(state, phase, actions, proposals, candidate, 45, lane_y)
                _, candidate, _ = max(rows, key=lambda row: row[0])
                result, state, phase, actions = forecast.roll(state, phase, actions, candidate, .92, 10, lane_y)
                w, i, j, k = scratch.qpos[3:7]
                yaw = float(np.arctan2(2.*(w*k+i*j), 1.-2.*(j*j+k*k)))
                if result["failed"] or result["peak"] > 46. or abs(result["y"]-y) > .12 or abs(yaw) > .38:
                    return None
                plan.append((candidate, result["x"], result["y"], yaw))
                if result["x"]-x >= .37:
                    self.nav.event("receding_"+kind+"_preview", time, pose, edge=list(edge),
                                   baseline=[dict(failed=r["failed"], peak=r["peak"], advance_m=r["dx"])
                                             for r in baseline], blocks=len(plan))
                    return dict(start=time, edge=edge, plan=plan, index=0, kind=kind)
            return None

        def apply_transition_forecast(self, cmd, pose, time, edge, desired):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            prediction = self.planned_transition
            if prediction:
                step = round((time-prediction["start"])/.02) // 10
                reason = None
                if edge != prediction["edge"] or nav.return_to is not None:
                    reason = "route_change"
                elif cmd.vx <= .008:
                    reason = "stop_requested"
                elif step >= len(prediction["plan"]):
                    reason = "planned_traverse"
                elif step > prediction["index"]:
                    _, x, y, yaw = prediction["plan"][step-1]
                    if np.hypot(pose[0]-x, pose[1]-y) > .022 or abs(self.ev.wrap(pose[2]-yaw)) > .16:
                        reason = "prediction_deviation"
                    prediction["index"] = step
                if reason:
                    nav.event("receding_"+prediction.get("kind","descent")+"_exit", time, pose,
                              edge=list(edge), reason=reason, completed_blocks=step)
                    self.planned_transition = self.pulse = None
                    return None
            else:
                support = self.preview_support_transition(pose, time, edge, cmd, desired)
                if support:
                    self.planned_transition = support
                    self.toe_walk = self.hold = self.continuation = None
                    return self.use_transition_forecast(cmd, time, edge, support, 0)
                if (len(edge) != 2 or nav.return_to is not None or cmd.vx < .025
                        or abs(cmd.yaw_rate) >= .005 or desired[3] is None
                        or self.toe_walk or abs(data.qvel[1]) < .060 or abs(data.qvel[3]) < .55
                        or sum(map(bool, self.ev.A.contacts())) != 1):
                    return None
                x, y, z = map(float, data.qpos[:3])
                rear, here, near, farther, foot = [
                    ground_height(x+d, y, z+.35) for d in (-.10, 0., .10, .20, .45)
                ]
                if (None in (rear, here, near, farther, foot) or abs(rear-here) > .004
                        or not .0105 <= here-near <= .0145 or not .016 <= near-farther <= .019
                        or not .054 <= here-foot <= .063):
                    return None
                attempts, review_after = self.descent_reviews.get(edge, (0, -1.))
                if attempts >= 2 or time < review_after:
                    return None
                self.descent_reviews[edge] = attempts+1, time+.12
                plan, baseline = self.preview_descent_plan(desired, float(np.rint(y)))
                if plan is None:
                    return None
                self.descent_reviews[edge] = 2, time+10.
                nav.event("receding_descent_preview", time, pose, edge=list(edge),
                          baseline=[dict(failed=r["failed"], peak=r["peak"], advance_m=r["dx"]) for r in baseline],
                          blocks=len(plan))
                self.toe_walk = self.hold = self.continuation = None
                self.planned_transition = prediction = dict(start=time, edge=edge, plan=plan, index=0)
                step = 0
            return self.use_transition_forecast(cmd, time, edge, prediction, step)

        def use_transition_forecast(self, cmd, time, edge, prediction, step):
            nav = self.nav
            speed, lateral, rate, heading = prediction["plan"][step][0]
            nav.phase_rate, nav.heading_reference, nav.toe_manages_pace = rate, heading, True
            self.pulse = np.zeros_like(self.preview.actor.actions[0]), speed, lateral, rate, heading, time+.02
            self.profile_edge, self.previous_profile = edge, (speed, lateral, rate, heading)
            return replace(cmd, vx=speed, vy=lateral, yaw_rate=0.)

        def review_flat_runout(self, cmd, pose, time, edge, desired):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            straight = (len(edge) == 2 and nav.return_to is None and cmd.vx > .023
                        and abs(cmd.yaw_rate) < .005)
            hold = self.flat_runout_hold
            if hold and (not straight or hold["edge"] != edge or time >= hold["deadline"]
                         or pose[0]-hold["x"] >= hold["advance"]):
                self.flat_runout_hold = self.pulse = hold = None
            if hold is None:
                prior = self.previous_profile
                rate = self.applied_cadence
                if (not straight or edge in self.flat_runout_reviewed or self.toe_walk or self.continuation
                        or not prior or rate is None or sum(map(bool,self.ev.A.contacts())) != 1):
                    return None
                vx, vy, _, roll, pitch, yaw = map(float,data.qvel[:6])
                toe = (.031 <= prior[0] <= .036 and .145 <= abs(prior[3]) <= .205 and .98 <= rate <= 1.03
                       and .073 <= vx <= .112 and .15 <= abs(vy) <= .25
                       and vy*prior[3] <= -.022 and vy*roll <= -.14)
                acceleration = (.084 <= prior[0] <= .093 and .065 <= abs(prior[3]) <= .10
                                and 1.01 <= rate <= 1.045 and .125 <= vx <= .173
                                and .05 <= abs(vy) <= .096 and vy*prior[3] > .003)
                landing = (
                    not toe and not acceleration and .055 <= prior[0] <= .075 and abs(prior[3]) <= .07
                    and .98 <= rate <= 1.055 and .04 <= vx <= .11 and .045 <= abs(vy) <= .105
                    and abs(pitch) >= .32 and abs(yaw) >= .42
                    and desired[3] is not None and desired[0] >= .060
                )
                if not (toe or acceleration or landing):
                    return None
                handoff = next((e for e in reversed(nav.events[-12:]) if e["event"] == "descent_flat_speed_handoff"
                                and e.get("edge") == list(edge)), None)
                if landing:
                    profile_checked = any(e["event"] == "descent_toe_plan_rechecked"
                        and e.get("edge") == list(edge) and 0. <= time-e["time_s"] <= 1.35
                        for e in nav.events[-12:])
                    if not profile_checked:
                        return None
                else:
                    if handoff is None:
                        return None
                    since = time-handoff["time_s"]
                    if toe and not .12 <= since <= .22 or acceleration and not 1.39 <= since <= 1.67:
                        return None
                x, y, z = map(float, data.qpos[:3])
                rear, under, near, level = [ground_height(x+d,y,z+.35) for d in (-.16,0.,.10,.23)]
                if None in (rear, under, near, level):
                    return None
                if toe:
                    if (not .016 <= rear-under <= .022 or not .0065 <= under-level <= .0095
                            or not -.001 <= near-level <= .003):
                        return None
                    advance = .36
                    combined = (prior[0]+.015, 0., rate, 0.)
                    aligned = (prior[0], 0., rate, 0.)
                elif landing:
                    if (not .017 <= rear-under <= .025 or not .004 <= under-level <= .009
                            or abs(near-level) > .0025):
                        return None
                    advance = .32
                    combined = prior[:2] + (rate, prior[3])
                    aligned = (.062, 0., 1.05, 0.)
                else:
                    if (not .010 <= rear-under <= .017 or not .001 <= under-level <= .004
                            or abs(near-level) > .002):
                        return None
                    advance = .40
                    combined = (.105, 0., 1.05, 0.)
                    aligned = (.088, 0., 1.03, 0.)
                if not landing:
                    self.flat_runout_reviewed.add(edge)
                f, worlds, state, actor = self.continuation_state()
                settings = dict(horizon_s=13., advance_m=advance, max_tilt_deg=46., max_lateral_m=.14)
                baseline = [f.rollout(state, actor.phase, actor.actions.copy(), combined, ratio,
                                      corrective=False, **settings) for ratio in worlds]
                if landing:
                    if all(r["passed"] for r in baseline):
                        return None
                elif next(r for r in baseline if r["friction_ratio"] == .92)["passed"]:
                    return None
                settled = [f.rollout(state, actor.phase, actor.actions.copy(), aligned, ratio,
                                     corrective=False, **settings) for ratio in worlds]
                if not all(r["passed"] for r in settled):
                    return None
                self.flat_runout_reviewed.add(edge)
                self.hold = None
                self.flat_runout_hold = hold = dict(edge=edge, x=x, deadline=time+13.,
                                                    profile=aligned, advance=advance)
                event = "descent_to_level_stabilized" if landing else "flat_runout_heading_first"
                nav.event(event, time, pose, edge=list(edge),
                          profile=list(aligned), combined=list(combined),
                          baseline_peak_deg=[r["peak_deg"] for r in baseline],
                          aligned_peak_deg=[r["peak_deg"] for r in settled])
            speed, lateral, rate, heading = hold["profile"]
            nav.phase_rate, nav.heading_reference, nav.toe_manages_pace = rate, heading, True
            self.pulse = np.zeros_like(self.preview.actor.actions[0]), speed, lateral, rate, heading, time+.02
            self.profile_edge, self.previous_profile = edge, hold["profile"]
            return replace(cmd, vx=speed, vy=lateral, yaw_rate=0.)

        def review_flat_heading(self, cmd, pose, time, edge, desired):
            from heading_nav import ground_height

            nav, data = self.nav, self.ev.A.data
            follow = self.flat_heading_hold
            forward = (len(edge) == 2 and nav.surface == "flat" and nav.return_to is None
                       and cmd.vx > .060 and abs(cmd.yaw_rate) < .005)
            if follow and (not forward or edge != follow["edge"] or pose[0]-follow["x"] >= .40
                           or time >= follow["deadline"]):
                self.flat_heading_hold = self.pulse = follow = None
            if not forward:
                return None
            if follow is None:
                j = float(data.site_xmat[self.ev.A.imu, 8])
                if (time < self.flat_heading_review_at or self.toe_walk or self.hold or self.continuation
                        or not .096 <= desired[0] <= .114 or desired[3] is None
                        or not .72 <= j <= .84 or not .025 <= data.qvel[0] <= .18
                        or abs(data.qvel[1]) > .14 or sum(map(bool, self.ev.A.contacts())) != 1):
                    return None
                nodes = getattr(nav, "ascent_release_nodes", {})
                if not all(node in nodes for node in edge):
                    return None
                a, b = (np.asarray(nodes[node], dtype=float) for node in edge)
                delta = b-a
                direction = float(np.arctan2(delta[1], delta[0]))
                if (abs(direction) > .04 or abs(self.ev.wrap(desired[3]-direction)) < .145
                        or abs(self.ev.wrap(pose[2]-direction)) < .17):
                    return None
                x, y, z = map(float, data.qpos[:3])
                heights = [ground_height(x+dx, y, z+.35) for dx in (-.14, 0., .14, .30, .50)]
                if None in heights or max(heights)-min(heights) > .003:
                    return None
                self.flat_heading_review_at = time+.06
                f, worlds, state, actor = self.continuation_state()
                bridge = desired[:3] + (direction,)
                settings = dict(horizon_s=7., advance_m=.46, max_tilt_deg=49., max_lateral_m=.14)
                original = [f.rollout(state, actor.phase, actor.actions.copy(), desired, ratio,
                                      corrective=False, **settings) for ratio in worlds]
                if not all(q["advance_m"] < .04 and q["peak_deg"] > 49. for q in original):
                    return None
                centered = [f.rollout(state, actor.phase, actor.actions.copy(), bridge, ratio,
                                      corrective=False, **settings) for ratio in worlds]
                if not all(q["passed"] for q in centered):
                    return None
                self.flat_heading_hold = follow = dict(edge=edge, x=x, deadline=time+5.5, profile=bridge)
                nav.event("flat_heading_recovery_begin", time, pose, edge=list(edge),
                          profile=list(bridge), previous_profile=list(desired),
                          baseline_peak_deg=[q["peak_deg"] for q in original],
                          centered_peak_deg=[q["peak_deg"] for q in centered])
            speed, lateral, rate, heading = follow["profile"]
            nav.phase_rate, nav.heading_reference, nav.toe_manages_pace = rate, heading, True
            self.pulse = np.zeros_like(self.preview.actor.actions[0]), speed, lateral, rate, heading, time+.02
            self.profile_edge, self.previous_profile = edge, follow["profile"]
            return replace(cmd, vx=speed, vy=lateral, yaw_rate=0.)

        def command(self, pose, time, hits=None):
            from heading_nav import ground_height

            if args.review_yaw_handoff or args.review_pit_lateral_slip or args.review_shallow_exit:
                actor = self.preview.actor
                phase = float(actor.phase)
                previous = self.applied_phase_sample
                self.applied_phase_sample = time, phase
                self.applied_cadence = ((phase-previous[1]) % actor.contract["phase_period_steps"]
                                        if previous and .019 <= time-previous[0] <= .021 else None)
            prior_profile = self.previous_profile
            climb_before = self.continuation
            cmd = super().command(pose, time, hits)
            nav = self.nav
            edge = tuple(nav.path[:2])
            desired = (cmd.vx, cmd.vy, nav.phase_rate, nav.heading_reference)
            transition = self.apply_transition_forecast(cmd, pose, time, edge, desired)
            if transition is not None:
                return transition
            runout = self.review_flat_runout(cmd, pose, time, edge, desired)
            if runout is not None:
                return runout
            flat_command = self.review_flat_heading(cmd, pose, time, edge, desired)
            if flat_command is not None:
                return flat_command
            active = (edge == self.profile_edge and nav.return_to is None and len(edge) == 2
                      and cmd.vx > .025 and abs(cmd.yaw_rate) < .005 and desired[3] is not None)
            grade = self.standing_grade(pose, 0.) if active else 0.
            if args.crest_support:
                self.review_crest(pose, time, edge, desired, active, grade)
            if args.wave_valley_support:
                self.review_wave_valley(pose, time, edge, desired, active, grade)
            if args.wave_valley_support:
                self.review_valley_support_duration(pose, time, edge, desired, active)
                self.review_independent_valley(pose, time, edge, desired, active, grade)
                self.review_wave_valley_intake(pose, time, edge, active)
            if args.review_valley_release:
                self.review_valley_cadence_dip(pose, time, edge, desired, active, grade)
                self.review_low_rate_valley_support(pose, time, edge, active)
            if args.review_valley_release:
                self.review_valley_release(pose, time, edge, active, grade)
            if args.review_wave_handoff:
                self.review_wave_handoff(pose, time, edge, desired, active, grade)
            if args.review_signed_wave_release:
                self.review_unheld_intake_crest(pose, time, edge, active, grade)
                self.review_intake_precrest_stall(pose, time, edge, active, grade)
                self.review_precrest_heading_reversal(pose, time, edge, active, grade)
                self.review_uphill_cadence_release(pose, time, edge, desired, active, grade)
                self.review_uphill_stall_support(pose, time, edge, desired, active, grade)
                self.review_low_crest_slip(pose, time, edge, desired, active, grade)
                self.review_long_crest_low_pace(pose, time, edge, active, grade)
                self.review_wave_followup(pose, time, edge, desired, active, grade)
            if args.guard_wave_toe:
                self.review_wave_toe(pose, time, edge, active, grade)
            if args.guard_wave_runout:
                self.review_wave_runout(pose, time, edge, desired, active)
            if args.guard_pit_exit:
                self.review_pit_exit(pose, time, edge, desired, active)
            if args.review_moving_pit:
                self.review_moving_pit(pose, time, edge, desired, active)
                self.review_rough_exit_momentum(pose, time, edge, desired, active)
            if args.review_shallow_rise:
                self.review_initial_shallow_lip(pose, time, edge, desired, active)
                self.review_pit_entry_momentum(pose, time, edge, desired, active)
                self.review_shallow_lip_momentum(pose, time, edge, active)
                self.review_late_shallow_lip(pose, time, edge, desired, active)
            if args.guard_optional_pit_forecast and self.review_optional_pit(pose, time, edge, desired, active):
                return self.ev.brake()
            if args.anticipate_steep_toe:
                self.review_early_descent_handoff(pose, time, edge, active)
                self.review_steep_descent_roll(pose, time, edge, active)
                self.review_descent_heading_margin(pose, time, edge, desired, active)
                self.review_descent_contact_bridge(pose, time, edge, desired, active)
                self.review_angled_toe_release(pose, time, edge, active)
                self.review_toe_rate_handoff(pose, time, edge, active)
                self.review_straight_descent_runout(pose, time, edge, cmd)
                self.review_steep_descent(pose, time, edge, active)
            if args.review_steep_ramp_entry:
                self.review_steep_ramp_entry(pose, time, edge, desired, active)
            if args.stable_ramp_continuation:
                self.review_climb_crest_handoff(pose, time, edge, desired, active, climb_before)
                self.review_steep_intake_bridge(pose, time, edge, desired, active)
                self.review_wave_entry_support_duration(pose, time, edge, active)
                self.review_steep_support_duration(pose, time, edge, active)
                self.review_steep_crest_support(pose, time, edge, active)
                self.review_steep_entry_footing(pose, time, edge, desired, active)
                self.review_steep_lateral_support(pose, time, edge, active)
                self.review_stalled_steep_climb(pose, time, edge, desired, active, grade)
                self.review_ramp_continuation(pose, time, edge, desired, active)
            descending = active and nav.surface == "down" and -10.5 <= grade <= -5.
            valley = active and time < nav.valley_until and -9. <= grade <= 6.
            if args.review_valley_release:
                self.review_valley_hold_expiry(pose, time, grade, edge, desired, active)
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
            if args.toe_support or args.valley_support or args.ascent_release_check or args.crest_support:
                cmd = self.toe_support(cmd, pose, time, grade, edge, prior_profile if active else None)
            return cmd

    with ExitStack() as patches:
        patches.enter_context(patch.object(sys, "argv", [sys.argv[0], *remaining]))
        patches.enter_context(patch.object(climb, "ContinuationPlanner", AscentHandover))
        import miniduck_precise_finish_evidence as finish_evidence

        patches.enter_context(patch.object(finish_evidence, "evidence_trial",
                                           with_dance_rehearsal(finish_evidence.evidence_trial)))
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
                                    mandatory_after=tuple(args.require_connector_after) if args.require_connector_after else None,
                                    compare_shallow_cost=args.observed_route_cost == "shallow-cost",
                                    guard_optional_pits=args.guarded_optional_pits,
                                    record_roll_retreat=args.record_roll_retreat)
                    if args.rgb_first_forks_model:
                        from rgb_hybrid import add_first_forks_camera

                        add_first_forks_camera(module, args.rgb_first_forks_model, patches)
                return module

            patches.enter_context(patch.object(precision, "load_module", load_with_trip_cost))
        return run_three_rounds.main()


if __name__ == "__main__":
    sys.argv.append("--finish-yaw-fallback")
    main()
