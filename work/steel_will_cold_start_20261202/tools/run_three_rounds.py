"""Run the existing native course with isolated verification options."""

import argparse
from contextlib import ExitStack
import math
import sys
from unittest.mock import patch

import miniduck_precision_wave as precision
import run_climb_continuation
import run_transition
import run_unmodeled_sliding


def install_mild_pace(nav, ev, bonus):
    from heading_nav import ground_height

    steer = nav.steer
    previously_on = False
    sample_offsets = (-.07, 0., .08, .16, .23)

    def command(yaw, desired, speed, rate=1., turn_limit=None):
        nonlocal previously_on
        data = ev.A.data
        time = round(float(data.time), 2)
        uphill = nav.surface == "up" and speed == .067
        downhill = nav.surface == "down" and speed == .042
        active = False
        if ((uphill or downhill) and len(nav.path) >= 2 and nav.path[1] != "finish"
                and nav.return_to is None and abs(ev.wrap(desired-yaw)) < .12
                and abs(yaw) < .18
                and time >= max(nav.toe_until, nav.rough_until, nav.valley_until,
                                nav.plateau_support_until, nav.plateau_descent_until)
                and data.site_xmat[ev.A.imu, 8] >= math.cos(math.radians(24.))):
            x, y, z = map(float, data.qpos[:3])
            heights = [ground_height(x+d, y, z+.35) for d in sample_offsets]
            if None not in heights:
                sign = 1 if uphill else -1
                grades = [sign*math.degrees(math.atan2(h1-h0, d1-d0))
                          for d0, d1, h0, h1 in zip(sample_offsets, sample_offsets[1:], heights, heights[1:])]
                active = all(4.5 <= grade <= 7.25 for grade in grades)
                if active and not previously_on:
                    nav.event("confirmed_mild_pace", time, (x, y, float(yaw)),
                              edge=list(nav.path[:2]), grade_deg=grades, extra_m_s=bonus)
        previously_on = active
        return steer(yaw, desired, speed + bonus if active else speed, rate, turn_limit)

    nav.steer = command


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fast-brake", action="store_true")
    parser.add_argument("--start-yaw-offset-deg", type=float, default=0.)
    parser.add_argument("--finish-shift-m", type=float, default=0.)
    parser.add_argument("--mild-pace-bonus", type=float, default=0.)
    args, rest = parser.parse_known_args()
    if not (-5. <= args.start_yaw_offset_deg <= 5. and -.20 <= args.finish_shift_m <= .20
            and 0. <= args.mild_pace_bonus <= .006):
        parser.error("Use the bounded course perturbations")
    original_read = run_transition.read
    original_install = run_transition.add_transition_control

    def fixture(path):
        value = original_read(path)
        if (path.parts[-3:-1] == ("level_10_choice_v3_native_swapped_sides_20261130", "b_closed")
                and path.name == "layout.json" and (args.start_yaw_offset_deg or args.finish_shift_m)):
            # The final straight uses the physical goal independently of the
            # road-network endpoint. Keep the empty road memory compatible.
            value["start_xy_yaw"][2] += math.radians(args.start_yaw_offset_deg)
            value["finish_line_x"] += args.finish_shift_m
        return value

    def install(nav, ev, *positional):
        original_install(nav, ev, *positional)
        if args.mild_pace_bonus:
            install_mild_pace(nav, ev, args.mild_pace_bonus)
        return nav

    with ExitStack() as patches:
        patches.enter_context(patch.object(sys, "argv", [sys.argv[0], *rest]))
        patches.enter_context(patch.object(precision, "FAST_BRAKE_FORECAST", args.fast_brake))
        patches.enter_context(patch.object(run_transition, "read", fixture))
        if args.mild_pace_bonus:
            patches.enter_context(patch.object(run_transition, "add_transition_control", install))
        run = run_climb_continuation.main
        if "--friction-reference" in rest:
            original = run_unmodeled_sliding.run_combined_recovery.main

            def blinded():
                # Restore the downstream entry point before entering it.
                with patch.object(run_unmodeled_sliding.run_combined_recovery, "main", original):
                    run()

            with patch.object(run_unmodeled_sliding.run_combined_recovery, "main", blinded):
                run_unmodeled_sliding.main()
        else:
            run()


if __name__ == "__main__":
    main()
