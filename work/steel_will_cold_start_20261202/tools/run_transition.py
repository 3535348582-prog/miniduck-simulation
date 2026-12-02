"""Evaluate terrain-driven handover and isolate individual slope interventions."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

from miniduck_next_wave import configure, read, save, sha256, shifted_layout
from miniduck_wave_stability import attach_prestance, attach_valley_reentry, uphill_connector


class FirstWaveHandover:
    def __init__(self, navigator, ev):
        self.navigator = navigator
        self.ev = ev
        self.edge = None
        self.second_ascent = False
        self.final_descent = False
        self.contacts_seen = [None, None]
        self.flat_since = None
        self.release = None

    def observe(self, pose, time, hits, events):
        import numpy as np
        from heading_nav import ground_height

        nav = self.navigator
        for event in events:
            if event["event"] == "preslope_stand_started" and self.edge is None:
                self.edge = tuple(event["edge"])
            if event["event"] == "valley_second_ascent_support" and tuple(event["edge"]) == self.edge:
                self.second_ascent = True
        if self.edge is None:
            return
        current = tuple(nav.path[:2])
        if current != self.edge:
            self.finish(pose, time, "connector_left")
            return
        if self.second_ascent and nav.surface == "down" and nav.near_grade < -4.4:
            self.final_descent = True
        if not self.final_descent:
            return
        for foot, touching in enumerate(self.ev.A.contacts()):
            if touching:
                self.contacts_seen[foot] = time
        if hits is None:
            return
        ready = nav.surface == "flat" and nav.heading_reference is not None
        if ready:
            direction = np.array((math.cos(nav.heading_reference), math.sin(nav.heading_reference)))
            offsets = (-.12, 0., .12, .24)
            xy = np.array(pose[:2])
            sensor_z = float(self.ev.A.data.qpos[2]) + .35
            heights = [ground_height(*(xy + direction * x), sensor_z) for x in offsets]
            ready = None not in heights and max(heights) - min(heights) <= .012
        if not ready:
            self.flat_since = None
            return
        if self.flat_since is None:
            self.flat_since = time
        upright = float(self.ev.A.data.site_xmat[self.ev.A.imu, 8]) > math.cos(math.radians(40.))
        support = all(stamp is not None and time - stamp <= .45 for stamp in self.contacts_seen)
        if time - self.flat_since >= .19 and upright and support:
            self.finish(pose, time, "flat_confirmed_with_recent_both_feet_support")

    def finish(self, pose, time, reason):
        self.release = {"time_s": time, "xy": list(pose[:2]), "edge": list(self.edge), "reason": reason}
        self.navigator.event("wave_assist_released", time, pose, edge=list(self.edge), reason=reason)


def add_transition_control(navigator, ev, nodes, args, expected, evidence):
    original = navigator.command
    attach_prestance(navigator, ev, align_nodes=nodes)
    with_stand = navigator.command
    stand_enabled = False

    def selective_stand(pose, time, hits=None):
        controller = with_stand if stand_enabled else original
        return controller(pose, time, hits)

    navigator.command = selective_stand
    attach_valley_reentry(navigator)
    with_valley = navigator.command
    navigator.transition_valley_enabled = False
    handover = FirstWaveHandover(navigator, ev) if args.scope == "terrain" else None
    legacy_limit = expected["wave_profile"][1] + .12 if args.scope == "legacy" else None
    legacy_done = False

    if args.flat_speed is not None:
        clear_flat = navigator.clear_flat

        def after_handover(*values):
            if handover.release is None:
                return False
            clear = clear_flat(*values)
            if clear:
                evidence["verified_flat_pace_ticks"] = evidence.get("verified_flat_pace_ticks", 0) + 1
            return clear

        navigator.clear_flat = after_handover

    def command(pose, time, hits=None):
        nonlocal legacy_done, stand_enabled
        if handover is not None:
            first = handover.release is None
        else:
            legacy_done |= pose[0] >= legacy_limit
            first = not legacy_done
        in_test = args.test_edge is not None and tuple(navigator.path[:2]) == tuple(args.test_edge)
        if in_test and "test_entry" not in evidence:
            evidence["test_entry"] = {"time_s": time, "xy": list(pose[:2])}
        stand_enabled = first or (in_test and args.ablation in ("stand", "both"))
        use_valley = first or (in_test and args.ablation in ("valley", "both"))
        navigator.transition_valley_enabled = use_valley
        event_start = len(navigator.events)
        response = (with_valley if use_valley else selective_stand)(pose, time, hits)
        if handover is not None and first:
            handover.observe(pose, time, hits, navigator.events[event_start:])
            if handover.release is not None:
                evidence["handover"] = handover.release
        return response

    navigator.command = command
    return navigator


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "assets", "classroom", "archive", "out"):
        cli.add_argument("--" + name, required=True, type=lambda x: Path(x).resolve())
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--scope", choices=("terrain", "legacy"), default="terrain")
    cli.add_argument("--horizon", type=int, default=1200)
    cli.add_argument("--test-edge", nargs=2)
    cli.add_argument("--ablation", choices=("none", "stand", "valley", "both"), default="none")
    cli.add_argument("--memory", type=lambda x: Path(x).resolve())
    cli.add_argument("--shift-first-wall", action="store_true")
    cli.add_argument("--flat-speed", type=float, help="Clear flat ground pace after the terrain-based handover")
    cli.add_argument("--smoke", action="store_true", help="Run a ten-second native input and physics check")
    args = cli.parse_args()
    if args.ablation != "none" and args.test_edge is None:
        cli.error("--ablation needs --test-edge")
    if args.flat_speed is not None and (args.scope != "terrain" or not .105 <= args.flat_speed <= .120):
        cli.error("--flat-speed needs terrain scope and a pace between .105 and .120 m/s")
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.smoke:
        args.horizon = 10
    configure(args.repo, args.classroom, args.assets)
    import numpy as np
    import evaluate as ev
    import steel_will_recovery as recovery
    import miniduck_precision_wave as precision

    args.initial_memory = args.memory or args.archive / "01_route_ab/stable_warm/146308/stable_warm/stable_warm/memory_after.json"
    args.use_valley_lateral = False
    args.course, args.mode, args.bound_m, args.fine_brake, args.blocked = "full", "predict", 0., True, False
    admitted = args.archive / "03_wave_stability" / f"valley_aligned_{args.seed}" / "stability.json"
    expected = read(admitted) if admitted.is_file() else None
    if expected is None and args.scope == "legacy":
        cli.error("Legacy scope requires an admitted trial for its fixed cutoff")
    if expected is not None and sha256(Path(__file__).with_name("miniduck_wave_stability.py")) != expected["controller_sha256"]:
        raise ValueError("The underlying slope controller must match the accepted version")
    before = ev.run_case
    evidence = {}

    def wrapped(*call, **settings):
        factory = settings["navigator_type"]
        nodes = read(args.out / "input/network.json")["nodes"]
        settings["navigator_type"] = lambda *p, **kw: add_transition_control(factory(*p, **kw), ev, nodes, args, expected, evidence)
        return before(*call, **settings)

    class UphillSupportPriority(recovery.ToePacePreview):
        def command(self, command, max_vx=None, minimum_forecast_tilt=39.):
            if (getattr(self.nav, "transition_valley_enabled", False) and uphill_connector(self.nav)
                    and self.nav.observed_descent_edge == tuple(self.nav.path[:2])):
                self.selection = None
                self.until = -1.
                return command
            return super().command(command, max_vx, minimum_forecast_tilt)

    def read_inputs(path):
        value = read(path)
        source = path.parts[-3:-1] == ("level_10_choice_v3_native_swapped_sides_20261130", "b_closed")
        if source and args.shift_first_wall and path.name == "layout.json":
            return shifted_layout(value, read(path.with_name("network.json")))
        if source and args.flat_speed is not None and path.name == "network.json":
            value.update(clear_flat_speed_m_s=args.flat_speed, clear_flat_balance_guard=True)
        return value

    with (patch.object(ev, "run_case", wrapped), patch.object(recovery, "ToePacePreview", UphillSupportPriority),
          patch.object(precision, "read", read_inputs)):
        precision.run(args)
    row = read(args.out / "precision/report.json")
    result = read(args.out / "result.json")
    trail = args.out / "precision/trace.npz"
    evidence.update(result, scope=args.scope, ablation=args.ablation, test_edge=args.test_edge, flat_speed_m_s=args.flat_speed,
                    fall_reason=row["fall_reason"], max_tilt_deg=row["max_tilt_deg"],
                    initial_memory_sha256=sha256(args.initial_memory), trace_sha256=sha256(trail))
    with np.load(trail, allow_pickle=False) as actual:
        if expected and not args.shift_first_wall and evidence["initial_memory_sha256"] == expected["initial_memory_sha256"]:
            short_trace = admitted.parent / str(args.seed) / "stable_warm/stable_warm/trace.npz"
            with np.load(short_trace, allow_pickle=False) as prior:
                evidence["accepted_prefix"] = {
                    name: bool(np.array_equal(actual[name][:len(prior[name])], prior[name][:len(actual[name])]))
                    for name in ("path", "qpos", "phase")
                }
        if args.smoke:
            path = actual["path"]
            evidence["smoke_pass"] = bool(row["seconds"] >= 9.98 and not row["fell"] and not row["collision"]
                                          and np.isfinite(path).all() and path[-1, 1] - path[0, 1] >= .10)
    save(args.out / "transition.json", evidence)
    display = ("seed", "fell", "stop_s", "max_tilt_deg", "final_line_depth_m", "full_route_and_dance_pass",
               "handover", "accepted_prefix", "test_entry", "smoke_pass", "verified_flat_pace_ticks")
    print(json.dumps({key: evidence[key] for key in display if key in evidence}), flush=True)
    if args.smoke and not evidence["smoke_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
