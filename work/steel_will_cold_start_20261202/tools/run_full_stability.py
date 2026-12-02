"""Revalidate the wave-stability and 20 ms finish controllers on the full course."""

import argparse
import json
from pathlib import Path
import shutil
from unittest.mock import patch

from miniduck_next_wave import configure, read, save, sha256
from miniduck_wave_stability import attach_prestance, attach_valley_reentry, uphill_connector


def scope_until_first_wave(navigator, condition):
    """Return to the proven controller once the first assisted wave is behind us."""
    assisted_command = navigator.command

    def command(pose, time, hits=None):
        if condition(pose, time):
            return assisted_command(pose, time, hits)
        return condition.original(pose, time, hits)

    navigator.command = command
    return navigator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "assets", "classroom", "archive", "out"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=1200)
    parser.add_argument("--scope", choices=("all_connectors", "first_wave"), default="all_connectors")
    args = parser.parse_args()
    args.initial_memory = args.archive / "01_route_ab/stable_warm/146308/stable_warm/stable_warm/memory_after.json"
    args.use_valley_lateral = False  # Match the released short-window stability candidate.
    args.course = "full"
    args.mode = "predict"
    args.bound_m = 0.
    args.fine_brake = True
    args.blocked = False
    configure(args.repo, args.classroom, args.assets)
    import evaluate as ev
    import numpy as np
    import steel_will_recovery as recovery
    from miniduck_precision_wave import run

    before = ev.run_case
    admitted_case = args.archive / "03_wave_stability" / f"valley_aligned_{args.seed}" / "stability.json"
    expected = read(admitted_case)
    if sha256(Path(__file__).with_name("miniduck_wave_stability.py")) != expected["controller_sha256"]:
        raise ValueError("The integration does not use the admitted short-window controller")
    if sha256(args.initial_memory) != expected["initial_memory_sha256"]:
        raise ValueError("The initial road memory differs from the controlled short-window experiment")
    if args.out.exists():
        raise FileExistsError(args.out)

    def wrapped(*call, **settings):
        create = settings["navigator_type"]
        nodes = read(args.out / "input/network.json")["nodes"]

        def factory(*p, **kw):
            navigator = create(*p, **kw)
            original = navigator.command
            navigator = attach_valley_reentry(attach_prestance(navigator, ev, align_nodes=nodes))
            if args.scope == "first_wave":
                limit = expected["wave_profile"][1] + .12

                def condition(pose, time):
                    if pose[0] >= limit:
                        condition.completed = True
                    return not condition.completed

                condition.completed = False
                condition.original = original
                scope_until_first_wave(navigator, condition)
            return navigator

        settings["navigator_type"] = factory
        return before(*call, **settings)

    class UphillSupportPriority(recovery.ToePacePreview):
        def command(self, command, max_vx=None, minimum_forecast_tilt=39.):
            edge = getattr(self.nav, "observed_descent_edge", None)
            if uphill_connector(self.nav) and edge == tuple(self.nav.path[:2]):
                self.selection = None
                self.until = -1.
                return command
            return super().command(command, max_vx, minimum_forecast_tilt)

    with patch.object(ev, "run_case", wrapped), patch.object(recovery, "ToePacePreview", UphillSupportPriority):
        run(args)

    for filename in ("run_full_stability.py", "miniduck_wave_stability.py"):
        shutil.copy2(Path(__file__).with_name(filename), args.out / filename)
    report = read(args.out / "precision/report.json")
    result = read(args.out / "result.json")
    actual_trace = args.out / "precision/trace.npz"
    short_trace = admitted_case.parent / str(args.seed) / "stable_warm/stable_warm/trace.npz"
    with np.load(short_trace, allow_pickle=False) as short, np.load(actual_trace, allow_pickle=False) as full:
        fields = {name: bool(np.array_equal(short[name], full[name][:len(short[name])]))
                  for name in ("path", "qpos", "phase")}
        prefix = {"exact": all(fields.values()), "fields": fields, "through_s": 215.}
    nav = report["full_course_audit"]
    evidence = {
        **result, "controller_scope": args.scope, "initial_memory_sha256": sha256(args.initial_memory),
        "short_window_prefix": prefix, "trace_sha256": sha256(actual_trace),
        "slope_segments_passed": len(nav["supported_slopes"]), "slope_segments_required": len(nav["required_slopes"]),
        "mandatory_pits_passed": len(nav["supported_pits"]), "mandatory_pits_required": len(nav["required_pits"]),
        "navigation_gates": report["independent_memory_finish"]["gates"],
        "fall_reason": report["fall_reason"],
    }
    save(args.out / "full_stability.json", evidence)
    print(json.dumps({k: evidence[k] for k in (
        "seed", "stop_s", "fell", "collision", "full_route_and_dance_pass", "short_window_prefix"
    )}), flush=True)


if __name__ == "__main__":
    main()
