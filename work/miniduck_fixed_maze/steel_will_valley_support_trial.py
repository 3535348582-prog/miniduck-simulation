"""Paired native experiments for lateral support in the wave-valley approach."""

import argparse
from contextlib import nullcontext
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
from unittest.mock import patch


VARIANTS = ("reference", "capture", "capture_transitions", "capture_exit_cap",
            "foot_placement", "pace_preview", "guarded_pace", "guarded_capture")
CONTROLLER_SHA = "4996d19e0061c4b6548b206c4006ceb3885295f6bf3d7c2e4bdb91c7a421ad57"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    instance = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(instance)
    return instance


def wave_exit(path, np):
    x = -18.26
    crossings = np.flatnonzero((path[:-1, 1] < x) & (path[1:, 1] >= x))
    for i in crossings:
        a, b = path[i:i + 2]
        portion = (x - a[1]) / (b[1] - a[1])
        y = a[2] + portion * (b[2] - a[2])
        if -1.46 < y < -.7:
            return dict(t_s=float(a[0] + portion * (b[0] - a[0])), y_m=float(y))
    return None


def with_lateral_support(recovery, simulator, engine, np, variant):
    base = recovery.EarlyDescentRecovery

    class LateralSupport(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.valley_active = False
            self.capture_allowed = True

        def __call__(self, obs):
            transition_until = self.nav.valley_until
            if variant in {"capture_transitions", "guarded_capture"}:
                transition_until = max(transition_until, self.nav.toe_until)
            self.valley_active = simulator.data.time <= transition_until + .24
            self.capture_allowed = variant != "guarded_capture"
            self.perturbations = base.perturbations
            if self.valley_active and variant == "foot_placement":
                # The left and right hip roll joints can move independently.
                # Let the preview select the stance/swing assignment and sign.
                units = np.eye(10, dtype=np.float32)[[1, 6]]
                self.perturbations += tuple(sign * v for sign in (-.36, .36) for v in units)
            return super().__call__(obs)

        def evaluate(self, command, reference, residual, *args, **kwargs):
            result = super().evaluate(command, reference, residual, *args, **kwargs)
            if variant == "guarded_capture" and self.valley_active and not self.capture_allowed:
                if not np.any(residual) and result[1] >= 48.:
                    # Use the existing descent warning level. Stable predicted
                    # motion follows the original score and action sequence.
                    self.capture_allowed = True
                    result = super().evaluate(command, reference, residual, *args, **kwargs)
            return result

        def support_risk(self, data, forward_x, forward_y):
            current_risk = super().support_risk(data, forward_x, forward_y)
            if not self.valley_active or not self.capture_allowed or variant == "foot_placement":
                return current_risk
            contacts = [
                contact.pos for contact in data.contact
                if contact.dist <= 0 and (
                    (contact.geom1 in self.feet and contact.geom2 in self.support)
                    or (contact.geom2 in self.feet and contact.geom1 in self.support)
                )
            ]
            if not contacts:
                return current_risk
            engine.mj_subtreeVel(simulator.model, data)
            root = int(simulator.model.jnt_bodyid[simulator.model.joint("floating_base").id])
            center = data.subtree_com[root]
            velocity = data.subtree_linvel[root]
            feet = np.asarray(contacts)
            settle_time = math.sqrt(max(.06, center[2] - feet[:, 2].mean()) / 9.81)
            side = np.asarray((-forward_y, forward_x))
            capture = float((center[:2] + settle_time * velocity[:2]) @ side)
            support = feet[:, :2] @ side
            outside = max(float(support.min()) - capture, capture - float(support.max()), 0.)
            return current_risk + 1.35 * (max(0., outside - .018) / .055) ** 2

    return LateralSupport


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("variant", choices=VARIANTS)
    cli.add_argument("seeds", nargs="+", type=int)
    cli.add_argument("--classroom", type=Path, required=True)
    cli.add_argument("--previous", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seconds", type=int, default=290)
    cli.add_argument("--full-course", action="store_true")
    cli.add_argument("--live-finish", action="store_true")
    args = cli.parse_args()
    if args.live_finish and not args.full_course:
        cli.error("--live-finish requires --full-course")
    args.classroom = args.classroom.resolve()
    args.previous = args.previous.resolve()
    args.out = args.out.resolve()
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

    import numpy as np
    import evaluate as ev
    import steel_will_curriculum as course
    import steel_will_recovery as recovery
    from steel_will_memory_recheck_trial import run

    hashes = dict(script_sha256=ev.sha(Path(__file__)),
                  curriculum_sha256=ev.sha(Path(course.__file__)),
                  recovery_sha256=ev.sha(Path(recovery.__file__)))
    previous = args.previous
    archived_source = previous / "speed_gate/source/steel_will_dp6.py"
    if ev.sha(archived_source) != CONTROLLER_SHA:
        raise ValueError("Unexpected archived speed controller")
    speed = module(archived_source)
    early = module(previous / "source/sample_seeds.py")
    source = previous.parent / "level_10_choice_v3_native_swapped_sides_20261130"
    graph = read(source / "b_closed/network.json")
    graph.update(merge_slow=True, merge_lateral_m=.15, merge_speed_m_s=.055, merge_turn_lead_m=.10)
    if args.variant in {"pace_preview", "guarded_pace"}:
        graph["valley_pace_preview"] = True
    if args.variant == "guarded_pace":
        graph["valley_risk_gate_deg"] = 55.
    if args.variant == "capture_exit_cap":
        graph["limit_toe_preview_pace"] = True
    change = recovery.EarlyDescentRecovery
    if args.variant in {"capture", "capture_transitions", "capture_exit_cap",
                        "foot_placement", "guarded_capture"}:
        change = with_lateral_support(recovery, ev.A, ev.mujoco, np, args.variant)
    if args.live_finish:
        evidence = module(previous / "full_route_memory/steel_will_memory_finish_live.py")
        walls = {tuple(edge) for edge in read(source / "memory_before.json")["walls"]}
        assess = patch.object(course, "trial", evidence.evidence_trial(course.trial, walls))
    else:
        assess = nullcontext()
    for seed in args.seeds:
        folder = args.out / f"{args.variant}_{args.seconds}" / str(seed)
        inputs = folder / "input"
        inputs.mkdir(parents=True, exist_ok=False)
        shutil.copy2(source / "b_closed/layout.json", inputs / "layout.json")
        shutil.copy2(source / "memory_before.json", folder / "memory_before.json")
        (inputs / "network.json").write_text(json.dumps(graph), encoding="utf-8")
        with (
            patch.object(course, "make_pilot", speed.make_pilot),
            patch.object(recovery, "EarlyDescentRecovery", change),
            assess,
        ):
            with patch.object(course, "make_pilot", early.early_factory(graph)):
                run((args.variant, inputs, folder, args.classroom, seed, args.seconds),
                    full_course=args.full_course)
        target = folder / args.variant
        report = read(target / "report.json")
        summary = read(target / "summary.json")
        with np.load(target / "trace.npz", allow_pickle=False) as trace:
            path = trace["path"]
            exit_point = wave_exit(path, np)
        result = dict(seed=seed, variant=args.variant, seconds=report["seconds"],
                      first_wave_exit=exit_point, fell=report["fell"], collision=report["collision"],
                      fall_reason=report["fall_reason"], peak_tilt_deg=report["max_tilt_deg"],
                      final_xy=report["final_xy"], reached=report["goal_reached"],
                      audit=summary.get("full_course_audit"), actor_sha256=summary["actor_sha256"],
                      live_finish=report.get("independent_memory_finish"),
                      layout_sha256=ev.sha(inputs / "layout.json"),
                      memory_sha256=ev.sha(folder / "memory_before.json"),
                      controller_sha256=CONTROLLER_SHA, **hashes)
        (folder / "outcome.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
