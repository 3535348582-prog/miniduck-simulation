"""Run one physical perturbation using the frozen full-course controller."""

import argparse
from contextlib import ExitStack
import math
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

from miniduck_next_wave import save, sha256
import run_b2_exit_guard
import run_transition


def main(run=run_b2_exit_guard.main):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stress", required=True, choices=("sliding90", "delay20"))
    parser.add_argument("--out", type=lambda value: Path(value).resolve(), required=True)
    settings, remaining = parser.parse_known_args()
    out = settings.out
    configure = run_transition.configure

    with ExitStack() as patches:
        def configure_stress(*paths):
            configure(*paths)
            import evaluate as ev

            build = ev.build_world

            def perturbed_build(layout, *, decorate=None):
                def decorate_model(spec, layout):
                    if decorate is not None:
                        decorate(spec, layout)
                    if settings.stress == "delay20":
                        samples = math.ceil(.020 / spec.option.timestep) + 3
                        for actuator in spec.actuators:
                            actuator.nsample = samples
                            actuator.delay = .020
                            actuator.interp = 0

                model = build(layout, decorate=decorate_model)
                details = {"condition": settings.stress, "mujoco": ev.mujoco.__version__,
                           "physics_step_s": float(model.opt.timestep),
                           "source_sha256": sha256(Path(__file__))}
                if settings.stress == "sliding90":
                    floor = {i for i in range(model.ngeom)
                             if model.geom(i).name == "rough_ground" or model.geom(i).name.startswith(
                                 ("grade_", "steel_deck_"))}
                    feet = {model.geom(f"{side}_foot_bottom_tpu").id for side in ("left", "right")}
                    if not floor or len(feet) != 2:
                        raise ValueError("Missing physical terrain or feet")
                    details["geom_sliding"] = {}
                    for idx in sorted(feet | floor):
                        name = model.geom(idx).name
                        before = float(model.geom_friction[idx, 0])
                        model.geom_friction[idx, 0] *= .90
                        details["geom_sliding"][name] = [before, float(model.geom_friction[idx, 0])]
                    details["explicit_pair_ids"] = []
                    for idx, (left, right) in enumerate(zip(model.pair_geom1, model.pair_geom2)):
                        contact = {int(left), int(right)}
                        if contact & feet and contact & floor:
                            model.pair_friction[idx, :2] *= .90
                            details["explicit_pair_ids"].append(idx)
                else:
                    if not (model.nu and model.nhistory > 0 and (model.actuator_historyadr >= 0).all()
                            and (model.actuator_delay == .020).all()):
                        raise ValueError("Compiled motor delays did not match the test")
                    details.update(delay_s=model.actuator_delay.tolist(), history_size=int(model.nhistory))
                save(out / "physics_stress.json", details)
                shutil.copy2(Path(__file__), out / Path(__file__).name)
                return model

            patches.enter_context(patch.object(ev, "build_world", perturbed_build))

        patches.enter_context(patch.object(run_transition, "configure", configure_stress))
        patches.enter_context(patch.object(sys, "argv", [sys.argv[0], *remaining, "--out", str(out)]))
        run()


if __name__ == "__main__":
    main()
