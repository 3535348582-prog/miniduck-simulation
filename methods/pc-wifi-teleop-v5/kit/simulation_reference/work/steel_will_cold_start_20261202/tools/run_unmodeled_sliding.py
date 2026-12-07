"""Evaluate a low-friction world while the controller forecasts nominal friction."""

import argparse
from contextlib import ExitStack
from copy import copy
from pathlib import Path
import sys
from unittest.mock import patch

from miniduck_next_wave import read, save, sha256
import run_combined_recovery
import run_transition


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--friction-reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    settings, remaining = parser.parse_known_args()
    reference = read(settings.friction_reference)
    if reference["condition"] != "sliding90" or reference["explicit_pair_ids"]:
        parser.error("Use a sliding90 receipt with the same geometry and no explicit contact pairs")

    configure = run_transition.configure
    models = None
    calls = {"live_steps": 0, "predictive_steps": 0}
    coefficient_pairs = {}

    with ExitStack() as patches:
        def configure_trial(*paths):
            configure(*paths)
            import evaluate as ev

            build = ev.build_world
            step = ev.mujoco.mj_step
            forward = ev.mujoco.mj_forward

            def build_models(layout, *, decorate=None):
                nonlocal models
                nominal = build(layout, decorate=decorate)
                physical = copy(nominal)
                for name, (before, after) in reference["geom_sliding"].items():
                    index = nominal.geom(name).id
                    if abs(nominal.geom_friction[index, 0] - before) > 1e-12 or not 0. < after < before:
                        raise ValueError(f"Friction receipt does not match geometry {name}")
                    physical.geom_friction[index, 0] = after
                    coefficient_pairs[name] = [float(nominal.geom_friction[index, 0]),
                                               float(physical.geom_friction[index, 0])]
                if any(before == after for before, after in coefficient_pairs.values()):
                    raise ValueError("The two models must retain distinct friction")
                models = nominal, physical
                return nominal

            def step_for_data(model, data, *args, **kwargs):
                if models is not None and model is models[0]:
                    if data is ev.A.data:
                        calls["live_steps"] += 1
                        return step(models[1], data, *args, **kwargs)
                    calls["predictive_steps"] += 1
                return step(model, data, *args, **kwargs)

            def forward_for_data(model, data, *args, **kwargs):
                if models is not None and model is models[0] and data is ev.A.data:
                    return forward(models[1], data, *args, **kwargs)
                return forward(model, data, *args, **kwargs)

            patches.enter_context(patch.object(ev, "build_world", build_models))
            patches.enter_context(patch.object(ev.mujoco, "mj_step", step_for_data))
            patches.enter_context(patch.object(ev.mujoco, "mj_forward", forward_for_data))

        patches.enter_context(patch.object(run_transition, "configure", configure_trial))
        patches.enter_context(patch.object(sys, "argv", [sys.argv[0], *remaining, "--out", str(settings.out)]))
        run_combined_recovery.main()

    if min(calls.values()) <= 0:
        raise RuntimeError("Expected both live motion and predictive physics")
    save(settings.out / "friction_model_receipt.json",
         {"geom_sliding_prediction_and_live": coefficient_pairs, "calls": calls,
          "reference_sha256": sha256(settings.friction_reference), "runner_sha256": sha256(Path(__file__))})


if __name__ == "__main__":
    main()
