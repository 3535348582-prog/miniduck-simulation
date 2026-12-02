"""Screen valley pace changes from real native integration snapshots."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from miniduck_next_wave import configure, read


def init_model(layout, ev):
    from steel_will import assemble

    model = assemble(layout, ev.build_world)
    with patch.object(ev.r4_terrain, "model_for_acceptance", return_value=model):
        ev.r4_profile.init_custom("flat")
    ev.A.walls.update(model.geom(name).id for name in ev.wall_names(layout))
    if layout["terrain"].get("planar_ramps"):
        ev.A.ground.extend(i for i in range(model.ngeom) if model.geom(i).name.startswith("grade_"))
    else:
        ev.A.ground.append(model.geom("rough_ground").id)


def run_case(folder, x_window, ev, actor, *, lane_y=-1.08, spacing=1, horizon=63, pace_options=None):
    import numpy as np
    from heading_nav import ground_height
    from slope_preview import BalancePreview, STATE

    init_model(read(folder / "layout.json"), ev)
    nav = SimpleNamespace(preview_progress_weight=8.)
    preview = BalancePreview(actor, nav)
    preview.initialize()
    with np.load(folder / "trace.npz", allow_pickle=False) as sample:
        indexes = np.flatnonzero((sample["snapshot_metadata"][:, 1] >= x_window[0])
                                 & (sample["snapshot_metadata"][:, 1] <= x_window[1])
                                 & (abs(sample["snapshot_metadata"][:, 2] - lane_y) < .20))[::spacing]
        path = sample["path"]
        qpos = sample["qpos"]
        snapshots = sample["snapshot_state"][indexes]
        actions = sample["snapshot_actions"][indexes]
        metadata = sample["snapshot_metadata"][indexes]
    for state, offsets, row in zip(snapshots, actions, metadata):
        clock, x, y, heading, phase, cadence, vx, vy, yaw = row
        if abs(yaw) >= .005 or vx <= .02:
            continue
        ev.mujoco.mj_setState(ev.A.model, ev.A.data, state, STATE)
        ev.mujoco.mj_forward(ev.A.model, ev.A.data)
        actor.reset()
        actor.phase, actor.actions = phase, offsets.copy()
        matrix = ev.A.data.site_xmat[ev.A.imu].reshape(3, 3)
        pitch = float(math.degrees(math.atan2(-matrix[2, 0], matrix[2, 2])))
        pitch_rate = float(np.degrees(ev.A.sensor("gyro")[1]))
        support = [float(v) for v in ev.A.contacts()]
        speed = float(np.dot(ev.A.data.qvel[:2], [math.cos(heading), math.sin(heading)]))
        direction = np.array((math.cos(heading), math.sin(heading)))
        pos = np.array((x, y))
        z = float(ev.A.data.qpos[2]) + .35
        height = [ground_height(*(pos + direction * dx), z) for dx in (-.16, 0., .12, .24, .40)]
        preview.state[:] = state
        zero = np.zeros(10, dtype=np.float32)
        choices = {"actual": (vx, cadence)}
        if pace_options is None:
            pace_options = [(cap, rate) for cap in (.032, .040, .052) for rate in (.88, 1.05, 1.24)]
        for cap, rate in pace_options:
            choices[f"{cap:.3f}/{rate:.2f}"] = (cap, rate)
        forecasts = {}
        for label, (cap, rate) in choices.items():
            cost, worst = preview.evaluate(np.array((cap, vy, yaw)), heading, zero, horizon,
                                           rate=rate, steady_rate=rate)
            advance = float(np.dot(preview.data.qpos[:2] - pos, direction))
            forecasts[label] = [round(cost, 3), round(worst, 2), round(advance, 3)]
        window = (path[:, 0] > clock) & (path[:, 0] <= clock + horizon * .02)
        roll_part, pitch_part = qpos[window, 4:6].T
        actual_peak = None if not len(roll_part) else round(float(np.degrees(np.arccos(np.clip(
            1. - 2. * (roll_part ** 2 + pitch_part ** 2), -1., 1.))).max()), 2)
        cue = None if None in height else [round(height[0] - height[1], 4), round(height[-1] - min(height[2:4]), 4),
                                           round(height[-1] - height[-2], 4)]
        yield {"case": folder.parent.name, "t": round(clock, 2), "x": round(x, 4), "pitch_deg": round(pitch, 2),
               "pitch_rate_dps": round(pitch_rate, 2), "forward_m_s": round(speed, 3), "support": support,
               "terrain_cue": cue, "recorded_peak_1p26s_deg": actual_peak, "forecast": forecasts,
               "horizon_s": horizon * .02}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "assets", "classroom", "stage"):
        parser.add_argument("--" + name, required=True, type=lambda x: Path(x).resolve())
    args = parser.parse_args()
    configure(args.repo, args.classroom, args.assets)
    import evaluate as ev

    actor = ev.RebuiltHeadingPolicy.load(ev.BASE, ev.CONTRACT)
    cases = ("stress_cold_146308", "flat112_149053", "terrain_146308", "terrain_149053", "stress_shift_149053")
    for name in cases:
        for row in run_case(args.stage / name / "precision", (-8.79, -8.43), ev, actor):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
