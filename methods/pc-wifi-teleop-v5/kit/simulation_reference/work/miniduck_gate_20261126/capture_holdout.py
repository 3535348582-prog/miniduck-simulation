"""Capture a full native snapshot at the 7-degree crest (u ~ 0.55-0.70 m).

Reuses the capture/restore pattern of miniduck_fixed_maze/center_exit_tail_probe.py.
Saves MuJoCo integration state, warmstart, policy/nav/preview state, phase, and a
rolling action history; exits immediately after writing. Frozen files untouched.
"""

import argparse
import copy
import json
import os
import pickle
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
WORK = PROJECT / "work"


def configure(classroom, runtime_assets):
    assets = WORK / "miniduck_native_gate_20261123"
    os.environ.update(
        MINIDUCK_ROOT=str(runtime_assets),
        MINIDUCK_TRAINING=str(classroom),
        MINIDUCK_ASSET_ROOT=str(classroom),
        MINIDUCK_XML_DIR=str(classroom / "training/adapted/playground/open_duck_mini_v2/xmls"),
        OPENBLAS_NUM_THREADS="1",
    )
    sys.path[:0] = [str(WORK / "miniduck_fixed_maze"), str(WORK), str(assets),
                    str(WORK / "slope10_final_candidate_v1_20261123"),
                    str(classroom / "training")]


class CaptureFinished(Exception):
    pass


def mutable_state(obj, omit):
    return copy.deepcopy({k: v for k, v in vars(obj).items()
                          if k not in omit and not callable(v)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classroom", type=Path, required=True)
    parser.add_argument("--runtime-assets", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--x-min", type=float, default=2.61)
    parser.add_argument("--x-max", type=float, default=2.76)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    configure(args.classroom, args.runtime_assets)
    import center_exit_recovery as recovery
    import center_exit_test as course

    layout = json.loads(course.MAP.read_text(encoding="utf-8"))
    band7 = next(b for b in layout["terrain"]["grade_bands"] if b["degrees"] == 7)
    lo, hi = band7["y_bounds"]

    class CapturePilot(recovery.RecoveringCenterPilot):
        use_preview = sequence_driving = True
        action_log = None

        def configure_policy(self, actor):
            super().configure_policy(actor)
            self.capture_actor = actor
            self.action_log = []
            preview = self.preview
            original = actor.infer

            def infer(obs):
                action = original(obs)
                self.action_log.append({
                    "t": float(course.A.data.time),
                    "obs": course.np.asarray(obs, course.np.float64).copy(),
                    "action": course.np.asarray(action, course.np.float64).copy(),
                    "targets": course.np.asarray(getattr(actor, "targets", ()), course.np.float64).copy(),
                    "phase": int(getattr(actor, "phase", -1)),
                })
                if len(self.action_log) > 64:
                    self.action_log.pop(0)
                return action

            actor.infer = infer
            self.preview = preview

        def command(self, pose, t, hits=None):
            if args.x_max >= pose[0] >= args.x_min and lo <= pose[1] <= hi:
                data = course.A.data
                integration = course.np.empty(course.mujoco.mj_stateSize(
                    course.A.model, course.mujoco.mjtState.mjSTATE_INTEGRATION))
                course.mujoco.mj_getState(course.A.model, data, integration,
                                          course.mujoco.mjtState.mjSTATE_INTEGRATION)
                saved = {
                    "seed": args.seed, "tick": int(round(t / .02)), "time": float(data.time),
                    "pose": tuple(float(v) for v in pose), "qpos": data.qpos.copy(),
                    "qvel": data.qvel.copy(), "qacc": data.qacc.copy(),
                    "warmstart": data.qacc_warmstart.copy(),
                    "integration": integration,
                    "map_sha256": course.sha(course.MAP), "actor_sha256": course.sha(course.BASE),
                    "physics": course.mujoco.__version__,
                    "band7": {k: band7[k] for k in ("degrees", "start_x", "direction",
                                                    "ascent", "crest", "descent", "y_bounds")},
                    "u_m": float((pose[0] - band7["start_x"]) * band7["direction"]),
                    "grade_deg": float(getattr(self, "grade", 0.)),
                    "approach_grade_deg": float(getattr(self, "approach_grade", 0.)),
                    "last_surface": getattr(self, "last_surface", None),
                    "policy": mutable_state(self.capture_actor, {"params", "contract"}),
                    "nav": mutable_state(self, {"preview", "capture_actor", "action_log"}),
                    "preview": mutable_state(self.preview, {"actor", "nav", "data", "sensors",
                                                            "feet", "support"}),
                    "action_history": self.action_log,
                }
                args.out.parent.mkdir(parents=True, exist_ok=True)
                with args.out.open("xb") as stream:
                    pickle.dump(saved, stream)
                info = {k: saved[k] for k in ("seed", "tick", "time", "pose", "u_m",
                                              "grade_deg", "approach_grade_deg", "last_surface",
                                              "map_sha256", "actor_sha256", "physics")}
                info["snapshot"] = str(args.out)
                info["action_history_rows"] = len(self.action_log)
                print(json.dumps({"CAPTURED": info}), flush=True)
                raise CaptureFinished
            if int(round(t / .02)) % 1500 == 0:
                print("CAPTURE", args.seed, round(t, 1), [round(v, 3) for v in pose], flush=True)
            return super().command(pose, t, hits)

    try:
        row, _ = course.run_case(layout, args.seed, "normal", navigator_type=CapturePilot, measure_gait=True)
    except CaptureFinished:
        return
    receipt = {key: row.get(key) for key in ('seed', 'seconds', 'fell', 'fall_reason', 'collision', 'goal_reached')}
    receipt['snapshot_captured'] = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.capture.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt), flush=True)
    raise RuntimeError("run ended before the crest checkpoint")


if __name__ == "__main__":
    main()
