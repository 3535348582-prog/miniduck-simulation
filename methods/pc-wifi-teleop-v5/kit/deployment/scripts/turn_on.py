import argparse
import os
import time

import numpy as np

from mini_bdx_runtime.duck_config import DuckConfig
from mini_bdx_runtime.no_head_constants import LEG_JOINTS
from mini_bdx_runtime.rustypot_position_hwi import HWI


HOME_DIR = os.path.expanduser("~")


def settle_start_pose(hwi, offsets, duration=0.75):
    if not isinstance(offsets, dict):
        raise ValueError("startup_settle_offsets_rad must be a joint-to-offset object.")

    targets = {}
    for joint, offset in offsets.items():
        if joint not in LEG_JOINTS:
            raise ValueError(f"Unknown startup settle joint: {joint}")
        if isinstance(offset, bool) or not isinstance(offset, (int, float)):
            raise ValueError(f"Startup settle offset for {joint} must be a number.")
        if not np.isfinite(offset) or abs(offset) > 0.02:
            raise ValueError(f"Startup settle offset for {joint} exceeds 0.02 rad.")
        if offset != 0:
            targets[joint] = float(hwi.init_pos[joint]) + float(offset)

    if not targets:
        return

    try:
        for joint, target in targets.items():
            hwi.set_position(joint, target)
        time.sleep(duration)
    finally:
        for joint in targets:
            hwi.set_position(joint, float(hwi.init_pos[joint]))
    time.sleep(duration)
    print("Startup joint settling completed:", list(targets))


def main():
    parser = argparse.ArgumentParser(
        description="Move MiniDuck smoothly to the policy initial pose."
    )
    parser.add_argument(
        "--duck_config_path", default=f"{HOME_DIR}/duck_config.json"
    )
    parser.add_argument("--serial_port", default="/dev/ttyACM0")
    parser.add_argument("--transition_duration", type=float, default=3.0)
    parser.add_argument("--control_freq", type=float, default=50.0)
    parser.add_argument("--kp", type=float, default=30.0)
    parser.add_argument("--kd", type=float, default=0.0)
    parser.add_argument("--max_pose_error", type=float, default=0.20)
    args = parser.parse_args()

    duck_config = DuckConfig(args.duck_config_path)
    hwi = HWI(duck_config, args.serial_port)
    hwi.set_kps([args.kp] * len(LEG_JOINTS))
    hwi.set_kds([args.kd] * len(LEG_JOINTS))

    try:
        hwi.turn_on(
            transition_duration=args.transition_duration,
            control_freq=args.control_freq,
        )
        settle_start_pose(
            hwi, duck_config.json_config.get("startup_settle_offsets_rad", {})
        )
        time.sleep(0.5)
        positions = hwi.get_present_positions()
        if positions is None or len(positions) != len(LEG_JOINTS):
            raise RuntimeError("Could not verify the policy initial pose.")

        init = np.asarray([hwi.init_pos[joint] for joint in LEG_JOINTS])
        errors = np.asarray(positions) - init
        bad = np.where(np.abs(errors) > args.max_pose_error)[0]
        for index, joint in enumerate(LEG_JOINTS):
            print(
                f"{joint:16s} measured={positions[index]: .4f} "
                f"init={init[index]: .4f} error={errors[index]: .4f}"
            )
        if len(bad) > 0:
            names = [LEG_JOINTS[index] for index in bad]
            raise RuntimeError(
                "Turn-on pose verification failed for: " + ", ".join(names)
            )

        print(
            "TURN-ON READY: verified policy init pose; torque remains enabled. "
            "Start the policy deployment next."
        )
    except BaseException:
        hwi.turn_off()
        print("TURN-ON FAILED: motor torque disabled.")
        raise


if __name__ == "__main__":
    main()
