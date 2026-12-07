"""Supervised diagnostic: 1 s zero-command policy, 1-3 s forward, torque off."""

import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mini_bdx_runtime"))
import numpy as np
from mini_bdx_runtime.mujoco_heading_policy import HeadingPolicy, JOINTS, vector
from check_mujoco_forward_candidate import packet_age


def emit(output, event, **values):
    output.write(json.dumps(dict(event=event, **values)) + "\n")
    output.flush()


def read_packet(hwi, imu, feet, clock=time):
    data = imu.get_data()
    age = packet_age(data, clock.monotonic())
    if age > .08:
        raise RuntimeError(f"Stale IMU packet: {age:.3f}s")
    q = vector(hwi.get_present_positions(), 10, "q")
    dq = vector(hwi.get_present_velocities(), 10, "dq")
    gravity = vector(data["gravity"], 3, "gravity")
    gyro = vector(data["gyro"], 3, "gyro")
    accel = vector(data["accelero"], 3, "accelerometer")
    heading = float(data["relative_yaw"])
    if not 7 < np.linalg.norm(gravity) < 12 or not np.isfinite(heading):
        raise RuntimeError("Invalid gravity/heading")
    pitch = np.degrees(np.arctan2(-gravity[0], np.hypot(gravity[1], gravity[2])))
    roll = np.degrees(np.arctan2(gravity[1], gravity[2]))
    return dict(q=q, dq=dq, gravity=gravity, gyro=gyro, accel=accel,
                contacts=vector(feet.get(), 2, "contacts"), heading=heading,
                pitch=float(pitch), roll=float(roll), age=age,
                imu_sample_monotonic=data["sample_monotonic"])


def startup_ok(packet, policy):
    w, x, y, z = policy.contract["initial_qpos_wxyz"][3:7]
    expected = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
    gravity = packet["gravity"] / np.linalg.norm(packet["gravity"])
    attitude_error = np.degrees(np.arccos(np.clip(np.dot(gravity, expected), -1, 1)))
    accel_norm = np.linalg.norm(packet["accel"])
    agreement = np.dot(packet["accel"] / max(accel_norm, 1e-6), gravity)
    return (np.max(np.abs(packet["q"] - policy.default)) <= .10 and attitude_error < 12.
            and np.all(packet["contacts"] == 1) and np.max(np.abs(packet["dq"])) < .3
            and np.linalg.norm(packet["gyro"]) < .35 and 8 < accel_norm < 11.5 and agreement > .985)


def run_probe(policy, hwi, imu, feet, output, clock=time, forward_seconds=1):
    """Caller has explicitly authorized torque-off, including on precheck failure."""
    complete = False
    try:
        if isinstance(forward_seconds, bool) or forward_seconds not in (1, 2, 3):
            raise ValueError("Forward duration must be 1, 2 or 3 seconds")
        control_steps = 50 * (1 + int(forward_seconds))
        deadline_seconds = 1 + forward_seconds + .10
        policy.reset()
        started, stable_since = clock.monotonic(), None
        while True:
            packet = read_packet(hwi, imu, feet, clock)
            now = clock.monotonic()
            if startup_ok(packet, policy):
                stable_since = now if stable_since is None else stable_since
                if now - stable_since >= .4:
                    break
            else:
                stable_since = None
            if now - started > 3.:
                raise RuntimeError("Start pose/attitude/contacts failed; run turnon and inspect")
            clock.sleep(.02)
        baseline = np.array([packet["pitch"], packet["roll"]])
        emit(output, "start_checked", pitch=packet["pitch"], roll=packet["roll"],
             max_home_error=float(np.max(np.abs(packet["q"] - policy.default))))
        started = previous_tick = clock.monotonic()
        tilt_since = tracking_since = None
        for step in range(control_steps):
            tick = clock.monotonic()
            if tick - started > deadline_seconds or tick - previous_tick > .05:
                raise RuntimeError(f"Control deadline/interval exceeded: elapsed={tick - started:.6f}s, "
                                   f"interval={tick - previous_tick:.6f}s, step={step}")
            previous_tick = tick
            packet = read_packet(hwi, imu, feet, clock)
            pitch, roll = packet["pitch"], packet["roll"]
            if abs(pitch) > 55 or abs(roll) > 30:
                raise RuntimeError("Absolute attitude limit")
            beyond_tilt = np.max(np.abs(np.array([pitch, roll]) - baseline)) > 20
            tilt_since = (tick if tilt_since is None else tilt_since) if beyond_tilt else None
            error = float(np.max(np.abs(packet["q"] - policy.targets)))
            tracking_since = (tick if tracking_since is None else tracking_since) if error > .35 else None
            if (error > .65 or (tracking_since is not None and tick - tracking_since >= .15)
                    or (tilt_since is not None and tick - tilt_since >= .20)):
                raise RuntimeError("Sustained tilt or joint tracking limit")
            command = [0., 0., 0.] if step < 50 else [.04, 0., 0.]
            obs = policy.build(packet["gyro"], packet["accel"], command, packet["q"], packet["dq"],
                               packet["contacts"], heading=packet["heading"])
            heading_error = np.arctan2(obs[-2], obs[-1])
            if abs(heading_error) > np.deg2rad(15):
                raise RuntimeError("Forward heading deviation exceeds 15 degrees")
            action = policy.infer(obs)
            target = policy.target(action)
            if clock.monotonic() - tick > .025:
                raise RuntimeError("Sensor/inference deadline exceeded before write")
            hwi.set_position_all(dict(zip(JOINTS, map(float, target))))
            policy.commit(action, target)
            emit(output, "control", step=step, time_s=tick - started, command=command,
                 observation=obs.tolist(), action=action.tolist(), target=target.tolist(),
                 **{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in packet.items()})
            clock.sleep(max(0., .02 - (clock.monotonic() - tick)))
        complete = True
    except BaseException as error:
        emit(output, "aborted", reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            hwi.turn_off()
        except BaseException as error:
            emit(output, "torque_off_failed", reason=str(error))
            raise
        emit(output, "torque_off", completed=complete, hardware_accepted=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--execute-supervised-forward", action="store_true")
    parser.add_argument("--forward-seconds", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--native-report", type=Path, required=True)
    parser.add_argument("--precheck-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path.home() / "duck_config.json")
    args = parser.parse_args()
    if not args.execute_supervised_forward:
        parser.error("No motor access without explicit supervised-forward flag")
    policy = HeadingPolicy.load(args.policy)
    native, precheck = json.loads(args.native_report.read_text()), json.loads(args.precheck_report.read_text())
    if (not native.get("passed") or native.get("model_sha256") != policy.contract["onnx_sha256"]
            or not precheck.get("completed") or precheck.get("model_sha256") != policy.contract["onnx_sha256"]
            or precheck.get("read_only", {}).get("config_sha256") != hashlib.sha256(args.config.read_bytes()).hexdigest()):
        raise ValueError("Candidate/config does not match passing diagnostics")
    from mini_bdx_runtime.duck_config import DuckConfig
    from mini_bdx_runtime.rustypot_position_hwi import HWI
    from mini_bdx_runtime.raw_imu import Imu
    from mini_bdx_runtime.feet_contacts import FeetContacts
    config = DuckConfig(str(args.config))
    calibration = Path.home() / ".config/miniduck/imu_calib_data.pkl"
    if hashlib.sha256(calibration.read_bytes()).hexdigest() != precheck["read_only"]["calibration_sha256"]:
        raise ValueError("IMU calibration changed since precheck")
    policy.warmup()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    with args.output.open("x") as output:
        emit(output, "manifest", checkpoint=policy.contract["checkpoint"], model_sha256=policy.contract["onnx_sha256"],
             config_sha256=precheck["read_only"]["config_sha256"],
             warmup_seconds=1., forward_seconds=args.forward_seconds, forward_command=.04,
             heading_hz=100, control_hz=50, automatic_home=False)
        hwi = HWI(config)
        feet = None
        entered_probe = False
        try:
            if list(hwi.joints) != JOINTS:
                raise ValueError("Hardware joint order mismatch")
            tracker = HeadingPolicy(policy.contract)
            def attach_heading(data):
                data["relative_yaw"] = tracker.update_heading(data["gyro"], data["gravity"], data["sample_monotonic"])
            imu = Imu(100, upside_down=config.imu_upside_down, sample_callback=attach_heading)
            feet = FeetContacts()
            deadline = time.monotonic() + 2.
            while packet_age(imu.get_data(), time.monotonic()) > .08:
                if time.monotonic() > deadline:
                    raise RuntimeError("IMU never became fresh")
                time.sleep(.01)
            entered_probe = True
            run_probe(policy, hwi, imu, feet, output, forward_seconds=args.forward_seconds)
        finally:
            if not entered_probe:
                hwi.turn_off()
                emit(output, "torque_off", completed=False)
            if feet is not None:
                feet.stop()


if __name__ == "__main__":
    main()
