"""Benchmark and optionally read sensors. Never sends any servo commands."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mini_bdx_runtime"))

import numpy as np
from mini_bdx_runtime.mujoco_heading_policy import HeadingPolicy, JOINTS, vector


def benchmark(policy):
    policy.warmup()
    obs = policy.build([0, 0, 0], [0, 0, 9.81], [0, 0, 0], policy.default,
                       np.zeros(10), [1, 1])
    for _ in range(20):
        policy.infer(obs)
    timings = []
    complete_path = []
    for _ in range(250):
        start = time.perf_counter()
        action = policy.infer(obs)
        timings.append((time.perf_counter() - start) * 1000)
        target = policy.target(action)
        policy.commit(action, target)
        json.dumps(dict(observation=obs.tolist(), action=action.tolist(), target=target.tolist()))
        complete_path.append((time.perf_counter() - start) * 1000)
    policy.reset()
    return {"median_ms": float(np.median(timings)), "p99_ms": float(np.percentile(timings, 99)),
            "max_ms": max(timings), "calls": len(timings),
            "infer_target_commit_json_max_ms": max(complete_path),
            "infer_target_commit_json_p99_ms": float(np.percentile(complete_path, 99))}


def packet_age(data, now):
    stamp = data.get("sample_monotonic")
    if stamp is None or not np.isfinite(stamp) or stamp > now:
        return float("inf")
    return now - stamp


def read_sensors(policy, config_path, serial_port, seconds):
    from mini_bdx_runtime.duck_config import DuckConfig
    from mini_bdx_runtime.raw_imu import Imu
    from mini_bdx_runtime.feet_contacts import FeetContacts
    from mini_bdx_runtime.rustypot_position_hwi import HWI
    import mini_bdx_runtime.raw_imu as imu_module

    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = DuckConfig(str(config_path))
    if set(config.joints_offset) != set(JOINTS):
        raise ValueError("All ten calibrated offsets are required")
    calibration = Path.home() / ".config/miniduck/imu_calib_data.pkl"
    if not calibration.is_file():
        raise FileNotFoundError("IMU calibration is required for this diagnostic")
    hwi = HWI(config, usb_port=serial_port)
    if list(hwi.joints) != JOINTS:
        raise ValueError("Hardware joint order mismatch")
    np.testing.assert_allclose([hwi.init_pos[j] for j in JOINTS], policy.default, atol=1e-6)
    tracker = HeadingPolicy(policy.contract)
    def attach_heading(data):
        data["relative_yaw"] = tracker.update_heading(
            data["gyro"], data["gravity"], data["sample_monotonic"])
    imu = Imu(100, upside_down=config.imu_upside_down, sample_callback=attach_heading)
    feet = FeetContacts()
    rows = []
    try:
        deadline = time.monotonic() + 3.
        while True:
            data = imu.get_data()
            if packet_age(data, time.monotonic()) < .1:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("IMU did not produce a fresh sample")
            time.sleep(.02)
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            tick = time.monotonic()
            data = imu.get_data()
            age = packet_age(data, time.monotonic())
            if age > .10:
                raise RuntimeError(f"Stale IMU sample: {age:.3f}s")
            gyro = vector(data["gyro"], 3, "gyro")
            accel = vector(data["accelero"], 3, "accelero")
            gravity = vector(data["gravity"], 3, "gravity")
            q = vector(hwi.get_present_positions(), 10, "joint positions")
            dq = vector(hwi.get_present_velocities(), 10, "joint velocities")
            contacts = list(map(int, feet.get()))
            heading = data["relative_yaw"]
            obs = policy.build(gyro, accel, [0, 0, 0], q, dq, contacts, heading=heading)
            action = policy.infer(obs)
            # Deliberately no target write, torque, gain or motor-enable call.
            rows.append(dict(t=tick - start, gyro=gyro.tolist(), accel=accel.tolist(),
                             gravity=gravity.tolist(), q=q.tolist(), dq=dq.tolist(),
                             contacts=contacts, heading=heading, imu_age=age,
                             imu_sample_monotonic=data["sample_monotonic"],
                             action_not_sent=action.tolist(),
                             read_infer_ms=1000 * (time.monotonic() - tick)))
            time.sleep(max(0., .02 - (time.monotonic() - tick)))
    finally:
        feet.stop()
    return {"imu_module": imu_module.__file__, "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "calibration_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(), "samples": rows,
            "max_read_infer_ms": max(r["read_infer_ms"] for r in rows),
            "p99_read_infer_ms": float(np.percentile([r["read_infer_ms"] for r in rows], 99)),
            "servo_commands_sent": 0, "pose_ready_not_checked": True,
            "imu_heading_sample_hz": 100, "policy_control_hz": 50}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--read-sensors", action="store_true")
    parser.add_argument("--config", type=Path, default=Path.home() / "duck_config.json")
    parser.add_argument("--serial-port", default="/dev/ttyACM0")
    parser.add_argument("--seconds", type=float, default=3.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.seconds <= 10 or not np.isfinite(args.seconds):
        parser.error("Read-only duration must be in (0, 10] seconds")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        report = {"servo_commands_sent": 0, "hardware_accepted": False}
        try:
            policy = HeadingPolicy.load(args.policy)
            report["model_sha256"] = policy.contract["onnx_sha256"]
            report["benchmark"] = benchmark(policy)
            if args.read_sensors:
                report["read_only"] = read_sensors(policy, args.config, args.serial_port, args.seconds)
            report["completed"] = True
        except Exception as error:
            report.update(completed=False, error=f"{type(error).__name__}: {error}")
            raise
        finally:
            json.dump(report, output, indent=2)
            output.write("\n")
            summary = {k: v for k, v in report.items() if k != "read_only"}
            if "read_only" in report:
                summary["read_only"] = {k: v for k, v in report["read_only"].items() if k != "samples"}
            print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
