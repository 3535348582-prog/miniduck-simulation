"""Operator-owned, guarded terminal deployment of the 75-input MuJoCo actor."""

import argparse
from datetime import datetime, timezone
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
from pilot_skills import Celebration, pilot_keyboard_class
from mirror_turn import V35
from precision_turn import field_infer, accepted_tick, reset_turn, load_table, load_sustain
V16="53b1d5c3fd7739e2482833b5d69974779cbf02cccfa630819dd5de1ab08bb90e"
from check_mujoco_forward_candidate import benchmark, packet_age
from probe_mujoco_forward import emit, read_packet, startup_ok


TRAINED_MAXIMUM = np.array([.08, .10, .45])
DEFAULT_SPEEDS = (.04, .04, .06, .25)
DIAGNOSTIC_MAX_SECONDS = 60.
DIAGNOSTIC_MAX_SPEEDS = np.array([.04, .04, .06, .25])
SOFT_CYCLE_SECONDS = .025
HARD_CYCLE_SECONDS = .05
MAX_CONSECUTIVE_DEADLINE_MISSES = 3


def validate_speeds(speeds):
    value = vector(speeds, 4, "forward/backward/lateral/yaw speeds")
    if np.any(value <= 0) or np.any(value > TRAINED_MAXIMUM[[0, 0, 1, 2]] + 1e-7):
        raise ValueError("Speeds must be positive and within training limits: .08/.08/.10/.45")
    return value


def validate_heading_diagnostic(speeds, max_seconds, enabled):
    if enabled and (not np.isfinite(max_seconds) or not 1 <= max_seconds <= DIAGNOSTIC_MAX_SECONDS
                    or np.any(validate_speeds(speeds) > DIAGNOSTIC_MAX_SPEEDS + 1e-7)):
        raise ValueError("Heading diagnostic requires <=60 seconds and speeds <=.04/.04/.06/.25")


def wait_heading_ready(imu, tracker, clock=time):
    # Attach the worker-only integrator after a valid first raw sample. Do not
    # latch a transient fusion-startup packet as a permanent heading fault.
    deadline = clock.monotonic() + 3.
    while clock.monotonic() < deadline:
        data = imu.get_data()
        if packet_age(data, clock.monotonic()) < .08:
            try:
                tracker.update_heading(data["gyro"], data["gravity"], data["sample_monotonic"])
                break
            except ValueError:
                pass
        clock.sleep(.01)
    else:
        raise RuntimeError("No valid initial IMU heading sample")
    def attach_heading(data):
        data["relative_yaw"] = tracker.update_heading(data["gyro"], data["gravity"], data["sample_monotonic"])
    imu.sample_callback = attach_heading
    while clock.monotonic() < deadline:
        data = imu.get_data()
        if packet_age(data, clock.monotonic()) < .08 and np.isfinite(data.get("relative_yaw", np.nan)):
            return
        clock.sleep(.01)
    raise RuntimeError("IMU heading worker never became ready")


class Guard:
    def __init__(self, packet):
        self.attitude = np.array([packet["pitch"], packet["roll"]])
        self.tilt_since = self.tracking_since = None

    def check(self, packet, targets, now):
        attitude = np.array([packet["pitch"], packet["roll"]])
        if abs(attitude[0]) > 55 or abs(attitude[1]) > 30:
            raise RuntimeError("Absolute attitude limit")
        tilt = np.max(np.abs(attitude - self.attitude)) > 20
        self.tilt_since = (now if self.tilt_since is None else self.tilt_since) if tilt else None
        error = float(np.max(np.abs(packet["q"] - targets)))
        self.tracking_since = (now if self.tracking_since is None else self.tracking_since) if error > .35 else None
        if (error > .65 or (self.tracking_since is not None and now - self.tracking_since >= .15)
                or (self.tilt_since is not None and now - self.tilt_since >= .20)):
            raise RuntimeError("Sustained tilt or joint tracking limit")


def clear_keys(keyboard):
    keyboard.intent.cancel()
    keyboard.dance_requested = False
    keyboard.last_commands = [0., 0., 0.]
    keyboard._last_key_time = {"x":0., "y":0., "yaw":0.}


def run_keyboard(policy, hwi, imu, feet, keyboard, output, max_seconds=600., clock=time,
                 *, diagnostic_no_heading_stop=False):
    paused = True
    walking = False
    deadline_misses = 0
    try:
        if not np.isfinite(max_seconds) or not 1 <= max_seconds <= 1800:
            raise ValueError("Session duration must be 1-1800 seconds")
        if diagnostic_no_heading_stop and max_seconds > DIAGNOSTIC_MAX_SECONDS:
            raise ValueError("Heading diagnostic session must be <=60 seconds")
        policy.reset()
        reset_turn(policy)
        begin, stable = clock.monotonic(), None
        while True:
            packet = read_packet(hwi, imu, feet, clock)
            now = clock.monotonic()
            stable = (now if stable is None else stable) if startup_ok(packet, policy) else None
            if stable is not None and now - stable >= .4:
                break
            if now - begin > 3.:
                raise RuntimeError("Start pose/attitude/contacts failed; run turnon.py first")
            clock.sleep(.02)
        guard = Guard(packet)
        dance = Celebration(policy)
        clear_keys(keyboard)
        started = previous_tick = clock.monotonic()
        last_pause = -float("inf")
        warm_until = 0.
        warned = False
        heading_warned = False
        emit(output, "start_checked", pitch=packet["pitch"], roll=packet["roll"], paused=True,
             heading_guard_enabled=not diagnostic_no_heading_stop)
        print("Ready, paused. Space to arm; see PC key table. Esc/focus loss disconnect. Keep physical support ready.",flush=True)
        if diagnostic_no_heading_stop:
            print("DIAGNOSTIC: heading stop disabled for this short low-speed session; all other guards remain.", flush=True)
            emit(output, "heading_diagnostic", heading_guard_enabled=False,
                 max_seconds=max_seconds, hardware_accepted=False)
        while clock.monotonic() - started < max_seconds:
            tick = clock.monotonic()
            if tick - previous_tick > .05:
                raise RuntimeError("Control interval exceeded 50 ms")
            previous_tick = tick
            command, buttons, _, _ = keyboard.get_last_command()
            keys_done = clock.monotonic()
            packet = read_packet(hwi, imu, feet, clock)
            sensors_done = clock.monotonic()
            if getattr(keyboard,"force_pause",False):
                paused=True
                clear_keys(keyboard)
            if not paused and tick>=warm_until:
                command = keyboard.intent.heading_turn(command,packet["heading"],sensors_done,keyboard.speeds[3])
            if buttons.A.triggered:
                # Repeated pause bytes do not repeatedly re-arm the robot.
                if tick - last_pause > keyboard.command_timeout:
                    if not paused:
                        paused = True
                    elif startup_ok(packet, policy):
                        paused, warm_until = False, tick + 1.
                    clear_keys(keyboard)
                    previous_targets = policy.targets.copy()
                    policy.reset()
                    policy.targets = previous_targets
                    walking = False
                    emit(output, "mode", paused=paused)
                    print("Paused" if paused else "Armed; first second holds home, then direction keys enable gait", flush=True)
                last_pause = tick
            guard.check(packet, policy.targets, tick)
            if not warned and max_seconds - (tick - started) < 5.:
                print("Session ending in under 5 seconds; prepare to support the robot.", flush=True)
                warned = True
            command = vector(command, 3, "keyboard command")
            is_arc = getattr(keyboard.intent,"motion",None) in ("arcL","arcR") and 0 < command[0] <= .020001 and command[1] == 0 and abs(command[2]) <= .120001 and command[2]*(1 if keyboard.intent.motion=="arcL" else -1)>0
            if (np.count_nonzero(np.abs(command) > .01) > 1 and not is_arc) or np.any(np.abs(command) > TRAINED_MAXIMUM + 1e-6):
                raise ValueError("Keyboard command must be one trained axis within limits")
            if diagnostic_no_heading_stop and np.any(np.abs(command) > DIAGNOSTIC_MAX_SPEEDS[[0, 2, 3]] + 1e-7):
                raise ValueError("Heading diagnostic command exceeds low-speed limits")
            if paused or tick < warm_until:
                command = np.zeros(3, dtype=np.float32)
            if dance.active and not keyboard.dance_requested:
                command = np.zeros(3, dtype=np.float32)
                clear_keys(keyboard)
            requested_motion = np.max(np.abs(command)) > .01
            if requested_motion and not walking and not startup_ok(packet, policy):
                command = np.zeros(3, dtype=np.float32)
                holding_reason = "waiting_for_start_pose"
            else:
                holding_reason = ("paused" if paused else "warmup" if tick < warm_until
                                  else "no_command" if not requested_motion else None)
            moving = holding_reason is None
            if moving != walking:
                reset_turn(policy)
                previous_targets = policy.targets.copy()
                policy.reset()
                policy.targets = previous_targets
                emit(output, "gait_mode", active=moving, holding_reason=holding_reason)
            walking = moving
            obs = policy.build(packet["gyro"], packet["accel"], command, packet["q"], packet["dq"],
                               packet["contacts"], heading=packet["heading"])
            heading_error = float(np.arctan2(obs[-2], obs[-1]))
            if np.linalg.norm(command[:2]) > .01 and abs(heading_error) > np.deg2rad(15):
                if not diagnostic_no_heading_stop:
                    raise RuntimeError("Translation heading deviation exceeds 15 degrees")
                if not heading_warned:
                    emit(output, "heading_warning", time_s=tick - started,
                         heading_error_deg=float(np.degrees(heading_error)),
                         heading_guard_enabled=False, hardware_accepted=False)
                    print("Heading deviation exceeds 15 degrees; diagnostic only. Stop manually if unsafe.", flush=True)
                    heading_warned = True
            observation_done = clock.monotonic()
            if not walking:
                action = np.zeros(10, dtype=np.float32)
            else:
                policy._sample_time=packet['imu_sample_monotonic']
                action = field_infer(policy,obs,getattr(keyboard.intent,"motion",None))
            inference_done = clock.monotonic()
            target = policy.target(action)
            dance_target = dance.choose(keyboard.dance_requested, not paused and tick >= warm_until and not walking,
                                        startup_ok(packet,policy),tick,policy,packet,keyboard.intent)
            if dance_target is not None:
                target = dance_target
                holding_reason = "dance" if dance.i < 500 else "dance_post_hold"
            target_done = clock.monotonic()
            timing = dict(keyboard_ms=1000 * (keys_done - tick),
                          sensors_ms=1000 * (sensors_done - keys_done),
                          state_observation_ms=1000 * (observation_done - sensors_done),
                          inference_ms=1000 * (inference_done - observation_done),
                          target_ms=1000 * (target_done - inference_done),
                          prewrite_ms=1000 * (target_done - tick))
            if target_done - tick > SOFT_CYCLE_SECONDS:
                deadline_misses += 1
                emit(output, "deadline_miss", time_s=tick - started, timing=timing,
                     consecutive_misses=deadline_misses, command=command.tolist(),
                     action_not_sent=action.tolist(), target_not_sent=target.tolist(),
                     retained_target=policy.targets.tolist(), servo_target_written=False,
                     pitch=packet["pitch"], roll=packet["roll"],
                     contacts=packet["contacts"].tolist())
                if target_done - tick > HARD_CYCLE_SECONDS:
                    raise RuntimeError("Hard sensor/inference deadline exceeded 50 ms before write")
                if deadline_misses >= MAX_CONSECUTIVE_DEADLINE_MISSES:
                    raise RuntimeError("Sustained sensor/inference deadline misses: 3 consecutive cycles")
                # Drop a late target without advancing action history or gait phase.
                # The servo retains its last valid target; a single miss is not torque-off.
                continue
            deadline_misses = 0
            hwi.set_position_all(dict(zip(JOINTS, map(float, target))))
            dance_tick = dance.i if dance_target is not None else None
            if dance_target is not None:
                dance.written(keyboard.intent)
            if not walking:
                policy.targets = target.copy()
            else:
                policy.commit(action, target)
                accepted_tick(policy)
            if hasattr(keyboard,"status"):
                keyboard.status(tick,keyboard.intent.motion,holding_reason or "gait",command,packet,target)
            emit(output, "control", time_s=tick - started, paused=paused, gait_active=walking,
                 pc_requested=getattr(keyboard,"raw_name",None), rejected_key=getattr(keyboard,"last_rejected",None),
                 key_motion=getattr(keyboard.intent,"motion",None), mirrored=bool(walking and getattr(keyboard.intent,"motion",None) in ("arcR","right") and policy.contract["onnx_sha256"]==V35), field_mode=keyboard.intent.mode, declared_grade_deg=keyboard.intent.grade,
                 dance_tick=dance_tick,
                 heading_error_deg=float(np.degrees(heading_error)),
                 heading_guard_enabled=not diagnostic_no_heading_stop,
                 holding_reason=holding_reason, command=command.tolist(),
                 timing=timing,
                 observation=obs.tolist(), action=action.tolist(), target=target.tolist(),
                 **{k:v.tolist() if isinstance(v, np.ndarray) else v for k,v in packet.items()})
            clock.sleep(max(0., .02 - (clock.monotonic() - tick)))
        print("Session time limit reached; torque off", flush=True)
    except BaseException as error:
        emit(output, "stopped", reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            hwi.turn_off()
            emit(output, "torque_off", hardware_accepted=False)
        finally:
            keyboard.stop()


def blocked_keys(sha,trial,grade):
    blocked=set() if trial and sha==V35 else {"left","right","arcL","arcR","sideL","sideR"}
    if sha!=V16 or grade!=1: blocked.update(("up","down"))
    return blocked


def benchmark_field_tracking(policy):
    """Time the deployed steady W path, including its second actor inference on v35.
    No board, SSH, sensors or servos; observed on the host actually running this.
    """
    if policy.contract["onnx_sha256"] != V35:
        return None
    samples = []
    try:
        reset_turn(policy)
        policy.warmup()
        for i in range(240):
            start = time.perf_counter()
            obs = policy.build([0, 0, 0], [0, 0, 9.81], [.025, 0, 0], policy.default,
                               np.zeros(10), [1, 1], heading=0.)
            action = field_infer(policy, obs, "forward")
            policy.commit(action, policy.target(action))
            accepted_tick(policy)
            if i >= 120:
                samples.append((time.perf_counter()-start)*1000)
    finally:
        policy.reset()
        reset_turn(policy)
    p99 = float(np.percentile(samples, 99))
    budget = 1000*policy.contract["dt"]
    return dict(samples=len(samples),p99_ms=p99,max_ms=max(samples),period_ms=budget,
                fits_period_without_io=p99 < budget, includes_hardware_io=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path.home() / "duck_config.json")
    parser.add_argument("--serial-port", default="/dev/ttyACM0")
    parser.add_argument("--forward-speed", type=float, default=.025)
    parser.add_argument("--backward-speed", type=float, default=.020)
    parser.add_argument("--lateral-speed", type=float, default=.025)
    parser.add_argument("--yaw-speed", type=float, default=.20)
    parser.add_argument("--keyboard-timeout", type=float, default=.25)
    parser.add_argument("--max-ramp-deg",type=int,choices=(0,1),default=0,
                        help="Manually declared supervised test ceiling; default permits flat only")
    parser.add_argument("--max-seconds", type=float, default=60.)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--check", action="store_true", help="Model benchmark only; no hardware or keyboard access")
    parser.add_argument("--enable-motors", action="store_true", help="Operator acknowledges supervised hardware control")
    parser.add_argument("--diagnostic-no-heading-stop", action="store_true",
                        help="Supervised low-speed diagnostic only, <=60 s; keep tilt/tracking/timing/exit guards")
    parser.add_argument("--flat-fast", action="store_true",help="Experimental flat W only")
    parser.add_argument("--trial-keys",action="store_true",help="Attended experimental yaw, arc and lateral tests")
    parser.add_argument("--link-check", action="store_true",help="SSH key loop only, no GPIO or motors")
    args = parser.parse_args()
    if args.max_ramp_deg and args.policy.parent.name!="v16":
        parser.error("1-degree slope trial is restricted to v16; v35 slope direction not reliable in simulation")
    if args.link_check:
        from wifi_keys import WifiKeyboard
        sha=hashlib.sha256(args.policy.read_bytes()).hexdigest()
        k=WifiKeyboard((.025,.020,.025,.20),args.max_ramp_deg,args.flat_fast,blocked_keys(sha,args.trial_keys,args.max_ramp_deg))
        end=time.monotonic()+args.max_seconds; previous=None; last_report=0.
        while time.monotonic()<end:
            command,buttons,_,_=k.get_last_command()
            state=(k.intent.motion,tuple(command.tolist()),k.dance_requested,buttons.A.triggered)
            if state!=previous: print("NO MOTORS",state,flush=True); previous=state
            now=time.monotonic()
            if now-last_report>=1.:
                print('@LINK '+json.dumps(dict(received=k.raw_name,motion=k.intent.motion,**k.link_metrics(now))),flush=True)
                last_report=now
            time.sleep(.02)
        return
    if args.diagnostic_no_heading_stop:
        parser.error("Field pilot requires all guards enabled")
    speeds = validate_speeds([args.forward_speed, args.backward_speed, args.lateral_speed, args.yaw_speed])
    if not .1 <= args.keyboard_timeout <= 1. or not 1 <= args.max_seconds <= 1800:
        parser.error("Invalid timeout/session duration")
    validate_heading_diagnostic(speeds, args.max_seconds, args.diagnostic_no_heading_stop)
    policy = HeadingPolicy.load(args.policy)
    if policy.contract["onnx_sha256"]==V35: load_table(); load_sustain()
    if args.check:
        tracking = benchmark_field_tracking(policy)
        print(json.dumps(dict(checkpoint=policy.contract["checkpoint"], benchmark=benchmark(policy),
                              field_tracking=tracking,
                              speeds=speeds.tolist(), trained_maximum=TRAINED_MAXIMUM.tolist(),
                              heading_guard_enabled=not args.diagnostic_no_heading_stop,
                              diagnostic_no_heading_stop=args.diagnostic_no_heading_stop,
                              max_seconds=args.max_seconds,
                              idle_behavior="return_home_without_actor", servo_commands_sent=0), indent=2))
        if tracking and not tracking['fits_period_without_io']:
            raise SystemExit('V35 steady tracking alone exceeds the control period; do not arm.')
        return
    if not args.enable_motors or sys.stdin.isatty() or not __import__("os").environ.get("SSH_CONNECTION"):
        parser.error("Use the PC window over authenticated SSH; run the board homing procedure separately first")
    if not args.config.is_file():
        raise FileNotFoundError(args.config)
    tracking = benchmark_field_tracking(policy)
    if tracking and not tracking['fits_period_without_io']:
        raise RuntimeError('V35 steady tracking alone exceeds the control period; refusing motor initialization')
    from foot_order import checked_order, OrderedFeet
    order=checked_order()
    calibration = Path.home() / ".config/miniduck/imu_calib_data.pkl"
    if not calibration.is_file():
        raise FileNotFoundError(calibration)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    for signum in (signal.SIGTERM, signal.SIGHUP): signal.signal(signum, interrupted)
    policy.warmup()
    from mini_bdx_runtime.duck_config import DuckConfig
    from mini_bdx_runtime.rustypot_position_hwi import HWI
    from mini_bdx_runtime.raw_imu import Imu
    from mini_bdx_runtime.feet_contacts import FeetContacts
    config = DuckConfig(str(args.config))
    if set(config.joints_offset) != set(JOINTS):
        raise ValueError("All ten joint offsets are required")
    hwi = feet = keyboard = None
    entered = False
    log = args.log or ROOT / "logs" / (datetime.now(timezone.utc).strftime("keyboard_%Y%m%d_%H%M%S") + ".jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as output:
        emit(output, "manifest", checkpoint=policy.contract["checkpoint"], onnx_sha256=policy.contract["onnx_sha256"],
             field_tracking_preflight=tracking,
             config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
             calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),
             speeds=speeds.tolist(), flat_fast=args.flat_fast, ramp_trial_deg=args.max_ramp_deg, keyboard_timeout=.25, max_seconds=args.max_seconds,
             heading_guard_enabled=not args.diagnostic_no_heading_stop,
             diagnostic_no_heading_stop=args.diagnostic_no_heading_stop,
             automatic_home=False, idle_behavior="return_home_without_actor", imu_hz=100,
             control_hz=50, hardware_accepted=False)
        print("Log:", log, flush=True)
        try:
            hwi = HWI(config, usb_port=args.serial_port)
            if list(hwi.joints) != JOINTS:
                raise ValueError("Hardware joint order mismatch")
            np.testing.assert_allclose([hwi.init_pos[j] for j in JOINTS], policy.default, atol=1e-6)
            imu = Imu(100, upside_down=config.imu_upside_down)
            wait_heading_ready(imu, HeadingPolicy(policy.contract))
            feet = OrderedFeet(FeetContacts(),order)
            from wifi_keys import WifiKeyboard
            blocked=blocked_keys(policy.contract["onnx_sha256"],args.trial_keys,args.max_ramp_deg)
            keyboard = WifiKeyboard(speeds,args.max_ramp_deg,args.flat_fast,blocked)
            entered = True
            run_keyboard(policy, hwi, imu, feet, keyboard, output, args.max_seconds,
                         diagnostic_no_heading_stop=args.diagnostic_no_heading_stop)
        finally:
            if not entered:
                if hwi is not None: hwi.turn_off()
                if keyboard is not None: keyboard.stop()
            if feet is not None: feet.stop()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped by operator or disconnected terminal; torque-off cleanup attempted.", flush=True)
