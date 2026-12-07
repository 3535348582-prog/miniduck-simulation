"""Off-actuator telemetry: real sensors and held PC keys -> *proposed*, never written, targets."""
import json
import time
from pathlib import Path
import numpy as np
from board import verify, MODEL

def proposal(policy,packet,command,motion,armed,requested_dance,trim=None):
    cmd=np.asarray(command,dtype=np.float32) if armed and not requested_dance else np.zeros(3,np.float32)
    obs=policy.build(packet["gyro"],packet["accel"],cmd,packet["q"],packet["dq"],packet["contacts"],heading=packet["heading"])
    action=policy.infer(obs) if max(abs(cmd))>.01 else np.zeros(10,np.float32)
    if trim is not None:
        if max(abs(cmd))>.01: action=trim.apply(action,motion)
        else: trim.idle()
    target=policy.target(action)
    if max(abs(cmd))>.01: policy.commit(action,target)
    else:
        policy.reset()
        policy.targets=target.copy()
    return dict(mode="sensor_shadow",motion=motion,armed=armed,command=cmd.tolist(),
                proposed_action=action.tolist(),proposed_target=target.tolist(),observed_q=packet["q"].tolist(),
                imu_heading_rad=packet["heading"],contacts=packet["contacts"].tolist(),
                servo_position_writes=0,history="hypothetical; no target applied")

def main(seconds,pitch_trim=False):
    from pitch_trim import PitchTrim
    trim=PitchTrim() if pitch_trim else None
    verify()
    import field_pilot as fp
    from mini_bdx_runtime.duck_config import DuckConfig
    from mini_bdx_runtime.raw_imu import Imu
    from mini_bdx_runtime.feet_contacts import FeetContacts
    from mini_bdx_runtime.rustypot_position_hwi import HWI
    from foot_order import OrderedFeet,checked_order
    from cues import ProfileKeys
    from assist import ManualAssist
    from release import NativeRelease
    if not (Path.home()/".config/miniduck/imu_calib_data.pkl").is_file():raise RuntimeError("Calibrate this board's IMU first")
    order=checked_order()
    cfg=Path.home()/"duck_config.json"
    if not cfg.is_file():raise RuntimeError("Missing this robot's duck_config.json; no defaults")
    config=DuckConfig(str(cfg))
    if set(config.joints_offset)!=set(fp.JOINTS):raise ValueError("Expected ten calibrated joint offsets")
    policy=fp.HeadingPolicy.load(MODEL)
    # The shipped HWI constructor opens the serial port. Use getters only.
    bus=HWI(config,usb_port="/dev/ttyACM0")
    if list(bus.joints)!=fp.JOINTS:raise ValueError("Wrong joint order")
    imu=Imu(100,upside_down=config.imu_upside_down)
    fp.wait_heading_ready(imu,fp.HeadingPolicy(policy.contract))
    feet=OrderedFeet(FeetContacts(),order)
    try:
        assist=ManualAssist(None);assist.bind(policy);ease=NativeRelease(policy)
        kb=ProfileKeys((.025,.020,.025,.20),1,False)
        armed=False; start=time.monotonic()
        while time.monotonic()-start<seconds:
            tick=time.monotonic()
            cmd,buttons,_,_=kb.get_last_command()
            if kb.force_pause:armed=False
            elif buttons.A.triggered:armed=not armed
            data=fp.read_packet(bus,imu,feet,time)
            if trim is not None: trim.sample(data["gravity"],tick)
            assist.name=None if kb.lease.profile=='normal' else kb.lease.profile
            cmd=assist.command(kb.intent.motion,cmd) if armed else np.zeros(3)
            ease.input(kb.intent.motion if armed else "brake",tick,assist.name)
            row=proposal(policy,data,cmd,kb.intent.motion,armed,kb.dance_requested,trim)
            row.update(ankle_trim_action=trim.trim if trim is not None else 0.,pitch_trim=pitch_trim,profile=kb.lease.profile,phase_rate=assist.rate,gyro=data['gyro'].tolist(),
                       accel=data['accel'].tolist(),dq=data['dq'].tolist(),
                       packet_age_s=data['age'],pitch_deg=data['pitch'],roll_deg=data['roll'])
            if not hasattr(kb,'next_shadow') or tick>=kb.next_shadow:
                print('SHADOW '+json.dumps(row),flush=True);kb.next_shadow=tick+.25
            time.sleep(max(0,.02-(time.monotonic()-tick)))
    finally:feet.stop()
