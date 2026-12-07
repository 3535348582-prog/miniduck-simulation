#!/usr/bin/env python3
"""Non-walking setup: contacts, IMU calibration, and explicit offset capture."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'mini_bdx_runtime'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['api','contacts','calibrate-imu','capture-offsets'])
    parser.add_argument('--serial-port',default='/dev/ttyACM0')
    parser.add_argument('--seconds',type=float,default=15)
    parser.add_argument('--upside-down',action='store_true')
    parser.add_argument('--known-logical-pose',type=Path)
    parser.add_argument('--pose-physically-verified',action='store_true')
    parser.add_argument('--output',type=Path,default=Path.home()/'duck_config.candidate.json')
    args=parser.parse_args()
    if args.mode=='api':
        import rustypot
        if not hasattr(rustypot,'feetech'):
            raise RuntimeError('Need legacy rustypot.feetech API; use robot.txt, not latest rustypot')
        print('rustypot.feetech API present; no device opened')
    elif args.mode=='contacts':
        from mini_bdx_runtime.feet_contacts import FeetContacts
        feet=FeetContacts()
        try:
            end=time.monotonic()+args.seconds
            while time.monotonic()<end:
                print('left/right:',feet.get(),flush=True)
                time.sleep(.1)
        finally:
            feet.stop()
    elif args.mode=='calibrate-imu':
        from mini_bdx_runtime.raw_imu import Imu
        Imu(100,calibrate=True,upside_down=args.upside_down)
    else:
        if not args.known_logical_pose or not args.pose_physically_verified:
            parser.error('Capture requires an independently known physical pose and explicit confirmation')
        if args.output.exists():
            raise FileExistsError(args.output)
        from mini_bdx_runtime.no_head_constants import LEG_JOINT_IDS
        import numpy as np
        import rustypot
        known=json.loads(args.known_logical_pose.read_text())
        if set(known)!=set(LEG_JOINT_IDS):
            raise ValueError('Need all ten independently known logical joint angles')
        io=rustypot.feetech(args.serial_port,1000000)
        raw=np.asarray(io.read_present_position(list(LEG_JOINT_IDS.values())))
        if raw.shape!=(10,) or not np.isfinite(raw).all():
            raise ValueError('Cannot read ten servo positions')
        offsets={joint:float(value-known[joint]) for joint,value in zip(LEG_JOINT_IDS,raw)}
        result=dict(start_paused=True,imu_upside_down=args.upside_down,joints_offsets=offsets,
            expression_features={},startup_settle_offsets_rad={})
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print('Candidate config saved. No servo targets or torque commands were sent.')


if __name__=='__main__':
    main()
