#!/usr/bin/env python3
"""Explicitly install a student's ONNX/contract, never move the robot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from datetime import datetime
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'mini_bdx_runtime'))
from mini_bdx_runtime.mujoco_heading_policy import HeadingPolicy

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('policy',type=Path)
args=parser.parse_args()
policy=HeadingPolicy.load(args.policy)
policy.warmup()
destination=ROOT/'policies/miniduck_policy.onnx'
if destination.resolve()==args.policy.resolve():
    raise ValueError('Input is already the installed policy; use --check')
if destination.exists():
    backup=ROOT/'policy_backups'/datetime.now().strftime('%Y%m%d_%H%M%S')
    backup.mkdir(parents=True)
    for ext in ('.onnx','.json'):
        shutil.copy2(destination.with_suffix(ext),backup/('miniduck_policy'+ext))
destination.parent.mkdir(parents=True,exist_ok=True)
for ext in ('.onnx','.json'):
    shutil.copy2(args.policy.with_suffix(ext),destination.with_suffix(ext))
print(json.dumps(dict(installed=str(destination),sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
    servo_commands_sent=0),indent=2))
