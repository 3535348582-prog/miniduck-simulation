#!/usr/bin/env python3
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
runpy.run_path(str(ROOT / "scripts/walk_heading_keyboard.py"), run_name="__main__")
