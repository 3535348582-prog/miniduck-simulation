#!/usr/bin/env python3
import os
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parent
PACKAGE_PARENT = ROOT / "mini_bdx_runtime"
sys.path.insert(0, str(PACKAGE_PARENT))
runpy.run_path(str(ROOT / "scripts" / "turn_on.py"), run_name="__main__")
