"""Project-local paths; never resolve imports from a modified sibling repo."""

import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT/'upstream/Open_Duck_Playground'
ADAPTED = ROOT/'adapted'
ROBOT = UPSTREAM/'playground/open_duck_mini_v2'
MODEL = ROOT/'models/scene_flat_terrain_no_head.xml'


def activate():
    loaded = sys.modules.get('playground')
    if loaded and any(not Path(path).is_relative_to(ADAPTED) for path in loaded.__path__):
        raise RuntimeError('A modified sibling playground was imported; use a fresh process')
    sys.path.insert(0, str(ADAPTED))
    return importlib.import_module('playground')


def verify_sources():
    lock = json.loads((ROOT/'sources.lock.json').read_text())
    for relative, expected in lock['sha256'].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen official/model source changed: '+relative)
    return lock
