"""Reproduce the Steel Will cold-start comparison with frozen walk weights."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "results/steel-will-20261202"
ACTOR_SHA256 = "e20d7bd9a8bd9138dfe5e51e6c8d0e60b44d4dd08c57fa6a8e4e773dce058eb7"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("classroom", "assets", "out"):
        parser.add_argument("--" + option, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--smoke", action="store_true", help="Check software and physics for 235 simulated seconds")
    args = parser.parse_args()
    actor = args.assets / "models/duck_initial/slope6_ppo_p3_128k.npz"
    with actor.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != ACTOR_SHA256:
            parser.error("The runtime pack must contain the matching frozen actor")
    command = [
        sys.executable, "-B", "-u", str(HERE / "run_ascent_handover.py"),
        "--tools", str(HERE / "tools"), "--repo", str(REPO), "--classroom", str(args.classroom),
        "--assets", str(args.assets), "--archive", str(DATA), "--out", str(args.out),
        "--seed", str(args.seed), "--scope", "terrain", "--horizon", "235" if args.smoke else "1350",
        "--memory", str(DATA / "cold-memory.json"), "--friction-reference", str(DATA / "friction-092.json"),
        "--align-finish", "--uphill-support", "--descent-handover", "--exact-ticks", "--require-agreement",
        "--finish-align-distance", ".42", "--fast-brake", "--start-yaw-offset-deg", "-2.5",
        "--finish-shift-m", ".10", "--pit-cap", ".042", "--approach-mode", "crest-support",
        "--toe-mode", "safer", "--test-edge", "A3_cross", "A3_exit",
        "--toe-hold", "--toe-support", "--toe-support-min-grade", "8.45",
        "--valley-support", "--valley-continuation", "--ascent-release-check", "--guarded-optional-pits",
        "--robust-finish-brake", "--observed-route-cost", "shallow-cost", "--pit-foothold-planner",
    ]
    return subprocess.run(command, cwd=REPO, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
