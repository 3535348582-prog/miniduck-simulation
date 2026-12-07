"""Replay the frozen support-controller recipe from a fresh course start."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
COLD_START = HERE.parent / "steel_will_cold_start_20261202"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("classroom", "assets", "out"):
        parser.add_argument(f"--{option}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--horizon", type=int, default=1350)
    parser.add_argument("--recipe", type=Path, default=HERE / "recipe.json")
    args = parser.parse_args()
    if not 1 <= args.horizon <= 1350:
        parser.error("Choose a horizon between 1 and 1350 simulated seconds")
    if args.out.exists() or args.out.with_suffix(".log").exists():
        parser.error("Choose a fresh output path")

    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    runner = (HERE / recipe["controller"]).resolve()
    if runner.parent != HERE / "controllers" or not runner.is_file():
        parser.error("The recipe must select a controller in this replay directory")
    sys.path.insert(0, str(COLD_START))
    import reproduce

    execute = subprocess.run

    def run_frozen(command, **kwargs):
        command[3] = str(runner)
        command[command.index("--horizon") + 1] = str(args.horizon)
        command[command.index("--tools") + 1] = str(HERE / "tools")
        command.extend(recipe["arguments"])
        env = os.environ.copy()
        # The two revised tools take precedence. Other modules use the existing runtime tools.
        env["PYTHONPATH"] = str(COLD_START / "tools")
        with args.out.with_suffix(".log").open("xb") as log:
            return execute(command, env=env, stdout=log, stderr=subprocess.STDOUT, **kwargs)

    argv = [str(COLD_START / "reproduce.py"), "--classroom", str(args.classroom),
            "--assets", str(args.assets), "--seed", str(args.seed), "--out", str(args.out)]
    with patch.object(sys, "argv", argv), patch.object(reproduce.subprocess, "run", run_frozen):
        return reproduce.main()


if __name__ == "__main__":
    raise SystemExit(main())
