"""Verify the restricted A1 recovery and the slower terminal approach together."""

import argparse
from functools import partial
import sys
from unittest.mock import patch

import probe_a1_pace_hold
import probe_a3_pace_hold
import probe_finish_pacing
import run_contact_stress


def run():
    with patch.object(sys, "argv", [*sys.argv, "--first-alert-only"]):
        probe_finish_pacing.main(probe_a1_pace_hold.main)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stress", choices=("sliding90", "delay20"))
    parser.add_argument("--a3-hold", choices=("cycle", "forecast"))
    settings, _ = parser.parse_known_args()
    run_case = partial(run_contact_stress.main, run) if settings.stress else run
    if settings.a3_hold:
        probe_a3_pace_hold.main(run_case)
    else:
        run_case()


if __name__ == "__main__":
    main()
