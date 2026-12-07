"""Compare cadence at recorded A1 states without changing the deployed policy."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("classroom", "assets", "runs", "out"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if args.out.exists() or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose unique seeds and a fresh output file")
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "steel_will_cold_start_20261202/tools"))
    from miniduck_next_wave import configure

    configure(here.parents[1], args.classroom, args.assets)
    import evaluate as ev
    import numpy as np
    from probe_finish_and_climb import native_tick, restore
    from probe_valley_reentry import init_model

    actor_sha = digest(ev.BASE)
    actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
    rows = []
    for seed in args.seeds:
        run = args.runs / f"trial_{seed}"
        folder = run / "precision"
        transition = read(run / "transition.json")
        trace = folder / "trace.npz"
        trace_sha = digest(trace)
        if transition["trace_sha256"] != trace_sha or transition["actor_sha256"] != actor_sha:
            raise ValueError(f"Input hash mismatch for {seed}")
        report = read(folder / "report.json")
        if report["seed"] != seed:
            raise ValueError(f"Incorrect report seed for {seed}")
        valley = next(e["time_s"] for e in report["events"] if e["event"] == "wave_valley_pace")
        friction = read(run / "friction_model_receipt.json")["geom_sliding_prediction_and_live"]
        init_model(read(folder / "layout.json"), ev)
        with np.load(trace, allow_pickle=False) as raw:
            metadata = raw["snapshot_metadata"]
            states, actions = raw["snapshot_state"], raw["snapshot_actions"]
            picked = []
            for offset in (1.4, 2.2):
                eligible = np.flatnonzero((metadata[:, 0] >= valley + offset - 1e-6)
                    & (metadata[:, 0] <= valley + offset + .40) & (metadata[:, 6] >= .03))
                if not len(eligible):
                    raise ValueError(f"No A1 recovery sample for seed {seed}, offset {offset}")
                picked.append(int(eligible[0]))
        for index in picked:
            time, x, y, heading, phase, rate, vx, vy, yaw_rate = map(float, metadata[index])
            for scale in (1., .95, 1.05, 1.10):
                for friction_scale in (1., .90):
                    for geom, (_, live) in friction.items():
                        ev.A.model.geom(geom).friction[0] = float(live) * friction_scale
                    restore(ev, actor, states[index], phase, actions[index], 1.)
                    peak, failed, left_on, right_on = 0., False, 0, 0
                    prev_left, prev_right = map(bool, ev.A.contacts())
                    for tick in range(160):
                        tilt, failed = native_tick(ev, actor, (vx, vy, yaw_rate), heading, rate * scale)
                        peak = max(peak, tilt)
                        left, right = map(bool, ev.A.contacts())
                        left_on += left and not prev_left
                        right_on += right and not prev_right
                        prev_left, prev_right = left, right
                        if failed:
                            break
                    elapsed = (tick + 1) * .02
                    rows.append(dict(seed=seed, trace_sha256=trace_sha, snapshot_time_s=round(time, 2),
                                     base_cadence=rate, cadence_scale=scale, friction_scale=friction_scale,
                                     command_vx_m_s=vx, seconds=elapsed, peak_tilt_deg=peak, failed=failed,
                                     advance_m=float(ev.A.data.qpos[0]) - x,
                                     lateral_m=float(ev.A.data.qpos[1]) - y,
                                     left_touchdowns=left_on, right_touchdowns=right_on))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(scope="Native fixed-command short rollouts, not full controller replays",
                       policy_updates=0, actor_sha256=actor_sha, rows=rows),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {len(rows)} native rollouts to {args.out}")


if __name__ == "__main__":
    main()
