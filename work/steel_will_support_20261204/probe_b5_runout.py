"""Vary only the post-descent speed cap from recorded B5 native states."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("classroom", "assets", "run", "out"):
        parser.add_argument("--" + name, required=True, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "steel_will_cold_start_20261202/tools"))
    from miniduck_next_wave import configure

    configure(here.parents[1], args.classroom, args.assets)
    import evaluate as ev
    import numpy as np
    from probe_finish_and_climb import native_tick, restore
    from probe_valley_reentry import init_model

    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    if args.out.exists():
        parser.error("Choose a fresh output file")
    precision = args.run / "precision"
    trace = precision / "trace.npz"
    transition = read(args.run / "transition.json")
    assert transition["seed"] == 619002 and transition["fell"]
    assert digest(trace) == transition["trace_sha256"]
    assert digest(ev.BASE) == transition["actor_sha256"]
    layout = read(precision / "layout.json")
    friction = read(args.run / "friction_model_receipt.json")["geom_sliding_prediction_and_live"]
    actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))

    rows = []
    with np.load(trace, allow_pickle=False) as src:
        meta = src["snapshot_metadata"]
        gait = src["gait"]
        path, poses = src["path"], src["qpos"]
        release = float(gait[np.flatnonzero((gait[:, 0] >= 753) & (gait[:, 2] > .090))[0], 0])
        for time in (753.82, 754.02, 754.22):
            i = int(np.argmin(np.abs(meta[:, 0] - time)))
            assert abs(meta[i, 0] - time) < .011
            stamp, x, y, reference, phase = map(float, meta[i, :5])
            for ratio in (1., .92):
                for cap in (.105, .055, .034):
                    init_model(layout, ev)
                    for geom, (_, live) in friction.items():
                        ev.A.model.geom(geom).friction[0] = live * ratio
                    restore(ev, actor, src["snapshot_state"][i], phase, src["snapshot_actions"][i], 1.)
                    peak, failed, error, comparisons = 0., False, 0., 0
                    for j in range(175):
                        # Freeze the captured heading. This isolates speed but does not replay route logic.
                        tick = round(stamp / .02) + j + 1
                        k = int(np.searchsorted(gait[:, 0], min(tick * .02, gait[-1, 0]) - 1e-8))
                        t, _, vx, vy, yaw_rate, rate = gait[k, :6]
                        tilt, failed = native_tick(ev, actor, (min(vx, cap), vy, yaw_rate), reference, rate)
                        peak = max(peak, tilt)
                        if tick * .02 < release and ratio == 1.:
                            ref_index = int(np.searchsorted(path[:, 0], tick * .02 - 1e-8))
                            if ref_index < len(path) and abs(path[ref_index, 0] - tick * .02) < 1e-8:
                                error = max(error, float(np.max(np.abs(ev.A.data.qpos - poses[ref_index]))))
                                comparisons += 1
                        if failed:
                            break
                    rows.append(dict(snapshot_time_s=round(stamp, 2), friction_scale=ratio,
                                     command_cap_m_s=cap, seconds=round((j + 1) * .02, 2),
                                     failed=failed, max_tilt_deg=peak,
                                     advance_m=float(ev.A.data.qpos[0]) - x,
                                     side_displacement_m=float(ev.A.data.qpos[1]) - y,
                                     prefix_pose_max_error=error if comparisons else None,
                                     prefix_comparisons=comparisons))
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(dict(scope="Fixed-heading native snapshot ablation, not a closed-loop route",
                       seed=619002, speed_release_time_s=release, report_fall_time_s=transition["stop_s"],
                       actor_sha256=transition["actor_sha256"], trace_sha256=transition["trace_sha256"],
                       policy_updates=0, rows=rows), out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
