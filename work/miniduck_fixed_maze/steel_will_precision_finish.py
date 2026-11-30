"""Check whether a stopped robot can celebrate inside a measured finish zone."""

import math

import numpy as np


DEPTH_M = .02
DT = .02


def check_finish(config, samples):
    """Score [time, x, y, yaw, linear speed, angular speed] at 50 Hz."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or not len(samples) or samples.shape[1] != 6 or not np.isfinite(samples).all():
        return dict(allowed=False, reason="invalid_finish_samples")
    value = config.get("position_bound_m")
    bound = float(value) if value is not None else math.inf
    if not math.isfinite(bound) or bound < 0:
        return dict(allowed=False, reason="position_bound_unavailable")
    mode = config["mode"]
    positions = samples[:, 1:3]
    distance_m = None
    crossed = None
    clearance_m = None
    if mode == "point":
        distance = np.linalg.norm(positions - config["xy"], axis=1)
        distance_m = float(distance[-1])
        inside = distance + bound <= DEPTH_M
    elif mode == "line":
        start, end = (np.asarray(config[key], dtype=float) for key in ("start_xy", "end_xy"))
        edge = end - start
        length = float(np.linalg.norm(edge))
        if not math.isfinite(length) or length <= 0.:
            raise ValueError("Finish line endpoints must be distinct")
        tangent = edge / length
        normal = np.array((-tangent[1], tangent[0]))
        forward = float(normal @ config["approach_direction"])
        if not math.isfinite(forward) or abs(forward) <= 1e-8:
            raise ValueError("Approach direction must point across the finish line")
        signed = (positions - start) @ (normal * math.copysign(1., forward))
        across = (positions - start) @ tangent
        clearance_m = float(signed[-1])
        between_ends = (across >= bound) & (across <= length - bound)
        inside = (signed >= bound) & (signed <= DEPTH_M - bound) & between_ends
        before = np.flatnonzero(signed < -bound)
        start_ix = int(before[-1]) if len(before) else len(signed)
        after = np.flatnonzero(signed[start_ix:] > bound)
        crossed = False
        if len(after):
            stop_ix = start_ix + int(after[0]) + 1
            gap = np.diff(samples[start_ix:stop_ix, 0])
            crossed = bool(between_ends[start_ix:stop_ix].all() and np.all(abs(gap - DT) <= 1e-6))
    else:
        raise ValueError(f"Unknown finish mode: {mode}")

    stable = inside & (samples[:, 4] < .02) & (samples[:, 5] < .20)
    stable_ticks = 0
    for i in range(len(samples) - 1, -1, -1):
        if not stable[i]:
            break
        if stable_ticks and abs(samples[i + 1, 0] - samples[i, 0] - DT) > 1e-6:
            break
        stable_ticks += 1
    stable_s = stable_ticks * DT
    settle_s = float(config.get("settle_s", 3.))
    if not math.isfinite(settle_s) or settle_s <= 0.:
        raise ValueError("Finish settle duration must be positive")
    allowed = stable_s >= settle_s and (crossed is not False)
    return dict(allowed=allowed, mode=mode, stable_s=stable_s,
                required_stable_s=settle_s, position_bound_m=bound,
                endpoint_distance_m=distance_m, distance_past_line_m=clearance_m,
                crossed_line=crossed)
