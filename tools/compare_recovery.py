"""Rebuild the paired tilt plot from two archived MuJoCo runs. Requires NumPy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "results/steel-will-20261204-"
OUT = Path("docs/assets/tilt-619012.svg")
SEED = 619012


def read_run(root, variant):
    folder = root / (SOURCE + variant) / "cases" / str(SEED)
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    with np.load(folder / "precision/trace.npz", allow_pickle=False) as z:
        t, q = z["path"][:, 0], z["qpos"][:, 3:7]
    if len(q) != len(t) or not np.allclose(np.linalg.norm(q, axis=1), 1):
        raise ValueError("Expected a unit base quaternion for each path sample")
    # Base z axis dotted with world z. MuJoCo free joints store (w, x, y, z).
    tilt = np.degrees(np.arccos(np.clip(1 - 2*(q[:, 1]**2 + q[:, 2]**2), -1, 1)))
    return result, t, tilt


def compare(root):
    a, t, v100 = read_run(root, "full")
    b, u, v103 = read_run(root, "three-recovery")
    for key in ("seed", "layout_sha256", "actor_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"Cannot match {key}")
    if a["seed"] != SEED or not a["fell"] or b["fell"] or not b["goal_reached"]:
        raise ValueError("Unexpected outcomes")
    report = root / (SOURCE + "three-recovery") / "acceptance.json"
    summary = json.loads(report.read_text(encoding="utf-8"))
    row = next(x for x in summary["rows"] if x["seed"] == SEED)
    start = row["bridges"][0]["time_s"]
    if row["bridges"][0]["kind"] != "valley" or summary["policy_updates"] != 0:
        raise ValueError("Unexpected controller or policy change")
    if not np.array_equal(t, u[:len(t)]) or abs(t[-1] - a["stop_s"]) > 1e-6:
        raise ValueError("The time bases differ")
    if not np.allclose(v100[t < start], v103[:len(t)][t < start], atol=1e-6, rtol=0):
        raise ValueError("The traces differ before the first intervention")
    take = t >= t[-1] - 3 - 1e-8
    return t[take], v100[take], v103[:len(t)][take], start


def render(t, a, b, start):
    x = lambda s: 84 + (s - t[0]) * 248
    y = lambda d: 344 - d * 3.1
    blue, rust, ink = "#006b73", "#bb4626", "#162e40"
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="426" viewBox="0 0 1090 426">',
             '<title>MiniDuck on the A1 valley, seed 619012</title>',
             '<desc>Body tilt from two MuJoCo runs with the same policy. Lower angles are closer to upright.</desc>',
             '<rect width="1090" height="426" fill="#f8fafb"/>',
             '<g font-family="Arial,Helvetica,sans-serif" fill="#162e40">']

    def label(xp, yp, msg, size=18, colour=ink, weight=400, anchor="start"):
        lines.append(f'<text x="{xp:.2f}" y="{yp:.2f}" font-size="{size}" fill="{colour}" font-weight="{weight}" text-anchor="{anchor}">{msg}</text>')

    label(32, 40, "Body tilt through the A1 valley", 27, ink, 700)
    label(1050, 39, "MuJoCo   /   seed 619012   /   frozen policy", 17, "#476073", 400, "end")
    for d in range(0, 81, 20):
        label(65, y(d)+6, f"{d}°", 17, "#476073", 400, "end")
        lines.append(f'<path d="M84 {y(d)} H828" stroke="#d3dee3"/>')
    for s in np.arange(185, 188, .5):
        label(x(s), 375, f"{s:g}", 17, "#476073", 400, "middle")
    label(456, 407, "Simulation time (s)", 18, ink, 400, "middle")
    lines.append(f'<path d="M{x(start):.1f} 90 V344" stroke="#50626e" stroke-width="1.8" stroke-dasharray="5 5"/>')
    label(x(start), 78, f"V103 intervenes at {start:.2f} s", 17, ink, 600, "middle")
    for data, name, colour, dash in [(b, "V103", blue, ""), (a, "V100", rust, ' stroke-dasharray="9 5"')]:
        coords = " ".join(f"{x(s):.2f},{y(v):.2f}" for s, v in zip(t, data))
        lines.append(f'<polyline points="{coords}" stroke="{colour}" stroke-width="4" fill="none" stroke-linejoin="round"{dash}/>')
        end = y(data[-1])
        lines.append(f'<circle cx="828" cy="{end:.2f}" r="5" fill="{colour}"/>')
        label(850, end+6, f"{name}   {data[-1]:.1f}°", 22, colour, 700)
        label(850, end+31, "Fall" if name == "V100" else "Continued to finish", 17)
    label(828, 375, f"{t[-1]:.2f}", 17, ink, 700, "middle")
    lines.append("</g></svg>")
    return "\n".join(lines) + "\n"


def check_replay(root, run):
    """Check a fresh 190 s prefix against the full reference, without resampling."""
    reference = root / (SOURCE + "three-recovery") / "cases" / str(SEED)
    original = json.loads((reference / "result.json").read_text(encoding="utf-8"))
    replay = json.loads((run / "result.json").read_text(encoding="utf-8"))
    for key in ("seed", "actor_sha256", "layout_sha256", "runner_sha256"):
        if original[key] != replay[key]:
            raise ValueError(f"Mismatch in {key}")
    if replay["fell"] or abs(replay["stop_s"] - 190.0) > 1e-6:
        raise ValueError("Expected the 190 s diagnostic run without a fall")
    counts = {"path": 4750, "qpos": 4750, "gait": 9500, "phase": 4750}
    with np.load(reference / "precision/trace.npz", allow_pickle=False) as ref, \
            np.load(run / "precision/trace.npz", allow_pickle=False) as fresh:
        for name, n in counts.items():
            x = fresh[name]
            y = ref[name][:n]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"{name}: expected {y.shape} {y.dtype}, got {x.shape} {x.dtype}")
            if not np.array_equal(x, y):
                bad = np.flatnonzero((x != y).reshape(n, -1).any(axis=1))[0]
                raise ValueError(f"{name}: first differing row {bad} (zero-based)")
            digest = hashlib.sha256(x.tobytes(order="C")).hexdigest()
            print(f"{name}: {n} matched rows, SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write", type=Path, help="Export SVG instead of checking the committed figure")
    parser.add_argument("--replay", type=Path, help="Check a fresh 190 s V103 run directory")
    args = parser.parse_args()
    if args.replay:
        check_replay(args.root, args.replay)
    t, a, b, start = compare(args.root)
    svg = render(t, a, b, start)
    if args.write:
        args.write.write_text(svg, encoding="utf-8")
    elif svg != (args.root / OUT).read_text(encoding="utf-8"):
        raise SystemExit("Plot mismatch. Check input traces before replacing the SVG.")
    print(f"seed {SEED} | {len(t)} paired samples | {start:.2f} s intervention | "
          f"{t[-1]:.2f} s: V100 {a[-1]:.2f} deg, V103 {b[-1]:.2f} deg")
