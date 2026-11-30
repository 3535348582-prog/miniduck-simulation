"""Render synchronized baseline/candidate native trajectories for one seed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def scratch_directory(parent):
    scratch = parent / (".speed-replay-" + uuid4().hex)
    scratch.mkdir()
    try:
        yield scratch
    finally:
        for name in ("baseline.mp4", "candidate.mp4", "header.png"):
            (scratch / name).unlink(missing_ok=True)
        scratch.rmdir()


def load(directory):
    with (directory / "report.json").open(encoding="utf-8") as stream:
        report = json.load(stream)
    with (directory / "layout.json").open(encoding="utf-8") as stream:
        layout = json.load(stream)
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        first = trace["qpos"][0].copy()
        last_time = float(trace["path"][-1, 0])
    return report, layout, first, last_time


def approach_time(directory, report, edge, x_reference):
    event = next(e for e in report["events"] if e["event"] == "junction_turn_settled" and e["edge"] == edge)
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        path = trace["path"]
        matches = np.flatnonzero((path[:,0] >= event["time_s"]) & (path[:,1] >= x_reference))
        if not len(matches):
            raise ValueError(f"missing physical landmark on {edge}")
        return float(path[matches[0],0])


def header(banner, pair, label, left_name, right_name, finish=False, full_ends=None):
    canvas = Image.new("RGB", (1920, 110), "#111c26")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 28)
    smaller = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 21)
    for index, (report, name, tint) in enumerate(zip(pair, (left_name, right_name), ("#b4d9f0", "#f5cf7f"))):
        x = 960 * index + 22
        draw.text((x, 9), name, font=font, fill=tint)
        first = {}
        for event in report["events"]:
            first.setdefault(event["event"], event["time_s"])
        parts = []
        for event, text in (("blocked_connector", "首次发现封路"), ("returned_to_local_junction", "返回路口")):
            if event in first:
                parts.append(f"{text} {first[event]:.2f} s")
        returned = [e for e in report["events"] if e["event"] == "returned_to_local_junction"]
        if len(returned) > 1:
            parts.append(f"第二次返回 {returned[1]['time_s']:.2f} s")
        if finish:
            dance = report["celebration"]
            parts = [f"过线 {dance['finish_crossing_s']:.2f} s",
                     f"停稳完成 {report['seconds']:.2f} s",
                     f"完舞后停稳 {dance['post_dance_hold_s']:.2f} s"]
        if full_ends:
            if report.get("fell"):
                status = "跌倒"
            elif report.get("collision"):
                status = "碰撞"
            elif report.get("strict_run_passed"):
                status = "整程通过"
            else:
                status = "记录结束，未完成整程"
            parts = [f"seed {report['seed']}", f"{full_ends[index]:.2f} s {status}", "结束后定格"]
        draw.text((x, 58), "    ".join(parts) or label, font=smaller, fill="#f0f4f7")
    canvas.save(banner)


def make(args):
    directories = [args.baseline.resolve(), args.candidate.resolve()]
    runs = [load(directory) for directory in directories]
    base, candidate = runs
    if (base[0]["seed"] != candidate[0]["seed"] or base[1] != candidate[1]
            or not np.array_equal(base[2], candidate[2])):
        raise ValueError("Both traces must have identical layout, seed and initial recorded pose")
    full_ends = None
    if args.full:
        if args.start is not None or args.end is not None or args.finish is not None or args.also or args.course_highlights:
            raise ValueError("Use --full without highlights or cropping")
        full_ends = []
        for directory, (report, _, _, last_time) in zip(directories, runs):
            if abs(last_time - report["seconds"]) > .05:
                raise ValueError(f"Report endpoint differs from final native trace time in {directory}")
            with np.load(directory / "trace.npz", allow_pickle=False) as trace:
                duration = report["celebration"]["ended_s"] if "dance_qpos" in trace.files else report["seconds"]
            full_ends.append(float(duration))
        intervals_by_panel = [[(0., end)] for end in full_ends]
    elif args.finish is not None:
        if args.start is not None or args.end is not None or args.also or args.finish <= 0:
            raise ValueError("Use --finish alone with a positive duration")
        if not all(r[0].get("strict_run_passed") and r[0].get("celebration", {}).get("pass") for r in runs):
            raise ValueError("A complete passing record with dance is required for each side")
        intervals_by_panel = [[(r[0]["celebration"]["ended_s"] - args.finish, r[0]["celebration"]["ended_s"])]
                              for r in runs]
        if any(not 0 <= ints[0][0] < r[0]["celebration"]["finish_crossing_s"]
               for r,ints in zip(runs, intervals_by_panel)):
            raise ValueError("Finish interval must cover the approach and line crossing")
        captions = ["舞后停稳结束时刻对齐"]
        if args.course_highlights:
            if args.failed is None:
                raise ValueError("Specify failure evidence with --failed for course highlights")
            failed = json.loads((args.failed / "report.json").read_text(encoding="utf-8"))
            failed_layout = json.loads((args.failed / "layout.json").read_text(encoding="utf-8"))
            if failed.get("strict_run_passed") or failed["seed"] != base[0]["seed"] or failed_layout != base[1]:
                raise ValueError("Failure witness must correspond to this same map and seed")
            captions = ["旧候选失稳路段 · 同一纵向位置对齐", "10°上坡至下坡 · 坡脚位置对齐", *captions]
            terminal_profile = next(p for p in base[1]["terrain"]["profiles"] if p["zone"] == 9)
            slope_x = terminal_profile["x"] + terminal_profile["direction"] * terminal_profile["points"][0]
            for directory,run,ints in zip(directories,runs,intervals_by_panel):
                mid = approach_time(directory,run[0],["J5","C5_cross"],failed["final_xy"][0])
                slope = approach_time(directory,run[0],["A9_cross","A9_exit"],slope_x)
                ints[:0] = [(mid-7,mid+8),(slope-2,slope+23)]
    else:
        if args.start is None or args.end is None:
            raise ValueError("Specify --start and --end or --finish")
        intervals = [(args.start, args.end), *args.also]
        if any(not (0 <= a < b <= min(r[3] + 1e-5 for r in runs)) for a,b in intervals):
            raise ValueError("Requested interval exceeds the common recorded interval")
        intervals_by_panel = [intervals, intervals]
    ffmpeg = get_ffmpeg_exe()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with scratch_directory(args.out.parent) as scratch:
        panels = [scratch / "baseline.mp4", scratch / "candidate.mp4"]
        def replay(item):
            directory, panel, intervals = item
            pieces = []
            try:
                for i, (a,b) in enumerate(intervals):
                    clip = panel if len(intervals) == 1 else panel.with_suffix(f".{i}.mp4")
                    pieces.append(clip)
                    subprocess.run([sys.executable, "-B", str(HERE / "steel_will_replay.py"),
                                    "--classroom", str(args.classroom.resolve()), "--run", str(directory),
                                    "--curriculum", "--third-person", "--start", str(a),
                                    "--end", str(b), "--out", str(clip),
                                    *(["--last-recorded-frame"] if args.full else []),
                                    *(["--caption", captions[i]] if args.finish else []),
                                    *(["--finish-line"] if args.finish and i == len(intervals)-1 else [])],
                                   check=True, creationflags=NO_WINDOW)
                if len(intervals) > 1:
                    listing = panel.with_suffix(".txt")
                    listing.write_text("".join(f"file '{p.name}'\n" for p in pieces), encoding="utf-8")
                    try:
                        subprocess.run([ffmpeg, "-v","error","-nostdin","-n","-f","concat","-safe","1",
                                        "-i",str(listing),"-c","copy",str(panel)],check=True,creationflags=NO_WINDOW)
                    finally:
                        listing.unlink(missing_ok=True)
            finally:
                for p in pieces:
                    if p != panel:
                        p.unlink(missing_ok=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(replay, zip(directories, panels, intervals_by_panel)))
        banner = scratch / "header.png"
        header(banner, (base[0], candidate[0]), "第 10 关", args.left, args.right, finish=bool(args.finish), full_ends=full_ends)
        padding = ["", ""]
        if full_ends:
            frames = [math.ceil(end * 16) for end in full_ends]
            padding = [f",tpad=stop_mode=clone:stop={max(frames) - count}" for count in frames]
        filters = (f"[0:v]scale=960:540{padding[0]}[left];[1:v]scale=960:540{padding[1]}[right];"
                   "[left][right]hstack=shortest=1[pair];[2:v][pair]vstack=shortest=1,format=yuv420p[v]")
        subprocess.run([ffmpeg, "-hide_banner", "-v", "error", "-nostdin", "-n", "-i", str(panels[0]),
                        "-i", str(panels[1]), "-loop", "1", "-framerate", "16", "-i", str(banner),
                        "-filter_complex", filters, "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "fast",
                        "-threads", "2", "-crf", "20", "-movflags", "+faststart", str(args.out)],
                       check=True, creationflags=NO_WINDOW)
    decoded = subprocess.run([ffmpeg, "-v", "error", "-xerror", "-nostdin", "-nostats", "-progress", "pipe:1",
                              "-i", str(args.out), "-f", "null", "-"], check=True,
                             capture_output=True, text=True, creationflags=NO_WINDOW)
    decoded_frames = int([line.split("=", 1)[1] for line in decoded.stdout.splitlines() if line.startswith("frame=")][-1])
    if full_ends and decoded_frames != max(frames):
        raise RuntimeError(f"Decoded {decoded_frames} frames, expected {max(frames)} at 16 fps")
    receipt = {"seed": base[0]["seed"], "playback_rate":1, "sim_intervals_s_by_panel":intervals_by_panel,
               "alignment":captions if args.finish else "simulation clock",
               "source_trace_sha256":{str(p):sha(p / "trace.npz") for p in directories},
               "file":str(args.out), "bytes":args.out.stat().st_size, "sha256":sha(args.out)}
    if full_ends:
        receipt.update(full_recording=True, video_fps=16, expected_frames=max(frames), decoded_frames=decoded_frames,
                       terminal_freeze_frames=[max(frames) - count for count in frames],
                       source_reports_sha256=[sha(d / "report.json") for d in directories],
                       source_layouts_sha256=[sha(d / "layout.json") for d in directories])
    args.out.with_suffix(".json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "out", "classroom"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--start", type=float)
    cli.add_argument("--full", action="store_true", help="Render both complete recordings; hold the shorter final pose on the common clock")
    cli.add_argument("--end", type=float)
    cli.add_argument("--finish", type=float, metavar="SECONDS", help="Use the last N seconds of each original run")
    cli.add_argument("--course-highlights", action="store_true", help="Include the location of an earlier loss and the 10° slope")
    cli.add_argument("--failed", type=Path)
    cli.add_argument("--also", type=float, nargs=2, action="append", default=[])
    cli.add_argument("--left", default="基准 · 原速度策略")
    cli.add_argument("--right", default="候选 · 开阔平地提速")
    make(cli.parse_args())
