"""Render a continuous native navigation window or the complete finish and dance."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "training", "assets", "run", "out"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--start", required=True, type=float)
    parser.add_argument("--end", type=float, help="End a navigation-only segment at this simulation time")
    parser.add_argument("--show-walls", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
    from miniduck_next_wave import configure

    configure(args.repo, args.training, args.assets)
    import evaluate as ev
    from steel_will import assemble

    folder = args.run / "precision"
    layout = json.loads((folder / "layout.json").read_text(encoding="utf-8"))
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        times = trace["path"][:, 0]
        poses = trace["qpos"]
        if len(times) < 2 or len(poses) != len(times) or not np.allclose(np.diff(times), .04):
            raise ValueError("Expected continuous native navigation poses at 25 Hz")
        if args.end is None:
            live = report["independent_memory_finish"]
            if not live["passed"] or not live["continuity"]["clock_contiguous"]:
                raise ValueError("A continuous physical finish and dance are required")
            times = np.r_[times, trace["memory_dance_t"]]
            poses = np.vstack((poses, trace["memory_dance_qpos"]))
    finish = report["seconds"]
    if args.end is not None:
        start, end = args.start, args.end
        if not math.isfinite(start) or not math.isfinite(end) or not times[0] <= start < end <= times[-1] + 1e-8:
            parser.error("The segment must stay within the recorded navigation poses")
        deadline_label = "Segment only / no full-course result"
    else:
        end = times[-1]
        if not times[0] <= args.start < finish < end:
            parser.error("Start inside the recorded navigation")
        deadline_label = "Navigation within 1350 s" if finish <= 1350. else "1350 s deadline exceeded"
    fps, width, view_height = 25, 832, 464
    height = view_height + 68
    ffmpeg = [get_ffmpeg_exe(), "-n", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
              "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", str(args.out)]
    font = ImageFont.truetype("arial.ttf", 19)
    model = assemble(layout, ev.build_world, render_tile_m=2.5)
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = view_height
    data = ev.mujoco.MjData(model)
    camera = ev.mujoco.MjvCamera()
    camera.type = ev.mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.azimuth, camera.elevation = (2.8 if args.show_walls else 1.9), 110., -53.
    option = ev.mujoco.MjvOption()
    option.geomgroup[3] = 1
    option.geomgroup[4] = int(args.show_walls)
    option.geomgroup[5] = 1
    look = poses[int(np.searchsorted(times, args.start)), :2].copy()
    with ev.mujoco.Renderer(model, width=width, height=view_height) as renderer, subprocess.Popen(
            ffmpeg, stdin=subprocess.PIPE) as process:
        for frame in range(int(np.ceil((end-args.start)*fps))):
            time = args.start + frame / fps
            index = max(0, int(np.searchsorted(times, time+1e-7, side="right"))-1)
            data.qpos[:] = poses[index]
            ev.mujoco.mj_forward(model, data)
            look += .065 * (poses[index, :2] - look)
            camera.lookat[:] = [look[0]+.12, look[1], .13]
            renderer.update_scene(data, camera=camera, scene_option=option)
            picture = Image.new("RGB", (width, height), (18, 23, 31))
            picture.paste(Image.fromarray(renderer.render()), (0, 34))
            draw = ImageDraw.Draw(picture)
            phase = "Navigation" if time < finish else "Victory dance" if time < finish+10. else "Hold after dance"
            draw.text((14, 7), f"Steel Will / Run from start / Seed {report['seed']}", fill="white", font=font)
            draw.text((14, view_height+40), f"1x   {time:.2f} s   {phase}   |   {deadline_label}",
                      fill=(170, 223, 214), font=font)
            process.stdin.write(picture.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg could not encode the replay")


if __name__ == "__main__":
    main()
