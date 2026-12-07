"""Render Steel Will's native geoms and real trajectories from above."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from steel_will import assemble, height, zones


def select_dance(row, archive, memory_finish=False):
    """Return the after-step physical poses and their timestamps on the mission clock."""
    if memory_finish:
        gate = row["independent_memory_finish"]
        result = gate.get("dance") or {}
        poses = archive["memory_dance_qpos"] if "memory_dance_qpos" in archive.files else None
        if poses is None or not len(poses):
            if result.get("dance_ticks", 0):
                raise ValueError("Reported dance without recorded native frames")
            return None, None, result
        proof = gate["continuity"]
        nav_state, dance_state = (archive[k] for k in ("memory_nav_final_state", "memory_pre_dance_state"))
        digest = hashlib.sha256(nav_state.tobytes()).hexdigest()
        if not (np.array_equal(nav_state, dance_state) and digest == proof["nav_integration_sha256"]
                and digest == proof["first_step_input_integration_sha256"] and proof["same_live_mjdata"]
                and proof["same_live_model"] and proof["clock_contiguous"] and gate["native_celebration_calls"] == 1):
            raise ValueError("Same-process native handover does not verify")
        ts = archive["memory_dance_t"]
        navigation_time = proof["nav_physics_time_s"]
        if not (len(poses) == len(ts) == proof["physics_samples"] and np.isfinite(poses).all()
                and abs(navigation_time - proof["pre_dance_physics_time_s"]) < 1e-7
                and np.allclose(np.diff(np.r_[navigation_time, ts]), .02, rtol=0, atol=1e-6)):
            raise ValueError("Discontinuous dance samples")
        times = row["seconds"] + (ts - navigation_time)
        if abs(times[-1] - result["ended_s"]) > 1e-6:
            raise ValueError("Dance timestamps do not agree with the mission receipt")
        return poses, times, result
    result = row.get("celebration") or {}
    poses = archive["dance_qpos"] if "dance_qpos" in archive.files else None
    if poses is None or not len(poses):
        return None, None, result
    times = np.linspace(row["seconds"], result["ended_s"], len(poses)+1)[1:]
    return poses, times, result


def playback_segments(start, end, rate, slow_ranges):
    current = start
    slow_end = start
    for low, high in sorted(slow_ranges):
        low, high = max(start, low), min(end, high)
        if high <= low or high <= slow_end:
            continue
        if low > current:
            yield current, low, rate
        yield max(current, low), high, 1.
        current = slow_end = high
    if current < end:
        yield current, end, rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classroom", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--trial")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--end", type=float)
    parser.add_argument("--speed", type=float, default=1.)
    parser.add_argument("--whole-map", action="store_true")
    parser.add_argument("--follow-body", action="store_true")
    parser.add_argument("--third-person", action="store_true")
    parser.add_argument("--slow", type=float, nargs=2, metavar=("START", "END"), action="append", default=[])
    parser.add_argument("--dp6", action="store_true")
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--camera", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--caption")
    parser.add_argument("--memory-finish", action="store_true", help="Replay the separately scored native memory-route dance")
    parser.add_argument("--finish-line", action="store_true", help="Annotate the recorded 3-D finish-line position in follow-camera video")
    parser.add_argument("--last-recorded-frame", action="store_true",
                        help="Use the last saved qpos for the final video frame of a terminal replay")
    args = parser.parse_args()
    if args.third_person:
        args.follow_body = True
    if not math.isfinite(args.speed) or args.speed <= 0.:
        parser.error("--speed must be a finite positive playback rate")
    if args.dp6 and (not args.trial or args.whole_map):
        parser.error("--dp6 needs a recorded local trial")
    if args.curriculum and (args.trial or args.dp6):
        parser.error("--curriculum reads the run's native report and trace")
    if args.follow_body and (args.whole_map or args.camera or not (args.curriculum or args.trial)):
        parser.error("--follow-body needs a recorded trial and selects its own camera")
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom.resolve())

    import evaluate as ev
    from imageio_ffmpeg import get_ffmpeg_exe

    layout_file = args.run / "layout.json"
    if args.dp6:
        layout_file = args.run / (args.trial.rsplit("_", 1)[0] + "_layout.json")
    layout = json.loads(layout_file.read_text(encoding="utf-8"))
    manifest = None if args.dp6 or args.curriculum else json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    graph = json.loads((args.run / "network.json").read_text(encoding="utf-8")) if args.curriculum else None
    recorded = args.curriculum or bool(args.trial)
    if args.memory_finish and not args.curriculum:
        parser.error("--memory-finish needs the recorded curriculum trial")
    width, pixels = (1440, 960) if args.whole_map or not recorded else (960, 576)
    if args.follow_body:
        width, pixels = 1280, 720
    trace, dance, row = None, None, None
    first_index = 0
    if recorded:
        if args.curriculum:
            row = json.loads((args.run / "report.json").read_text(encoding="utf-8"))
            source = args.run / "trace.npz"
            section = f"第 {row['level']} 关" if "level" in row else "实测轨迹"
        else:
            rows = [json.loads(line) for line in (args.run / "trials.jsonl").read_text(encoding="utf-8").splitlines()]
            if args.dp6:
                matches = [r for r in rows if f"{r['scene']}_{r['seed']}" == args.trial]
            else:
                matches = [r for r in rows if f"{r['section']}_{r['profile']}_{r['seed']}" == args.trial]
            if len(matches) != 1:
                parser.error("the replay name must match exactly one recorded trial")
            row = matches[0]
            section = "DP6" if args.dp6 else row["section"]
            source = args.run / (args.trial + ".npz")
        seed = row["seed"]
        with np.load(source, allow_pickle=False) as loaded:
            trace, path = loaded["qpos"], loaded["path"]
            dance,dance_times,celebration = select_dance(row, loaded, args.memory_finish)
        last_time = celebration["ended_s"] if dance is not None else row["seconds"]
        end = last_time if args.end is None else min(last_time, args.end)
        if not 0. <= args.start < end:
            parser.error("the replay needs 0 <= start < end within the trial")
        first_index = max(0, int(np.searchsorted(path[:, 0], args.start, side="right")) - 1)
        last_index = int(np.searchsorted(path[:, 0], end, side="right"))
        visible_poses = trace[first_index:max(first_index + 1, last_index)]
        if not args.whole_map:
            xy = np.median(visible_poses[:, :2], axis=0)
            radius = max(1.1, *np.max(np.abs(visible_poses[:, :2] - xy), axis=0))
            camera = [*xy, float(np.max(visible_poses[:, 2])) + (radius + .55) / math.tan(math.radians(16.5))]
        else:
            camera = [0., 0., 79.]
            if graph:
                x0, x1 = layout["start_xy_yaw"][0], layout["goal_xy"][0]
                camera = [(x0 + x1) / 2., 0., max(8.2, (abs(x1 - x0) * .5 + 1.2) / .43)]
    else:
        camera = [0., 0., 75.]
    if args.camera is not None:
        if args.camera[2] <= 0. or not all(math.isfinite(value) for value in args.camera):
            parser.error("--camera must specify a positive finite height")
        camera = args.camera
    focal = pixels / (2 * math.tan(math.radians(16.5)))

    def pixel(x, y, z=0.):
        scale = focal / (camera[2] - z)
        return width / 2 + (x - camera[0]) * scale, pixels / 2 - (y - camera[1]) * scale

    if args.follow_body:
        camera = [*visible_poses[0, :2], 2.95]
    model = assemble(layout, ev.build_world, camera=camera, spacing=.025 if args.follow_body else .060,
                     render_tile_m=4. if args.follow_body else None)
    model.vis.global_.offwidth, model.vis.global_.offheight = width, pixels
    data = ev.mujoco.MjData(model)
    scene = ev.mujoco.MjvOption()
    scene.geomgroup[3:5] = 1
    font_path = Path(os.environ["WINDIR"]) / "Fonts/msyh.ttc"
    font = ImageFont.truetype(str(font_path), 21)
    small = ImageFont.truetype(str(font_path), 15)
    if args.follow_body:
        cam_id = model.camera("steel_overhead").id
        tile_ids = [i for i in range(model.ngeom) if model.geom(i).name.startswith("steel_tile_")]
        tile_centers = model.geom_pos[tile_ids, :2].copy()
        angle = math.radians(23.)
        sine, cosine = math.sin(angle), math.cos(angle)
        model.cam_quat[cam_id] = (math.cos(angle / 2.), math.sin(angle / 2.), 0., 0.)
        focus = visible_poses[0, :3].copy()
        heading = np.array([1., 0.])
        basis = np.eye(3)
        if args.third_person:
            model.cam_fovy[cam_id] = 48.
            focal = pixels / (2 * math.tan(math.radians(24.)))
            facing = path[max(0, first_index), 3]
            heading[:] = math.cos(facing), math.sin(facing)
        section = section if args.curriculum or args.dp6 else "第 1 关"
        outlines = []
        for profile in layout["terrain"]["profiles"]:
            side = float(profile["width"]) * .5
            lengths = profile["points"]
            heights = profile["elevations"]
            for a, b, lo, hi in zip(lengths, lengths[1:], heights, heights[1:]):
                xa = profile["x"] + profile["direction"] * a
                xb = profile["x"] + profile["direction"] * b
                y = profile["y"]
                tint = "#d38a51" if hi > lo else "#5eafbf" if hi < lo else "#a2a991"
                outlines += [((xa, y + dy, lo), (xb, y + dy, hi), tint) for dy in (-side, side)]

        def perspective(point):
            delta = np.asarray(point) - model.cam_pos[cam_id]
            x, y, z = delta
            if args.third_person:
                x, vertical, backwards = basis.T @ delta
                depth = -backwards
            else:
                depth, vertical = y * sine - z * cosine, y * cosine + z * sine
            if depth <= .05:
                return None
            scale = focal / depth
            return width / 2 + x * scale, pixels / 2 - vertical * scale

    def frame(renderer, pose=None, sec=None, rate=None):
        if pose is None:
            ev.mujoco.mj_resetDataKeyframe(model, data, 0)
            data.qpos[0], data.qpos[1] = layout["start_xy_yaw"][:2]
        else:
            data.qpos[:] = pose
        if args.follow_body:
            focus[:] += .21 * (pose[:3] - focus)
            if args.third_person:
                w, x, y, z = pose[3:7]
                yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                heading[:] = .84 * heading + .16 * np.array([math.cos(yaw), math.sin(yaw)])
                heading[:] /= max(np.linalg.norm(heading), 1e-9)
                side = np.array([-heading[1], heading[0]])
                eye_xy = focus[:2] - 1.05 * heading + .45 * side
                eye = np.r_[eye_xy, focus[2] + .89]
                target = np.r_[focus[:2] + .30 * heading, focus[2] - .06]
                forward = target - eye
                forward /= np.linalg.norm(forward)
                right = np.cross(forward, [0., 0., 1.])
                right /= np.linalg.norm(right)
                basis[:] = np.column_stack((right, np.cross(right, forward), -forward))
                model.cam_pos[cam_id] = eye
                ev.mujoco.mju_mat2Quat(model.cam_quat[cam_id], basis.ravel())
            else:
                model.cam_pos[cam_id] = (focus[0], focus[1] - 2.75 * math.tan(angle), focus[2] + 2.75)
            visible = np.all(np.abs(tile_centers - focus[:2]) <= 4.7, axis=1)
            model.geom_group[tile_ids] = np.where(visible, 3, 5)
            ev.mujoco.mj_kinematics(model, data)
            ev.mujoco.mj_comPos(model, data)
            ev.mujoco.mj_camlight(model, data)
        else:
            ev.mujoco.mj_fwdPosition(model, data)
        renderer.update_scene(data, camera="steel_overhead", scene_option=scene)
        out = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(out)
        if args.follow_body:
            for a, b, tint in outlines:
                if min(a[0], b[0]) - 2.1 <= focus[0] <= max(a[0], b[0]) + 2.1 and abs(a[1] - focus[1]) < 1.4:
                    p, q = perspective(a), perspective(b)
                    if p is not None and q is not None:
                        draw.line((p, q), fill=tint, width=3)
            for pit in layout["terrain"]["pits"]:
                if abs(pit["x"] - focus[0]) > 2.1 or abs(pit["y"] - focus[1]) > 1.4:
                    continue
                x, y = pit["x"], pit["y"]
                z = float(height(layout["terrain"], x, y)) + pit["depth"]
                dx, dy = pit["length"] / 2, pit["width"] / 2
                border = [perspective((x + a, y + b, z)) for a, b in ((-dx, -dy), (-dx, dy), (dx, dy), (dx, -dy))]
                if all(point is not None for point in border):
                    draw.line([*border, border[0]], fill="#d99462", width=2)
            if args.finish_line and "finish_line_x" in layout:
                finish_x = layout["finish_line_x"]
                center_y = layout["goal_xy"][1]
                if abs(finish_x - focus[0]) < 2.1:
                    # Leave a gap at the body, so an overlay can never hide the feet.
                    for sign in (-1, 1):
                        ends = [perspective((finish_x, center_y + sign * dy, .003))
                                for dy in (.22, .70)]
                        if all(pt is not None for pt in ends):
                            draw.line(ends, fill="#9df6b6", width=4)
                    pt = perspective((finish_x, center_y + .53, .003))
                    if pt:
                        draw.text(pt, "终点线", font=small, fill="#c9ffdb", stroke_width=2, stroke_fill="#20372e")
                if dance is not None and sec >= celebration["celebration_started_s"] + celebration["dance_duration_s"]:
                    status = "舞后停稳"
                elif dance is not None and sec >= celebration["celebration_started_s"]:
                    status = "胜利舞蹈"
                elif celebration and celebration.get("finish_crossing_s") is not None and sec >= celebration["finish_crossing_s"]:
                    status = "已过线 · 减速停稳"
                elif abs(finish_x - focus[0]) < 2.1:
                    status = "终点进场"
                else:
                    status = None
                if status:
                    draw.text((18, pixels-14), status, font=font, fill="#e3fff0", anchor="ls",
                              stroke_width=2, stroke_fill="#17271e")
            title = f"{layout.get('title', '钢铁意志')}  |  {section}  |  seed {seed}"
            clock = f"仿真 {sec:07.2f} s   {rate:g}×"
            caption_title = f"{title}  |  {args.caption}" if args.caption else title
            wrap_caption = args.caption and draw.textlength(caption_title,font=font) + draw.textlength(clock,font=font) + 52 > width
            draw.rectangle((0, 0, width, 66 if wrap_caption else 41), fill="#111c26")
            draw.text((16, 20), title if wrap_caption else caption_title, font=font, fill="#fbf6ee", anchor="lm")
            if wrap_caption:
                draw.text((16, 48), args.caption, font=font, fill="#d5e2ee", anchor="lm")
            draw.text((width - 16, 20), clock, font=font, fill="#f1c781", anchor="rm")
            return out
        for p in layout["terrain"]["pits"]:
            x, y = p["x"], p["y"]
            z = float(height(layout["terrain"], x, y)) + p["depth"]
            u, v = pixel(x - p["length"] / 2, y + p["width"] / 2, z)
            s, t = pixel(x + p["length"] / 2, y - p["width"] / 2, z)
            draw.rectangle((u, v, s, t), outline="#c46330", width=2)
            center = (u + s) / 2.
            if not args.whole_map and 58 < center < width - 58 and 68 < v < pixels:
                draw.text((center, v - 6), f"坑深 {p['depth'] * 1000:g} mm", font=small,
                          fill="#fff4dd", anchor="mb", stroke_width=2, stroke_fill="#473426")
        for profile in layout["terrain"]["profiles"]:
            side = float(profile["width"]) * .5
            for a, b, lo, hi in zip(profile["points"][:-1], profile["points"][1:],
                                    profile["elevations"][:-1], profile["elevations"][1:]):
                xa = profile["x"] + profile["direction"] * a
                xb = profile["x"] + profile["direction"] * b
                y = profile["y"]
                color = "#c7773a" if hi > lo else "#3c97ad" if lo > hi else "#73976b"
                draw.line([pixel(xa, y + side, lo), pixel(xb, y + side, hi)], fill=color, width=4)
                draw.line([pixel(xa, y - side, lo), pixel(xb, y - side, hi)], fill=color, width=4)
        if pose is None or args.whole_map:
            if graph:
                points = [pixel(*graph["nodes"][name]) for name in ("start", "finish")]
                labels = [(name, *point) for name, point in graph["nodes"].items() if name.startswith("J")]
            else:
                points = [pixel(x, y, float(height(layout["terrain"], x, y))) for x, y in manifest["waypoints"]]
                draw.line(points, fill="#fff4ac", width=2)
                labels = [(f"Z{i:02} / DP{i}", *zone.point(zone.length * .5, 1.7)) for i, zone in zones().items()]
            for label, (u, v), color in (("起点", points[0], "#61e7a1"), ("终点", points[-1], "#ffcb63")):
                draw.ellipse((u - 6, v - 6, u + 6, v + 6), fill=color, outline="#182225")
                draw.text((u, v + 17), label, fill="#ffffff", font=small, anchor="mm",
                          stroke_width=2, stroke_fill="#182225")
            if pose is None:
                draw.rectangle((0, 0, width, 56), fill="#101a28")
                draw.text((24, 24), "钢铁意志  |  MuJoCo 实体场地俯视  |  60 m × 40 m",
                          font=font, fill="white", anchor="lm")
            for label, x, y in labels:
                z = float(height(layout["terrain"], x, y))
                draw.text(pixel(x, y, z), label, font=small, fill="#fbffe7",
                          anchor="mm", stroke_width=2, stroke_fill="#182225")
        if pose is not None:
            tint = "#ffe88d"
            idx = np.searchsorted(path[:, 0], sec, side="right")
            if idx > first_index + 6:
                stride = 40 if args.whole_map else 5
                draw.line([pixel(*p[:3]) for p in trace[first_index:idx:stride]], fill=tint, width=2)
            u, v = pixel(*pose[:3])
            draw.ellipse((u - 13, v - 13, u + 13, v + 13), outline=tint, width=2)
            draw.rectangle((0, 0, width, 43), fill="#101a28")
            title = f"{layout.get('title', '钢铁意志')}  |  {section}  |  seed {seed}  |  {sec:05.2f} s  |  {args.speed:g}×"
            if args.caption:
                title += "  |  " + args.caption
            if args.dp6:
                active = [e for e in row["events"] if e["time_s"] <= sec
                          and e["event"] in ("blocked_connector", "returned_to_local_junction", "planned")]
                if active:
                    event = active[-1]
                    if event["event"] == "blocked_connector":
                        title += f"  |  {event['lane']} 路受阻"
                    elif event["event"] == "returned_to_local_junction":
                        title += "  |  已退到最近路口"
                    else:
                        title += "  |  已选路线 " + " → ".join(event["remaining"][:3])
            draw.text((16, 20), title, font=font, fill="white", anchor="lm")
        return out

    with ev.mujoco.Renderer(model, width=width, height=pixels) as renderer:
        if trace is None:
            frame(renderer).save(args.out)
        else:
            fps = 16 if args.follow_body else 20
            command = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
                       "-pix_fmt", "rgb24", "-s", f"{width}x{pixels}", "-r", str(fps), "-i", "-",
                       "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "23",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
                for start, stop, rate in playback_segments(args.start, end, args.speed, args.slow):
                    for n in range(math.ceil((stop - start) * fps / rate)):
                        t = start + n * rate / fps
                        if dance is not None and t >= row["seconds"]:
                            index = np.searchsorted(dance_times, t + 1.e-9, side="right")-1
                            pose = dance[index] if index >= 0 else trace[-1]
                            if args.last_recorded_frame and end >= last_time - 1.e-6 and t + rate/fps >= end - 1.e-6:
                                pose, t = dance[-1], last_time
                        else:
                            pose = trace[max(0, np.searchsorted(path[:, 0], t, side="right") - 1)]
                            if (args.last_recorded_frame and end >= row["seconds"] - 1.e-6
                                    and t + rate/fps >= end - 1.e-6):
                                pose = trace[-1]
                                t = path[-1, 0]
                        process.stdin.write(frame(renderer, pose, t, rate).tobytes())
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError("FFmpeg encoding failed")


if __name__ == "__main__":
    main()
