"""Compare five physical routes with the frozen MiniDuck controller in MuJoCo."""

import argparse
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np


MAP = Path(__file__).with_name("map_five_routes.json")
MODES = ("auto", "shortest", "A", "B", "C", "D", "E")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def course_heights(terrain):
    x0, x1 = terrain["x_bounds"]
    y0, y1 = terrain["y_bounds"]
    spacing = terrain.get("sample_spacing_scale", 1.)
    xs = np.linspace(x0, x1, math.ceil((x1 - x0) / (.012 * spacing)) + 1)
    ys = np.linspace(y0, y1, math.ceil((y1 - y0) / (.014 * spacing)) + 1)
    heights = np.zeros((len(ys), len(xs)))
    for patch_info in terrain["patches"]:
        lo, hi = patch_info["x"]
        length = hi - lo
        f = np.clip((xs - lo) / length, 0., 1.)
        bottom, top = patch_info["y"]
        across = np.clip((ys - bottom) / .07, 0., 1.) * np.clip((top - ys) / .07, 0., 1.)
        shape = patch_info["kind"]
        if shape == "patch":
            profile = patch_info["height_m"] * np.sin(np.pi * f) ** 2
        else:
            gradient = math.tan(math.radians(patch_info["degrees"]))
            if shape == "ramp":
                apron = patch_info.get("apron_m", 0.) / length
                summit = .44 - .60 * apron
                if apron:
                    profile = np.interp(f, [0., apron, .44, .56, 1. - apron, 1.],
                                        [0., .40 * apron, summit, summit, .40 * apron, 0.])
                else:
                    profile = np.interp(f, [0., .44, .56, 1.], [0., .44, .44, 0.])
                profile *= gradient * length
            else:
                cycles = 2 if shape == "wave" else 1
                profile = gradient * length / (np.pi * cycles) * np.sin(np.pi * cycles * f) ** 2
        heights += across[:, None] * profile[None, :]
    return xs, ys, heights


def add_course_ground(spec, terrain):
    from evaluate import mujoco

    xs, ys, heights = course_heights(terrain)
    lowest = float(heights.min())
    scale = float(heights.max()) - lowest
    spec.add_hfield(name="five_route_ground_asset", size=[np.ptp(xs) / 2, np.ptp(ys) / 2, scale, .03],
                    nrow=len(ys), ncol=len(xs), userdata=((heights - lowest) / scale).ravel())
    floor = spec.geom("floor")
    floor.pos[2] -= .05
    floor.contype = floor.conaffinity = 0
    spec.worldbody.add_geom(name="rough_ground", type=mujoco.mjtGeom.mjGEOM_HFIELD,
                           hfieldname="five_route_ground_asset",
                           pos=[(xs[0] + xs[-1]) / 2, (ys[0] + ys[-1]) / 2, lowest],
                           group=3, contype=1, conaffinity=1, friction=[.78, .02, .01],
                           rgba=[.53, .59, .52, 1.])


def route_distance(layout, route):
    points = [layout["start_xy_yaw"][:2], layout["junction_xy"], *route["waypoints"],
              layout["merge_xy"], layout["goal_xy"]]
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def rank_routes(layout, mode, blocked, calibration):
    """The graph has one split and one merge, so enumerating its five paths is exact."""
    options = []
    for route in layout["routes"]:
        name = route["id"]
        if name in blocked or (mode not in ("auto", "shortest") and mode != name):
            continue
        data = calibration.get(name)
        measured = data is not None and data["trials"] > 0
        success = data["passed"] / data["trials"] if measured else None
        safe = not measured or data["passed"] == data["trials"]
        seconds = data["median_time_s"] if measured and data["median_time_s"] is not None else route["prior_time_s"]
        options.append(dict(route=name, distance_m=round(route_distance(layout, route), 4),
                            estimated_time_s=seconds, calibration_success=success, eligible=safe))
    if mode == "shortest":
        return sorted(options, key=lambda item: (item["distance_m"], item["route"]))
    if mode == "auto":
        options = [item for item in options if item["eligible"]]
    return sorted(options, key=lambda item: (item["estimated_time_s"], item["route"]))


def pilot_factory(layout, mode, calibration):
    from evaluate import A, wrap
    from heading_nav import HeadingNavigator, brake, ground_height

    class FiveRoutePilot(HeadingNavigator):
        start_jitter = (.012, .017, .020)
        stop_x = math.inf
        max_seconds = 260.

        def __init__(self, goal, preferred):
            super().__init__(goal, preferred)
            self.sensor_range = .94
            self.route_by_id = {route["id"]: route for route in layout["routes"]}
            self.points = [np.asarray(layout["junction_xy"])]
            self.vertex = 0
            self.anchor = np.asarray(layout["start_xy_yaw"][:2])
            self.current = None
            self.returning = False
            self.block_votes = 0
            self.brake_until = -math.inf
            self.slope_until = -math.inf
            self.surface_speed = .105

        def choose_route(self, pose, t, from_start=False):
            ranked = rank_routes(layout, mode, self.blocked, calibration)
            if not ranked:
                self.phase = "hold"
                self.event("no_open_branch", t, pose, rejected=sorted(self.blocked))
                return
            self.current = self.route_by_id[ranked[0]["route"]]
            self.event("choose_branch", t, pose, branch=self.current["id"], ranked=ranked,
                       rejected=sorted(self.blocked))
            points = [*self.current["waypoints"], layout["merge_xy"], self.goal]
            if from_start:
                points.insert(0, layout["junction_xy"])
            self.points = list(map(np.asarray, points))
            self.vertex = 0
            self.anchor = np.asarray(layout["start_xy_yaw"][:2] if from_start else layout["junction_xy"])
            self.phase = "explore"

        def lane_blocked(self, pose, hits):
            x, y, yaw = pose
            if (self.current is None or self.returning or hits is None or x < 2.56 or x > 5.52
                    or abs(y - self.current["lane_y"]) > .24 or abs(wrap(yaw)) > .56):
                return False
            dy = hits[:, 1] - self.current["lane_y"]
            dx = hits[:, 0] - x
            ahead = hits[(dx > .17) & (dx < .78) & (abs(dy) < .295)]
            across_lane = False
            for front_x in ahead[:, 0]:
                face = ahead[abs(ahead[:, 0] - front_x) < .036, 1] - self.current["lane_y"]
                if len(face) >= 5 and face.min() < -.11 and face.max() > .11:
                    across_lane = True
                    break
            self.block_votes = self.block_votes + 1 if across_lane else 0
            return self.block_votes >= 2

        def retreat(self, pose, t):
            name = self.current["id"]
            self.blocked.add(name)
            self.blocked_pose = np.asarray(pose[:2])
            self.event("branch_rejected_from_scan", t, pose, branch=name, observed_scans=self.block_votes)
            if mode not in ("auto", "shortest"):
                self.phase = "hold"
                return
            x, _, _ = pose
            earlier = [point for point in self.current["waypoints"] if point[0] < x - .17]
            self.points = list(map(np.asarray, [*reversed(earlier), layout["junction_xy"]]))
            self.vertex = 0
            self.anchor = np.asarray(pose[:2])
            self.returning = True
            self.phase = "retreat"
            self.block_votes = 0
            self.brake_until = t + .36
            self.forward_command = 0.
            self.walk_heading = None

        def pace(self, pose, desired, t, scan):
            if scan:
                x, y, _ = pose
                z = float(A.data.qpos[2]) + .26
                c, s = math.cos(desired), math.sin(desired)
                offsets = (-.13, .07, .25, .43)
                heights = [ground_height(x + d * c, y + d * s, z) for d in offsets]
                if all(h is not None for h in heights):
                    grades = np.degrees(np.arctan(np.diff(heights) / np.diff(offsets)))
                    if np.min(grades) < -2.8:
                        self.surface_speed = .040
                        self.slope_until = t + .70
                    elif np.max(grades) > 2.6:
                        self.surface_speed = .055
                        self.slope_until = t + .70
                    else:
                        self.surface_speed = .060 if t < self.slope_until else .105
            return self.surface_speed

        def command(self, pose, t, hits=None):
            pos = np.asarray(pose[:2])
            remaining = math.dist(pos, self.goal)
            if self.phase in ("hold", "settle"):
                return brake()
            if self.current is None:
                self.choose_route(pose, t, from_start=True)
                if self.phase == "hold":
                    return brake()
            if remaining <= .051:
                self.phase = "settle"
                self.event("entered_goal", t, pose)
                return brake()
            if self.lane_blocked(pose, hits):
                self.retreat(pose, t)
                return brake()
            if t < self.brake_until:
                return brake()
            target = self.points[self.vertex]
            gap = math.dist(pos, target)
            advance = gap < (.105 if self.vertex + 1 == len(self.points) else .16)
            if advance and self.returning and self.vertex + 1 == len(self.points):
                self.event("returned_to_junction", t, pose, branch=self.current["id"],
                           retreat_m=math.dist(pos, self.blocked_pose))
                self.returning = False
                self.choose_route(pose, t)
                if self.phase == "hold":
                    return brake()
                target = self.points[self.vertex]
            elif advance and self.vertex + 1 < len(self.points):
                self.anchor = target
                self.vertex += 1
                target = self.points[self.vertex]
            segment = target - self.anchor
            length = float(np.linalg.norm(segment))
            if length <= 1e-9:
                return brake()
            axis = segment / length
            progress = float(np.clip(np.dot(pos - self.anchor, axis), 0., length))
            aim = self.anchor + min(length, progress + .39) * axis
            d = aim - pos
            desired = math.atan2(d[1], d[0])
            speed = self.pace(pose, desired, t, hits is not None)
            if self.returning:
                speed = min(speed, .080)
            if remaining < .45:
                speed = min(speed, .035 + .11 * remaining)
            return self.steer(pose[2], desired, speed, 1.08 if speed > .09 else 1.)

    return FiveRoutePilot


def build_course(layout, blocker_route, world_builder, decorate=None):
    import evaluate as ev

    gate = layout["roadblock"]
    def add_extras(spec, layout_data):
        if blocker_route is not None:
            height = layout_data["wall_height"] / 2
            blocker = spec.worldbody.add_body(name="late_block_body", pos=[-10., -10., height])
            blocker.mocap = True
            geom = blocker.add_geom(name="late_block", type=ev.mujoco.mjtGeom.mjGEOM_BOX,
                                    size=[(gate["back_x"] - gate["front_x"]) / 2, gate["half_width_m"], height])
            geom.group, geom.contype, geom.conaffinity = 4, 1, 1
            geom.rgba = [.85, .23, .13, 1.]
        if decorate is not None:
            decorate(spec, layout_data)

    with patch.object(ev, "add_rough_ground", add_course_ground):
        return world_builder(layout, decorate=add_extras)


def run_trial(layout, mode, seed, blocker_route, calibration, dance):
    import evaluate as ev

    pilot_type = pilot_factory(layout, mode, calibration)
    world_builder = ev.build_world
    metrics = []
    activation = None
    gate = layout["roadblock"]
    lane = next((r["lane_y"] for r in layout["routes"] if r["id"] == blocker_route), None)

    def build(layout_arg):
        return build_course(layout_arg, blocker_route, world_builder)

    def observe(frame):
        nonlocal activation
        data = frame["data"]
        x, y = map(float, data.qpos[:2])
        metrics.append([frame["t"], x, y, np.linalg.norm(data.qvel[:2]), np.linalg.norm(data.qvel[3:6])])
        if lane is not None and activation is None and x >= gate["trigger_x"] and abs(y - lane) < .20:
            model = ev.A.model
            body = model.body("late_block_body")
            arr = data.mocap_pos[model.body_mocapid[body.id]]
            arr[:] = [(gate["front_x"] + gate["back_x"]) / 2, lane, layout["wall_height"] / 2]
            ev.A.walls.add(model.geom("late_block").id)
            ev.mujoco.mj_forward(model, data)
            activation = dict(time_s=float(frame["t"]), route=blocker_route, pose=[x, y], mocap_pos=arr.tolist())

    with patch.object(ev, "build_world", build):
        row, trace = ev.run_case(layout, seed, mode, record=True, navigator_type=pilot_type,
                                 measure_gait=True, physical_observer=observe)
    trace["physical_metrics"] = np.asarray(metrics)
    row["finish_crossed"] = bool(np.any((trace["path"][:, 1] >= layout["finish_line_x"])
                                        & (np.abs(trace["path"][:, 2] - layout["goal_xy"][1]) < .25)))
    row["strict_success"] = row["goal_reached"] and row["finish_crossed"] and not row["fell"] and not row["collision"]
    row["roadblock_activation"] = activation
    row["actor_sha256"] = ev.sha(ev.BASE)
    if dance and row["strict_success"]:
        from slope10_finish_celebration import celebrate

        frames = []
        actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
        nav = dict(path=trace["path"][:, 1:3], seconds=row["seconds"], strict_nav_success=True)
        row["celebration"] = celebrate(actor, nav, lambda pose, tilt: frames.append(pose.copy()),
                                      amplitude=1.7, goal=tuple(layout["goal_xy"]),
                                      finish_line_x=layout["finish_line_x"], exit_y_bounds=(-.25, .25), sample_dt=.04)
        trace["dance_qpos"] = np.asarray(frames)
    return row, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classroom", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--map", type=Path, default=MAP)
    parser.add_argument("--mode", choices=MODES, default="auto")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--block", choices=MODES[2:])
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--dance", action="store_true")
    args = parser.parse_args()
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom.resolve())
    layout = read_json(args.map)
    calibration = read_json(args.calibration) if args.calibration else {}
    args.out.mkdir(parents=True, exist_ok=False)
    row, trace = run_trial(layout, args.mode, args.seed, args.block, calibration, args.dance)
    from evaluate import sha

    row.update(map_id=layout["map_id"], map_sha256=sha(args.map), mode=args.mode, blocker_route=args.block)
    (args.out / "report.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / "trace.npz", **trace)
    print(json.dumps({k: row.get(k) for k in ("mode", "seed", "chosen_branches", "blocked_branches",
                                            "seconds", "strict_success", "fell", "collision", "final_error_m")}), flush=True)


if __name__ == "__main__":
    main()
