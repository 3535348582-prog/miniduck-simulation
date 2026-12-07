"""Native MuJoCo curriculum for five successive forks and unseen route hazards."""

import argparse
import heapq
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from five_route_maze import add_course_ground, read_json


SPAN = 3.45
FORKS = [round(.48 + i * SPAN, 2) for i in range(5)]
END = round(FORKS[-1] + SPAN, 2)
JUNCTIONS = [f"J{i}" for i in range(1, 6)]
SCENARIOS = ("clear", "pit", "dead_end", "both", "mirror", "dynamic")


def wall(name, x, y):
    return dict(name=name, x_bounds=list(x), y_bounds=list(y))


def course(scenario):
    """Physical terrain and topology are constructed separately for the controller."""
    goal = (END + .65, 0.)
    nodes = {name: [x, 0.] for name, x in zip(JUNCTIONS, FORKS)}
    nodes.update(start=[0., 0.], merge=[END, 0.], finish=list(goal))
    edges, obstacles = [], []
    walls = [wall("wall_left", [-.55, goal[0] + .50], [1.01, 1.09]),
             wall("wall_right", [-.55, goal[0] + .50], [-1.09, -1.01]),
             wall("west", [-.55, -.47], [-1.09, 1.09]),
             wall("east", [goal[0] + .42, goal[0] + .50], [-1.09, 1.09])]

    def link(a, b, pace):
        edges.append(dict(a=a, b=b, seconds=math.dist(nodes[a], nodes[b]) / pace))

    def surface(stage, side, name, kind, span, value, y_range=None):
        x = FORKS[stage - 1]
        bounds = (.07, 1.) if side == "L" else (-1., -.07)
        data = dict(name=name, kind=kind, x=[x + a for a in span], y=list(y_range or bounds), stage=stage)
        data["height_m" if kind == "patch" else "degrees"] = value
        if kind == "ramp" and value >= 8:
            data["apron_m"] = .10
        obstacles.append(data)

    link("start", "J1", .10)
    link("merge", "finish", .075)
    for stage, (junction, x) in enumerate(zip(JUNCTIONS, FORKS), start=1):
        next_node = JUNCTIONS[stage] if stage < 5 else "merge"
        connected = stage in {2, 4}
        solids = ((.89, 1.03), (1.96, 2.57)) if connected else ((.89, 2.57),)
        for i, (a, b) in enumerate(solids):
            walls.append(wall(f"partition_{stage}_{i}", [x + a, x + b], [-.045, .045]))
        for side, y in (("L", .48), ("R", -.48)):
            name = f"{stage}{side}"
            enter, exit_ = f"{name}_in", f"{name}_out"
            nodes[enter], nodes[exit_] = [x + .77, y], [x + 2.64, y]
            pace = {1: (.092, .064), 2: (.104, .081), 3: (.071, .058),
                    4: (.034, .072), 5: (.104, .078)}[stage][side == "R"]
            link(junction, enter, .088)
            if connected:
                cross = f"{name}_cross"
                nodes[cross] = [x + 1.48, y]
                link(enter, cross, pace)
                link(cross, exit_, pace)
            else:
                link(enter, exit_, pace)
            link(exit_, next_node, .088)
        if connected:
            link(f"{stage}L_cross", f"{stage}R_cross", .048)

    x = FORKS[0]
    walls.extend((wall("narrow_left", [x + 1.07, x + 1.35], [.78, 1.01]),
                  wall("narrow_right", [x + 1.69, x + 1.98], [.045, .18])))
    surface(1, "L", "1L shallow heave", "patch", (1.16, 1.79), .006)
    surface(1, "R", "1R gentle ramp", "ramp", (1.16, 2.34), 5)
    surface(2, "L", "2L shallow dip", "patch", (.97, 1.41), -.004, (.60, 1.))
    surface(2, "R", "2R shallow dip", "patch", (1.14, 1.68), -.006)
    surface(2, "R", "2R low ridge", "patch", (1.93, 2.51), .006)
    surface(3, "L", "3L rounded crest", "arch", (1.20, 2.43), 5)
    surface(3, "R", "3R rolling double crest", "wave", (1.08, 2.53), 7)
    surface(4, "L", "4L eight-degree ridge", "ramp", (1.04, 1.69), 8)
    surface(4, "L", "4L ten-degree ridge", "ramp", (1.88, 2.59), 10)
    surface(4, "R", "4R low ridge", "arch", (1.18, 2.42), 6)
    surface(4, "R", "4R side bank", "ramp", (1.46, 2.44), 9, (-1., -.74))
    x = FORKS[4]
    walls.extend((wall("slalom_right_outer", [x + 1.20, x + 1.42], [-1.01, -.74]),
                  wall("slalom_right_inner", [x + 1.74, x + 1.97], [-.20, -.045])))
    surface(5, "L", "5L shallow wear", "patch", (1.08, 1.69), .005)
    surface(5, "R", "5R worn surface", "patch", (1.29, 2.05), -.006)

    if scenario in {"pit", "both", "mirror", "dynamic"}:
        side = "R" if scenario == "mirror" else "L"
        surface(2, side, "unseen pit", "patch", (2.01, 2.60), -.065)
        if scenario == "mirror":
            walls.append(wall("early_left_obstacle", [FORKS[1] + 1.07, FORKS[1] + 1.15], [.045, 1.01]))
    if scenario in {"dead_end", "both", "mirror"}:
        walls.append(wall("unseen_end_wall", [x + 2.00, x + 2.08], [.045, 1.01]))

    layout = dict(map_id="miniduck_five_junctions", scenario=scenario, wall_height=.285,
                  start_xy_yaw=[0., 0., 0.], goal_xy=list(goal), goal_radius=.08,
                  finish_line_x=goal[0] - .24, walls=walls,
                  terrain=dict(x_bounds=[-.58, goal[0] + .55], y_bounds=[-1.12, 1.12], patches=obstacles))
    if scenario == "dynamic":
        layout["dynamic_wall"] = dict(trigger_x=x + 1.04, position=[x + 2.04, .5275, .1425])
    network = dict(nodes=nodes, edges=edges, junctions=JUNCTIONS)
    return layout, network


def edge_id(a, b):
    return tuple(sorted((a, b)))


def use_measured_times(network, timings):
    branch_edges = {}
    for edge in network["edges"]:
        lanes = {node[:2] for node in (edge["a"], edge["b"]) if node[0].isdigit()}
        if len(lanes) == 1:
            branch_edges.setdefault(lanes.pop(), []).append(edge)
    for lane, data in timings.items():
        edges = branch_edges.get(lane)
        if edges and data["samples"] >= 2 and data["median_s"] > 0:
            factor = data["median_s"] / sum(e["seconds"] for e in edges)
            for edge in edges:
                edge["seconds"] *= factor


def plan(network, start, closed):
    adjacency = {n: [] for n in network["nodes"]}
    for e in network["edges"]:
        a, b = e["a"], e["b"]
        if edge_id(a, b) not in closed:
            adjacency[a].append((b, e["seconds"]))
            adjacency[b].append((a, e["seconds"]))
    heap = [(0., start, [start])]
    best = {start: 0.}
    while heap:
        cost, node, path = heapq.heappop(heap)
        if node == "finish":
            return path, cost
        if cost > best[node]:
            continue
        for vertex, seconds in adjacency[node]:
            new_cost = cost + seconds
            if new_cost < best.get(vertex, math.inf):
                best[vertex] = new_cost
                heapq.heappush(heap, (new_cost, vertex, [*path, vertex]))
    return [], math.inf


def pilot_factory(network, max_seconds, start_node, uphill_phase, ankle_trim, local_grade_control, downhill_trim,
                  finish_radius, finish_axis):
    from evaluate import A, wrap
    from heading_nav import HeadingNavigator, brake, ground_height

    class JunctionPilot(HeadingNavigator):
        start_jitter = (.006, .009, .016)
        stop_x = math.inf

        def __init__(self, goal, mode):
            super().__init__(goal, mode)
            self.max_seconds = max_seconds
            self.sensor_range = .85
            self.nodes = {name: np.asarray(xy) for name, xy in network["nodes"].items()}
            self.path = []
            self.blocked_edges = set()
            self.decisions = set()
            self.return_to = None
            self.blocked_at = None
            self.stable_since = None
            self.check = None
            self.votes = 0
            self.surface = None
            self.speed = .105
            self.recent_slope = -math.inf
            self.terrain_observations = []
            self.local_grade = 0.

        def configure_policy(self, actor):
            if not ankle_trim and not downhill_trim:
                return
            infer = actor.infer

            def trim(obs):
                action = infer(obs)
                amount = 0.
                if self.local_grade >= 6.4:
                    amount = ankle_trim
                elif self.local_grade <= -5.5:
                    amount = -downhill_trim
                if amount and obs[6] > .02:
                    action = action.copy()
                    action[[4, 9]] = np.clip(action[[4, 9]] + amount, -1., 1.)
                return action

            actor.infer = trim

        def replan(self, node, pose, t):
            self.path, cost = plan(network, node, self.blocked_edges)
            if not self.path:
                self.phase = "hold"
                self.event("no_path", t, pose, from_node=node)
                return
            self.phase = "explore"
            self.event("planned_path", t, pose, from_node=node, route=self.path,
                       expected_remaining_s=round(cost, 2), closed_edges=sorted(self.blocked_edges))

        def ground_scan(self, pose, angle):
            x, y, _ = pose
            height = float(A.data.qpos[2]) + .28
            offsets = np.array([-.13, 0., .12, .24, .36, .48, .58])
            c, s = math.cos(angle), math.sin(angle)
            z = [ground_height(x + d * c, y + d * s, height) for d in offsets]
            if any(v is None for v in z):
                return None
            return offsets, np.asarray(z)

        def classify(self, data, pose, t):
            if data is None:
                return
            offsets, heights = data
            grades = np.degrees(np.arctan(np.diff(heights) / np.diff(offsets)))
            ahead = grades[2:]
            self.local_grade = float(np.degrees(np.arctan2(heights[2] - heights[0], .25)))
            gap = float(np.min(heights[2:] - heights[1]))
            if local_grade_control:
                nearby = next((g for g in grades[1:] if abs(g) > 2.7), 0.)
                grade = self.local_grade if abs(self.local_grade) >= 2.4 else nearby
                descending, ascending = grade < -2.4, grade > 2.4
            else:
                descending, ascending = float(np.min(grades)) < -2.8, float(np.max(grades)) > 2.7
            if gap < -.025 and float(np.min(ahead)) < -16.:
                kind, speed = "deep_pit_ahead", .044
            elif descending:
                kind, speed = "downhill", .041
                self.recent_slope = t + .64
            elif ascending:
                kind, speed = "uphill", .055
                self.recent_slope = t + .64
            elif np.ptp(heights) >= .003:
                kind, speed = "rough", .089
            else:
                kind, speed = "flat", .060 if t < self.recent_slope else .105
            self.speed = speed
            self.terrain_observations.append([t, *pose, *(heights - heights[1])])
            if kind != self.surface:
                self.surface = kind
                self.event("observed_terrain", t, pose, terrain=kind, target_m_s=speed,
                           signed_grade_deg=[round(float(np.min(grades)), 2), round(float(np.max(grades)), 2)])

        def wall_observation(self, pose, hits, line_y):
            dx = hits[:, 0] - pose[0]
            dy = hits[:, 1] - line_y
            evidence = hits[(dx > .16) & (dx < .72) & (abs(dy) < .25)]
            for x in evidence[:, 0]:
                face = evidence[abs(evidence[:, 0] - x) < .028, 1] - line_y
                if len(face) >= 5 and face.min() < -.10 and face.max() > .10:
                    return True
            return False

        def check_hazard(self, a, b, pose, hits, data, t):
            start, end = self.nodes[a], self.nodes[b]
            if hits is None or end[0] <= start[0] or abs(end[1] - start[1]) > .09 or abs(start[1]) < .30:
                return False
            if abs(pose[1] - start[1]) > .19 or abs(wrap(pose[2])) > .42:
                return False
            danger = "wall" if self.wall_observation(pose, hits, start[1]) else None
            if self.surface == "deep_pit_ahead" and data is not None and danger is None:
                danger = "deep_pit"
            previous = (edge_id(a, b), danger)
            self.votes = self.votes + 1 if danger and previous == self.check else int(danger is not None)
            self.check = previous
            if self.votes < 2:
                return False
            self.blocked_edges.add(edge_id(a, b))
            self.return_to = a
            self.blocked_at = np.asarray(pose[:2])
            self.stable_since = None
            self.walk_heading = None
            self.forward_command = 0.
            self.phase = "retreat"
            self.event("hazard_detected", t, pose, kind=danger, closed_edge=[a, b], nearest_connection=a,
                       sensor="ground_preview" if danger == "deep_pit" else "horizontal_range", scans=self.votes)
            return True

        def command(self, pose, t, hits=None):
            position = np.asarray(pose[:2])
            if self.phase in ("hold", "settle"):
                return brake()
            remaining_x, remaining_y = self.goal - position
            reached = (abs(remaining_y) <= .055 and -.055 <= remaining_x <= .038 if finish_axis
                       else math.dist(position, self.goal) <= finish_radius)
            if reached:
                self.phase = "settle"
                self.event("entered_goal", t, pose)
                return brake()
            if finish_axis and remaining_x < -.09:
                self.phase = "hold"
                self.event("finish_approach_overshot", t, pose)
                return brake()
            if not self.path:
                self.replan(start_node, pose, t)
            if self.return_to is not None:
                if self.stable_since != math.inf:
                    slow = np.linalg.norm(A.data.qvel[:2]) < .032 and np.linalg.norm(A.sensor("gyro")) < .28
                    self.stable_since = (t if self.stable_since is None else self.stable_since) if slow else None
                    if self.stable_since is None or t - self.stable_since < .12:
                        return brake()
                    self.event("stable_before_turn", t, pose, hold_s=round(t - self.stable_since, 3))
                    self.stable_since = math.inf
                node = self.return_to
                gap = self.nodes[node] - position
                if np.linalg.norm(gap) > .105:
                    return self.steer(pose[2], math.atan2(gap[1], gap[0]), .063)
                self.event("reached_local_connection", t, pose, node=node,
                           displacement_m=round(float(np.linalg.norm(position - self.blocked_at)), 3))
                self.return_to = None
                self.replan(node, pose, t)
            if not self.path or len(self.path) < 2:
                return brake()
            a, b = self.path[:2]
            side = self.nodes[b] - self.nodes[a]
            radius = .115 if b.endswith("cross") else .135
            if b != "finish" and math.dist(position, self.nodes[b]) < radius:
                self.path = self.path[1:]
                a, b = self.path[:2]
                side = self.nodes[b] - self.nodes[a]
            if a in JUNCTIONS and a not in self.decisions:
                self.decisions.add(a)
                self.event("junction_decision", t, pose, junction=a, branch=b)
            if a.endswith("cross") and b.endswith("cross") and self.phase != "align":
                self.event("using_cross_connection", t, pose, from_node=a, to_node=b)
                self.phase = "align"
            elif not (a.endswith("cross") and b.endswith("cross")):
                self.phase = "explore"
            length = float(np.linalg.norm(side))
            direction = side / length
            progress = float(np.clip(np.dot(position - self.nodes[a], direction), 0., length))
            aim = self.nodes[a] + min(length, progress + .40) * direction
            dx, dy = aim - position
            heading = math.atan2(dy, dx)
            if finish_axis and b == "finish":
                heading = float(np.clip(2.3 * remaining_y, -.26, .26))
            data = self.ground_scan(pose, math.atan2(side[1], side[0])) if hits is not None else None
            if hits is not None:
                self.classify(data, pose, t)
            if self.check_hazard(a, b, pose, hits, data, t):
                return brake()
            speed = self.speed
            if self.phase == "align":
                speed = min(speed, .071)
            distance = math.dist(position, self.goal)
            if distance < .48:
                speed = min(speed, .037 + .10 * distance)
            result = self.steer(pose[2], heading, speed, 1.08 if speed > .09 else 1.)
            if uphill_phase != 1. and self.local_grade >= 6.4 and result.vx > .02:
                self.phase_rate = uphill_phase
            return result

    return JunctionPilot


def add_dynamic_wall(spec, layout):
    if "dynamic_wall" not in layout:
        return
    from evaluate import mujoco

    body = spec.worldbody.add_body(name="late_wall_body", pos=[-5., -5., .1425])
    body.mocap = True
    geom = body.add_geom(name="late_wall_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.04, .4825, .1425])
    geom.group, geom.contype, geom.conaffinity = 4, 1, 1
    geom.rgba = [.87, .26, .18, 1.]


def assemble(layout, tint=None, build_world=None):
    import evaluate as ev

    def decorate(spec, physical_layout):
        add_dynamic_wall(spec, physical_layout)
        if tint is not None:
            tint(spec, physical_layout)

    with patch.object(ev, "add_rough_ground", add_course_ground):
        return (build_world or ev.build_world)(layout, decorate=decorate)


def trial(layout, network, seed, max_seconds, do_dance, start_node="start", uphill_phase=1., ankle_trim=0.,
          local_grade_control=False, downhill_trim=0., finish_radius=.051, finish_axis=False):
    import evaluate as ev

    pilot = pilot_factory(network, max_seconds, start_node, uphill_phase, ankle_trim, local_grade_control,
                          downhill_trim, finish_radius, finish_axis)
    build = ev.build_world
    metrics = []
    navigator = None
    activation = None
    dynamic = layout.get("dynamic_wall")
    terrain_contact_ticks = {item["name"]: 0 for item in layout["terrain"]["patches"]}

    def create_pilot(goal, mode):
        nonlocal navigator
        navigator = pilot(goal, mode)
        return navigator

    def physical_world(spec_layout):
        return assemble(spec_layout, build_world=build)

    def record(frame):
        nonlocal activation
        data = frame["data"]
        metrics.append([frame["t"], *data.qpos[:2], np.linalg.norm(data.qvel[:2]), np.linalg.norm(data.qvel[3:6])])
        x, y = data.qpos[:2]
        if dynamic and activation is None and x >= dynamic["trigger_x"] and .28 < y < .73:
            model = frame["model"]
            body = model.body("late_wall_body")
            data.mocap_pos[int(model.body_mocapid[body.id])] = dynamic["position"]
            ev.A.walls.add(model.geom("late_wall_geom").id)
            ev.mujoco.mj_forward(model, data)
            activation = dict(t=float(frame["t"]), position=dynamic["position"], robot_xy=[float(x), float(y)])
        touches = set()
        for c in data.contact:
            a, b = int(c.geom1), int(c.geom2)
            if c.dist > 0. or not ((a in ev.A.ground and b in ev.A.feet) or (b in ev.A.ground and a in ev.A.feet)):
                continue
            x, y = c.pos[:2]
            for item in layout["terrain"]["patches"]:
                if item["x"][0] < x < item["x"][1] and item["y"][0] < y < item["y"][1]:
                    touches.add(item["name"])
        for name in touches:
            terrain_contact_ticks[name] += 1

    with patch.object(ev, "build_world", physical_world):
        row, trace = ev.run_case(layout, seed, "auto", record=True, navigator_type=create_pilot,
                                 measure_gait=True, physical_observer=record)
    trace["physical_metrics"] = np.asarray(metrics)
    trace["ground_sensor_history"] = np.asarray(navigator.terrain_observations)
    row["terrain_contact_ticks"] = terrain_contact_ticks
    decisions = [e["junction"] for e in row["events"] if e["event"] == "junction_decision"]
    row["five_junctions"] = decisions == JUNCTIONS
    expected = JUNCTIONS[JUNCTIONS.index(start_node):] if start_node in JUNCTIONS else JUNCTIONS
    row["required_junctions_completed"] = decisions == expected
    row["finish_crossed"] = bool(np.any((trace["path"][:, 1] >= layout["finish_line_x"])
                                        & (abs(trace["path"][:, 2]) <= .25)))
    row["strict_success"] = bool(row["required_junctions_completed"] and row["goal_reached"] and row["finish_crossed"])
    row["actor_sha256"] = ev.sha(ev.BASE)
    row["wall_activation"] = activation
    if row["strict_success"] and do_dance:
        from slope10_finish_celebration import celebrate

        actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
        frames = []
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
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--max-seconds", type=float, default=440.)
    parser.add_argument("--dance", action="store_true")
    parser.add_argument("--start-junction", choices=JUNCTIONS)
    parser.add_argument("--force", nargs="+", choices=[f"{i}{s}" for i in range(1, 6) for s in "LR"])
    parser.add_argument("--uphill-phase", type=float, choices=(1., 1.16, 1.30), default=1.)
    parser.add_argument("--ankle-trim", type=float, choices=(0., .06, .10), default=0.)
    parser.add_argument("--local-grade-control", action="store_true")
    parser.add_argument("--downhill-trim", type=float, choices=(0., .06, .10), default=0.)
    parser.add_argument("--measured-times", type=Path)
    parser.add_argument("--finish-radius", type=float, choices=(.038, .051), default=.051,
                        help="Brake trigger. The evaluation tolerances stay fixed.")
    parser.add_argument("--finish-axis", action="store_true")
    args = parser.parse_args()
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom.resolve())
    layout, network = course(args.scenario)
    if args.measured_times:
        use_measured_times(network, read_json(args.measured_times))
    start = args.start_junction or "start"
    if start != "start":
        layout["start_xy_yaw"] = [*network["nodes"][start], 0.]
    forced = args.force or []
    if len({choice[0] for choice in forced}) != len(forced):
        parser.error("Select at most one forced branch for each junction")
    forbidden = set()
    for choice in forced:
        stage, side = choice
        other = "R" if side == "L" else "L"
        forbidden.add(edge_id(f"J{stage}", f"{stage}{other}_in"))
        forbidden.add(edge_id(f"{stage}L_cross", f"{stage}R_cross"))
    network["edges"] = [e for e in network["edges"] if edge_id(e["a"], e["b"]) not in forbidden]
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("layout", layout), ("network", network)):
        (args.out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    row, trace = trial(layout, network, args.seed, args.max_seconds, args.dance, start,
                       args.uphill_phase, args.ankle_trim, args.local_grade_control, args.downhill_trim,
                       args.finish_radius, args.finish_axis)
    row.update(scenario=args.scenario, start_node=start, forced_branches=forced,
               uphill_phase=args.uphill_phase, ankle_trim=args.ankle_trim,
               local_grade_control=args.local_grade_control, downhill_trim=args.downhill_trim,
               measured_times=str(args.measured_times) if args.measured_times else None,
               finish_radius=args.finish_radius, finish_axis=args.finish_axis)
    (args.out / "report.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / "trace.npz", **trace)
    print(json.dumps({k: row[k] for k in ("scenario", "seed", "five_junctions", "strict_success", "seconds",
                                         "fell", "collision", "final_error_m")}))


if __name__ == "__main__":
    main()
