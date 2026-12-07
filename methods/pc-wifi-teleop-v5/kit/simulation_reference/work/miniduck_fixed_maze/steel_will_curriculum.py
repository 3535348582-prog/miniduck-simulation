"""Generate and verify the next native Steel Will training map."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from five_junction_maze import edge_id
from steel_will import assemble, pilot_factory
from steel_will_dp6 import make_pilot


TITLES = ("钢铁意志", "双路口折返", "错位分岔", "分段变坡", "坑洼与回路",
          "波浪岔道", "狭窄坡口", "连续障碍", "高坡回路", "十级综合场")
GRADES = (5., 5., 6., 6.5, 7., 8., 8.5, 9., 10.)
LANES = {"A": -1.08, "C": 0., "B": 1.08}
SPAN = 5.34


def make_course(level, rounded_depressions=False, separate_slope_depressions=False, wave_blend_m=0.,
                exit_depression_grade=None, split_exit_terrain=False, terminal_toe_blend_m=0.,
                mixed_slope_grades=False, single_terminal_crest=False, route_risk_cost=False):
    origin = -27.4
    exit_x = origin + level * SPAN
    goal = (exit_x + 1.22, 0.)
    nodes = {"start": (origin - .45, 0.), "finish": goal}
    edges, walls, profiles, pits, barriers, targets = [], [], [], [], [], []
    optional_hill = 7 if route_risk_cost and level >= 8 else None

    def wall(name, x1, x2, y1, y2):
        walls.append(dict(name=name, x_bounds=[x1, x2], y_bounds=[y1, y2]))

    def link(a, b, speed):
        edges.append(dict(a=a, b=b, seconds=math.dist(nodes[a], nodes[b]) / speed))

    def ridge(i, x, side, grade, wave):
        length = .86
        rise = length * math.tan(math.radians(grade))
        points = [1.92, 2.78, 2.99, 3.85]
        elevations = [0., rise, rise, 0.]
        added_plateau = single_terminal_crest and (i == level - 1 or i >= 7)
        if added_plateau:
            rise = .41 * math.tan(math.radians(8.5))
            length = rise / math.tan(math.radians(grade))
            points = [1.88, 1.88 + length, 2.31 + length, 2.31 + 2. * length]
            elevations = [0., rise, rise, 0.]
            wave = False
        elif wave:
            points = [1.88, 2.36, 2.84, 3.32, 3.80]
            rise = .48 * math.tan(math.radians(grade))
            elevations = [0., rise, 0., rise, 0.]
        profile = dict(zone=i, x=x, y=side, direction=1, width=.86, points=points, elevations=elevations)
        if wave and wave_blend_m:
            profile["profile_blend_m"] = wave_blend_m
        if (i == level - 1 or added_plateau) and terminal_toe_blend_m:
            profile["toe_blend_m"] = terminal_toe_blend_m
        profiles.append(profile)
        targets.append(dict(zone=i, x_bounds=[x + points[0], x + points[-1]], y=side, grade_deg=grade,
                            plateau_cadence=added_plateau))

    for idx in range(level + 1):
        nodes[f"J{idx}"] = (origin + SPAN * idx, 0.)
    link("start", "J0", .095)
    link(f"J{level}", "finish", .086)
    outer = 1.77 if level < 7 else 1.66
    west, east = origin - .75, goal[0] + .41
    wall("wall_left", west, east, outer, outer + .085)
    wall("wall_right", west, east, -outer - .085, -outer)
    wall("west", west, west + .08, -outer, outer)
    wall("east", east - .08, east, -outer, outer)
    for i in range(level):
        x = origin + SPAN * i
        for side in (-.55, .55):
            wall(f"divider_{i}_{side:+g}", x + 1.78, x + 4.06, side - .045, side + .045)
        blocked_lanes = {"C", "A"} if level >= 4 and i % 3 == 2 else {"C"}
        available = "B" if "A" in blocked_lanes else "A"
        for lane, side in LANES.items():
            a, b = f"{lane}{i}_cross", f"{lane}{i}_exit"
            nodes[a], nodes[b] = (x + 1.13, side), (x + 4.48, side)
            link(f"J{i}", a, .09)
            speed = {"C": .119, "A": .101, "B": .080}[lane]
            if i == optional_hill and lane == available:
                speed = .035
            link(a, b, speed)
            link(b, f"J{i+1}", .082)
            if lane in blocked_lanes:
                wall(f"late_wall_{lane}{i}", x + 2.66, x + 2.75, side - .51, side + .51)
                barriers.append(edge_id(a, b))
        for lane in ("A", "B"):
            link(f"C{i}_cross", f"{lane}{i}_cross", .057)
        retained_crest = single_terminal_crest and i >= 7
        if i == level - 1 or retained_crest or (i % 2 == 1 and level >= 3):
            grade = GRADES[level - 2]
            if mixed_slope_grades and i < level - 1:
                grade = min(grade, {5: 7., 8: 9.}.get(i, 8.5))
            ridge(i, x, LANES[available], grade, level >= 6 and i % 2 == 1)
        if i == 0 or (level >= 5 and i % 2 == 0):
            depth = min(.016, .004 + .0015 * level)
            pit_offset = 4.19 if separate_slope_depressions and (i == level - 1 or retained_crest) else 3.52
            pit_lane = "B" if split_exit_terrain and i == level - 1 and available == "A" else available
            pit = dict(name=f"shallow_depression_{i}", zone=i, x=x + pit_offset, y=LANES[pit_lane],
                       length=.28, width=.70, depth=depth, mandatory=len(blocked_lanes) == 2)
            if rounded_depressions:
                edge_grade = exit_depression_grade if i == level - 1 and exit_depression_grade else 10.
                pit["edge_run_m"] = min(.139, depth / math.tan(math.radians(edge_grade)))
            pits.append(pit)
    layout = dict(map_id=f"steel_will_level_{level:02d}", title=TITLES[level - 1],
                  terrain=dict(x_bounds=[-30., 30.], y_bounds=[-20., 20.], profiles=profiles, pits=pits),
                  walls=walls, fixtures=[], goal_xy=goal, goal_radius=.05, wall_height=.41,
                  finish_line_x=goal[0] - .17, start_xy_yaw=[*nodes["start"], 0.], ground_only_rays=True,
                  grade_targets_deg={target["zone"]: target["grade_deg"] for target in targets},
                  optional_grade_zones=[] if optional_hill is None else [optional_hill])
    graph = dict(nodes=nodes, edges=edges, retreat_mode="reverse", rough_preview=True,
                 bypass_depressions=level >= 4, avoid_long_rough_retreats=level >= 7)
    graph["pace_uphill_edges"] = [edge_id(f"{lane}{t['zone']}_cross", f"{lane}{t['zone']}_exit")
                                  for t in targets if t["plateau_cadence"]
                                  for lane, y in LANES.items() if t["y"] == y]
    return layout, graph, set(barriers), [t for t in targets if t["zone"] != optional_hill]


def trial(layout, graph, barriers, targets, model, seed, duration, progress_file=None):
    import evaluate as ev
    from slope10_finish_celebration import celebrate
    from steel_will_recovery import (DepressionRecovery, EarlyDescentRecovery, PlateauSlopeRecovery,
                                     RoughGroundRecovery, SlopeRecovery, ToePacePreview)

    parent = make_pilot(graph, duration)
    guard = pilot_factory([layout["start_xy_yaw"][:2], layout["goal_xy"]], duration, "terrain_dual", True, False)
    navigator = None
    goal = np.asarray(layout["goal_xy"])
    precision_config = layout.get("celebration_finish")
    samples, controllers = [], {}
    snapshots, snapshot_meta, action_history = [], [], []
    terrain_steps = {target["zone"]: 0 for target in targets}
    slope_segments = {}
    for profile in layout["terrain"]["profiles"]:
        if profile["zone"] not in terrain_steps:
            continue
        for j, (lo, hi) in enumerate(zip(profile["elevations"], profile["elevations"][1:])):
            if abs(hi - lo) < .001:
                continue
            start, end = profile["points"][j:j + 2]
            name = f"{profile['zone']}:{j}:{'up' if hi > lo else 'down'}"
            slope_segments[name] = (profile["x"] + start + .06, profile["x"] + end - .06,
                                    profile["y"], profile["width"] * .46)
    slope_steps = dict.fromkeys(slope_segments, 0)
    depressions = [p for p in layout["terrain"]["pits"] if p.get("mandatory")]
    depression_steps = {p["name"]: 0 for p in depressions}

    class MissionPilot(parent):
        def __init__(self, position, mode):
            super().__init__(position, mode)
            self.brake_data = None
            self.brake_time = -1.
            self.toe_manages_pace = False
            self.finish_scan_at = -math.inf
            self.finish_blocked = False
            self.finish_clear_scans = 0

        def configure_policy(self, actor):
            self.actor = actor
            controllers["up"] = SlopeRecovery(actor, self, "up", support_feedback=True,
                                               match_cadence=graph.get("uphill_cadence") is not None)
            controllers["down"] = EarlyDescentRecovery(actor, self)
            controllers["flat"] = RoughGroundRecovery(actor, self, capture_feedback=graph.get("rough_capture_feedback", False))
            if any(graph.get(key) for key in ("toe_pace_preview", "rough_pace_preview",
                                             "climb_pace_preview", "valley_pace_preview")):
                controllers["toe"] = ToePacePreview(actor, self)
            if graph.get("plateau_ascent_plan"):
                controllers["plateau"] = PlateauSlopeRecovery(actor, self)
            if graph.get("plateau_descent_plan"):
                controllers["plateau_descent"] = PlateauSlopeRecovery(actor, self, "down")
            if graph.get("terminal_depression_plan_speed") is not None:
                controllers["depression"] = DepressionRecovery(actor, self)
            base = actor.infer

            def infer(obs):
                active = controllers.get(self.surface)
                if self.depression_plan_active:
                    active = controllers.get("depression", active)
                elif self.terminal_climb_active:
                    active = controllers.get("plateau", active)
                elif self.plateau_descent_active:
                    active = controllers.get("plateau_descent", active)
                for controller in controllers.values():
                    if controller is not active:
                        controller.remaining = 0
                return base(obs) if active is None or self.toe_manages_pace else active(obs)

            actor.infer = infer

        def command(self, pose, time, hits=None):
            self.toe_manages_pace = False
            self.depression_plan_active = False
            if self.phase == "settle":
                return ev.brake()
            if len(self.path) == 2 and self.path[1] == "finish":
                xy = np.asarray(pose[:2])
                distance = float(np.linalg.norm(goal - xy))
                if precision_config is not None:
                    if hits is not None:
                        self.finish_scan_at = time
                        forward = np.array((math.cos(pose[2]), math.sin(pose[2])))
                        offset = hits - xy
                        along = offset @ forward
                        across = offset @ np.array((-forward[1], forward[0]))
                        blocked = bool(np.any((along >= 0.) & (along <= min(.40, distance + .16))
                                              & (abs(across) <= .20)))
                        if blocked and not self.finish_blocked:
                            self.event("finish_corridor_blocked", time, pose)
                        self.finish_blocked = blocked
                        self.finish_clear_scans = 0 if blocked else self.finish_clear_scans + 1
                    if time - self.finish_scan_at > .16 or self.finish_clear_scans < 2:
                        return ev.brake()
                if distance < .095 and time - self.brake_time >= .055:
                    self.brake_time = time
                    if guard.predict_stop(self, goal):
                        self.phase = "settle"
                        return ev.brake()
                direction = float(np.clip(2.1 * (goal[1] - xy[1]), -.20, .20))
                speed = min(.095, .029 + .12 * distance)
                finish_speed = graph.get("finish_flat_speed_m_s")
                if finish_speed is not None and distance > .62:
                    from heading_nav import ground_height
                    a, b = self.path
                    axis = goal - np.asarray(graph["nodes"][a])
                    axis /= np.linalg.norm(axis)
                    sensor_z = float(ev.A.data.qpos[2]) + .35
                    if self.clear_flat(a, b, xy, pose[2], axis, sensor_z, ground_height(*xy, sensor_z), hits, time):
                        speed = finish_speed
                return self.steer(pose[2], direction, speed, 1.)
            command = super().command(pose, time, hits)
            if self.depression_plan_active:
                return command
            near_toe = (graph.get("toe_pace_preview") and time < self.toe_until + .28
                        and not self.plateau_descent_active)
            near_pit = (graph.get("rough_pace_preview") and self.required_rough_current
                        and time < max(self.valley_until, self.rough_until) + 1.3)
            near_climb = False
            if (graph.get("climb_pace_preview") and self.surface == "up" and self.near_grade > 5.2
                    and not ("plateau" in controllers and self.terminal_climb_active)):
                imu = ev.A.data.site_xmat[ev.A.imu].reshape(3, 3)
                near_climb = math.degrees(math.atan2(-imu[2, 0], imu[2, 2])) < 23.
            near_valley = graph.get("valley_pace_preview") and time < self.valley_until
            if near_toe or near_pit or near_climb or near_valley:
                controller = controllers["toe"]
                if near_toe and self.surface == "down" and graph.get("limit_toe_preview_pace"):
                    command = controller.command(command, max_vx=command.vx)
                elif near_valley and not (near_toe or near_pit or near_climb) and graph.get("valley_risk_gate_deg"):
                    command = controller.command(command, minimum_forecast_tilt=graph["valley_risk_gate_deg"])
                else:
                    command = controller.command(command)
                self.toe_manages_pace = controller.selection is not None
            return command

    def pilot(position, mode):
        nonlocal navigator
        navigator = MissionPilot(position, mode)
        return navigator

    class TerminalAdapter(ev.CoordinateGoalAdapter):
        def estimate(self, pose, timestamp):
            estimate = super().estimate(pose, timestamp)
            return replace(estimate, valid=navigator.phase == "settle" and abs(ev.wrap(pose.yaw)) <= math.radians(3.))

    def observe(frame):
        data = frame["data"]
        samples.append((frame["t"], *data.qpos[:2], ev.A.heading(),
                        np.linalg.norm(data.qvel[:2]), np.linalg.norm(data.qvel[3:6])))
        difficult = (navigator.surface != "flat" or data.time <= navigator.rough_until + 1.)
        if difficult and frame["tick"] % 10 == 0 and navigator.heading_reference is not None:
            state_type = ev.mujoco.mjtState.mjSTATE_INTEGRATION
            full_state = np.empty(ev.mujoco.mj_stateSize(model, state_type))
            ev.mujoco.mj_getState(model, data, full_state, state_type)
            actor, cmd = navigator.actor, frame["cmd"]
            snapshots.append(full_state)
            action_history.append(actor.actions.copy())
            snapshot_meta.append((float(data.time), *data.qpos[:2], navigator.heading_reference,
                                  actor.phase, navigator.phase_rate, cmd.vx, cmd.vy, cmd.yaw_rate))
        if progress_file is not None and frame["tick"] % 750 == 0:
            info = dict(seed=seed, seconds=frame["t"], position=data.qpos[:2].tolist(),
                        route=navigator.path[:3], retreat=navigator.return_to, surface=navigator.surface)
            with progress_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(info) + "\n")
        if targets or depressions:
            feet, ground = set(ev.A.feet), set(ev.A.ground)
            support = [c.pos for c in data.contact if c.dist <= 0.
                       and ({int(c.geom1), int(c.geom2)} & feet)
                       and ({int(c.geom1), int(c.geom2)} & ground)]
            for target in targets:
                if any(target["x_bounds"][0] <= p[0] <= target["x_bounds"][1]
                       and abs(p[1] - target["y"]) < .42 for p in support):
                    terrain_steps[target["zone"]] += 1
            for name, (low, high, y, half_width) in slope_segments.items():
                if any(low <= p[0] <= high and abs(p[1] - y) < half_width for p in support):
                    slope_steps[name] += 1
            for pit in depressions:
                radius = pit["length"] / 2 - .65 * pit.get("edge_run_m", .023)
                if any(abs(p[0] - pit["x"]) <= radius and abs(p[1] - pit["y"]) < pit["width"] * .45
                       for p in support):
                    depression_steps[pit["name"]] += 1

    config = ev.MissionConfig
    try:
        with (patch.object(ev, "build_world", return_value=model),
              patch.object(ev, "CoordinateGoalAdapter", TerminalAdapter),
              patch.object(ev, "MissionConfig", lambda **kw: config(**{**kw, "settle_s": 3.04}))):
            row, trace = ev.run_case(layout, seed, "auto", record=True, navigator_type=pilot,
                                     measure_gait=True, physical_observer=observe)
    finally:
        for controller in controllers.values():
            controller.close()
    values = np.asarray(samples)
    stable = ((np.linalg.norm(values[:, 1:3] - goal, axis=1) <= .05)
              & (np.abs(values[:, 3]) <= math.radians(3.))
              & (values[:, 4] < .02) & (values[:, 5] < .20))
    stable_s = .02 * next((i for i, good in enumerate(stable[::-1]) if not good), len(stable))
    seen = [tuple(event["edge"]) for event in row["events"] if event["event"] == "blocked_connector"]
    retreats = [event["node"] for event in row["events"] if event["event"] == "returned_to_local_junction"]
    avoided = [tuple(event["edge"]) for event in row["events"] if event["event"] == "depression_connector_bypassed"]
    detected = set(seen) == barriers and len(retreats) == len(seen) + len(avoided)
    crossed = bool(np.any(trace["path"][:, 1] > layout["finish_line_x"]))
    contact_coverage = all(count >= 10 for count in (*slope_steps.values(), *depression_steps.values()))
    passed = bool(row["goal_reached"] and not row["fell"] and not row["collision"] and stable_s >= 3.
                  and crossed and detected and contact_coverage)
    row.update(strict_settle_s=stable_s, finish_yaw_error_deg=math.degrees(values[-1, 3]),
               verified_blocked_edges=seen, verified_depression_replans=avoided, local_retreats=retreats,
               obstacle_decisions_confirmed=detected,
               incline_support_ticks=terrain_steps, incline_segment_support_ticks=slope_steps,
               mandatory_depression_support_ticks=depression_steps,
               strict_navigation=passed, strict_run_passed=False,
               recovery={key: dict(applied=value.applied, forecasts=value.forecasts, events=value.log)
                         for key, value in controllers.items()})
    if precision_config is not None:
        from steel_will_precision_finish import check_finish
        row["precision_finish"] = check_finish(precision_config, values)
    if passed and row.get("precision_finish", {}).get("allowed", True):
        actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
        dance = []
        info = dict(path=trace["path"][:, 1:3], seconds=row["seconds"], strict_nav_success=True)
        row["celebration"] = celebrate(actor, info, lambda q, _: dance.append(q.copy()), amplitude=1.7,
                                       goal=tuple(goal), finish_line_x=layout["finish_line_x"],
                                       exit_y_bounds=(goal[1] - .13, goal[1] + .13), sample_dt=.04)
        trace["dance_qpos"] = np.asarray(dance)
        row["strict_run_passed"] = bool(row["celebration"]["pass"] and row["celebration"]["dance_ticks"] == 500
                                        and row["celebration"]["post_dance_hold_s"] >= 2.)
    trace["terminal_metrics"] = values
    trace["snapshot_state"] = np.asarray(snapshots)
    trace["snapshot_actions"] = np.asarray(action_history)
    trace["snapshot_metadata"] = np.asarray(snapshot_meta)
    row["snapshot_metadata_columns"] = ["time_s", "x_m", "y_m", "heading_reference_rad", "phase",
                                        "phase_rate", "vx_m_s", "vy_m_s", "yaw_rate_rad_s"]
    return row, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classroom", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--level", type=int, choices=range(2, 11), required=True)
    parser.add_argument("--seed", type=int, default=142001)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--rough-capture-feedback", action="store_true")
    parser.add_argument("--round-depression-edges", action="store_true")
    parser.add_argument("--separate-slope-depressions", action="store_true")
    parser.add_argument("--guard-slope-exit", action="store_true")
    parser.add_argument("--compound-slope-guard", action="store_true")
    parser.add_argument("--wave-valley-control", action="store_true")
    parser.add_argument("--wave-crest-control", action="store_true")
    parser.add_argument("--wave-toe-control", action="store_true")
    parser.add_argument("--all-slope-toes", action="store_true")
    parser.add_argument("--slow-depression-exit", action="store_true")
    parser.add_argument("--shallow-exit-cadence", action="store_true")
    parser.add_argument("--wave-blend-m", type=float, default=0.)
    parser.add_argument("--uphill-cadence", type=float)
    parser.add_argument("--terminal-climb-cadence", type=float)
    parser.add_argument("--plateau-ascent-plan", action="store_true")
    parser.add_argument("--plateau-descent-plan", action="store_true")
    parser.add_argument("--terminal-depression-plan-speed", type=float)
    parser.add_argument("--plateau-climb-speed", type=float)
    parser.add_argument("--clear-flat-speed", type=float, metavar="M/S",
                        help="Cruise command on scan-confirmed clear straight ground (.105 to .120 m/s).")
    parser.add_argument("--clear-flat-balance-guard", action="store_true")
    parser.add_argument("--finish-flat-speed", type=float, metavar="M/S")
    parser.add_argument("--wall-detection-range", type=float, metavar="METERS")
    parser.add_argument("--exit-depression-grade", type=float)
    parser.add_argument("--split-exit-terrain", action="store_true")
    parser.add_argument("--terminal-toe-blend-m", type=float, default=0.)
    parser.add_argument("--mixed-slope-grades", action="store_true")
    parser.add_argument("--single-terminal-crest", action="store_true")
    parser.add_argument("--route-risk-cost", action="store_true")
    parser.add_argument("--toe-pace-preview", action="store_true")
    parser.add_argument("--rough-pace-preview", action="store_true")
    parser.add_argument("--climb-pace-preview", action="store_true")
    parser.add_argument("--rough-cadence", type=float)
    args = parser.parse_args()
    former = json.loads(args.previous.read_text(encoding="utf-8"))
    if former["level"] != args.level - 1 or not former["strict_run_passed"]:
        parser.error("Complete and verify the preceding map first")
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom.resolve())
    import evaluate as ev

    layout, graph, barriers, targets = make_course(args.level, args.round_depression_edges,
                                                  args.separate_slope_depressions, args.wave_blend_m,
                                                  args.exit_depression_grade, args.split_exit_terrain,
                                                  args.terminal_toe_blend_m, args.mixed_slope_grades,
                                                  args.single_terminal_crest, args.route_risk_cost)
    graph["rough_capture_feedback"] = args.rough_capture_feedback
    graph["rough_cadence"] = args.rough_cadence
    graph["guard_slope_exit"] = args.guard_slope_exit
    graph["compound_slope_guard"] = args.compound_slope_guard
    graph["wave_valley_control"] = args.wave_valley_control
    graph["wave_crest_control"] = args.wave_crest_control
    graph["wave_toe_control"] = args.wave_toe_control
    graph["toe_pace_preview"] = args.toe_pace_preview
    graph["rough_pace_preview"] = args.rough_pace_preview
    graph["climb_pace_preview"] = args.climb_pace_preview
    if args.split_exit_terrain and not args.all_slope_toes:
        graph["toe_range_m"] = 3.5
    graph["slow_depression_exit"] = args.slow_depression_exit
    graph["shallow_exit_cadence"] = args.shallow_exit_cadence
    graph["uphill_cadence"] = args.uphill_cadence
    graph["terminal_climb_cadence"] = args.terminal_climb_cadence
    graph["plateau_ascent_plan"] = args.plateau_ascent_plan
    graph["plateau_descent_plan"] = args.plateau_descent_plan
    if args.terminal_depression_plan_speed is not None:
        graph["terminal_depression_plan_speed"] = args.terminal_depression_plan_speed
    if args.plateau_climb_speed is not None:
        graph["plateau_climb_speed"] = args.plateau_climb_speed
    if args.clear_flat_speed is not None:
        graph["clear_flat_speed_m_s"] = args.clear_flat_speed
    if args.clear_flat_balance_guard:
        graph["clear_flat_balance_guard"] = True
    if args.finish_flat_speed is not None:
        graph["finish_flat_speed_m_s"] = args.finish_flat_speed
    if args.wall_detection_range is not None:
        graph["wall_detection_range_m"] = args.wall_detection_range
    model = assemble(layout, ev.build_world)
    args.out.mkdir()
    for name, document in (("layout", layout), ("network", graph)):
        (args.out / f"{name}.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    duration = args.max_seconds or 260. * args.level + 120.
    row, trace = trial(layout, graph, barriers, targets, model, args.seed, duration, args.out / "progress.jsonl")
    traj_file = args.out / "trace.npz"
    np.savez_compressed(traj_file, **trace)
    row.update(level=args.level, title=layout["title"], trace_sha256=ev.sha(traj_file),
               preceding_qualification_sha256=ev.sha(args.previous), actor_sha256=ev.sha(ev.BASE))
    (args.out / "report.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if row["strict_run_passed"]:
        doc = dict(level=args.level, title=layout["title"], strict_run_passed=True, seed=args.seed,
                   seconds=row["seconds"], decision_count=len(row["verified_blocked_edges"]),
                   endpoint_error_m=row["final_error_m"], settle_s=row["strict_settle_s"],
                   dance_s=row["celebration"]["dance_duration_s"], trace_sha256=row["trace_sha256"])
        (args.out / "qualification.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                                                     encoding="utf-8")
    print(json.dumps({k: row[k] for k in ("level", "seed", "strict_run_passed", "seconds", "fell", "collision",
                                         "obstacle_decisions_confirmed", "final_error_m")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
