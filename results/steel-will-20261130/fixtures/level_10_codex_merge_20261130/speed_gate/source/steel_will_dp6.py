"""Native DP6 branch selection and local replanning trials for Steel Will."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from five_junction_maze import edge_id, plan
from steel_will import assemble, make_layout, zones


LANES = {"A": -1.30, "B": 1.25, "C": 0., "D": -2.85}


def setup(blocked, retreat_mode="turn"):
    layout = make_layout(final_option="A")
    zone = zones()[6]
    layout["fixtures"] = [g for g in layout["fixtures"] if not g["name"].startswith("maze_")]
    nodes = {"start": zone.point(.20), "j1": zone.point(1.0), "merge": zone.point(7.15),
             "finish": zone.point(7.72)}
    roads = [("start", "j1"), ("merge", "finish")]
    for lane, side in LANES.items():
        # Turn around the end of the divider with room for the body and
        # planted foot to translate during an actual pivot.
        nodes[lane + "_cross"] = zone.point(1.74 if retreat_mode == "reverse" else 2.2, side)
        nodes[lane + "_exit"] = zone.point(6.22, side)
        roads.extend((("j1", lane + "_cross"), (lane + "_cross", lane + "_exit"),
                      (lane + "_exit", "merge")))
    roads.extend((("A_cross", "C_cross"), ("C_cross", "B_cross"), ("A_cross", "D_cross")))
    for idx, side in enumerate((-2.07, -.65, .65)):
        x, y = zone.point(4.2, side)
        layout["walls"].append(dict(name=f"dp6_divider_{idx}", x_bounds=[x - 1.72, x + 1.65],
                                    y_bounds=[y - .045, y + .045]))
    for lane in blocked:
        x, y = zone.point(4.05, LANES[lane])
        layout["fixtures"].append(dict(name=f"dp6_late_barrier_{lane}", x=x, y=y, kind="box",
                                       size=[.055, .61, .23], rgba=[.71, .24, .14, 1.]))
    x, y = zone.point(0., LANES["D"])
    rise = 1.2 * math.tan(math.radians(4.))
    layout["terrain"]["profiles"].append(dict(zone=6, x=x, y=y, direction=zone.direction,
                                               width=1.32, points=[2.4, 3.6, 5.1, 6.3],
                                               elevations=[0., rise, rise, 0.]))
    edges = [dict(a=a, b=b, seconds=math.dist(nodes[a], nodes[b]) /
                  (.067 if "D" in a[:1] + b[:1] else .101)) for a, b in roads]
    layout.update(start_xy_yaw=[*nodes["start"], math.pi], goal_xy=nodes["finish"], goal_radius=.08)
    return layout, dict(nodes=nodes, edges=edges, retreat_mode=retreat_mode)


def make_pilot(graph, limit):
    import evaluate as ev
    from heading_nav import HeadingNavigator, ground_height

    nodes = {n: np.asarray(point) for n, point in graph["nodes"].items()}
    reverse = graph.get("retreat_mode") == "reverse"
    retreat_backwards = graph.get("blocked_exit_mode", graph.get("retreat_mode")) == "reverse"
    pace_uphill_edges = {tuple(edge) for edge in graph.get("pace_uphill_edges", ())}
    clear_flat_speed = graph.get("clear_flat_speed_m_s")
    for pace in (clear_flat_speed, graph.get("finish_flat_speed_m_s")):
        if pace is not None and not .105 <= pace <= .120:
            raise ValueError("Clear-flat pace must be between .105 and .120 m/s")
    use_balance_guard = graph.get("clear_flat_balance_guard", False)
    wall_range = graph.get("wall_detection_range_m", .66)
    if not .66 <= wall_range <= .78:
        raise ValueError("Wall detection must use a calibrated .66 to .78 m range")

    class Pilot(HeadingNavigator):
        max_seconds = limit
        stop_x = math.inf
        sensor_range = .85
        start_jitter = (.008, .012, .022)

        def __init__(self, goal, mode):
            super().__init__(goal, mode)
            self.closed = set()
            self.path = []
            self.return_to = None
            self.votes = 0
            self.vote_edge = None
            self.retreat_stage = None
            self.retreat_heading = None
            self.yaw_remaining = None
            self.turn_yaw = None
            self.stopped_since = None
            self.align_edge = None
            self.align_phase = None
            self.aligned_since = None
            self.near_grade = 0.
            self.surface = "flat"
            self.rough_until = -1.
            self.rough_edges = set()
            self.committed_rough_edges = {}
            self.required_rough_edges = set()
            self.required_rough_current = False
            self.depression_exit_cadence = False
            self.descent_until = -1.
            self.descent_grade = 0.
            self.valley_until = -1.
            self.climb_cadence_until = -1.
            self.terminal_climb_active = False
            self.plateau_support_until = -1.
            self.plateau_descent_active = False
            self.plateau_descent_until = -1.
            self.depression_plan_active = False
            self.depression_plan_until = -1.
            self.depression_runout_edge = None
            self.toe_until = -1.
            self.clear_scan_until = -1.
            self.clear_scan_edge = None
            self.boost_locked_until = -1.
            self.early_sheet_confirmed = False
            self.slip_recover_until = -1.

        def clear_flat(self, a, b, pos, yaw, direction, sensor_z, ground_z, hits, t):
            # Reuse a clear range scan only along the same edge and only until the next scan.
            edge = (a, b)
            normal = np.array([-direction[1], direction[0]])
            if use_balance_guard:
                orientation = ev.A.data.site_xmat[ev.A.imu].reshape(3, 3)
                roll = math.atan2(orientation[2, 1], orientation[2, 2])
                roll_rate = float(ev.A.sensor("gyro")[0])
                # Lock out a full step cycle while the body is tipping outward.
                if abs(roll) > math.radians(18.) or (abs(roll) > math.radians(12.)
                        and math.copysign(1., roll) * roll_rate > math.radians(65.)):
                    self.boost_locked_until = t + .80
            if (self.forward_command < .088 or self.pivoting or ground_z is None
                    or t < self.boost_locked_until
                    or abs(ev.wrap(math.atan2(direction[1], direction[0]) - yaw)) > .15
                    or abs(float((pos - nodes[a]) @ normal)) > .12
                    or float((nodes[b] - pos) @ direction) < .62
                    or t < max(self.toe_until, self.rough_until, self.valley_until,
                               self.plateau_support_until, self.plateau_descent_until) + .40
                    or ev.A.data.site_xmat[ev.A.imu, 8] < math.cos(math.radians(38.))):
                self.clear_scan_until = -1.
                return False
            if hits is not None:
                self.clear_scan_until = -1.
                self.clear_scan_edge = edge
                if len(hits):
                    delta = hits - pos
                    along = delta @ direction
                    if np.any((along > 0.) & (along < .72) & (abs(delta @ normal) < .21)):
                        return False
                heights = [ground_height(*(pos + direction * step), sensor_z)
                           for step in (-.18, .12, .25, .40, .55, .70)]
                if None not in heights and max([ground_z, *heights]) - min([ground_z, *heights]) < .004:
                    self.clear_scan_until = t + .105
            return self.clear_scan_edge == edge and t <= self.clear_scan_until

        def choose(self, here, pose, t):
            self.path, cost = plan(graph, here, self.closed | self.rough_edges)
            self.event("planned", t, pose, from_node=here, remaining=list(self.path), expected_seconds=cost)
            self.phase = "explore" if self.path else "hold"

        def barrier(self, a, b, pos, yaw, hits):
            if hits is None or len(hits) == 0 or not (a.endswith("_cross") and b.endswith("_exit")):
                return False
            axis = nodes[b] - nodes[a]
            direction = axis / np.linalg.norm(axis)
            if abs(ev.wrap(math.atan2(direction[1], direction[0]) - yaw)) > .37:
                return False
            normal = np.array([-direction[1], direction[0]])
            along = (hits - pos) @ direction
            cross = (hits - nodes[a]) @ normal
            candidates = (along > .15) & (along < wall_range) & (abs(cross) < .25)
            return any(np.any(cross[candidates & (abs(along - u) < .038)] < -.12)
                       and np.any(cross[candidates & (abs(along - u) < .038)] > .12)
                       for u in along[candidates])

        def stopped(self):
            return (np.linalg.norm(ev.A.data.qvel[:2]) <= .026
                    and np.linalg.norm(ev.A.sensor("gyro")) < .24)

        def start_retreat(self, a, b):
            self.return_to = a
            back = nodes[a] - nodes[b]
            self.retreat_heading = math.atan2(back[1], back[0])
            self.retreat_stage = "brake"
            self.stopped_since = None
            self.forward_command = 0.
            self.walk_heading = None

        def bypass_depression(self, a, b, pose, t, direction, sensor_z):
            if not (a.endswith("_cross") and b.endswith("_exit")):
                return False
            position = np.asarray(pose[:2])
            heights = [ground_height(*(position + direction * s), sensor_z)
                       for s in (0., .12, .24, .36, .48, .60, .72)]
            if None in heights:
                return False
            drops = np.asarray(heights) - heights[0]
            if not (abs(drops[1]) < .003 and -.023 < min(drops) < -.008
                    and abs(drops[-1]) < .003):
                return False
            key = edge_id(a, b)
            if key in self.committed_rough_edges:
                return False
            alternative, _ = plan(graph, a, self.closed | self.rough_edges | {key})
            if not alternative:
                if key not in self.required_rough_edges:
                    self.required_rough_edges.add(key)
                    self.event("mandatory_depression_detected", t, pose, edge=list(key),
                               sensed_depth_m=float(-min(drops)))
                return False
            remaining = float((nodes[b] - position) @ direction)
            if graph.get("avoid_long_rough_retreats") and remaining < .84 and min(drops) > -.017:
                self.committed_rough_edges[key] = float(heights[0])
                self.depression_exit_cadence = False
                self.event("shallow_depression_crossing_selected", t, pose, edge=list(key),
                           sensed_depth_m=float(-min(drops)), remaining_to_exit_m=remaining)
                return False
            self.rough_edges.add(key)
            self.start_retreat(a, b)
            self.event("depression_connector_bypassed", t, pose, edge=list(key),
                       sensed_depth_m=float(-min(drops)), alternative=list(alternative))
            return True

        def align_junction(self, a, b, pose, t):
            key = (a, b)
            if not (a.endswith("_cross") or b.endswith("_cross")):
                return None
            edge = nodes[b] - nodes[a]
            desired = math.atan2(edge[1], edge[0])
            error = ev.wrap(desired - pose[2])
            if key != self.align_edge:
                self.align_edge = key
                self.align_phase = "brake" if abs(error) > .33 else "done"
                self.aligned_since = None
            if self.align_phase == "done":
                return None
            self.phase_rate = 1.
            if self.align_phase in ("brake", "settle"):
                if not self.stopped():
                    self.aligned_since = None
                    return ev.brake()
                if self.aligned_since is None:
                    self.aligned_since = t
                if t - self.aligned_since < .22:
                    return ev.brake()
                if self.align_phase == "settle" and abs(error) <= .19:
                    self.align_phase = "done"
                    self.walk_heading = desired
                    self.pivoting = False
                    self.forward_command = 0.
                    self.event("junction_turn_settled", t, pose, edge=[a, b], yaw_error_deg=math.degrees(error))
                    return None
                self.align_phase = "turn"
            if abs(error) <= .105:
                self.align_phase = "settle"
                self.aligned_since = None
                return ev.brake()
            rate = math.copysign(float(np.clip(1.38 * abs(error), .095, .44)), error)
            return ev.MotionCommand(0., 0., rate, 1., "turn")

        def retreat(self, pose, t):
            pos = np.asarray(pose[:2])
            yaw = pose[2]
            heading = ev.wrap(self.retreat_heading + (math.pi if retreat_backwards else 0.))
            error = ev.wrap(heading - yaw)
            if self.retreat_stage in ("brake", "turn_settle"):
                self.stopped_since = (t if self.stopped_since is None else self.stopped_since) if self.stopped() else None
                if self.stopped_since is None or t - self.stopped_since < .20:
                    return ev.brake()
                if (self.retreat_stage == "turn_settle" or retreat_backwards) and abs(error) < .16:
                    self.retreat_stage = "walk"
                    self.walk_heading = heading
                    self.pivoting = False
                    self.forward_command = 0.
                    self.event("retreat_heading_stable", t, pose, yaw_error_deg=math.degrees(error))
                else:
                    self.retreat_stage = "turn"
                    self.yaw_remaining = error
                    self.turn_yaw = yaw
            if self.retreat_stage == "turn":
                self.yaw_remaining -= ev.wrap(yaw - self.turn_yaw)
                self.turn_yaw = yaw
                self.phase_rate = 1.
                if abs(self.yaw_remaining) < .115:
                    self.retreat_stage = "turn_settle"
                    self.stopped_since = None
                    return ev.brake()
                speed = math.copysign(float(np.clip(1.5 * abs(self.yaw_remaining), .095, .48)), self.yaw_remaining)
                return ev.MotionCommand(0., 0., speed, 1., "turn")
            back = nodes[self.return_to] - pos
            direction = np.array([math.cos(self.retreat_heading), math.sin(self.retreat_heading)])
            offset = float(back @ np.array([-direction[1], direction[0]]))
            gap = float(back @ direction)
            if gap <= .105 and abs(offset) < .125:
                here = self.return_to
                self.return_to = None
                self.retreat_stage = None
                self.event("returned_to_local_junction", t, pose, node=here)
                self.choose(here, pose, t)
                return ev.brake()
            if abs(error) > .36:
                self.retreat_stage = "brake"
                self.stopped_since = None
                return ev.brake()
            if retreat_backwards:
                correction = float(np.clip(-.55 * offset, -.016, .016))
                return ev.MotionCommand(-.042 if gap > .15 else -.024, correction, 0., 1., "p070")
            cmd = self.steer(yaw, self.retreat_heading, .056 if gap > .15 else .027, 1.)
            correction = float(np.clip(.55 * offset, -.022, .022))
            return replace(cmd, vy=correction) if cmd.vx else cmd

        def command(self, pose, t, hits=None):
            self.required_rough_current = False
            self.terminal_climb_active = False
            self.plateau_descent_active = False
            self.depression_plan_active = False
            pos = np.asarray(pose[:2])
            yaw = pose[2]
            if self.phase in ("hold", "settle"):
                return ev.brake()
            if np.linalg.norm(pos - self.goal) <= .045:
                self.phase = "settle"
                return ev.brake()
            if not self.path:
                self.choose("start", pose, t)
            if self.return_to is not None:
                return self.retreat(pose, t)
            if len(self.path) < 2:
                return ev.brake()
            a, b = self.path[:2]
            current = edge_id(a, b)
            terminal_pit = (graph.get("terminal_depression_plan_speed") is not None
                            and current in self.required_rough_edges and current in pace_uphill_edges)
            near_waypoint = b != "finish" and math.dist(pos, nodes[b]) < .12
            lead_in = 0.
            if (graph.get("merge_turn_lead_m") and self.early_sheet_confirmed
                    and a.endswith("_exit") and b.startswith("J") and len(self.path) >= 3):
                incoming = nodes[b] - nodes[a]
                outgoing = nodes[self.path[2]] - nodes[b]
                forward = incoming / np.linalg.norm(incoming)
                if float(forward @ outgoing) < .5 * np.linalg.norm(outgoing):
                    lead_in = graph["merge_turn_lead_m"]
                    offset = pos - nodes[b]
                    advance = float(offset @ forward)
                    cross_track = float(np.linalg.norm(offset - advance * forward))
                    near_waypoint = advance >= -.02 and cross_track <= .18
                    if near_waypoint:
                        self.event("completed_merge_lead_in", t, pose, node=b,
                                   advance_m=advance, cross_track_m=cross_track)
                        lead_in = 0.
            if near_waypoint and terminal_pit:
                if self.depression_runout_edge != current:
                    self.depression_runout_edge = current
                    self.event("defer_turn_at_depression_exit", t, pose, edge=list(current), runout_m=.17)
            extra_runout = self.depression_runout_edge == current
            if extra_runout:
                edge = nodes[b] - nodes[a]
                direction = edge / np.linalg.norm(edge)
                if float((pos - nodes[b]) @ direction) >= .17:
                    self.depression_runout_edge = None
                    extra_runout = False
                    self.path.pop(0)
            elif near_waypoint:
                self.path.pop(0)
            a, b = self.path[:2]
            if reverse:
                alignment = self.align_junction(a, b, pose, t)
                if alignment is not None:
                    return alignment
            if hits is not None:
                observed = self.barrier(a, b, pos, yaw, hits)
                key = edge_id(a, b)
                self.votes = self.votes + 1 if observed and key == self.vote_edge else int(observed)
                self.vote_edge = key
                if self.votes >= 2:
                    self.closed.add(key)
                    self.start_retreat(a, b)
                    self.event("blocked_connector", t, pose, lane=a[0], edge=list(key), scans=self.votes)
                    return ev.brake()
            edge = nodes[b] - nodes[a]
            length = float(np.linalg.norm(edge))
            direction = edge / length
            ahead = float(np.clip(np.dot(pos - nodes[a], direction), 0., length)) + .35
            aim = nodes[a] + min(ahead, length + (.25 if extra_runout else lead_in)) * direction - pos
            if (graph.get("merge_guide") and b.startswith("J") and a.endswith("_exit")
                    and float(np.linalg.norm(nodes[b] - pos)) < graph.get("merge_guide_m", .5)):
                # Short centerline guide at the rejoin: aim straight at the junction center so the
                # lateral drift into the strict gate / following branch is reduced before turning.
                aim = nodes[b] - pos
            sensor_z = float(ev.A.data.qpos[2]) + .35
            ground = ground_height(*pos, sensor_z), ground_height(*(pos + direction * .32), sensor_z)
            delta = ground[1] - ground[0] if None not in ground else 0.
            self.near_grade = math.degrees(math.atan2(delta, .32))
            self.surface = "down" if delta < -.015 else "up" if delta > .015 else "flat"
            terrain_speed = .042 if delta < -.015 else .067 if delta > .015 else .105
            if graph.get("guard_slope_exit"):
                rear = ground_height(*(pos - direction * .16), sensor_z)
                standing_grade = (math.degrees(math.atan2(ground[0] - rear, .16))
                                  if rear is not None and ground[0] is not None else 0.)
                if self.surface == "down" or (t < self.descent_until and standing_grade < -2.4):
                    self.descent_until = t + .45
                    self.descent_grade = min(-4.5, self.near_grade, standing_grade)
                if t < self.descent_until and self.surface != "up":
                    self.surface = "down"
                    self.near_grade = self.descent_grade
                    terrain_speed = min(terrain_speed, .042)
            elif graph.get("compound_slope_guard"):
                if self.surface == "down":
                    self.descent_until = t + .45
                    self.descent_grade = min(-4.5, self.near_grade)
                elif self.surface == "flat" and t < self.descent_until:
                    grades = [ground_height(*(pos + direction * s), sensor_z)
                              for s in (-.16, .32, .51, .72)]
                    if (None not in grades and grades[0] - ground[0] > .006 and grades[1] - grades[2] > .006
                            and grades[3] - grades[2] > .006):
                        self.surface = "down"
                        self.near_grade = self.descent_grade
                        terrain_speed = .042
                        self.descent_until = t + .45
            if graph.get("wave_valley_control") or graph.get("wave_crest_control"):
                samples = [ground_height(*(pos + direction * s), sensor_z) for s in (-.16, .12, .24, .40)]
                if None not in samples and ground[0] is not None:
                    rear_drop = samples[0] - ground[0]
                    # A full-width pothole can look like a wave valley over the first
                    # few rays. The farther pair must still be gaining elevation.
                    rise_ahead = samples[3] - min(samples[1:3]) > .012
                    wave_rise = samples[3] - samples[2] > .006
                    slow_exit = wave_rise or graph.get("slow_depression_exit")
                    if graph.get("wave_valley_control") and rear_drop > .009 and rise_ahead and slow_exit:
                        if t >= self.valley_until:
                            event = "wave_valley_pace" if wave_rise else "depression_exit_pace"
                            self.event(event, t, pose, sensed_rear_drop_m=rear_drop)
                        self.valley_until = t + .58
                    if t < self.valley_until:
                        terrain_speed = min(terrain_speed, .040)
                        if rear_drop > .009:
                            self.surface = "down"
                            self.near_grade = min(-4.5, math.degrees(math.atan2(-rear_drop, .16)))
                    falling_ahead = max(samples[1:3]) - samples[3] > .012
                    if graph.get("wave_crest_control") and rear_drop < -.009 and falling_ahead:
                        self.surface = "up"
                        self.near_grade = max(4.5, math.degrees(math.atan2(-rear_drop, .16)))
                        terrain_speed = min(terrain_speed, .043)
            if graph.get("wave_toe_control") and math.dist(pos, self.goal) < graph.get("toe_range_m", math.inf):
                heights = [ground_height(*(pos + direction * s), sensor_z) for s in (-.13, .18, .38, .52)]
                if None not in heights and ground[0] is not None:
                    leaving_down = (heights[0] - ground[0] > .004 and ground[0] - heights[1] > .006
                                    and abs(heights[2] - heights[3]) < .003
                                    and ground[0] - heights[2] > .013)
                    if leaving_down:
                        if t >= self.toe_until:
                            self.event("wave_toe_pace", t, pose, sensed_drop_m=ground[0] - heights[2])
                        self.toe_until = t + .68
                    if t < self.toe_until and self.surface != "up":
                        terrain_speed = min(terrain_speed, .034)
                        self.surface = "down"
                        self.near_grade = min(self.near_grade, -4.5)
            if graph.get("rough_preview") and hits is not None and self.surface == "flat":
                if graph.get("bypass_depressions") and self.bypass_depression(a, b, pose, t, direction, sensor_z):
                    return ev.brake()
                heights = [ground_height(*(pos + direction * step), sensor_z) for step in (0., .09, .17, .26, .37)]
                if None not in heights and max(heights) - min(heights) >= .004:
                    if t >= self.rough_until:
                        self.event("rough_surface_ahead", t, pose, relative_heights_m=[z - heights[0] for z in heights])
                    self.rough_until = t + .34
            if t < self.rough_until:
                terrain_speed = min(terrain_speed, .072)
            if reverse and a.endswith("_cross") and b.endswith("_cross"):
                terrain_speed = min(terrain_speed, .057)
            connection = edge_id(a, b)
            self.required_rough_current = connection in self.required_rough_edges
            terminal_rate = graph.get("terminal_climb_cadence")
            plateau_climb = False
            if terminal_rate is not None and connection in pace_uphill_edges:
                plateau_climb = self.surface == "up" and self.near_grade > 4.4
                if t < self.plateau_support_until and ground[0] is not None:
                    trailing_height = ground_height(*(pos - direction * .16), sensor_z)
                    if trailing_height is not None and ground[0] - trailing_height > .009:
                        plateau_climb = True
                        self.surface = "up"
                        self.near_grade = max(self.near_grade, 4.5)
                if plateau_climb:
                    self.plateau_support_until = t + .40
            if plateau_climb:
                terrain_speed = min(terrain_speed, graph.get("plateau_climb_speed", .067))
            if graph.get("plateau_descent_plan") and connection in pace_uphill_edges and not plateau_climb:
                dropping = self.surface == "down"
                if t < self.plateau_descent_until and ground[0] is not None:
                    trailing_height = ground_height(*(pos - direction * .16), sensor_z)
                    dropping |= trailing_height is not None and trailing_height - ground[0] > .003
                if dropping:
                    self.plateau_descent_until = t + .38
                if t < self.plateau_descent_until:
                    self.plateau_descent_active = True
                    self.surface = "down"
                    terrain_speed = min(terrain_speed, .042)
            pit_speed = graph.get("terminal_depression_plan_speed")
            if pit_speed is not None and self.required_rough_current and connection in pace_uphill_edges:
                samples = [ground_height(*(pos + direction * k), sensor_z) for k in (-.20, 0., .12, .24)]
                if None not in samples and max(samples) - min(samples) > .006:
                    if t >= self.depression_plan_until:
                        self.event("terminal_depression_plan", t, pose, speed_m_s=pit_speed)
                    self.depression_plan_until = t + .85
                if extra_runout or t < self.depression_plan_until:
                    self.depression_plan_active = True
                    terrain_speed = min(terrain_speed, pit_speed)
            depression_height = self.committed_rough_edges.get(connection)
            shallow_transfer = (graph.get("shallow_exit_cadence") and depression_height is not None
                                and ground[0] is not None)
            if shallow_transfer:
                terrain_speed = min(terrain_speed, .042)
                if not self.depression_exit_cadence and depression_height - ground[0] >= .007:
                    self.depression_exit_cadence = True
                    self.event("shallow_depression_step_up_cadence", t, pose,
                               drop_below_approach_m=float(depression_height - ground[0]), cadence=1.39)
            if (clear_flat_speed is not None and terrain_speed == .105 and self.surface == "flat"
                    and self.clear_flat(a, b, pos, yaw, direction, sensor_z, ground[0], hits, t)):
                terrain_speed = clear_flat_speed
            speed = min(terrain_speed, .037 + .13 * float(np.linalg.norm(pos - self.goal)))
            if (graph.get("merge_slow") and b.startswith("J") and a.endswith("_exit")
                    and getattr(self, "early_sheet_confirmed", False) and len(self.path) >= 3
                    and np.dot(nodes[b] - nodes[a], nodes[self.path[2]] - nodes[b])
                    < .5 * np.linalg.norm(nodes[b] - nodes[a]) * np.linalg.norm(nodes[self.path[2]] - nodes[b])
                    and abs(pos[1]) > graph.get("merge_lateral_m", .15)):
                # Conditional merge correction: only on a rejoin connector, only after the second
                # wall is confirmed this trial, and only while the lateral error is still large.
                speed = min(speed, graph.get("merge_speed_m_s", .055))
            command = self.steer(yaw, math.atan2(aim[1], aim[0]), speed, 1.05)
            if graph.get("valley_slip_recover") and command.vx > .03 and self.surface == "down":
                # Out-of-valley slip recovery (deployable signals only): in a wave valley with a
                # forward command, a rapid nose-down pitch rate signals the body pitching forward
                # while the feet lose traction. Brake briefly to regain footing.
                gyro = ev.A.sensor("gyro")
                pitch_rate = math.degrees(gyro[1])
                if pitch_rate < -30.:
                    self.slip_recover_until = t + graph.get("slip_recover_s", .30)
                    self.event("valley_slip_recover", t, pose, pitch_rate_deg=round(pitch_rate, 1),
                               cmd_vx=round(command.vx, 3))
                if t < self.slip_recover_until:
                    command = ev.brake()
            rough_cadence = graph.get("rough_cadence")
            if rough_cadence is not None and t < self.rough_until and command.vx > .03:
                self.phase_rate = rough_cadence
            uphill_cadence = graph.get("uphill_cadence")
            if uphill_cadence is not None and self.surface == "up" and command.vx > .027:
                imu = ev.A.data.site_xmat[ev.A.imu].reshape(3, 3)
                pitch = math.degrees(math.atan2(-imu[2, 0], imu[2, 2]))
                if pitch < 20. and self.near_grade > 5.2:
                    if t >= self.climb_cadence_until:
                        self.event("climb_cadence_assist", t, pose, pitch_deg=pitch, cadence=uphill_cadence)
                    self.climb_cadence_until = t + .40
                if t < self.climb_cadence_until:
                    self.phase_rate = uphill_cadence
            if shallow_transfer and command.vx > .027:
                self.phase_rate = 1.39 if self.depression_exit_cadence else .83
            if plateau_climb and command.vx > .027:
                self.terminal_climb_active = True
                self.phase_rate = terminal_rate
            return command

    return Pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classroom", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", choices=("clear", "blocked_C", "blocked_CB", "blocked_CBA"),
                        default=["clear", "blocked_C", "blocked_CB"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[131101, 131107])
    parser.add_argument("--retreat", choices=("turn", "reverse"), default="turn")
    parser.add_argument("--ground-only-rays", action="store_true")
    args = parser.parse_args()
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom.resolve())
    import evaluate as ev

    args.out.mkdir()
    reset = ev.A.reset
    rows = []
    for scene in args.scenes:
        blocked = () if scene == "clear" else tuple(scene.split("_")[1])
        layout, graph = setup(blocked, retreat_mode=args.retreat)
        if args.ground_only_rays:
            layout["ground_only_rays"] = True
        model = assemble(layout, ev.build_world)
        (args.out / f"{scene}_layout.json").write_text(json.dumps(layout, indent=2) + "\n")

        def initialize(x, y, yaw, **kwargs):
            reset(x, y, yaw, **kwargs)
            ev.A.walls.update(model.geom(g["name"]).id for g in layout["fixtures"])

        for seed in args.seeds:
            with (patch.object(ev, "build_world", return_value=model),
                  patch.object(ev.A, "reset", initialize)):
                row, trace = ev.run_case(layout, seed, "auto", record=True,
                                         navigator_type=make_pilot(graph, 380.), measure_gait=True)
            observed = [e["lane"] for e in row["events"] if e["event"] == "blocked_connector"]
            returns = [e["node"] for e in row["events"] if e["event"] == "returned_to_local_junction"]
            row.update(scene=scene, retreat_mode=args.retreat, sensed_blocked=observed, local_returns=returns,
                       passed=bool(row["goal_reached"] and not row["fell"] and not row["collision"]
                                   and set(observed) == set(blocked) and len(returns) == len(observed)))
            path = args.out / f"{scene}_{seed}.npz"
            np.savez_compressed(path, **trace)
            row.update(trace=path.name, trace_sha256=ev.sha(path))
            rows.append(row)
            with (args.out / "trials.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: row[k] for k in ("scene", "seed", "passed", "seconds", "sensed_blocked",
                                                   "local_returns", "fell", "collision")}), flush=True)
    report = dict(scope="DP6 branch-only native physical probes", trials=len(rows),
                  passed=sum(row["passed"] for row in rows), actor_sha256=ev.sha(ev.BASE),
                  phases={scene: sum(row["scene"] == scene and row["passed"] for row in rows)
                          for scene in args.scenes})
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
