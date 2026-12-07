"""Evaluate bounded route-cost updates from confirmed observations during one trip."""

import argparse
from collections import defaultdict
from heapq import heappop, heappush
import math
import re
import sys
from unittest.mock import patch

import run_transition
import run_valley_reentry


CONNECTOR = re.compile(r"(?P<family>[A-Z]+)\d+_cross\Z")


def family(edge):
    a, b = sorted(edge)
    lane = CONNECTOR.fullmatch(a)
    return lane["family"] if lane and b == a.removesuffix("_cross") + "_exit" else None


class TripEvidence:
    def __init__(self):
        self.observed = defaultdict(dict)

    def mark(self, edge, blocked):
        key = family(edge)
        if key is None:
            return False
        edge = tuple(sorted(edge))
        old = self.penalty(key)
        recent = self.observed[key]
        recent.pop(edge, None)
        recent[edge] = blocked
        if len(recent) > 4:
            del recent[next(iter(recent))]
        return old != self.penalty(key)

    def penalty(self, key):
        observations = self.observed.get(key, {})
        blocked = sum(observations.values())
        passed = len(observations) - blocked
        return min(42., 18. * max(0, blocked - passed)) if blocked >= 2 else 0.

    def price(self, a, b, seconds):
        key = family((a, b))
        seen = self.observed.get(key, {}).get(tuple(sorted((a, b))))
        return seconds + self.penalty(key) if key and seen is None else seconds


def shallow_with_steep_retreat(ahead, rearward):
    if None in ahead or None in rearward:
        return None
    depth = ahead[0] - min(ahead)
    if not (.008 < depth < .017 and abs(ahead[1] - ahead[0]) < .003
            and abs(ahead[-1] - ahead[0]) < .003):
        return None
    rise = max(b - a for a, b in zip(rearward, rearward[1:]))
    grade = math.degrees(math.atan2(rise, .16))
    if grade < 7.:
        return None
    return float(depth), grade


def visible_shallow_preview(ev, position, direction, ground_z):
    """Measure depressions from first-hit rays on the same side of occluders as the duck."""
    import numpy as np

    origin = ev.A.data.site_xpos[ev.A.imu].copy()
    if origin[2] - ground_z < .12:
        return None
    mask = np.array([0, 0, 0, 1, 1, 0], dtype=np.uint8)
    geom = np.empty(1, dtype=np.int32)
    hits = []
    for reach in np.linspace(.32, 1.28, 25):
        aim = np.r_[position + reach * direction, ground_z]
        vector = aim - origin
        vector /= np.linalg.norm(vector)
        distance = ev.mujoco.mj_ray(ev.A.model, ev.A.data, origin, vector, mask, True, -1, geom)
        if distance < 0. or ev.A.model.geom_group[geom[0]] != 3:
            continue
        hit = origin + distance * vector
        forward = float((hit[:2] - position) @ direction)
        if .25 <= forward <= 1.35:
            hits.append((forward, float(hit[2] - ground_z)))
    ordered = sorted(hits)
    for i, (forward, height) in enumerate(ordered):
        if not -.023 < height < -.008:
            continue
        if (any(abs(z) < .003 and x < forward - .06 for x, z in ordered[:i])
                and any(abs(z) < .003 and x > forward + .045 for x, z in ordered[i + 1:])
                and all(-.024 < z < .004 for _, z in ordered)):
            return -height, forward
    return None


def plan_via_connector(graph, start, closed, required):
    if tuple(sorted(required)) in closed:
        return [], math.inf
    neighbors = {node: [] for node in graph["nodes"]}
    for edge in graph["edges"]:
        a, b, seconds = edge["a"], edge["b"], edge["seconds"]
        if tuple(sorted((a, b))) in closed:
            continue
        neighbors[a].append((b, seconds))
        neighbors[b].append((a, seconds))
    previous = {(start, False): 0.}
    queue = [(0., start, False, [start])]
    while queue:
        cost, a, visited, path = heappop(queue)
        if cost > previous[(a, visited)]:
            continue
        if a == "finish" and visited:
            return path, cost
        for b, duration in neighbors[a]:
            traversed = visited or (a, b) == required
            total = cost + duration
            if total < previous.get((b, traversed), math.inf):
                previous[b, traversed] = total
                heappush(queue, (total, b, traversed, [*path, b]))
    return [], math.inf


def add_trip_policy(module, reconsider_shallow, activate_after=None, avoid_steep_retreat=None,
                    mandatory_after=None, shallow_preview=None, compare_shallow_cost=False,
                    guard_optional_pits=False, record_roll_retreat=False):
    original = module.make_pilot

    def factory(graph, limit):
        Base = original(graph, limit)

        class TripPilot(Base):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.trip_evidence = TripEvidence()
                self.reprice_at_next_junction = False
                self.sensed_shallow = {}
                self.shallow_route_commitments = set()
                self.prior_armed = activate_after is None
                self.inspection_active = False
                self.inspection_complete = False
                self.preview_time = None

            def event(self, name, t, pose, **details):
                super().event(name, t, pose, **details)
                if name == "blocked_connector" and details["scans"] >= 2:
                    self.trip_evidence.mark(details["edge"], blocked=True)
                if name == "depression_connector_bypassed" and .008 < details["sensed_depth_m"] < .023:
                    self.sensed_shallow[tuple(sorted(details["edge"]))] = details["sensed_depth_m"]

            def ranked_path(self, here):
                excluded = self.closed | self.rough_edges
                requires_inspection = self.inspection_active and not self.inspection_complete
                if not self.prior_armed and not requires_inspection:
                    return module.plan(graph, here, excluded)
                edges = [dict(e, seconds=self.trip_evidence.price(e["a"], e["b"], e["seconds"])) for e in graph["edges"]]

                def solve(blocked):
                    weighted = dict(graph, edges=edges)
                    if requires_inspection:
                        return plan_via_connector(weighted, here, blocked, mandatory_after[1:])
                    return module.plan(weighted, here, blocked)

                path, cost = solve(excluded)
                retry = self.rough_edges & self.sensed_shallow.keys()
                if not path and reconsider_shallow and retry:
                    for e in edges:
                        if tuple(sorted((e["a"], e["b"]))) in retry:
                            e["seconds"] += 25.
                    path, cost = solve(self.closed | (self.rough_edges - retry))
                return path, cost

            def choose(self, here, pose, t):
                self.path, cost = self.ranked_path(here)
                self.phase = "explore" if self.path else "hold"
                self.reprice_at_next_junction = False
                for a, b in zip(self.path, self.path[1:]):
                    edge = tuple(sorted((a, b)))
                    if edge in self.rough_edges and edge in self.sensed_shallow:
                        self.rough_edges.remove(edge)
                        self.required_rough_edges.add(edge)
                        self.shallow_route_commitments.add(edge)
                        self.event("retry_sensed_shallow_only_route", t, pose, edge=list(edge),
                                   sensed_depth_m=self.sensed_shallow[edge])
                penalties = {key: self.trip_evidence.penalty(key) for key in self.trip_evidence.observed} if self.prior_armed else {}
                self.event("planned", t, pose, from_node=here, remaining=list(self.path),
                           expected_seconds=cost if self.path else None,
                           trip_lane_penalties={key: value for key, value in penalties.items() if value > 0.})

            def bypass_depression(self, a, b, pose, t, direction, sensor_z):
                edge = tuple(sorted((a, b)))
                if (compare_shallow_cost and self.prior_armed and a.endswith("_cross")
                        and family(edge) and edge not in self.closed
                        and edge not in self.required_rough_edges
                        and edge not in self.committed_rough_edges):
                    decision = self.decide_loaded_shallow_route(a, b, edge, pose, t, direction, sensor_z)
                    if decision is not None:
                        return decision
                if (a, b) == avoid_steep_retreat and edge not in self.closed:
                    from heading_nav import ground_height
                    import numpy as np

                    position = np.asarray(pose[:2])
                    ahead = [ground_height(*(position + direction * s), sensor_z)
                             for s in (0., .12, .24, .36, .48, .60, .72)]
                    behind = [ground_height(*(position - direction * s), sensor_z)
                              for s in (.48, .64, .80, .96)]
                    reading = shallow_with_steep_retreat(ahead, behind)
                    if reading is not None:
                        if edge not in self.required_rough_edges:
                            self.required_rough_edges.add(edge)
                            self.event("shallow_crossing_selected_over_steep_retreat", t, pose, edge=list(edge),
                                       sensed_depth_m=reading[0], retreat_grade_deg=reading[1])
                        return False
                if edge in self.shallow_route_commitments:
                    return False
                if (a, b) == shallow_preview and self.preview_depression(a, b, edge, pose, t, direction, sensor_z):
                    return True
                return super().bypass_depression(a, b, pose, t, direction, sensor_z)

            def decide_loaded_shallow_route(self, a, b, edge, pose, t, direction, sensor_z):
                from heading_nav import ground_height
                import numpy as np

                origin = np.asarray(pose[:2])
                ahead = [ground_height(*(origin + direction * step), sensor_z)
                         for step in (0., .12, .24, .36, .48, .60, .72)]
                if None in ahead:
                    return None
                depth = ahead[0] - min(ahead)
                lateral_offset = abs(float((origin - graph["nodes"][a]) @ [-direction[1], direction[0]]))
                if (not .008 < depth <= .017 or abs(ahead[1]-ahead[0]) >= .003
                        or abs(ahead[-1]-ahead[0]) >= .003 or lateral_offset > .12):
                    return None
                excluded = self.closed | self.rough_edges
                weighted = dict(graph, edges=[
                    dict(e, seconds=self.trip_evidence.price(e["a"], e["b"], e["seconds"])) for e in graph["edges"]
                ])
                continued_path, continued = module.plan(weighted, b, excluded | {edge})
                alternative, alternate = module.plan(weighted, a, excluded | {edge})
                if not continued_path or not alternative:
                    return None
                to_exit = float((graph["nodes"][b] - origin) @ direction)
                to_junction = float((origin - graph["nodes"][a]) @ direction)
                forward_eta = continued + max(0., to_exit) / .042
                retreat_eta = alternate + max(0., to_junction) / .043
                if forward_eta + 8. >= retreat_eta:
                    return None
                if guard_optional_pits:
                    import evaluate as ev

                    rotation = ev.A.data.site_xmat[ev.A.imu].reshape(3, 3)
                    roll = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
                    alternate_connector = next((family(pair) for pair in zip(alternative, alternative[1:])
                                                if family(pair)), None)
                    credible_detour = (alternate_connector is not None
                                       and self.trip_evidence.penalty(alternate_connector) < 18.)
                    if abs(roll) > 9. and credible_detour:
                        self.rough_edges.add(edge)
                        self.sensed_shallow[edge] = depth
                        self.start_retreat(a, b)
                        event = ("depression_connector_bypassed" if record_roll_retreat
                                 else "shallow_crossing_deferred_for_roll")
                        self.event(event, t, pose, edge=list(edge), sensed_depth_m=float(depth),
                                   roll_deg=roll, alternative=alternative, reason="roll_limit")
                        return True
                self.required_rough_edges.add(edge)
                self.shallow_route_commitments.add(edge)
                self.event("shallow_crossing_preferred", t, pose, edge=list(edge), sensed_depth_m=float(depth),
                           continuing_eta_s=forward_eta, retreat_eta_s=retreat_eta,
                           alternative=alternative)
                return False

            def preview_depression(self, a, b, edge, pose, t, direction, sensor_z):
                import evaluate as ev
                from heading_nav import ground_height
                import numpy as np

                if (edge in self.required_rough_edges or edge in self.committed_rough_edges
                        or abs(ev.wrap(pose[2] - math.atan2(direction[1], direction[0]))) > .25):
                    return False
                pos = np.asarray(pose[:2])
                ground = ground_height(*pos, sensor_z)
                if ground is None:
                    return False
                reading = visible_shallow_preview(ev, pos, direction, ground)
                previous, self.preview_time = self.preview_time, t if reading is not None else None
                if reading is None or previous is None or not .04 <= t - previous <= .15:
                    return False
                self.rough_edges.add(edge)
                alternative, _ = self.ranked_path(a)
                if not alternative or any(tuple(sorted(pair)) == edge for pair in zip(alternative, alternative[1:])):
                    self.rough_edges.remove(edge)
                    return False
                self.start_retreat(a, b)
                depth, distance = reading
                self.event("depression_connector_bypassed", t, pose, edge=list(edge), alternative=list(alternative),
                           sensed_depth_m=depth, preview_distance_m=distance, preview="first_hit_rays")
                return True

            def command(self, pose, t, hits=None):
                previous_edge = tuple(self.path[:2])
                cmd = super().command(pose, t, hits)
                if len(previous_edge) != 2 or len(self.path) < 2 or self.return_to is not None:
                    return cmd
                a, b = previous_edge
                if self.path[0] != b or self.phase != "explore":
                    return cmd
                if family((a, b)) and math.dist(pose[:2], graph["nodes"][b]) <= .21:
                    changed = self.trip_evidence.mark((a, b), blocked=False)
                    if changed and self.prior_armed:
                        self.reprice_at_next_junction = True
                    self.event("trip_connector_traversed", t, pose, edge=[a, b], family=family((a, b)))
                    if not self.prior_armed and (a, b) == activate_after:
                        self.prior_armed = True
                        self.reprice_at_next_junction = True
                        self.event("observed_route_cost_armed", t, pose, edge=[a, b])
                    if self.inspection_active and (a, b) == mandatory_after[1:]:
                        self.inspection_complete = True
                        self.event("assigned_connector_traversed", t, pose, edge=[a, b])
                just_armed = (mandatory_after is not None and not self.inspection_active
                              and b == mandatory_after[0] and math.dist(pose[:2], graph["nodes"][b]) <= .18)
                if just_armed:
                    self.inspection_active = True
                    self.reprice_at_next_junction = True
                    self.event("assigned_connector_required", t, pose, edge=list(mandatory_after[1:]))
                if self.reprice_at_next_junction and b.startswith("J") and math.dist(pose[:2], graph["nodes"][b]) <= .18:
                    self.reprice_at_next_junction = False
                    proposal, _ = self.ranked_path(b)
                    if (proposal or just_armed) and proposal != self.path:
                        self.choose(b, pose, t)
                return cmd

        return TripPilot

    module.make_pilot = factory
    return module


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--route-prior", action="store_true")
    parser.add_argument("--reconsider-shallow", action="store_true")
    parser.add_argument("--activate-after", nargs=2)
    parser.add_argument("--avoid-steep-retreat", nargs=2)
    parser.add_argument("--require-connector-after", nargs=3)
    parser.add_argument("--shallow-preview", nargs=2)
    parser.add_argument("--center-clear", action="store_true")
    args, remaining = parser.parse_known_args()
    if (args.activate_after or args.reconsider_shallow or args.avoid_steep_retreat
            or args.require_connector_after or args.shallow_preview) and not args.route_prior:
        parser.error("Activation and shallow fallback require --route-prior")
    activation = tuple(args.activate_after) if args.activate_after else None
    retreat_edge = tuple(args.avoid_steep_retreat) if args.avoid_steep_retreat else None
    required = tuple(args.require_connector_after) if args.require_connector_after else None
    preview = tuple(args.shallow_preview) if args.shallow_preview else None
    import miniduck_precision_wave as precision

    old_module = precision.load_module
    old_read = run_transition.read

    def load_module(path):
        module = old_module(path)
        if args.route_prior and path.name == "steel_will_dp6.py":
            add_trip_policy(module, args.reconsider_shallow, activation, retreat_edge, required, preview)
        return module

    def read(path):
        data = old_read(path)
        if args.center_clear and path.parts[-3:] == ("level_10_choice_v3_native_swapped_sides_20261130", "b_closed", "layout.json"):
            data["walls"] = [wall for wall in data["walls"] if not wall["name"].startswith("late_wall_C")]
        return data

    with (patch.object(sys, "argv", [sys.argv[0], *remaining]), patch.object(precision, "load_module", load_module),
          patch.object(run_transition, "read", read)):
        run_valley_reentry.main()


if __name__ == "__main__":
    main()
