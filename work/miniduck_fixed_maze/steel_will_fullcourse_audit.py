"""Held-out, post-rollout scoring of the changed Steel Will map. No pilot inputs."""

import re


def course_requirements(layout, graph):
    nodes = graph["nodes"]
    edges = {tuple(sorted((e["a"], e["b"]))) for e in graph["edges"]}
    barriers = set()
    for wall in layout["walls"]:
        if not wall["name"].startswith("late_wall_"):
            continue
        match = re.fullmatch(r"late_wall_([ABC]\d+)", wall["name"])
        if match is None:
            raise ValueError(f"Unrecognized connector wall {wall['name']}")
        lane = match.group(1)
        edge = (lane + "_cross", lane + "_exit")
        a, b = (nodes[n] for n in edge)
        wx0, wx1 = wall["x_bounds"]
        wy0, wy1 = wall["y_bounds"]
        if not (edge in edges and a[0] < wx0 < wx1 < b[0] and wy0 < a[1] < wy1 and a[1] == b[1]):
            raise ValueError(f"Wall geometry does not block its graph connector: {wall['name']}")
        if edge in barriers:
            raise ValueError(f"Duplicate connector wall: {wall['name']}")
        barriers.add(edge)
    targets = []
    optional = set(layout["optional_grade_zones"])
    for profile in layout["terrain"]["profiles"]:
        zone = profile["zone"]
        if zone in optional:
            continue
        x = profile["x"]
        targets.append(dict(zone=zone, y=profile["y"],
                            x_bounds=[x + profile["points"][0], x + profile["points"][-1]]))
    return barriers, targets


def summarize_navigation(layout, barriers, prior_walls, row, path):
    """Keep original strict verdict intact; an unobserved prior never verifies a wall."""
    observed = {tuple(sorted(event["edge"])) for event in row["events"]
                if event["event"] == "blocked_connector" and event.get("scans", 0) >= 2}
    expected_segments = {f"{p['zone']}:{j}:{'up' if b > a else 'down'}"
                         for p in layout["terrain"]["profiles"] if p["zone"] not in layout["optional_grade_zones"]
                         for j, (a, b) in enumerate(zip(p["elevations"], p["elevations"][1:]))
                         if abs(b - a) >= .001}
    expected_pits = {p["name"] for p in layout["terrain"]["pits"] if p.get("mandatory")}
    slopes, pits = row["incline_segment_support_ticks"], row["mandatory_depression_support_ticks"]
    touched_slopes = {k for k in expected_segments if slopes.get(k, 0) >= 10}
    touched_pits = {k for k in expected_pits if pits.get(k, 0) >= 10}
    crossed_finish = bool((path[:, 1] > layout["finish_line_x"]).any())
    obstacle_events = row["verified_blocked_edges"]
    decisions_consistent = (not (observed - barriers)
                            and len(row["local_retreats"]) == len(obstacle_events) + len(row["verified_depression_replans"])
                            and {tuple(sorted(e)) for e in obstacle_events} == observed)
    completed = (row["goal_reached"] and not row["fell"] and not row["collision"] and crossed_finish
                 and row["strict_settle_s"] >= 3. and decisions_consistent
                 and touched_slopes == expected_segments and touched_pits == expected_pits)
    return dict(original_strict_navigation=row["strict_navigation"],
                original_strict_run_passed=row["strict_run_passed"],
                memory_assisted_route_completed=bool(completed), crossed_finish=crossed_finish,
                required_slopes=sorted(expected_segments), supported_slopes=sorted(touched_slopes),
                required_pits=sorted(expected_pits), supported_pits=sorted(touched_pits),
                obstacle_events_consistent=decisions_consistent,
                actual_walls=sorted(barriers), reobserved_or_newly_detected=sorted(observed & barriers),
                unobserved_prior_walls_on_layout=sorted((prior_walls & barriers) - observed),
                unobserved_without_prior=sorted(barriers - prior_walls - observed),
                stale_prior_walls_on_open_edges=sorted(prior_walls - barriers),
                false_detections=sorted(observed - barriers),
                wall_coverage_this_run=[len(observed & barriers), len(barriers)],
                prior_evidence_scope="network history only; unobserved priors receive no detection credit")
