"""Native MuJoCo course and controller calibration for the Steel Will map."""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
from unittest.mock import patch
import zipfile

import numpy as np


ROWS = ((-28., -16., 1, (8, 10, 13, 12, 10)),
        (25., -8., -1, (8, 4, 15)),
        (-2., 0., 1, (6, 12, 8)),
        (24., 8., -1, (10, 8)),
        (6., 16., 1, (10, 6)))
PROFILE = {
    "baseline": (.105, .055, .041, .069),
    "guarded": (.105, .050, .034, .055),
    "adaptive": (.120, .054, .036, .062),
    "balance": (.105, .044, .037, .059),
    "hip_plus": (.105, .050, .034, .055),
    "hip_minus": (.105, .050, .034, .055),
    "gravity_plus": (.105, .055, .041, .069),
    "gravity_minus": (.105, .055, .041, .069),
    "high_motion": (.105, .080, .048, .069),
    "low_motion": (.105, .031, .026, .059),
    "grade_lane": (.122, .065, .030, .060),
    "descent_lane": (.105, .055, .030, .069),
    "descent_damped": (.105, .055, .030, .069),
    "descent_rescue": (.105, .055, .030, .069),
    "crest_rescue": (.105, .055, .030, .069),
    "terrain_dual": (.105, .055, .030, .069),
    "terrain_prestance": (.105, .055, .030, .069),
    "entry_rescue": (.105, .055, .041, .069),
    "entry_sequence": (.105, .055, .041, .069),
    "entry_support": (.105, .055, .041, .069),
    "entry_support_sequence": (.105, .055, .041, .069),
    "entry_launch": (.122, .035, .041, .069),
    "entry_transfer": (.105, .035, .041, .069),
    "entry_transfer_fast": (.102, .055, .041, .069),
    "cadence_slow": (.105, .055, .041, .069),
    "cadence_fast": (.105, .055, .041, .069),
}
PACING = (.062, .121, .062, .134, .067)


@dataclass(frozen=True)
class Zone:
    index: int
    x: float
    y: float
    direction: int
    length: float

    def point(self, along, lateral=0.):
        return (self.x + self.direction * along, self.y + lateral)


def zones():
    result = {}
    for x, y, direction, lengths in ROWS:
        for length in lengths:
            index = len(result) + 1
            result[index] = Zone(index, x, y, direction, length)
            x += direction * length
    return result


def source_spec(archive):
    with zipfile.ZipFile(archive) as source:
        contents = source.read("robot-training-map-spec.md").decode("utf-8-sig")
    catalog = {}
    for match in re.finditer(r"^### DP(\d+): (.*?) 🔸 (\d+) 选项\s*\n([\s\S]*?)(?=^### |\Z)",
                             contents, flags=re.MULTILINE):
        number, title, expected, table = match.groups()
        choices = {l[0]: [v.strip() for v in l[1].strip().strip("|").split("|")]
                   for l in re.findall(r"^\| \*\*([A-E])\*\* \|([^\n]+)", table, re.MULTILINE)}
        if len(choices) != int(expected):
            raise ValueError(f"DP{number} option table count mismatch")
        catalog[f"DP{number}"] = {"title": title, "choices": choices}
    if len(catalog) != 15 or sum(len(d["choices"]) for d in catalog.values()) != 69:
        raise ValueError("Missing decision points from the supplied specification")
    return {"sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "decisions": catalog}


def make_layout(pace_grade=5., final_option="C", toe_blend_m=0.):
    z = zones()
    walls = []
    fixtures = []
    terrain = {"x_bounds": [-30., 30.], "y_bounds": [-20., 20.], "profiles": [], "pits": []}

    def wall(name, x, y):
        walls.append({"name": name, "x_bounds": sorted(x), "y_bounds": sorted(y)})

    def fixture(name, zone, along, side, size, kind="box", color=None):
        x, y = z[zone].point(along, side)
        fixtures.append(dict(name=name, x=x, y=y, size=size, kind=kind,
                             rgba=color or [.74, .33, .19, 1.]))

    def land(zone, points, elevations, width):
        terrain["profiles"].append(dict(zone=zone, x=z[zone].x, y=z[zone].y,
                                        direction=z[zone].direction, width=width,
                                        points=points, elevations=elevations))

    def pit(zone, along, length, lateral, width, name):
        x, y = z[zone].point(along, lateral)
        terrain["pits"].append(dict(name=name, zone=zone, x=x, y=y, length=length,
                                    width=width, depth=.15))

    wall("wall_left", [-30., 30.], [-20., -19.9])
    wall("wall_right", [-30., 30.], [19.9, 20.])
    wall("wall_west", [-30., -29.9], [-20., 20.])
    wall("wall_east", [29.9, 30.], [-20., 20.])
    for k, (left, right, center) in enumerate(((-29., 23., -12.), (0., 26., -4.),
                                               (-4., 22., 4.), (8., 26., 12.)), 1):
        wall(f"row_divider_{k}", [left, right], [center - .06, center + .06])

    high = 10 * math.tan(math.radians(pace_grade))
    drop_length = min(10.0, 8.0 + 2.0 * (pace_grade > 8.))
    # Position the start of the descent so all listed ascent variants exit at
    # the same boundary. The steepest descending centerline remains at 10°.
    land(2, [0., 10., 23. - drop_length, 23.], [0., high, high, 0.], 3.)
    hill = 6 * math.tan(math.radians(6.))
    land(10, [0., 6., 12.], [0., hill, 0.], 3.)
    grades = {"A": (6.,), "B": (8.,), "C": (10.,), "D": (3., 7., 5., 10.)}[final_option]
    climb = np.linspace(0., 10., len(grades) + 1)
    elevations = [0., *np.cumsum(np.tan(np.radians(grades)) * np.diff(climb)).tolist()]
    if toe_blend_m:
        width = toe_blend_m
        grade = math.tan(math.radians(grades[0]))
        blend = np.linspace(0., width, 21)
        # A fillet changes only the toe. The rest of the ramp has the
        # original slope angle, and the original geometry remains the default.
        climb = np.concatenate((blend, climb[1:]))
        elevations = [*(grade * blend ** 2 / (2 * width)).tolist(),
                      *(value - grade * width * .5 for value in elevations[1:])]
    land(14, [*climb.tolist(), 18., 19.], [*elevations, elevations[-1], 0.], 3.)
    if final_option == "B":
        for i in range(2):
            fixture(f"final_hill_obstacle_{i}", 14, 2.5 + 4.5 * i, (-1) ** i * .61, [.16, .18, .11])
    for i in range(12):
        fixture(f"forest_column_{i:02}", 4, .55 + (i // 3) * 3.0 + (i % 3) * .58,
                (-2.12, 0.72, 2.05)[i % 3], [.15, .25], "cylinder")
    for i in range(4):
        fixture(f"forest_wall_{i:02}", 4, 1.35 + 3 * i, (-.47, .47, -.47, .47)[i],
                [.15, .50, .15])
    for i in range(6):
        fixture(f"forest_box_{i:02}", 4, 1.8 + i * 1.65, (-1.60, 1.45)[i % 2],
                [.25, .25, .25])
    for i, width in enumerate((.4, .6, .8)):
        pit(5, 1.9 + 2.9 * i, width, 0., 4., f"Z05_full_{i + 1}")
    for i in range(4):
        pit(5, 3.0 + i * 1.86, .5, (-1.) ** i, 2., f"Z05_half_{i + 1}")
    for i in range(3):
        fixture(f"maze_partition_{i}", 6, 1.75 + 2.1 * i, (-1.) ** i * 1.25, [.06, .95, .24])
        fixture(f"maze_dead_end_{i}", 6, 2.28 + 2.1 * i, (-1.) ** i * 2.17, [.55, .06, .24])
    for i in range(4):
        fixture(f"lateral_baffle_{i}", 9, .9 + 1.38 * i, (-1.) ** i * 1.2, [.15, .50, .15])
    for i in range(3):
        fixture(f"hill_obstacle_{i}", 10, 1.2 + 1.5 * i, (-1.) ** i * .82, [.10, .12, .08])
    for i in range(2):
        pit(10, 7.8 + 2.4 * i, .45, (-1.) ** i * .77, 1.5, f"Z10_half_{i + 1}")
    for i in range(6):
        pit(11, .8 + i * 1.24, .6, (-1.) ** i * .75, 1.5, f"Z11_half_{i + 1}")
    land(12, [5., 6., 7.], [0., math.tan(math.radians(3.)), 0.], 3.)
    for i in range(4):
        fixture(f"mixed_obstacle_{i}", 12, 1.0 + i * 2.25, (-1.) ** i * .95, [.20, .22, .16])
    for i in range(2):
        pit(12, 2.2 + i * 5.5, .50, (-1.) ** i * .75, 1.5, f"Z12_half_{i + 1}")
    finish = z[15].point(5.6)
    return dict(terrain=terrain, walls=walls, fixtures=fixtures, goal_xy=finish, goal_radius=.05,
                wall_height=.50, start_xy_yaw=[*z[1].point(.20), 0.],
                finish_yaw_deg=0., approach_grade_deg=pace_grade, dp14_option=final_option,
                dp14_grade_segments_deg=grades, dp14_toe_blend_m=toe_blend_m,
                speed_limits_m_s=[.2, .8, .2, 1., .3])


def height(terrain, x, y):
    value = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=np.float32)
    for p in terrain["profiles"]:
        along = p["direction"] * (x - p["x"])
        longitudinal = np.interp(along, p["points"], p["elevations"], left=0., right=0.)
        radius = p.get("profile_blend_m", 0.)
        toe_radius = p.get("toe_blend_m", radius)
        if radius or toe_radius:
            sides = np.r_[0., np.diff(p["elevations"]) / np.diff(p["points"]), 0.]
            for i, (center, z) in enumerate(zip(p["points"], p["elevations"])):
                blend = toe_radius if i == len(p["points"]) - 1 else radius
                if not blend:
                    continue
                m0, m1 = sides[i:i + 2]
                offset = np.clip(along - center + blend, 0., 2. * blend)
                curve = z + m0 * (offset - blend) + (m1 - m0) * offset ** 2 / (4. * blend)
                longitudinal = np.where(abs(along - center) < blend, curve, longitudinal)
        across = np.clip((p["width"] / 2 + .22 - np.abs(y - p["y"])) / .22, 0., 1.)
        value += (longitudinal * across).astype(np.float32)
    sinking = np.zeros_like(value)
    for p in terrain["pits"]:
        edge_run = p.get("edge_run_m", .023)
        long = np.clip((p["length"] / 2 - np.abs(x - p["x"])) / edge_run, 0., 1.)
        side = np.clip((p["width"] / 2 - np.abs(y - p["y"])) / .023, 0., 1.)
        np.maximum(sinking, p["depth"] * long * side, out=sinking)
    return value - sinking


def assemble(layout, builder, camera=None, spacing=.025, render_tile_m=None):
    import evaluate as ev

    def ground(spec, terrain):
        xs = np.linspace(-30., 30., round(60. / spacing) + 1)[None, :]
        ys = np.linspace(-20., 20., round(40. / spacing) + 1)[:, None]
        h = height(terrain, xs, ys)
        if layout.get("pace_planar"):
            pace = zones()[8]
            left, right = sorted((pace.x, pace.point(pace.length)[0]))
            left, right = left - 1., right + 1.
            half_width = 1.60
            deck = ((xs > left + .02) & (xs < right - .02)
                    & (np.abs(ys - pace.y) < half_width - .02))
            h[deck] -= .065
            spec.worldbody.add_geom(name="steel_deck_pace_0", type=ev.mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=[(left + right) / 2, pace.y, -.035],
                                    size=[(right - left) / 2, half_width, .035],
                                    contype=1, conaffinity=1, group=3, friction=[.78, .02, .01],
                                    rgba=[.57, .63, .58, 1.])
        if layout.get("planar_decks"):
            for p in terrain["profiles"]:
                if p["zone"] not in (2, 14):
                    continue
                mask = ((abs(ys - p["y"]) < p["width"] / 2) &
                        (p["direction"] * (xs - p["x"]) > p["points"][0] + .004) &
                        (p["direction"] * (xs - p["x"]) < p["points"][-1] - .004))
                h[mask] -= .065
                for i, (a, b, lo, hi) in enumerate(zip(p["points"][:-1], p["points"][1:],
                                                       p["elevations"][:-1], p["elevations"][1:])):
                    slope = math.atan2(hi - lo, p["direction"] * (b - a))
                    top_x = p["x"] + p["direction"] * (a + b) / 2
                    thickness = .038
                    spec.worldbody.add_geom(name=f"steel_deck_{p['zone']}_{i}",
                                            type=ev.mujoco.mjtGeom.mjGEOM_BOX,
                                            pos=[top_x + thickness * math.sin(slope), p["y"],
                                                 (lo + hi) / 2 - thickness * math.cos(slope)],
                                            size=[math.hypot(b - a, hi - lo) / 2 + .010,
                                                  p["width"] / 2, thickness],
                                            quat=[math.cos(slope / 2), 0., -math.sin(slope / 2), 0.],
                                            contype=1, conaffinity=1, group=3, friction=[.78, .02, .01],
                                            rgba=[.48, .62, .54, 1.])
        spec.geom("floor").contype = spec.geom("floor").conaffinity = 0
        spec.geom("floor").pos[2] = -.18
        if render_tile_m is None:
            lo, scale = float(h.min()), float(np.ptp(h))
            spec.add_hfield(name="steel_will_terrain", size=[30., 20., scale, .04],
                            nrow=h.shape[0], ncol=h.shape[1], userdata=((h - lo) / scale).ravel())
            spec.worldbody.add_geom(name="rough_ground", type=ev.mujoco.mjtGeom.mjGEOM_HFIELD,
                                    hfieldname="steel_will_terrain", pos=[0., 0., lo], group=3,
                                    contype=1, conaffinity=1, friction=[.78, .02, .01],
                                    rgba=[.57, .63, .58, 1.])
            return

        step = round(render_tile_m / spacing)
        for row in range(0, h.shape[0] - 1, step):
            r1 = min(row + step, h.shape[0] - 1)
            for col in range(0, h.shape[1] - 1, step):
                c1 = min(col + step, h.shape[1] - 1)
                tile = h[row:r1 + 1, col:c1 + 1]
                x0, x1 = xs[0, col], xs[0, c1]
                y0, y1 = ys[row, 0], ys[r1, 0]
                x, y = (x0 + x1) / 2., (y0 + y1) / 2.
                dx, dy = (x1 - x0) / 2., (y1 - y0) / 2.
                lo, scale = float(tile.min()), float(np.ptp(tile))
                name = f"steel_tile_{row}_{col}"
                options = dict(name=name, group=3, contype=0, conaffinity=0, rgba=[.57, .63, .58, 1.])
                if scale == 0.:
                    spec.worldbody.add_geom(type=ev.mujoco.mjtGeom.mjGEOM_BOX,
                                            pos=[x, y, lo - .02], size=[dx, dy, .02], **options)
                else:
                    spec.add_hfield(name=name, size=[dx, dy, scale, .04], nrow=tile.shape[0],
                                    ncol=tile.shape[1], userdata=((tile - lo) / scale).ravel())
                    spec.worldbody.add_geom(type=ev.mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=name,
                                            pos=[x, y, lo], **options)

    def decorate(spec, _):
        if layout.get("ground_only_rays"):
            # Group 3 is the downward terrain sensor's mask. Feet retain their
            # material and collision settings and stay visible in the renderer.
            for name in ("left_foot_bottom_tpu", "right_foot_bottom_tpu"):
                spec.geom(name).group = 2
        spec.site("single_goal").pos[2] += float(height(layout["terrain"], *layout["goal_xy"]))
        kinds = {"box": ev.mujoco.mjtGeom.mjGEOM_BOX, "cylinder": ev.mujoco.mjtGeom.mjGEOM_CYLINDER}
        for g in layout["fixtures"]:
            z = float(height(layout["terrain"], g["x"], g["y"]))
            spec.worldbody.add_geom(name=g["name"], type=kinds[g["kind"]], size=g["size"],
                                    pos=[g["x"], g["y"], z + g["size"][-1]],
                                    contype=1, conaffinity=1, group=4, rgba=g["rgba"])
        if camera:
            spec.worldbody.add_camera(name="steel_overhead", pos=camera, fovy=33.,
                                      quat=[1., 0., 0., 0.])

    with patch.object(ev, "add_rough_ground", ground):
        return builder(layout, decorate=decorate)


def zone_lanes(crest_aligned=False):
    half_pits = [(0., 0.)]
    for i in range(6):
        center = .8 + i * 1.24
        bypass = -.30 if i % 2 == 0 else .30
        half_pits.extend(((center - .45, bypass), (center + .45, bypass)))
    half_pits.append((8., 0.))
    paths = {
        4: ((0., 0.), (1.10, .29), (2.1, .30), (3.85, -.31), (5.0, -.33),
            (6.85, .31), (8.0, .33), (9.8, -.32), (11., -.30), (12., 0.)),
        5: ((0., 0.), (.65, -2.28), (9.15, -2.28), (10., 0.)),
        10: ((0., 0.), (6.45, 0.), (7.23, -.31), (8.35, -.31),
             (9.67, .31), (10.76, .31), (12., 0.)),
        11: tuple(half_pits),
        12: ((0., 0.), (1.55, -.32), (2.80, -.32), (4.75, 0.),
             (6.97, .32), (8.34, .32), (10., 0.)),
    }
    if crest_aligned:
        # Get clear of the first low-side pit before cresting. Traverse the
        # uphill-downhill change parallel to the ridge's normal.
        paths[10] = ((0., 0.), (3.6, -.03), (5.0, -.28), (5.72, -.32), (8.35, -.32),
                     (9.67, .31), (10.76, .31), (12., 0.))
    return paths


def course_points(z, crest_aligned=False):
    lanes = zone_lanes(crest_aligned)
    points = [z[1].point(.20)]
    boundaries = []
    for i, module in z.items():
        start = module.point(0.)
        if i == 14:
            # Turn on the flat apron, then approach the slope head-on.
            apron_x = start[0] - 1.10
            points.extend(((apron_x, points[-1][1]), (apron_x, start[1])))
        if i > 1 and math.dist(points[-1], start) > .01:
            points.append(start)
        points.extend(module.point(dx, dy) for dx, dy in lanes.get(i, ((0., 0.), (module.length, 0.)))[1:])
        boundaries.append(len(points) - 1)
    points[-1] = z[15].point(5.60)
    return points, boundaries


def sections(crest_aligned=False):
    z = zones()
    lanes = zone_lanes(crest_aligned)
    final_link = [z[13].point(7.40), (z[14].x - 1.10, z[13].y),
                  z[14].point(-1.10), z[14].point(0.), z[14].point(10.65)]

    def straight(zone, start, end, offset=0.):
        return [z[zone].point(start, offset), z[zone].point(end, offset)]

    return {
        "flat": straight(1, .2, 5.2),
        "entry_5": straight(2, -.40, 2.60),
        "crest_5": straight(2, 9.08, 11.08),
        "descent": straight(3, 4.40, 7.90),
        "descent_exit": straight(3, 4.40, 13.35),
        "forest": [z[4].point(x, y) for x, y in ((.10, .11), (1.10, .29), (2.1, .30), (3.85, -.31), (5., -.33))],
        "forest_full": [z[4].point(x, y) for x, y in lanes[4]],
        "pit_probe": straight(5, .10, 2.70),
        "pit_replan": straight(5, .10, 2.70),
        "pit_bypass": [z[5].point(x, y) for x, y in ((.18, 0.), (.63, -2.28), (3.15, -2.28))],
        "pit_bypass_full": [z[5].point(x, y) for x, y in lanes[5]],
        "speed_bands": straight(8, .18, 14.8),
        "combined_slope": [z[10].point(x, y) for x, y in lanes[10]],
        "combined_to_half_pit": [*(z[10].point(x, y) for x, y in lanes[10]),
                                 *(z[11].point(x, y) for x, y in lanes[11][1:5])],
        "half_pits": [z[11].point(x, y) for x, y in ((.13, -.30), (.85, -.38), (1.47, 0.), (2.04, .40), (2.64, .12))],
        "half_pits_full": [z[11].point(x, y) for x, y in lanes[11]],
        "mixed_surface": [z[12].point(x, y) for x, y in lanes[12]],
        "maze_entry": [(25., -9.25), z[6].point(0.), z[6].point(z[6].length)],
        "entry_10": straight(14, -.42, 2.58),
        "entry_prepared": straight(14, -1.10, 2.58),
        "entry_diagonal_left": [z[14].point(-.95, -.96), z[14].point(2.58, .96)],
        "entry_diagonal_right": [z[14].point(-.95, .96), z[14].point(2.58, -.96)],
        "climb_10": straight(14, -.42, 10.65),
        "last_ramp_link": final_link,
        "endgame": [*final_link, z[15].point(5.6)],
        "crest_10": straight(14, 9.10, 11.10),
        "finish": straight(15, 3.80, 5.60),
        "course": course_points(z, crest_aligned)[0],
    }


def pilot_factory(points, limit, profile_name, finish, replan, entry_trim=None, finish_trim=0., finish_preview=False,
                  entry_feedback=None, branch_graph=None, pace_guard=None, final_stance=False, descent_damped=False,
                  descent_anticipation=False, toe_exit_aligned=False):
    import evaluate as ev
    from heading_nav import HeadingNavigator, ground_height

    profile = PROFILE[profile_name]
    pacing_zone = zones()[8]
    last_ramp = zones()[14]
    long_slope = zones()[3]
    hill = zones()[10]
    toe_x = hill.point(hill.length)[0]
    if branch_graph:
        from steel_will_dp6 import make_pilot

        branch_pilot = make_pilot(branch_graph, limit)
        branch_entry = np.asarray(branch_graph["nodes"]["start"])
        module = zones()[6]
        end = module.point(module.length)
        branch_index = next(i for i, point in enumerate(points) if math.dist(point, end) < .001)

    class SteelPilot(HeadingNavigator):
        stop_x = math.inf
        start_jitter = (.006, .010, .015)

        def __init__(self, goal, mode):
            super().__init__(goal, mode)
            self.max_seconds = limit
            self.index = 1
            self.points = np.asarray(points)
            self.speed = profile[0]
            self.surface = None
            self.hazard_votes = 0
            self.sensor_range = 1.0
            self.near_grade = 0.
            self.replanned = False
            self.preview = None
            self.terrain_controllers = {}
            self.legacy_entry = None
            self.pacing_band = None
            self.in_pace_zone = False
            self.fast_hold_until = -1.
            self.crest_guard = False
            self.brake_time = -1.
            self.brake_data = None
            self.lateral_velocity = 0.
            self.long_slope_lateral = 0.
            self.in_long_descent = False
            self.toe_exit_active = False
            self.toe_side_velocity = 0.
            self.prestance_started = None
            self.prestance_stable = None
            self.prestance_done = False
            self.prestance_turning = False
            self.branch = None
            self.branch_finished = False

        def configure_policy(self, actor):
            self.actor = actor
            if profile_name.startswith("entry_transfer"):
                from steel_will_recovery import LegacyEntryTransfer

                module = zones()[14]
                start_from_toe = -.24 if profile_name == "entry_transfer" else -.37
                self.legacy_entry = LegacyEntryTransfer(actor, self, module.x + start_from_toe,
                                                        module.x + module.length, module.y, profile[1])
                actor.infer = self.legacy_entry
            if entry_feedback is not None:
                from steel_will_recovery import UphillFeedback

                actor.infer = UphillFeedback(actor, self, entry_feedback)
            if profile_name in ("terrain_dual", "terrain_prestance"):
                from steel_will_recovery import EarlyDescentRecovery, FlatPaceRecovery, SlopeRecovery

                base = actor.infer
                self.terrain_controllers = {
                    "up": SlopeRecovery(actor, self, "up", support_feedback=True),
                    "down": SlopeRecovery(actor, self, "down"),
                }
                if pace_guard in ("preview", "all-flat-preview"):
                    self.terrain_controllers["flat"] = FlatPaceRecovery(actor, self, pace_guard == "all-flat-preview")
                if descent_anticipation:
                    self.terrain_controllers["long_down"] = EarlyDescentRecovery(actor, self)

                def terrain_feedback(obs):
                    name = "long_down" if (descent_anticipation and self.in_long_descent and self.surface == "down"
                                           ) else self.surface
                    for label, controller in self.terrain_controllers.items():
                        if label != name:
                            controller.remaining = 0
                    active = self.terrain_controllers.get(name)
                    return base(obs) if active is None else active(obs)

                actor.infer = terrain_feedback
            recovery_profiles = ("descent_rescue", "crest_rescue", "entry_rescue", "entry_sequence", "entry_support",
                                 "entry_support_sequence")
            if profile_name in recovery_profiles:
                from steel_will_recovery import SlopeRecovery

                surface = "down" if profile_name in ("descent_rescue", "crest_rescue") else "up"
                self.preview = SlopeRecovery(actor, self, surface,
                                             sequence=profile_name in ("entry_sequence", "entry_support_sequence"),
                                             support_feedback=profile_name in ("entry_support", "entry_support_sequence"))
                actor.infer = self.preview
            if entry_trim is not None:
                base_infer = actor.infer
                hip, knee, ankle = entry_trim
                correction = np.array([0., 0., hip, knee, ankle, 0., 0., -hip, knee, ankle])

                def trim_on_entry(obs):
                    alpha = float(np.clip((self.near_grade - 3.) / 7., 0., 1.))
                    raw = base_infer(obs)
                    return np.clip(raw + alpha * correction, -1., 1.) if alpha and obs[6] > .02 else raw

                actor.infer = trim_on_entry
            if profile_name == "balance":
                from slope_preview import BalancePreview

                class SteelBalance(BalancePreview):
                    def active_on_grade(self):
                        return abs(self.nav.near_grade) > 4.4 and self.nav.surface in ("up", "down")

                self.preview = SteelBalance(actor, self)
                actor.infer = self.preview
            if profile_name in ("hip_plus", "hip_minus"):
                base_infer = actor.infer
                sign = 1. if profile_name == "hip_plus" else -1.

                def compensated(obs):
                    action = base_infer(obs)
                    if self.near_grade > 5.0 and obs[6] > .02:
                        coefficient = sign * .24 * float(np.clip((self.near_grade - 5.) / 5., 0., 1.))
                        action = action.copy()
                        action[[2, 7]] = np.clip(action[[2, 7]] + [coefficient, -coefficient], -1., 1.)
                    return action

                actor.infer = compensated
            if profile_name in ("gravity_plus", "gravity_minus"):
                base_infer = actor.infer
                sign = 1. if profile_name == "gravity_plus" else -1.

                def corrected(obs):
                    if abs(self.near_grade) <= 4.4 or obs[6] <= .02:
                        return base_infer(obs)
                    angle = math.radians(sign * self.near_grade)
                    yaw = ev.A.heading()
                    world = 9.81 * np.array([-math.sin(angle) * math.cos(yaw),
                                             -math.sin(angle) * math.sin(yaw), math.cos(angle) - 1.])
                    rotation = ev.A.data.site_xmat[ev.A.imu].reshape(3, 3)
                    shifted = obs.copy()
                    shifted[3:6] += rotation.T @ world
                    return base_infer(shifted)

                actor.infer = corrected

        def pit_detour(self, pos, direction, height_m):
            """Find a clear shelf using local range samples around the blocking drop."""
            perpendicular = np.array([-direction[1], direction[0]])
            here = ground_height(*pos, height_m)
            if here is None:
                return None
            for width in np.arange(.30, 2.46, .10):
                for signed in (-width, width):
                    shift = signed * perpendicular
                    approach = pos - .07 * direction
                    leave = pos + 1.16 * direction
                    end = self.points[-1]
                    if np.dot(end - leave, direction) < .12:
                        continue
                    probes = [approach + fraction * shift for fraction in np.linspace(0., 1., 9)]
                    probes.extend(approach + shift + m * direction for m in np.linspace(.09, 1.23, 9))
                    probes.extend(leave + fraction * shift for fraction in np.linspace(0., 1., 9))
                    probes.extend(leave + fraction * (end - leave) for fraction in (.5, 1.))
                    samples = [ground_height(*probe, height_m) for probe in probes]
                    if all(v is not None and abs(v - here) < .028 for v in samples):
                        return [pos, approach + shift + .16 * math.copysign(1, signed) * perpendicular,
                                leave + shift + .16 * math.copysign(1, signed) * perpendicular, leave, end], signed
            return None

        def predict_stop(self, goal, goal_yaw=0., radius=.048, hold_ticks=150):
            """Test the runner's actual 0.45 s brake blend on a cloned state."""
            physics = ev.mujoco
            model, live = ev.A.model, ev.A.data
            if self.brake_data is None:
                self.brake_data = physics.MjData(model)
            state_spec = physics.mjtState.mjSTATE_INTEGRATION
            state = np.empty(physics.mj_stateSize(model, state_spec))
            physics.mj_getState(model, live, state, state_spec)
            data = self.brake_data
            physics.mj_setState(model, data, state, state_spec)
            physics.mj_forward(model, data)
            initial = data.ctrl.copy()
            limit = self.actor.contract["max_motor_velocity"] * .02
            substeps = round(.02 / model.opt.timestep)
            ground, feet = set(ev.A.ground), set(ev.A.feet)
            stable = 0
            for tick in range(hold_ticks + 30):
                blend = min(1., tick * .02 / .45)
                target = initial + blend * (self.actor.default - initial)
                data.ctrl[:] += np.clip(target - data.ctrl, -limit, limit)
                physics.mj_step(model, data, nstep=substeps)
                physics.mj_forward(model, data)
                rot = data.site_xmat[ev.A.imu].reshape(3, 3)
                if rot[2, 2] < .4 or any(
                    {c.geom1, c.geom2} & ev.A.robot_geoms and (
                        {c.geom1, c.geom2} & ev.A.walls or
                        ({c.geom1, c.geom2} & ground and not {c.geom1, c.geom2} & feet)
                    ) for c in data.contact):
                    return False
                yaw = math.atan2(rot[1, 0], rot[0, 0])
                settled = (math.dist(goal, data.qpos[:2]) < radius
                           and abs(ev.wrap(yaw - goal_yaw)) < math.radians(2.8)
                           and np.linalg.norm(data.qvel[:2]) < .02 and abs(data.qvel[5]) < .10
                           and np.linalg.norm(data.qvel[3:6]) < .20)
                stable = stable + 1 if settled else 0
                if stable >= hold_ticks:
                    return True
            return False

        def command(self, pose, t, hits=None):
            x, y, yaw = pose
            if self.phase in ("hold", "settle"):
                return ev.brake()
            self.in_long_descent = (long_slope.x <= x <= long_slope.x + long_slope.length
                                    and abs(y - long_slope.y) < .32)
            pos = np.array([x, y])
            if self.index < len(self.points) - 1 and math.dist(pos, self.points[self.index]) < .135:
                self.event("waypoint", t, pose, index=self.index)
                self.index += 1
            in_branch = branch_graph and self.index == branch_index and not self.branch_finished
            if in_branch and (self.branch is not None or (x <= branch_entry[0] - .22
                                                         and abs(y - branch_entry[1]) < .16
                                                         and abs(ev.wrap(yaw - math.pi)) < .22)):
                if self.branch is None:
                    self.branch = branch_pilot(np.asarray(branch_graph["nodes"]["finish"]), "auto")
                    self.branch.events = self.events
                    self.branch.forward_command = self.forward_command
                    self.branch.walk_heading = self.walk_heading
                    self.event("dp6_started", t, pose)
                motion = self.branch.command(pose, t, hits)
                self.phase_rate = self.branch.phase_rate
                # run_case builds the actor observation from the outer pilot.
                # The maze pilot owns the reference while it is commanding motion.
                self.heading_reference = self.branch.heading_reference
                if self.branch.phase != "settle":
                    return motion
                self.branch_finished = True
                self.forward_command = 0.
                self.walk_heading = None
                self.event("dp6_completed", t, pose, blocked=sorted(self.branch.closed))
            a, b = self.points[self.index - 1], self.points[self.index]
            axis = b - a
            length = float(np.linalg.norm(axis))
            direction = axis / length
            final_approach = (final_stance and last_ramp.x - 1.13 <= x < last_ramp.x
                              and abs(y - last_ramp.y) < .22 and direction[0] > .97)
            if (profile_name == "terrain_prestance" or final_approach or self.prestance_started is not None
                ) and not self.prestance_done:
                if self.prestance_started is None and hits is not None:
                    angle = math.atan2(direction[1], direction[0])
                    aligned = abs(ev.wrap(yaw - angle)) < .15
                    if aligned:
                        reference_z = float(ev.A.data.qpos[2]) + .32
                        distances = (0., .15, .60, 1.02)
                        elevations = [ground_height(*(pos + direction * d), reference_z) for d in distances]
                        if all(value is not None for value in elevations):
                            near = abs(elevations[1] - elevations[0])
                            distant = math.degrees(math.atan2(elevations[3] - elevations[2], .42))
                            if near < .006 and distant > (5.05 if final_approach else 6.8):
                                self.prestance_started = t
                                self.event("prestance_start", t, pose, upcoming_grade_deg=distant)
                if self.prestance_started is not None:
                    data = ev.A.data
                    desired = math.atan2(direction[1], direction[0])
                    yaw_error = ev.wrap(desired - yaw)
                    standing = (np.linalg.norm(data.qvel[:2]) < .020 and
                                np.linalg.norm(data.qvel[3:6]) < .20 and np.all(ev.A.contacts()))
                    elapsed = t - self.prestance_started
                    if elapsed < 7. and (self.prestance_turning or (standing and abs(yaw_error) > .10)):
                        self.prestance_turning = abs(yaw_error) > .048
                        if self.prestance_turning:
                            self.prestance_stable = None
                            turn = math.copysign(float(np.clip(1.65 * abs(yaw_error), .095, .42)), yaw_error)
                            return ev.MotionCommand(0., 0., turn, 1., "turn")
                    aligned_stance = standing and abs(yaw_error) <= .10
                    if aligned_stance and self.prestance_stable is None:
                        self.prestance_stable = t
                    elif not aligned_stance:
                        self.prestance_stable = None
                    ready = self.prestance_stable is not None and t - self.prestance_stable >= .30
                    if ready or elapsed >= 7.:
                        if ready:
                            self.actor.reset()
                            self.forward_command = 0.
                            self.walk_heading = None
                        self.prestance_done = True
                        self.event("prestance_release", t, pose, stable=bool(ready),
                                   yaw_error_deg=math.degrees(yaw_error))
                    else:
                        return ev.brake()
            along = float(np.dot(pos - a, direction))
            final = self.index == len(self.points) - 1
            error = float(np.linalg.norm(pos - b))
            stop = final and error <= (.032 if finish_preview and finish else .039 if finish else .068)
            if finish_preview and finish and final and error < .095 and t - self.brake_time >= .055:
                self.brake_time = t
                if self.predict_stop(b):
                    stop = True
                    self.event("brake_prediction_accepted", t, pose, error_m=error)
            if stop:
                self.event("brake", t, pose, error_m=error)
                self.phase = "settle"
                return ev.brake()
            if hits is not None:
                pitch = float(ev.A.data.qpos[2]) + .32
                horizon = min(.50, max(.04, length - along - .05)) if final else .50
                offsets = [-.12, 0., *(x for x in (.14, .26, .38) if x < horizon), horizon]
                positions = (pos + direction * dx for dx in offsets)
                h = [ground_height(*p, pitch) for p in positions]
                if all(v is not None for v in h):
                    grades = np.degrees(np.arctan(np.diff(h) / np.diff(offsets)))
                    self.near_grade = next((g for g in grades[:3] if abs(g) > 4.4), 0.)
                    if min(grades[1:]) < -21. and min(h[2:]) < h[1] - .040:
                        surface, speed = "pit", .027
                    else:
                        nearby = next((g for g in grades if abs(g) > 2.7), 0.)
                        if nearby > 0:
                            surface, speed = "up", profile[1]
                            if profile_name == "entry_launch":
                                first_rise = next(offsets[i] for i, grade in enumerate(grades) if grade > 2.7)
                                blend = float(np.clip((first_rise - .20) / .19, 0., 1.))
                                weight = blend * blend * (3. - 2. * blend)
                                speed = profile[1] + weight * (profile[0] - profile[1])
                        elif nearby < 0:
                            surface, speed = "down", profile[2]
                        else:
                            surface, speed = "flat", profile[0]
                    if profile_name == "crest_rescue":
                        rises = np.flatnonzero(grades > 3.)
                        ridge = bool(len(rises) and np.any(grades[rises[0] + 1:] < -3.)
                                     and np.max(np.abs(grades)) < 13.)
                        if ridge:
                            speed = min(speed, .040)
                        if ridge != self.crest_guard:
                            self.event("crest_guard", t, pose, enabled=ridge,
                                       grades_deg=grades.tolist())
                            self.crest_guard = ridge
                    if surface != self.surface:
                        self.event("terrain_detected", t, pose, terrain=surface,
                                   grade_deg=float(nearby) if surface != "pit" else None,
                                   ground_samples=h)
                        self.surface = surface
                    self.speed = speed
                    ahead = (hits - pos) @ direction
                    side = (hits - pos) @ [-direction[1], direction[0]]
                    wall = np.count_nonzero((ahead > .03) & (ahead < min(.29, horizon)) & (abs(side) < .095)) >= 4
                    self.hazard_votes = self.hazard_votes + 1 if surface == "pit" or wall else 0
                    if self.hazard_votes >= 2:
                        if surface == "pit" and replan and not self.replanned:
                            detour = self.pit_detour(pos, direction, pitch)
                            if detour is not None:
                                route, offset = detour
                                self.points = np.asarray(route)
                                self.index = 1
                                self.replanned = True
                                self.hazard_votes = 0
                                self.event("pit_replan", t, pose, shelf_offset_m=float(offset),
                                           route=self.points.tolist())
                                return ev.brake()
                        self.phase = "hold"
                        self.event("hazard_brake", t, pose, hazard="drop" if surface == "pit" else "wall")
                        return ev.brake()
            aim = a + np.clip(along + .43, 0., length) * direction
            heading = math.atan2(*(aim - pos)[::-1])
            speed = self.speed
            band_position = pacing_zone.direction * (x - pacing_zone.x)
            self.in_pace_zone = abs(y - pacing_zone.y) < 1.4 and 0. <= band_position < pacing_zone.length
            if self.in_pace_zone:
                band = min(4, int(5. * band_position / pacing_zone.length))
                if self.pacing_band is not None:
                    band = max(self.pacing_band, band)
                speed = min(PACING[band], speed) if self.surface != "flat" else PACING[band]
                if band != self.pacing_band:
                    self.pacing_band = band
                    self.event("speed_band", t, pose, band=band + 1, command_m_s=speed)
                if pace_guard in ("cap", "reactive") and speed > .10:
                    if pace_guard == "cap":
                        speed = min(speed, .119 if band == 3 else .116)
                    else:
                        attitude = ev.A.data.site_xmat[ev.A.imu].reshape(3, 3)
                        pitch_deg = math.degrees(math.atan2(-attitude[2, 0], attitude[2, 2]))
                        roll_deg = math.degrees(math.atan2(attitude[2, 1], attitude[2, 2]))
                        gyro = ev.A.sensor("gyro")
                        unstable = (pitch_deg > 37. or (pitch_deg > 31.5 and gyro[1] > 1.35)
                                    or (abs(roll_deg) > 18. and roll_deg * gyro[0] > 20.))
                        if unstable:
                            if t >= self.fast_hold_until:
                                self.event("flat_speed_recovery", t, pose, pitch_deg=pitch_deg,
                                           roll_deg=roll_deg, gyro=gyro.tolist())
                            self.fast_hold_until = t + .62
                        if t < self.fast_hold_until:
                            speed = min(speed, .091)
            if final and error < .59:
                speed = min(speed, .028 + .10 * error)
                if finish:
                    heading = float(np.clip(2.2 * (b[1] - y) + finish_trim, -.19, .19))
            if not final and length - along < .40:
                speed = min(speed, profile[3])
            if self.surface == "pit":
                return ev.brake()
            self.phase = "finish" if final else "explore"
            toe = toe_exit_aligned and toe_x - .43 <= x < toe_x + .27 and abs(y - hill.y) < .58
            if toe != self.toe_exit_active:
                self.toe_exit_active = toe
                self.toe_side_velocity = 0.
                self.event("toe_exit_alignment", t, pose, active=toe)
            if toe:
                # Keep the torso facing along the slope while the feet
                # transfer to flat ground. Correct lateral position slowly.
                self.toe_side_velocity = .95 * self.toe_side_velocity + .05 * ev.A.data.qvel[1]
                target_y = hill.y + float(np.clip(-.35 * (x - toe_x), -.14, .14))
                cmd = self.steer(yaw, 0., min(.036, speed), 1., turn_limit=.42)
                side = .46 * (target_y - y) - .22 * self.toe_side_velocity
                return replace(cmd, vy=float(np.clip(side, -.012, .012))) if cmd.vx > .02 else cmd
            if ((profile_name == "grade_lane" and self.surface in ("up", "down")) or
                    (profile_name.startswith("entry_transfer") and self.surface == "up") or
                    (profile_name in ("descent_lane", "descent_damped", "descent_rescue", "crest_rescue",
                                      "terrain_dual", "terrain_prestance")
                     and self.surface == "down")):
                heading = math.atan2(direction[1], direction[0])
                command = self.steer(yaw, heading, speed, 1.)
                if command.vx > .02:
                    transverse = [-direction[1], direction[0]]
                    side = float((a - pos) @ transverse)
                    lateral = float(ev.A.data.qvel[:2] @ transverse)
                    self.lateral_velocity = .94 * self.lateral_velocity + .06 * lateral
                    cap = min(.04, .45 * command.vx)
                    if descent_damped and self.in_long_descent and self.surface == "down":
                        self.long_slope_lateral = .96 * self.long_slope_lateral + .04 * side
                        side = .65 * self.long_slope_lateral - .26 * self.lateral_velocity
                        cap = min(cap, .011)
                    elif profile_name == "descent_damped":
                        side -= .35 * self.lateral_velocity
                    command = replace(command, vy=float(np.clip(side, -cap, cap)))
                return command
            command = self.steer(yaw, heading, speed, 1.11 if speed >= .10 else 1.)
            if profile_name in ("cadence_slow", "cadence_fast") and self.surface in ("up", "down") and command.vx > .02:
                self.phase_rate = .75 if profile_name == "cadence_slow" else 1.24
            return command

    return SteelPilot


def simulate(layout, section, seed, profile, limit, model, dance=False, entry_trim=None, finish_trim=0.,
             finish_preview=False, progress=None, entry_feedback=None, branch_graph=None, pace_guard=None,
             capture_fast=False, capture_final=False, capture_descent=False):
    import evaluate as ev

    crest_aligned = layout.get("crest_aligned", False)
    points = sections(crest_aligned)[section]
    direction = np.subtract(points[1], points[0])
    is_finish = section in ("finish", "course", "endgame")
    goal = points[-1]
    local_layout = {**layout, "start_xy_yaw": [*points[0], math.atan2(direction[1], direction[0])],
                    "goal_xy": goal, "goal_radius": .05 if is_finish else .082}
    config = ev.MissionConfig
    reset = ev.A.reset
    if section == "pit_probe":
        limit = min(19., limit)
    pilot_class = pilot_factory(points, limit, profile, is_finish, section == "pit_replan", entry_trim, finish_trim,
                                finish_preview, entry_feedback, branch_graph, pace_guard, layout.get("final_stance", False),
                                layout.get("descent_damped", False), layout.get("descent_anticipation", False),
                                layout.get("toe_exit_aligned", False))
    navigator = None
    metrics = []
    pit_ticks = []
    checkpoints = []
    checkpoint_spec = ev.mujoco.mjtState.mjSTATE_INTEGRATION
    descent = zones()[3]
    max_hazard_hold = None
    advance = direction / np.linalg.norm(direction)
    pit_sections = {"pit_probe", "pit_bypass", "pit_bypass_full", "pit_replan", "half_pits", "half_pits_full",
                    "combined_slope", "combined_to_half_pit", "mixed_surface", "course"}
    boundaries = course_points(zones(), crest_aligned)[1] if section == "course" else []
    progress_period = 250 if section.startswith("entry_") else 1250
    pace_y = zones()[8].y if capture_fast else None
    final_module = zones()[14] if capture_final else None

    def pilot(goal, mode):
        nonlocal navigator
        navigator = pilot_class(goal, mode)
        return navigator

    def initialize(x, y, yaw, **kwargs):
        reset(x, y, yaw, **kwargs)
        ev.A.ground[:] = [g for g in range(model.ngeom)
                          if model.geom(g).name == "rough_ground" or model.geom(g).name.startswith("steel_deck_")]
        ev.A.walls.update(model.geom(g["name"]).id for g in layout["fixtures"])
        ev.A.data.qpos[2] += float(height(layout["terrain"], x, y))
        ev.mujoco.mj_forward(model, ev.A.data)

    def observe(frame):
        nonlocal max_hazard_hold
        data = frame["data"]
        t = frame["t"]
        x, y = data.qpos[:2]
        metrics.append((t, float(ev.A.heading()), np.linalg.norm(data.qvel[:2]),
                        abs(data.qvel[5]), np.linalg.norm(data.qvel[3:6]), x, y))
        if progress is not None and frame["tick"] % progress_period == 0:
            current = dict(seed=seed, profile=profile, t_s=t, x_m=float(x), y_m=float(y),
                           zones_completed=sum(waypoint < navigator.index for waypoint in boundaries),
                           current_waypoint=navigator.index, surface=navigator.surface)
            if navigator.branch is not None and not navigator.branch_finished:
                current["dp6"] = dict(path=navigator.branch.path, stage=navigator.branch.retreat_stage,
                                      return_to=navigator.branch.return_to,
                                      commanded_heading_rad=navigator.heading_reference)
            progress(current)
        fast_bands = pace_y is not None and abs(y - pace_y) < .30 and 1.5 < x < 4.5
        final_ramp = (final_module is not None and abs(y - final_module.y) < .28
                      and final_module.x - 1.12 < x < final_module.x + 3.2)
        down_state = capture_descent and abs(y - descent.y) < .45 and -4. <= x <= 3.4
        hill_toe_state = capture_descent and 15.5 < x < 16.40 and abs(y) < .70
        maze_state = navigator.branch is not None and not navigator.branch_finished
        if frame["tick"] % 5 == 0 and (fast_bands or final_ramp or down_state or hill_toe_state or maze_state or
                section.startswith("entry_") or
                section in ("last_ramp_link", "descent_exit") or
                (section == "course" and abs(y - descent.y) < .4 and 4. < x - descent.x < 8.)):
            state = np.empty(ev.mujoco.mj_stateSize(model, checkpoint_spec))
            ev.mujoco.mj_getState(model, data, state, checkpoint_spec)
            actor = navigator.actor
            heading = navigator.heading_reference
            checkpoints.append((t, state, actor.phase, actor.actions.copy(), data.ctrl.copy(),
                                actor.targets.copy(), np.nan if heading is None else heading))
        if frame["cmd"].mode == "brake" and section == "pit_probe" and max_hazard_hold is None:
            max_hazard_hold = t
        if section in pit_sections:
            for contact in data.contact:
                a, b = int(contact.geom1), int(contact.geom2)
                if contact.dist > 0 or not ({a, b} & set(ev.A.feet) and {a, b} & set(ev.A.ground)):
                    continue
                cx, cy = contact.pos[:2]
                if any(abs(cx - p["x"]) < p["length"] / 2 - .03
                       and abs(cy - p["y"]) < p["width"] / 2 - .03 for p in layout["terrain"]["pits"]):
                    pit_ticks.append(t)

    def mission_config(**kwargs):
        return config(**{**kwargs, "settle_s": 3.04 if is_finish else 2.})

    class FinishAdapter(ev.CoordinateGoalAdapter):
        def estimate(self, pose, timestamp):
            goal = super().estimate(pose, timestamp)
            return replace(goal, valid=bool(navigator.phase == "settle" and abs(ev.wrap(pose.yaw)) <= math.radians(3)))

    try:
        with (patch.object(ev, "build_world", return_value=model),
              patch.object(ev.A, "reset", initialize),
              patch.object(ev, "MissionConfig", mission_config),
              patch.object(ev, "CoordinateGoalAdapter", FinishAdapter if is_finish else ev.CoordinateGoalAdapter)):
            row, trace = ev.run_case(local_layout, seed, "auto", record=True,
                                     navigator_type=pilot, measure_gait=True, physical_observer=observe)
    finally:
        if navigator is not None:
            for controller in (navigator.preview, *navigator.terrain_controllers.values()):
                if hasattr(controller, "close"):
                    controller.close()
    samples = np.asarray(metrics)
    yaw_deg = np.rad2deg(np.arctan2(np.sin(samples[:, 1]), np.cos(samples[:, 1])))
    stable = ((np.linalg.norm(samples[:, 5:] - goal, axis=1) <= .05) & (np.abs(yaw_deg) <= 3)
              & (samples[:, 2] < .02) & (samples[:, 3] < .10) & (samples[:, 4] < .20))
    settle_ticks = next((i for i, yes in enumerate(stable[::-1]) if not yes), len(stable))
    hazards = [e for e in row["events"] if e["event"] == "hazard_brake"]
    passed = (bool(hazards and not pit_ticks and not row["collision"] and not row["fell"])
              if section == "pit_probe" else row["goal_reached"] and (not is_finish or settle_ticks >= 150))
    if section == "pit_replan":
        passed = bool(passed and navigator.replanned and not pit_ticks)
    if section in pit_sections:
        passed = bool(passed and not pit_ticks)
    if section == "course":
        visited = [i + 1 for i, waypoint in enumerate(boundaries) if waypoint < navigator.index]
        if passed:
            visited.append(15)
        row["zones_completed"] = visited
        passed = bool(passed and len(visited) == 15 and not pit_ticks)
    if branch_graph:
        scenario = layout["dp6_scenario"]
        expected = () if scenario == "clear" else tuple(scenario.split("_")[1])
        detected = [event["lane"] for event in row["events"] if event["event"] == "blocked_connector"]
        returned = [event["node"] for event in row["events"] if event["event"] == "returned_to_local_junction"]
        row["decision_maze_passed"] = bool(navigator.branch_finished and set(detected) == set(expected)
                                           and returned == [lane + "_cross" for lane in detected])
        passed = bool(passed and row["decision_maze_passed"])
    if section == "speed_bands":
        pace = [event["band"] for event in row["events"] if event["event"] == "speed_band"]
        module = zones()[8]
        distance = module.direction * (samples[:, 5] - module.x)
        speed_by_band = []
        for i in range(5):
            where = np.flatnonzero((distance >= i * 3 + .23) & (distance <= (i + 1) * 3 - .23))
            if len(where) >= 2:
                first, last = where[0], where[-1]
                speed_by_band.append(float((distance[last] - distance[first]) / (samples[last, 0] - samples[first, 0])))
        row["speed_band_actual_m_s"] = speed_by_band
        passed = bool(passed and pace == list(range(1, 6)) and len(speed_by_band) == 5 and
                      min(speed_by_band[1::2]) > max(speed_by_band[::2]) and
                      all(s <= limit for s, limit in zip(speed_by_band, layout["speed_limits_m_s"])))
    if navigator.preview is not None:
        preview = navigator.preview
        row["balance_search"] = dict(forecasts=preview.forecasts, perturbations=preview.candidate_evaluations,
                                     applied_ticks=preview.applied)
        if hasattr(preview, "log"):
            row["balance_search"]["trigger_events"] = preview.log
    if navigator.terrain_controllers:
        row["terrain_feedback"] = {
            key: dict(applied_ticks=controller.applied, forecasts=controller.forecasts,
                      perturbations=controller.candidate_evaluations, trigger_events=controller.log)
            for key, controller in navigator.terrain_controllers.items()
        }
    if entry_feedback is not None:
        row["uphill_feedback"] = np.asarray(entry_feedback).tolist()
    if pace_guard:
        row["pace_guard"] = pace_guard
    if navigator.legacy_entry is not None:
        row["legacy_entry_forecasts"] = navigator.legacy_entry.planner.records
    row.update(section=section, profile=profile, passed=bool(passed), pit_contact_ticks=len(set(pit_ticks)),
               goal_yaw_error_deg=float(yaw_deg[-1]), strict_settle_s=settle_ticks * .02,
               along_initial_m=float((np.asarray(row["final_xy"]) - points[0]) @ advance),
               max_along_initial_m=float(np.max((samples[:, 5:] - points[0]) @ advance)),
               hazard_brake_s=max_hazard_hold)
    if is_finish and row["passed"] and dance:
        from slope10_finish_celebration import celebrate

        actor = ev.RebuiltHeadingPolicy.load(str(ev.BASE), str(ev.CONTRACT))
        frames = []
        nav = dict(path=trace["path"][:, 1:3], seconds=row["seconds"], strict_nav_success=True)
        row["celebration"] = celebrate(actor, nav, lambda pose, tilt: frames.append(pose.copy()),
                                      amplitude=1.7, goal=goal, finish_line_x=goal[0] - .08,
                                      exit_y_bounds=(goal[1] - .25, goal[1] + .25), sample_dt=.04)
        trace["dance_qpos"] = np.asarray(frames)
        row["passed"] = bool(row["celebration"].get("success", row["celebration"].get("pass", False)))
    trace["metrics"] = samples
    if checkpoints:
        t, state, phase, actions, ctrl, targets, heading = zip(*checkpoints)
        trace.update(snapshot_time=np.asarray(t), snapshot_state=np.asarray(state), snapshot_phase=np.asarray(phase),
                     snapshot_actions=np.asarray(actions), snapshot_applied_ctrl=np.asarray(ctrl),
                     snapshot_target_history=np.asarray(targets), snapshot_heading_ref=np.asarray(heading))
        row["physics_snapshots"] = len(checkpoints)
    return row, trace


def fit_entry(layout, model, directory, seconds, seed):
    """Fit bounded sagittal offsets by cross-entropy search on the true 10° entry."""
    rng = np.random.default_rng(51103)
    location = np.zeros(3)
    deviation = np.full(3, .46)
    history = []

    def evaluate(label, trim, trial_seed):
        row, trace = simulate(layout, "entry_10", trial_seed, "baseline", seconds, model, entry_trim=trim)
        row["entry_trim"] = np.asarray(trim).tolist()
        row["label"] = label
        # Successful traversal wins, followed by progress without a fall.
        row["score"] = (10. * row["passed"] + row["max_along_initial_m"] -
                        .2 * (row["fell"] or row["collision"]) - .002 * row["max_tilt_deg"])
        history.append(row)
        np.savez_compressed(directory / f"{label}_{trial_seed}.npz", **trace)
        with (directory / "trials.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(label, trial_seed, row["passed"], row["score"], row["max_along_initial_m"], flush=True)
        return row

    baseline = evaluate("fit_baseline", location, seed)
    best = baseline
    for stage in range(2):
        samples = np.clip(rng.normal(location, deviation, (10, 3)), -.72, .72)
        batch = [evaluate(f"fit_{stage}_{i}", trim, seed) for i, trim in enumerate(samples)]
        elites = sorted(batch + [best], key=lambda r: r["score"], reverse=True)[:3]
        best = elites[0]
        controls = np.array([r["entry_trim"] for r in elites])
        location = controls.mean(axis=0)
        deviation = np.maximum(.13, .78 * controls.std(axis=0))
    chosen = best["entry_trim"]
    results = []
    for check_seed in range(seed + 1, seed + 4):
        results.append([evaluate("confirm_baseline", np.zeros(3), check_seed),
                        evaluate("confirm_candidate", chosen, check_seed)])
    promoted = bool(best["passed"] and all(pair[1]["passed"] for pair in results))
    summary = dict(method="cross_entropy", fit_seed=seed, trials=len(history), chosen=chosen,
                   development=best, holdout=results, candidate_passes=sum(r[1]["passed"] for r in results),
                   accepted_for_entry_only=promoted)
    (directory / "fit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def fit_entry_feedback(layout, model, directory, seconds, first_seed):
    """Fit a shared feedback controller against the lowest score over two independent starts."""
    rng = np.random.default_rng(43129)
    fit_seeds = (first_seed, first_seed + 1)
    holdout_seeds = range(first_seed + 2, first_seed + 6)
    mean = np.zeros(6)
    spread = np.full(6, .52)
    best = mean.copy()

    def evaluate(label, parameters, seed):
        row, trace = simulate(layout, "entry_10", seed, "baseline", seconds, model, entry_feedback=parameters)
        row["label"] = label
        row["score"] = (4. * row["passed"] + row["max_along_initial_m"]
                        - .40 * (row["fell"] or row["collision"]) - .003 * row["max_tilt_deg"])
        np.savez_compressed(directory / f"{label}_{seed}.npz", **trace)
        with (directory / "trials.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    leader_score = -math.inf
    generations = []
    for generation in range(3):
        random = np.clip(rng.normal(mean, spread, (8, len(mean))), -1., 1.)
        population = np.vstack((best, random))
        ranked = []
        for index, parameters in enumerate(population):
            sample = [evaluate(f"feedback_{generation}_{index}", parameters, seed) for seed in fit_seeds]
            values = [row["score"] for row in sample]
            score = .7 * min(values) + .3 * float(np.mean(values))
            ranked.append((score, parameters, sample))
        ranked.sort(key=lambda item: item[0], reverse=True)
        elite = np.asarray([entry[1] for entry in ranked[:3]])
        mean = elite.mean(axis=0)
        spread = np.clip(.4 * spread + .7 * elite.std(axis=0), .12, .48)
        candidate_score, candidate, pair = ranked[0]
        if candidate_score > leader_score:
            leader_score, best = candidate_score, candidate.copy()
        generation_record = dict(generation=generation + 1, champion_score=leader_score,
                                 distances_m=[row["max_along_initial_m"] for row in pair],
                                 passes=sum(row["passed"] for row in pair))
        with (directory / "fit_progress.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(generation_record) + "\n")
        generations.append(generation_record)
        print(json.dumps(generation_record), flush=True)
    holdout = [
        (evaluate("reference", np.zeros(6), seed), evaluate("selected", best, seed))
        for seed in holdout_seeds
    ]
    result = dict(feedback=best.tolist(), method="CEM native pitch and phase feedback",
                  fit_seeds=list(fit_seeds), generations=generations, holdout=holdout,
                  qualified_for_entry=all(p[1]["passed"] for p in holdout))
    (directory / "fit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "holdout"}), flush=True)


def main():
    runner_file = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classroom", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sections", nargs="+", choices=tuple(sections()), required=True)
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILE), default=["baseline"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[109100])
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--dance", action="store_true")
    parser.add_argument("--planar-decks", action="store_true")
    parser.add_argument("--approach-grade", type=float, choices=(3., 5., 7., 9., 10.), default=5.)
    parser.add_argument("--final-option", choices=tuple("ABCD"), default="C")
    parser.add_argument("--toe-blend-m", type=float, choices=(0., .40, .65), default=0.)
    parser.add_argument("--fit-entry", action="store_true")
    parser.add_argument("--entry-trim", type=float, nargs=3)
    parser.add_argument("--fit-entry-feedback", action="store_true")
    parser.add_argument("--uphill-feedback", type=float, nargs=6)
    parser.add_argument("--finish-trim-deg", type=float, choices=(-1.5, 0., 1.5), default=0.)
    parser.add_argument("--finish-preview", action="store_true")
    parser.add_argument("--dp6", choices=("clear", "blocked_C", "blocked_CB", "blocked_CBA"))
    parser.add_argument("--dp6-retreat", choices=("turn", "reverse"), default="turn")
    parser.add_argument("--pace-guard", choices=("cap", "reactive", "preview", "all-flat-preview"))
    parser.add_argument("--capture-fast", action="store_true")
    parser.add_argument("--capture-final", action="store_true")
    parser.add_argument("--capture-descent", action="store_true")
    parser.add_argument("--final-stance", action="store_true")
    parser.add_argument("--descent-damped", action="store_true")
    parser.add_argument("--descent-anticipation", action="store_true")
    parser.add_argument("--toe-exit-aligned", action="store_true")
    parser.add_argument("--crest-aligned", action="store_true")
    parser.add_argument("--pace-planar", action="store_true")
    parser.add_argument("--ground-only-rays", action="store_true")
    args = parser.parse_args()
    if args.seconds is None:
        args.seconds = 3500. if "course" in args.sections else 115.
    if args.fit_entry and (args.final_option != "C" or args.entry_trim is not None):
        parser.error("--fit-entry requires DP14 option C and estimates its own trim")
    if args.fit_entry_feedback and (args.fit_entry or args.entry_trim is not None or
                                    args.uphill_feedback is not None or args.final_option != "C"):
        parser.error("--fit-entry-feedback trains its own controller on DP14 option C")
    if args.uphill_feedback is not None and any(not -1. <= x <= 1. for x in args.uphill_feedback):
        parser.error("--uphill-feedback requires six parameters in [-1, 1]")
    if args.entry_trim and any(not -.72 <= v <= .72 for v in args.entry_trim):
        parser.error("--entry-trim must be within [-.72, .72] for each joint")
    if args.dp6 and any(name not in ("course", "maze_entry") for name in args.sections):
        parser.error("--dp6 requires the complete course or its maze connector")
    if "maze_entry" in args.sections and not args.dp6:
        parser.error("maze_entry requires a scenario from --dp6")
    if args.dp6_retreat != "turn" and not args.dp6:
        parser.error("--dp6-retreat requires a maze scenario from --dp6")
    if args.pace_guard in ("preview", "all-flat-preview") and any(
            p not in ("terrain_dual", "terrain_prestance") for p in args.profiles):
        parser.error("Predictive pace protection requires a terrain-aware recovery profile")
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom.resolve())

    import evaluate as ev

    src = source_spec(args.archive)
    layout = make_layout(args.approach_grade, args.final_option, args.toe_blend_m)
    if args.crest_aligned:
        layout["crest_aligned"] = True
    if args.pace_planar:
        layout["pace_planar"] = True
    if args.ground_only_rays:
        layout["ground_only_rays"] = True
    if args.final_stance:
        layout["final_stance"] = True
    if args.descent_damped:
        layout["descent_damped"] = True
    if args.descent_anticipation:
        layout["descent_anticipation"] = True
    if args.toe_exit_aligned:
        layout["toe_exit_aligned"] = True
    graph = None
    if args.dp6:
        from steel_will_dp6 import setup

        variant, graph = setup(() if args.dp6 == "clear" else tuple(args.dp6.split("_")[1]), args.dp6_retreat)
        layout["walls"] = variant["walls"]
        layout["fixtures"] = variant["fixtures"]
        layout["terrain"]["profiles"].extend(p for p in variant["terrain"]["profiles"] if p["zone"] == 6)
        layout["dp6_scenario"] = args.dp6
        if args.dp6_retreat != "turn":
            layout["dp6_retreat_mode"] = args.dp6_retreat
    layout["planar_decks"] = args.planar_decks
    points, bounds = course_points(zones(), args.crest_aligned)
    length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    args.out.mkdir(parents=True, exist_ok=False)
    model = assemble(layout, ev.build_world)
    manifest = dict(source=src, actor_sha256=ev.sha(ev.BASE), mujoco=ev.mujoco.__version__,
                    runner_sha256=ev.sha(runner_file),
                    nominal_course_m=length, waypoints=points, zone_boundaries=bounds,
                    terminal_trim_deg=args.finish_trim_deg,
                    terminal_preview=args.finish_preview or bool({"course", "endgame"} & set(args.sections)),
                    celebrate=args.dance or bool({"course", "endgame"} & set(args.sections)),
                    preview_workers=int(os.environ.get("MINIDUCK_PREVIEW_WORKERS", "1")),
                    decision_graph=graph,
                    pace_guard=args.pace_guard, fast_state_capture=args.capture_fast,
                    final_state_capture=args.capture_final,
                    descent_state_capture=args.capture_descent,
                    time_limit_s=args.seconds,
                    obstructions=len(layout["fixtures"]), protocols=PROFILE, dt_s=.02)
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "layout.json").write_text(json.dumps(layout, indent=2), encoding="utf-8")
    (args.out / "runner.py").write_bytes(runner_file.read_bytes())
    if graph:
        helper = runner_file.with_name("steel_will_dp6.py")
        (args.out / helper.name).write_bytes(helper.read_bytes())
    if args.fit_entry_feedback or args.uphill_feedback is not None or any(
            profile in ("descent_rescue", "crest_rescue", "terrain_dual", "terrain_prestance") or
            profile.startswith(("entry_rescue", "entry_sequence", "entry_support", "entry_transfer"))
            for profile in args.profiles):
        for name in ("steel_will_recovery.py", "slope_preview.py"):
            helper = runner_file.with_name(name)
            (args.out / name).write_bytes(helper.read_bytes())
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("source", "waypoints")}), flush=True)
    if args.fit_entry:
        fit_entry(layout, model, args.out, args.seconds, args.seeds[0])
        return
    if args.fit_entry_feedback:
        fit_entry_feedback(layout, model, args.out, args.seconds, args.seeds[0])
        return
    with (args.out / "trials.jsonl").open("x", encoding="utf-8") as log:
        for section in args.sections:
            for profile in args.profiles:
                for seed in args.seeds:
                    def live_progress(value):
                        with (args.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
                    whole_course = section == "course"
                    requires_completion = section in ("course", "endgame")
                    row, trace = simulate(layout, section, seed, profile, args.seconds, model,
                                          args.dance or requires_completion, args.entry_trim,
                                          math.radians(args.finish_trim_deg),
                                          args.finish_preview or requires_completion,
                                          live_progress if whole_course or section.startswith("entry_")
                                          or profile.startswith("entry_")
                                          or profile in ("terrain_dual", "terrain_prestance") else None,
                                          args.uphill_feedback, graph, args.pace_guard, args.capture_fast,
                                          args.capture_final, args.capture_descent)
                    name = f"{section}_{profile}_{seed}"
                    np.savez_compressed(args.out / f"{name}.npz", **trace)
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log.flush()
                    print(name, {k: row[k] for k in ("passed", "seconds", "final_error_m", "fell",
                                                       "collision", "strict_settle_s", "pit_contact_ticks")}, flush=True)


if __name__ == "__main__":
    main()
