"""Fixed-course V100 extension with short, physically checked pace bridges."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import run_wave_v100_descent_support_load as v100


# These are course connectors, not seed, clock or robot-position overrides.
CONNECTORS = {
    ("A1_cross", "A1_exit"): "valley",
    ("B5_cross", "B5_exit"): "runout",
    ("B8_cross", "B8_exit"): "plateau",
}


def terrain_window(kind, heights):
    if None in heights:
        return False
    rear, under, near, mid, shoulder, ahead, far = heights
    if kind == "valley":
        bottom = min(mid, shoulder)
        return (.013 <= rear-under <= .024 and .012 <= under-near <= .017
                and .025 <= under-bottom <= .039 and far-bottom >= .034)
    if kind == "runout":
        return (.009 <= rear-under <= .0126 and 0. <= under-near <= .0023
                and abs(near-far) <= .0015)
    return (.007 <= under-rear <= .014 and .014 <= near-under <= .018
            and .046 <= ahead-under <= .057 and abs(ahead-far) <= .003)


def safe_result(rows, minimum, lane, max_tilt):
    return all(not r["failed"] and r["peak"] <= max_tilt and r["dx"] >= minimum
               and abs(r["y"]-lane) <= .15 for r in rows)


def planner_with_bridges(base):
    import numpy as np
    from transition_forecast import RATIOS, TransitionForecast

    class BridgePlanner(base):
        bridge = None
        bridge_forecast = None
        next_bridge_probe = -1.

        def setup_bridge(self, kind, pose, time, edge, cmd, previous):
            from heading_nav import ground_height

            ev, nav, data = self.ev, self.nav, self.ev.A.data
            x, y, z = map(float, data.qpos[:3])
            events = nav.events[-20:]
            if kind == "valley":
                if previous is None or not .85 <= previous[2] <= .92:
                    return
                heading = float(previous[3])
                profiles = [(.04,.88,heading), (.032,.88,heading), (.038,1.,0.),
                            (.04,1.24,0.), (.055,1.24,heading)]
                required, max_tilt = .285, 47.
            elif kind == "runout":
                recent = next((e for e in reversed(events) if e["event"] == "descent_flat_speed_handoff"
                               and e.get("edge") == list(edge)), None)
                if (not recent or not .80 <= time-recent["time_s"] <= 4.5 or previous is None
                        or not .031 <= previous[0] <= .042):
                    return
                profiles = [(.055,1.,0.), (.062,1.05,0.), (.055,1.12,0.)]
                required, max_tilt = .37, 43.
            else:
                recovered = any(e["event"] == "dual_friction_recovery" and e.get("edge") == list(edge)
                                and 0. <= time-e["time_s"] <= .75 for e in events)
                if not recovered:
                    return
                profiles = [(.058,1.32,0.), (.052,1.24,0.), (.062,1.24,0.), (.058,1.12,0.)]
                required, max_tilt = .32, 44.
            heights = [ground_height(x+d,y,z+.35) for d in (-.15,0.,.10,.23,.34,.48,.60)]
            if not terrain_window(kind, heights):
                return
            self.next_bridge_probe = time+.045
            if self.bridge_forecast is None:
                self.bridge_forecast = f = TransitionForecast(ev)
            else:
                f = self.bridge_forecast
            state = f.snapshot()
            actor = self.preview.actor
            lane = float(np.rint(y)*1.08)
            for speed, cadence, reference in profiles:
                proposal = speed, 0., cadence, reference
                rows = [f.roll(state, float(actor.phase), actor.actions.copy(), proposal, ratio, 325, lane)[0]
                        for ratio in RATIOS]
                if not safe_result(rows, required+.015, lane, max_tilt):
                    continue
                nav.event("v101_bridge_enter", time, pose, edge=list(edge), kind=kind,
                          profile=list(proposal), advance_m=required,
                          forecast_min_advance_m=min(r["dx"] for r in rows),
                          forecast_max_tilt_deg=max(r["peak"] for r in rows))
                return dict(edge=edge, kind=kind, x=x, until=time+6.5, advance=required, profile=proposal)

        def command(self, pose, time, hits=None):
            previous = self.previous_profile
            cmd = super().command(pose,time,hits)
            nav, data = self.nav, self.ev.A.data
            edge = tuple(nav.path[:2])
            kind = CONNECTORS.get(edge)
            eligible = (kind is not None and nav.return_to is None and cmd.vx >= .014
                        and abs(cmd.yaw_rate) < .005 and nav.heading_reference is not None
                        and abs(pose[2]) < .30)
            if self.bridge:
                b = self.bridge
                current_x = float(data.qpos[0])
                if not eligible or b["edge"] != edge or time >= b["until"] or current_x-b["x"] >= b["advance"]:
                    nav.event("v101_bridge_exit",time,pose,edge=list(b["edge"]),kind=b["kind"],
                              advance_m=current_x-b["x"], reached=current_x-b["x"]>=b["advance"])
                    self.bridge = self.pulse = None
                    self.next_bridge_probe = time+.60
            if (not self.bridge and eligible and time>=self.next_bridge_probe
                    and sum(map(bool,self.ev.A.contacts())) in (1,2)):
                self.bridge = self.setup_bridge(kind,pose,time,edge,cmd,previous)
            if not self.bridge:
                return cmd
            speed, lateral, cadence, heading = profile = self.bridge["profile"]
            self.hold = self.toe_walk = self.continuation = None
            nav.phase_rate, nav.heading_reference, nav.toe_manages_pace = cadence, heading, True
            nav.forward_command = speed
            self.pulse = np.zeros_like(self.preview.actor.actions[0]), speed, lateral, cadence, heading, time+.02
            self.profile_edge, self.previous_profile = edge, profile
            return replace(cmd,vx=speed,vy=lateral,yaw_rate=0.)

    return BridgePlanner


def main():
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--tools",type=lambda p:Path(p).resolve(),required=True)
    args,_ = cli.parse_known_args()
    sys.path.insert(0,str(args.tools))
    import run_climb_continuation as climb
    import run_three_rounds as rounds

    run = rounds.main

    def with_bridges():
        # V100 has installed its planner by the time it invokes this entry.
        with patch.object(climb,"ContinuationPlanner",planner_with_bridges(climb.ContinuationPlanner)):
            return run()

    with patch.object(rounds,"main",with_bridges):
        sys.argv.append("--finish-yaw-fallback")
        return v100.main()


if __name__ == "__main__":
    main()
