"""Select recovery only inside measured transition geometry on the fixed course."""

from unittest.mock import patch

import run_wave_v101_transition_bridges as v101
from run_wave_v102_crest_bridge import crest_window


def main():
    make = v101.planner_with_bridges

    def extended(base):
        parent = make(base)
        from transition_forecast import RATIOS, TransitionForecast

        class SelectiveRecovery(parent):
            crest_probes = 0

            def setup_bridge(self, kind, pose, time, edge, cmd, previous):
                if kind == "runout" and (previous is None or previous[3] > -.015):
                    # Do not recenter the successful positive-heading runout.
                    return
                if kind != "crest":
                    return super().setup_bridge(kind,pose,time,edge,cmd,previous)
                from heading_nav import ground_height

                ev, nav, data = self.ev, self.nav, self.ev.A.data
                x, y, z = map(float, data.qpos[:3])
                heights = [ground_height(x+d,y,z+.35) for d in (-.15,0.,.10,.23,.34,.48,.60)]
                if None in heights:
                    return
                rear,under,near,mid,_,_,far=heights
                late = (.019 <= under-rear <= .024 and .011 <= near-under <= .015
                        and .009 <= mid-under <= .019 and -.039 <= far-under <= -.031)
                if not (crest_window(heights) or late):
                    return
                if self.applied_cadence is None or not 1.17 <= self.applied_cadence <= 1.29:
                    return
                if previous is None or not .085 <= float(previous[3]) <= .18:
                    return
                if self.crest_probes >= 85:
                    return
                self.crest_probes += 1
                self.next_bridge_probe = time+.019
                if self.bridge_forecast is None:
                    self.bridge_forecast = TransitionForecast(ev)
                forecast = self.bridge_forecast
                state = forecast.snapshot()
                actor = self.preview.actor
                previous_heading = float(previous[3]) if previous else float(nav.heading_reference)
                profiles = ((.058,0.,1.24,0.), (.058,0.,1.24,previous_heading),
                            (.052,0.,1.24,0.), (.062,0.,1.24,0.))
                for proposal in profiles:
                    rows = [forecast.roll(state,float(actor.phase),actor.actions.copy(),proposal,r,325,-1.08)[0]
                            for r in RATIOS]
                    if not v101.safe_result(rows,.465,-1.08,46.):
                        continue
                    nav.event("v101_bridge_enter",time,pose,edge=list(edge),kind=kind,
                              profile=list(proposal),advance_m=.44,probes=self.crest_probes,
                              forecast_min_advance_m=min(r["dx"] for r in rows),
                              forecast_max_tilt_deg=max(r["peak"] for r in rows))
                    return dict(edge=edge,kind=kind,x=x,until=time+6.5,advance=.44,profile=proposal)
                if self.crest_probes in (1,10,30,60):
                    nav.event("v103_crest_probe_rejected",time,pose,edge=list(edge),attempt=self.crest_probes)

        return SelectiveRecovery

    with patch.dict(v101.CONNECTORS,{("A3_cross","A3_exit"):"crest"}):
        with patch.object(v101,"planner_with_bridges",extended):
            return v101.main()


if __name__ == "__main__":
    main()
