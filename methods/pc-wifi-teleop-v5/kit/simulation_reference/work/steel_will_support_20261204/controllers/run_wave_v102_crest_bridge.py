"""Add a forecasted A3 crest handoff to the V101 transition bridge experiment."""

from unittest.mock import patch

import run_wave_v101_transition_bridges as v101


def crest_window(heights):
    if None in heights:
        return False
    rear, under, near, middle, shoulder, _, far = heights
    return (.018 <= under-rear <= .027 and .013 <= near-under <= .017
            and .019 <= middle-under <= .031 and shoulder-under >= .010
            and -.024 <= far-under <= -.012)


def main():
    make = v101.planner_with_bridges

    def extended(base):
        parent = make(base)
        from transition_forecast import RATIOS, TransitionForecast

        class CrestBridge(parent):
            def setup_bridge(self, kind, pose, time, edge, cmd, previous):
                if kind != "crest":
                    return super().setup_bridge(kind, pose, time, edge, cmd, previous)
                from heading_nav import ground_height

                if previous is None or not .055 <= previous[0] <= .067 or not 1.20 <= previous[2] <= 1.27:
                    return
                ev, nav, data = self.ev, self.nav, self.ev.A.data
                x, y, z = map(float, data.qpos[:3])
                heights = [ground_height(x+d,y,z+.35) for d in (-.15,0.,.10,.23,.34,.48,.60)]
                if not crest_window(heights):
                    return
                self.next_bridge_probe = time+.045
                if self.bridge_forecast is None:
                    self.bridge_forecast = TransitionForecast(ev)
                forecast = self.bridge_forecast
                state = forecast.snapshot()
                actor = self.preview.actor
                for proposal in ((.052,0.,1.24,0.), (.058,0.,1.24,float(previous[3])),
                                 (.058,0.,1.24,0.), (.062,0.,1.24,0.)):
                    rows = [forecast.roll(state,float(actor.phase),actor.actions.copy(),proposal,ratio,325,-1.08)[0]
                            for ratio in RATIOS]
                    if not v101.safe_result(rows,.465,-1.08,46.):
                        continue
                    nav.event("v101_bridge_enter",time,pose,edge=list(edge),kind=kind,
                              profile=list(proposal),advance_m=.44,
                              forecast_min_advance_m=min(r["dx"] for r in rows),
                              forecast_max_tilt_deg=max(r["peak"] for r in rows))
                    return dict(edge=edge,kind=kind,x=x,until=time+6.5,advance=.44,profile=proposal)

        return CrestBridge

    with patch.dict(v101.CONNECTORS,{("A3_cross","A3_exit"):"crest"}):
        with patch.object(v101,"planner_with_bridges",extended):
            return v101.main()


if __name__ == "__main__":
    main()
