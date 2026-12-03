"""Dry-run low-dimensional walking commands in detached MuJoCo worlds."""

from copy import copy
from unittest.mock import patch

RATIOS = (.92, 1., .90)

class TransitionForecast:
    def __init__(self, ev, descent=False):
        import numpy as np
        from run_climb_continuation import ClimbForecast
        from slope_preview import STATE
        from probe_finish_and_climb import native_tick, restore

        self.ev, self.np, self.descent = ev, np, descent
        self.native_tick, self.restore, self.state_type = native_tick, restore, STATE
        self.actor = ClimbForecast(ev).actor
        model = ev.A.model
        self.state_size = ev.mujoco.mj_stateSize(model, STATE)
        self.world_models = {ratio: copy(model) for ratio in RATIOS}
        for ratio, trial in self.world_models.items():
            for geom in set(ev.A.feet) | set(ev.A.ground):
                trial.geom_friction[geom, 0] *= ratio
        self.world_data = {ratio: ev.mujoco.MjData(trial) for ratio, trial in self.world_models.items()}

    def snapshot(self):
        ev = self.ev
        state = self.np.empty(self.state_size)
        ev.mujoco.mj_getState(ev.A.model, ev.A.data, state, self.state_type)
        return state

    def candidates(self, profile, last, live_data, lane_y):
        np = self.np
        _, _, previous_rate, previous_heading = last
        # Score candidates around the live heading and the observed corridor axis.
        toward_lane = float(np.clip(.7 * (lane_y-live_data.qpos[1]) - .24*live_data.qvel[1], -.12, .12))
        if self.descent:
            return list(dict.fromkeys([last, profile] + [
                (speed, 0., rate, heading)
                for speed in (.030, .036, .042, .048)
                for rate in (1.0, 1.12, 1.24)
                for heading in (toward_lane, 0.)
            ]))
        return list(dict.fromkeys([last, profile] + [
            (speed, 0., rate, heading)
            for speed, rate in ((.036, 1.05), (.042, 1.12), (.046, 1.24), (.053, 1.24), (.058, 1.32), (.066, 1.40))
            for heading in (float(np.clip(toward_lane, previous_heading-.10, previous_heading+.10)),
                            float(np.clip(previous_heading, -.10, .10)))
        ] + [(float(np.clip(last[0], .032, .064)), 0., previous_rate, toward_lane)]))

    def roll(self, state, phase, actions, proposal, friction, ticks, lane_y):
        ev, actor, np = self.ev, self.actor, self.np
        speed, vy, cadence, heading = proposal
        with patch.object(ev.A, "model", self.world_models[friction]), patch.object(ev.A, "data", self.world_data[friction]):
            self.restore(ev, actor, state, phase, actions, 1.)
            start_x, start_y = map(float, ev.A.data.qpos[:2])
            peak = 0.
            for tick in range(ticks):
                tilt, fail = self.native_tick(ev, actor, (speed, vy, 0.), heading, cadence)
                peak = max(peak, tilt)
                if fail:
                    break
            end_x, end_y = map(float, ev.A.data.qpos[:2])
            end_state = np.empty(self.state_size)
            ev.mujoco.mj_getState(ev.A.model, ev.A.data, end_state, self.state_type)
            dx = end_x-start_x
            # Penalize motion away from the lane, residual lateral momentum and roll.
            side = max(0., abs(end_y-lane_y) - abs(start_y-lane_y))
            velocity = ev.A.data.qvel[:6].copy()
            score = (dx-.90*side-.0015*max(peak-23., 0.)
                     -.055*abs(velocity[1])-.017*max(-velocity[0], 0.))
            if self.descent:
                score -= .25*max(velocity[0]-.13, 0.) + .0012*max(peak-38., 0.)
            if fail or peak >= 53.:
                score -= .35 + .004*max(peak-53., 0.)
            return dict(dx=dx, x=end_x, y=end_y, peak=peak, failed=bool(fail), score=float(score),
                        velocity=velocity.tolist(), ticks=tick+1), end_state, actor.phase, actor.actions.copy()

    def rank(self, state, phase, actions, proposals, previous, ticks, lane_y):
        ranked = []
        for candidate in proposals:
            forecasts = [
                self.roll(state, phase, actions, candidate, ratio, ticks, lane_y)[0]
                for ratio in RATIOS
            ]
            jump = .0006*abs(candidate[2]-previous[2]) + .008*abs(candidate[3]-previous[3])
            score = min(row["score"] for row in forecasts) - jump
            ranked.append((score, candidate, forecasts))
        return ranked

