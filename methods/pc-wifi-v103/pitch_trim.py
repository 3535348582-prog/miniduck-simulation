"""Experimental 50 Hz IMU pitch feedback for held W only. Not a grade detector."""
import math
import numpy as np

class PitchTrim:
    def __init__(self):
        self.pitch = self.t = self.last_pitch = self.last_t = None
        self.trim = 0.
    def sample(self, gravity, t):
        g = np.asarray(gravity, dtype=np.float64)
        if g.shape != (3,) or not np.isfinite(g).all() or not 7 < np.linalg.norm(g) < 12 or not math.isfinite(t):
            raise ValueError("Bad pitch feedback sample")
        if self.t is not None and (t <= self.t or t-self.t > .08):
            raise ValueError("Stale or reordered pitch feedback")
        raw = math.degrees(math.atan2(-g[0], math.hypot(g[1],g[2])))
        self.pitch = raw if self.pitch is None else self.pitch + .18*(raw-self.pitch)
        self.t = t
    def idle(self):
        self.last_t = self.last_pitch = None
        self.trim = 0.
    def apply(self, action, motion):
        if motion != "forward":
            self.idle()
            return action
        if self.pitch is None or self.last_t is not None and self.t <= self.last_t:
            raise ValueError("No fresh pitch for this control tick")
        dt = .02 if self.last_t is None else self.t-self.last_t
        if abs(dt-.02) < 1e-6: dt = .02
        if dt > .08: raise ValueError("Pitch feedback interrupted")
        v = 0. if self.last_pitch is None else (self.pitch-self.last_pitch)/dt
        demand = np.clip(.10*(29.-self.pitch)-.002*v,-.8,1.)
        self.trim += float(np.clip(demand-self.trim,-1.25*dt,1.25*dt))
        out = action.copy()
        out[[4,9]] += self.trim
        self.last_t,self.last_pitch = self.t,self.pitch
        return np.clip(out,-1.,1.)
