"""Only for the no-hardware stop experiment. No extra gait command on key release."""
import numpy as np

class NativeRelease:
    def __init__(self,p):
        self.policy=p;self.previous='idle';self.at=None;self.t=0.
        self.previous_endurance_w=False;self.transition_s=.45
        target=p.target
        def convert(action):
            if self.at is None or np.any(action):return target(action)
            alpha=min(1.,max(0.,(self.t-self.at+.02)/self.transition_s))
            v=self.start+alpha*(p.default-self.start)
            bound=p.contract['max_motor_velocity']*p.contract['dt']
            return np.clip(np.clip(v,p.targets-bound,p.targets+bound),*p.limits.T).astype(np.float32)
        p.target=convert
    def input(self,key,t,profile=None):
        self.t=t
        if key=='idle' and self.previous in ('forward','back','up','down','arcL','arcR','left','right','sideL','sideR'):
            self.at=t;self.start=self.policy.targets.copy()
            # Select by the movement just released, not a new cue on the idle packet.
            self.transition_s=.60 if self.previous_endurance_w else .45
        elif key!='idle':self.at=None
        self.previous_endurance_w=key=='forward' and profile=='flat_endurance'
        self.previous=key
