"""Only for the no-hardware stop experiment. No extra gait command on key release."""
import numpy as np

class NativeRelease:
    def __init__(self,p):
        self.policy=p;self.previous='idle';self.at=None;self.t=0.
        target=p.target
        def convert(action):
            if self.at is None or np.any(action):return target(action)
            alpha=min(1.,max(0.,(self.t-self.at+.02)/.45))
            v=self.start+alpha*(p.default-self.start)
            bound=p.contract['max_motor_velocity']*p.contract['dt']
            return np.clip(np.clip(v,p.targets-bound,p.targets+bound),*p.limits.T).astype(np.float32)
        p.target=convert
    def input(self,key,t):
        self.t=t
        if key=='idle' and self.previous in ('forward','back','up','down','arcL','arcR','left','right','sideL','sideR'):
            self.at=t;self.start=self.policy.targets.copy()
        elif key!='idle':self.at=None
        self.previous=key
