"""Replay V103 gait profiles only upon an operator cue (not terrain sensing).
Profiles taken from the measured bridges in the fixed-course acceptance file.
Do not import simulation into hardware or infer ground height from IMU alone.
"""
import numpy as np
# vx m/s, phase increment per accepted motor write. Keep *current* operator
# heading reference, not the archived absolute/map-dependent heading.
PROFILES={"crest":(.052,1.24),"crest_fast":(.058,1.24),"valley":(.032,.88),"runout":(.055,1.0),"plateau":(.058,1.32)}
class ManualAssist:
    def __init__(self,name):
        self.name=name
        if name is not None and name not in PROFILES: raise ValueError(name)
        self.rate=1.
        self.active_ticks=0
    def command(self,motion,vec):
        self.rate=1.
        if self.name and motion in ("forward","up","down") and vec[0]>.01 and not np.any(vec[1:]):
            speed,self.rate=PROFILES[self.name]
            vec=vec.copy()
            self.last=min(speed,getattr(self,"last",0.)+.002)
            vec[0]=max(vec[0],self.last) if self.last < speed else speed
        else:self.last=0.
        return vec
    def bind(self,policy):
        commit=policy.commit
        def write(action,target):
            phase=policy.phase
            commit(action,target)
            policy.phase=(phase+self.rate)%policy.contract["phase_period_steps"]
            if self.rate!=1. or getattr(self,"last",0.)>0.:self.active_ticks+=1
        policy.commit=write
