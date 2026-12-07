"""Replay V103 gait profiles only upon an operator cue (not terrain sensing).
Profiles taken from the measured bridges in the fixed-course acceptance file.
Do not import simulation into hardware or infer ground height from IMU alone.
"""
import numpy as np
# vx m/s, phase increment per accepted motor write. Keep *current* operator
# heading reference, not the archived absolute/map-dependent heading.
PROFILES={"crest":(.052,1.24),"crest_fast":(.058,1.24),"valley":(.032,.88),"runout":(.055,1.0),"plateau":(.058,1.32),"flat_fast":(.038,1.)}
PROFILES["flat_straight"]=PROFILES["flat_fast"]
PROFILES["flat_endurance"]=PROFILES["flat_fast"]
class ManualAssist:
    def __init__(self,name):
        self.name=name
        if name is not None and name not in PROFILES: raise ValueError(name)
        self.rate=1.
        self.active_ticks=0
        self.straight_w=False
    def command(self,motion,vec):
        self.rate=1.
        self.straight_w=False
        if self.name in ("flat_fast","flat_straight","flat_endurance"):
            # Human-selected level ground only. Never boost turns, slopes or reverse.
            if motion=="forward" and vec[0]>.01 and not np.any(vec[1:]):
                self.straight_w=self.name in ("flat_straight","flat_endurance")
                if not getattr(self,"last",0.): self.last=float(vec[0])
                self.last=min(PROFILES["flat_fast"][0],max(float(vec[0]),self.last+.0005))
                vec=vec.copy();vec[0]=self.last
            else:self.last=0.
            return vec
        if self.name and motion in ("forward","up","down") and vec[0]>.01 and not np.any(vec[1:]):
            speed,self.rate=PROFILES[self.name]
            vec=vec.copy()
            self.last=min(speed,getattr(self,"last",0.)+.002)
            vec[0]=max(vec[0],self.last) if self.last < speed else speed
        else:self.last=0.
        return vec
    def steering_observation(self,obs):
        # Keep raw IMU yaw and the original protective heading check untouched.
        # Only the actor aims at a slightly different relative heading while pure W is held.
        if not self.straight_w or self.name not in ("flat_straight","flat_endurance") or obs[6]<=.01 or np.any(obs[7:9]):return obs
        h=np.deg2rad(1.25 if self.name=="flat_endurance" else 2.)*float(np.clip((obs[6]-.01)/.028,0,1))
        ss,cc=map(float,obs[-2:])
        out=obs.copy()
        out[-2:]=[ss*np.cos(h)-cc*np.sin(h),cc*np.cos(h)+ss*np.sin(h)]
        return out
    def bind(self,policy):
        infer=policy.infer
        policy.infer=lambda obs:infer(self.steering_observation(obs))
        commit=policy.commit
        def write(action,target):
            phase=policy.phase
            commit(action,target)
            policy.phase=(phase+self.rate)%policy.contract["phase_period_steps"]
            if self.rate!=1. or getattr(self,"last",0.)>0.:self.active_ticks+=1
        policy.commit=write
