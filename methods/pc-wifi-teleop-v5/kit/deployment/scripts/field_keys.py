"""Shared PC/board key contract. Commands are (body vx, body vy, yaw rate)."""
import numpy as np
from collections import deque
from pilot_skills import Intent


from keymap import classify, MOTION, VALID

class FieldIntent(Intent):
    def __init__(self, grade=0, fast=False):
        super().__init__(grade)
        self.grade=grade
        self.fast=fast
        self.floor_confirmed=True
        self.dance_latch=False
        self.previous='idle'
        self.motion='idle'
        self.locked=False
        self.last_move_end=-1e9
        self.last_motion=None
        self.turn_sign=0
        self.turn_start=0.
        self.turn_yaw=0.
        self.arc_yaw=0.
        self.settle_until=None
        self.yaw_window=deque(maxlen=128)
        self.opposite_since=None

    def cancel(self):
        super().cancel()
        self.dance_latch=False
        self.turn_sign=0
        self.arc_yaw=0.
        self.motion='idle'
        self.settle_until=None
        self.opposite_since=None

    def receive(self,name,now):
        if name not in VALID: raise ValueError('Unknown key state')
        if name=='quit': raise KeyboardInterrupt('Operator stop')
        prev,self.previous=self.previous,name
        if name=='idle':
            if self.motion in MOTION: self.last_move_end=now
            self.motion='idle'; self.last_v=0.; self.locked=False
            self.settle_until=None
            return False
        if name in ('conflict','brake'):
            if self.motion in MOTION: self.last_move_end=now
            self.cancel(); self.locked=True
            return False
        if self.locked: return False
        if name=='arm':
            if self.motion in MOTION: self.last_move_end=now
            self.cancel()
            return prev=='idle'
        if name=='dance':
            if prev=='idle' and now-self.last_move_end>=2.0:
                # Tab is the operator's confirmation of level ground, not a terrain sensor.
                self.dance_latch=not (self.dance_latch and not self.dance_blocked)
                self.floor_confirmed=True; self.mode='flat'; self.dance_blocked=False
            elif prev!='dance':
                self.last_move_end=now
                self.cancel(); self.locked=True
            return False
        if self.dance_latch and not self.dance_blocked:
            self.cancel(); self.locked=True; return False
        self.dance_latch=False
        flat={'arcL','arcR','forward','left','right'}
        # A fresh, conflict-free flat request may reverse after a neutral dwell.
        # No key is queued: elapsed time alone (commands()) cannot start motion.
        if self.settle_until is not None and name in flat|{'back'}:
            if now < self.settle_until:return False
            self.settle_until=None
        if self.last_motion and name!=self.last_motion and not ({name,self.last_motion}<=flat):
            if self.motion!='idle' or now-self.last_move_end<.4:
                if {name,self.last_motion}<=flat|{'back'}:
                    stop=now if self.motion!='idle' else self.last_move_end
                    self.cancel();self.last_move_end=stop;self.settle_until=stop+.4
                    return False
                self.last_move_end=now; self.cancel(); self.locked=True; return False
        if name in ('up','down') and self.grade!=1:
            self.cancel(); self.locked=True; return False
        self.motion=self.last_motion=name
        self.mode={'up':'up','down':'down'}.get(name,'flat')
        self.floor_confirmed=self.mode=='flat'
        return False

    def commands(self,now,speeds):
        cmd=np.zeros(3,dtype=np.float32)
        n=self.motion
        if not n.startswith('arc'): self.arc_yaw=0.
        if n in ('forward','back','up','down','arcL','arcR'):
            self.key='s' if n=='back' else 'w'; self.expiry=now+.05
            cap=.035 if self.fast and n=='forward' else speeds[0]
            if n.startswith('arc'): cap=min(cap,.020)
            cmd,_=self.request(now,(cap,*speeds[1:]))
        if n in ('sideL','sideR'): cmd[1]=min(.020,speeds[2])*(1 if n=='sideL' else -1)
        if n in ('left','right','arcL','arcR'):
            sign=1 if n in ('left','arcL') else -1
            if n.startswith('arc'):
                if self.arc_yaw*sign<0:self.arc_yaw=0.
                self.arc_yaw+=float(np.clip(sign*min(.06,speeds[3])-self.arc_yaw,-.006,.006))
                cmd[2]=self.arc_yaw
            else:cmd[2]=sign*speeds[3]
        return cmd,self.dance_latch and not self.dance_blocked

    def heading_turn(self,cmd,heading,now,limit):
        # Stop on sustained-command wrong-way yaw, not on ordinary IMU jitter.
        sign=int(np.sign(cmd[2]))
        if sign!=self.turn_sign or not sign:
            self.turn_sign,self.turn_start,self.turn_yaw=sign,now,heading
            self.yaw_window.clear();self.yaw_window.append((now,sign*heading));self.opposite_since=None
        elif now-self.turn_start>=.30 and sign*(heading-self.turn_yaw)<-np.deg2rad(5):
            raise RuntimeError('Measured yaw opposite to requested turn by >5 deg')
        else:
            # Relative IMU yaw is unwrapped. Earlier completed turns must not
            # conceal a sustained reversal later in the same held command.
            cur=sign*heading
            self.yaw_window.append((now,cur))
            while len(self.yaw_window)>1 and self.yaw_window[1][0]<=now-1.6:
                self.yaw_window.popleft()
            stamp,early=self.yaw_window[0]
            if now-stamp>=1.59 and early-cur>np.deg2rad(5):
                if self.opposite_since is None:self.opposite_since=now
                elif now-self.opposite_since>=.30:
                    raise RuntimeError('Sustained yaw opposite to held turn by >5 deg')
            else:self.opposite_since=None
        return cmd
