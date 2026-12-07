"""Real-hardware adapter: declared terrain, expiring operator intent, original dance."""
import math
import numpy as np
from control.victory_dance_10s import VictoryDance10


class Intent:
    def __init__(self, max_grade=10):
        self.max_grade = max_grade
        self.mode = 'flat'
        self.grade = 1
        self.key = ''
        self.expiry = -math.inf
        self.floor_confirmed = False
        self.dance_blocked = False
        self.last_v = 0.
        self.turn_key, self.turn_goal = None,None

    def cancel(self):
        self.key = ''
        self.expiry = -math.inf
        self.last_v = 0.
        self.turn_key, self.turn_goal = None,None

    def feed(self, keys, now, timeout):
        # Never consume a stop in a burst and then replay buffered motion.
        if any(k in ('\x03','\x1b') for k in keys):
            raise KeyboardInterrupt()
        stop = next((k for k in keys if k.lower() in ('0',' ','p')), None)
        if stop:
            self.cancel()
            return [stop]
        for k in keys:
            k = k.lower()
            if k in 'funcr' or k in '123456789t':
                self.cancel()
                if k in '123456789t':
                    self.grade = 10 if k == 't' else int(k)
                else:
                    if k == 'r' and (self.mode not in ('flat','sprint') or not self.floor_confirmed):
                        continue
                    self.mode = {'f':'flat','u':'up','n':'down','c':'crest','r':'sprint'}[k]
                    self.floor_confirmed = k in 'fr'
                    self.dance_blocked = False
                continue
            if k in 'wsadqegjl':
                self.key, self.expiry = k, now+timeout
        return []

    def request(self, now, speeds):
        v,back,side,yaw = speeds
        active = self.key if now < self.expiry else ''
        cmd = [0.,0.,0.]
        # Reference corridor_speed: .071 flat / .056 climb / .037 descend.
        # Relative pacing only. Hardware velocity is capped by the operator,
        # not inferred from body pitch or the simulator's privileged raycast.
        ratio = {'flat':.85,'sprint':1.,'up':.056/.071,'down':.037/.071,'crest':0.}[self.mode]
        if self.mode in ('up','down'):
            ratio *= 1. - .2*(self.grade-1)/9
        if self.mode in ('up','down') and self.grade > self.max_grade:
            self.last_v=0.
            return np.zeros(3,dtype=np.float32),False
        if self.mode != 'crest' and active in ('w','s'):
            # Any released/reversed command first discards earlier momentum.
            sign = 1 if active=='w' else -1
            old = max(0., self.last_v*sign)
            cap = v if sign==1 else back
            # The official actor treats |command| <= .01 as idle.
            goal = min(cap,max(.012,ratio*cap))
            cmd[0] = sign*min(goal,old+.002)
        elif self.mode in ('flat','sprint') and active in ('q','e','a','d'):
            if active in 'qe': cmd[2] = yaw*(1 if active=='q' else -1)
            else: cmd[1] = side*(1 if active=='a' else -1)
        self.last_v = cmd[0]
        dance = active=='g' and self.mode=='flat' and self.floor_confirmed and not self.dance_blocked
        return np.array(cmd,np.float32),dance

    def heading_turn(self, cmd, heading, now, limit):
        # Port Navigator.steer's 1.9 yaw gain to a measured, relative IMU
        # heading; no absolute yaw, XY pose, or automatic route is assumed.
        k=self.key
        if k not in ('j','l') or self.mode!='flat' or now>=self.expiry:
            self.turn_key,self.turn_goal=None,None
            return cmd
        if k!=self.turn_key:
            self.turn_key,self.turn_goal=k,heading+(1 if k=='j' else -1)*math.pi/6
        diff=self.turn_goal-heading
        err=math.atan2(math.sin(diff),math.cos(diff))
        cmd=cmd.copy()
        cmd[2]=np.clip(1.9*err,-limit,limit) if abs(err)>math.radians(3) else 0.
        return cmd


def pilot_keyboard_class():
    from mini_bdx_runtime.keyboard_controller import KeyboardController
    import time
    class PilotKeyboard(KeyboardController):
        def __init__(self,*args,speeds,max_grade,**kwargs):
            super().__init__(*args,**kwargs)
            self.intent, self.speeds, self.dance_requested = Intent(max_grade),speeds,False

        def _drain_keys(self):
            old=self.intent.mode,self.intent.grade
            keys=self.intent.feed(super()._drain_keys(),time.monotonic(),self.command_timeout)
            if old!=(self.intent.mode,self.intent.grade):
                print(f'Mode: {self.intent.mode}; declared ramp: {self.intent.grade} deg; session limit: {self.intent.max_grade}',flush=True)
            return keys

        def get_last_command(self):
            _,buttons,p,y=super().get_last_command()
            cmd,self.dance_requested=self.intent.request(time.monotonic(),self.speeds)
            return cmd,buttons,p,y
    return PilotKeyboard


class Celebration:
    def __init__(self, policy):
        self.samples = VictoryDance10(policy.default,policy.limits).trajectory()
        self.i = 0
        self.active = False
        self.ready_since = None
        self.confirm_since = None

    def choose(self, want, idle, at_home, now, policy, packet, intent):
        # A single terminal 'G' must not start the dance during the OS's
        # initial key-repeat delay. Require a continuing stream of key repeats.
        self.confirm_since = (now if self.confirm_since is None else self.confirm_since) if want and idle else None
        if self.active and not (want and idle):
            self.active=False
            intent.dance_blocked=True
            self.ready_since=None
        if not self.active:
            if idle and at_home and intent.mode=='flat' and intent.floor_confirmed:
                if self.ready_since is None: self.ready_since=now
            else: self.ready_since=None
            if (self.confirm_since is not None and now-self.confirm_since>=.32
                    and self.ready_since is not None and now-self.ready_since>=2):
                self.active=True
                self.i=0
            else: return None
        # This gentle template is a two-foot exercise, not a jump. Loss of
        # support while executing it stops the session through the stock finally.
        if not np.all(packet['contacts']==1):
            raise RuntimeError('Dance lost two-foot support')
        if self.i>=len(self.samples) and not at_home:
            raise RuntimeError('Post-dance hold unstable')
        sample = self.samples[self.i].target if self.i<len(self.samples) else policy.default
        delta=policy.contract['max_motor_velocity']*policy.contract['dt']
        return np.clip(np.clip(sample,policy.targets-delta,policy.targets+delta),policy.limits[:,0],policy.limits[:,1])

    def written(self,intent):
        self.i+=1
        if self.i>=len(self.samples)+100:
            self.active=False
            self.ready_since=None
            intent.dance_blocked=True
