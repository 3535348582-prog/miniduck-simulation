"""One outstanding board challenge: delayed/queued PC commands cannot extend a lease."""
import os
import secrets
import sys
import time
from types import SimpleNamespace as NS
from field_keys import FieldIntent,VALID


class Lease:
    def __init__(self,timeout=.25):
        self.timeout=timeout; self.pending=None; self.sent=None; self.last=None
    def issue(self,t):
        self.check(t)
        if self.pending is not None: return None
        self.pending=secrets.token_hex(12); self.sent=t
        if self.last is None: self.last=t
        return self.pending
    def check(self,t):
        if self.last is not None and t-self.last>=self.timeout:
            raise RuntimeError('PC heartbeat timeout')
    def accept(self,line,t):
        self.check(t)
        parts=line.split()
        if (len(parts)!=2 or not self.pending or parts[0]!=self.pending or
                t-self.sent>=self.timeout or parts[1] not in VALID):
            raise RuntimeError('Invalid/expired PC key frame')
        self.last,self.pending=t,None
        return parts[1]


class WifiKeyboard:
    def __init__(self,speeds,grade,fast,blocked=()):
        self.speeds=speeds
        self.command_timeout=.25
        self.intent=FieldIntent(grade,fast)
        self.lease=Lease(self.command_timeout)
        self.fd=sys.stdin.fileno()
        os.set_blocking(self.fd,False)
        # Do not let an unread SSH output pipe stall the motor loop/watchdog.
        os.set_blocking(sys.stdout.fileno(),False)
        self.buf=b''; self.dance_requested=False
        self.blocked=set(blocked); self.last_rejected=None
        self.force_pause=False
        self.last_status=(None,-1e9); self.raw_name='idle'
        self.valid_frames=0; self.ack_at=None; self.max_gap_ms=0.; self.held_since=None
    def link_metrics(self,now):
        return dict(valid_frames=self.valid_frames,held_s=round(now-self.held_since,2) if self.held_since is not None else 0.,
                    max_gap_ms=round(self.max_gap_ms,1),ack_age_ms=round(1000*(now-self.ack_at),1) if self.ack_at is not None else None)
    def status(self,now,motion,why,cmd,packet,targets):
        import json, math
        state=('blocked' if self.last_rejected else 'release_keys' if self.intent.locked else
               'neutral_dwell' if self.intent.settle_until is not None else why)
        label=self.raw_name, motion, state
        prev,last=self.last_status
        if label!=prev or now-last>=.25:
            self.last_status=label,now
            print('@FIELD '+json.dumps(dict(requested=self.raw_name,mode=motion,
                state=state, **self.link_metrics(now), command=[round(float(x),3) for x in cmd],
                imu_yaw_deg=round(math.degrees(packet['heading']),1),
                joint_error_rad=round(max(abs(float(x-y)) for x,y in zip(packet['q'],targets)),3))),
                flush=True)
    def get_last_command(self):
        now=time.monotonic()
        self.lease.check(now)
        try: chunk=os.read(self.fd,1024)
        except BlockingIOError: chunk=None
        if chunk==b'': raise ConnectionError('PC disconnected')
        arm=False
        self.force_pause=False
        if chunk:
            self.buf+=chunk
            if len(self.buf)>128: raise ValueError('Oversize PC key frame')
            if b'\n' in self.buf:
                line,self.buf=self.buf.split(b'\n',1)
                name=self.lease.accept(line.decode('ascii'),now)
                if self.ack_at is not None:self.max_gap_ms=max(self.max_gap_ms,(now-self.ack_at)*1000)
                if self.held_since is None or name!=self.raw_name:self.held_since=now
                self.ack_at=now;self.valid_frames+=1
                self.raw_name=name
                self.force_pause=name=='brake' or (name=='arm' and self.intent.previous not in ('idle','arm'))
                if name in self.blocked:
                    if self.last_rejected!=name: print('NOT ENABLED in this session:',name,flush=True)
                    self.last_rejected=name
                    name='conflict'
                else:self.last_rejected=None
                arm=self.intent.receive(name,now)
        token=self.lease.issue(now)
        if token: print('@DUCK2 '+token,flush=True)
        command,self.dance_requested=self.intent.commands(now,self.speeds)
        return command,NS(A=NS(triggered=arm)),None,None
    def stop(self): self.intent.cancel()
