"""Attended V35 pivot/arc candidates. Joint order, pose limits and servo slew stay in HeadingPolicy."""
from functools import lru_cache
from collections import deque
from pathlib import Path
import hashlib
import numpy as np
from mirror_turn import V35, legs, observation

@lru_cache(maxsize=1)
def load_table():
    return _checked('pivot_v4.npz','794fd11250ea3fd2c5d9de548f4a885728d64245ea9c45d31ed5d87f16eb6ed6')

@lru_cache(maxsize=1)
def load_sustain():
    return _checked('pivot_sustain_v5.npz','d6f58ef2018017332614366439b36ffaaea7ce755836986d9e1b7fddce2bcf8e')

def _checked(name,digest):
    p=Path(__file__).parent/'control'/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
        raise ValueError('Pivot table integrity mismatch')
    with np.load(p,allow_pickle=False) as f:
        a=f['table']
    if a.shape!=(50,10) or not np.isfinite(a).all() or np.max(np.abs(a))>1:
        raise ValueError('Invalid pivot reference')
    a.setflags(write=False)
    return a

def reset_turn(p):
    p._turn_v3=None

def accepted_tick(p):
    st=getattr(p,'_turn_v3',None)
    if st is not None:
        if st[0]=='arcL' and len(st)>3:
            st[3].append((getattr(p,'_sample_time',st[1]*p.contract['dt']),p.heading))
        st[1]+=1

def field_infer(p,o,key):
    st=getattr(p,'_turn_v3',None)
    if p.contract['onnx_sha256']==V35 and key=='forward' and st is not None and st[0] in ('arcR','exitR'):
        if st[0]=='arcR':
            st=p._turn_v3=['exitR',0,None]
        if st[1]<25:
            # Keep the same (mirrored) support-leg convention when D is released
            # with W held. Give the straight actor authority over the next 0.5 s.
            w=1.-st[1]/25.
            return (1-w)*p.infer(o)+w*legs(p.infer(observation(o)))
    if p.contract['onnx_sha256']==V35 and key in ('forward','back'):
        if st is None or st[0]!=key:
            entry=o[29:39].copy() if key=='forward' and st and st[0]=='arcL' else None
            st=p._turn_v3=[key,0,entry]
        direct=p.infer(o)
        # Let the native actor acquire stance before symmetric steady tracking.
        # This does not delay the command: the original actor drives from tick 1.
        if key=='forward' and st[2] is not None and st[1]+1<4:
            u=(st[1]+1)/4.
            return ((1-u)*st[2]+u*direct).astype(np.float32)
        w=(.42*np.clip(st[1]/12.,0.,1.) if key=='back' else
           .5*np.clip((st[1]-2*p.contract['phase_period_steps'])/12.,0.,1.))
        if w==0:return direct
        mirrored=observation(o)
        mirrored[71:73]*=-1  # a leg swap swaps the gait clock by half a cycle
        return ((1-w)*direct+w*legs(p.infer(mirrored))).astype(np.float32)
    if p.contract['onnx_sha256']!=V35 or key not in ('left','right','arcL','arcR'):
        reset_turn(p)
        return p.infer(o)
    sign=1 if key in ('arcL','left') else -1
    if st is None or st[0]!=key:
        st=p._turn_v3=[key,0,o[29:39].copy()]
        if key=='arcL':st.append(deque(maxlen=50))
    ticks=st[1]; t=ticks*p.contract['dt']; n=ticks+1
    if key.startswith('arc'):
        a=p.infer(o if sign>0 else observation(o))
        ref=a.copy() if sign>0 else legs(a)
        ref[[0,5]]-=sign*(.55+.22*np.exp(-max(0.,t-.15)/.28))*min(1.,(t+.02)/.12)
    else:
        table=load_table()
        lag=14 if np.max(np.abs(st[2]))>.05 else 0
        idx=max(0,n-lag-1)%len(table)
        ref=table[idx] if n>lag else np.zeros(10)
        # After five successful gait cycles, centre sustained rotation over
        # both feet. Crossfade over one full cycle; never finish a turn after release.
        w=np.clip((ticks-5*len(table))/len(table),0,1)
        if w:ref=ref+w*(load_sustain()[idx]-ref)
        if sign<0: ref=legs(ref)
        blend=min(1.,n/7)
        ref=st[2]*(1-blend)+ref*blend
        ref[[0,5]]-=sign*(.25+.31*np.exp(-max(0.,t-.12)/.30))*min(1.,n/5)
    ref=np.clip(ref,-1,1).astype(np.float32)
    if key=='arcL' and ticks>=500 and len(st[3])==50:
        stamp,prior=st[3][0];dt=getattr(p,'_sample_time',ticks*p.contract['dt'])-stamp
        if .7<=dt<=1.5:
            rate=(p.heading-prior)/dt
            trim=np.clip(.5*(.08-rate),-.18,.25)*min(1.,(ticks-500)/50)
            ref[[0,5]]-=trim
    return np.clip(ref,-1,1).astype(np.float32)
