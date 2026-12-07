"""Replay actual board loop with native MuJoCo sensors and held/changing keys. No hardware."""
import argparse, contextlib, io, json, math, sys, os
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'pc-wifi-teleop-v5'/'kit'
sys.path.insert(0,str(ROOT/'deployment/scripts'))
import field_pilot as fp
from field_keys import FieldIntent,classify

def setup(repo):
    global pv,mj
    sys.path[:0]=[str(repo/'training'),str(repo/'vendor')]
    import preview as pv
    mj=pv.mujoco
    xml=pv.MODEL.resolve();os.chdir(xml.parent);pv.MODEL=Path(xml.name)
def wrap(v):return math.atan2(math.sin(v),math.cos(v))

def run(model,key,lead,roll=0.,friction=1.,grade=0.,variant=None,duration=4.,release=.8, amplitude=1.,sequence=None,endurance=False,profile=None,ridge=None,operator=None,mark_cue=False,observe=None,soft_stop=False,pitch_trim=False):
    if sequence: duration=sum(length for name,length in sequence)
    from board import verify, MODEL
    verify()
    if model != 'v103': raise ValueError('V103 only')
    p=fp.HeadingPolicy.load(MODEL)
    from assist import ManualAssist
    import ridge as terrain
    assist=ManualAssist(profile); assist.bind(p)
    from release import NativeRelease
    easing=NativeRelease(p) if soft_stop else None
    sim=pv.Preview(None,[],[]) if ridge is None else terrain.make(pv,ridge);d=sim.data;m=sim.model; d.ctrl[:]=p.default
    for geom in [sim.floor,*sim.feet]:m.geom_friction[geom,0]*=friction
    def rotate(axis,deg):
        half=np.deg2rad(deg)/2; quat=np.zeros(4);quat[0]=np.cos(half);quat[axis+1]=np.sin(half);return quat
    surf=rotate(1,-grade);mat=np.zeros((3,3));mj.mju_quat2Mat(mat.ravel(),surf)
    m.geom_quat[sim.floor]=surf;m.geom_sameframe[sim.floor]=mj.mjtSameFrame.mjSAMEFRAME_NONE
    floor=m.geom_pos[sim.floor];d.qpos[:3]=floor+mat@(d.qpos[:3]-floor)
    mj.mju_mulQuat(d.qpos[3:7],surf,d.qpos[3:7].copy())
    mj.mju_mulQuat(d.qpos[3:7],d.qpos[3:7].copy(),rotate(0,roll))
    mj.mj_forward(m,d)
    track=fp.HeadingPolicy(p.contract)
    # The slope is real plane geometry. Only the measurement logger knows x/y.
    def grav():return d.site_xmat[sim.imu].reshape(3,3)[2]*9.81
    class Board:
        def get_data(self):return dict(gravity=grav(),gyro=sim.sensor('gyro'),accelero=sim.sensor('accelerometer'),relative_yaw=track.heading,sample_monotonic=d.time)
        def get_present_positions(self):return d.qpos[sim.qaddr].copy()
        def get_present_velocities(self):return d.qvel[sim.daddr].copy()
        def set_position_all(self,tar):d.ctrl[:]=[tar[j] for j in fp.JOINTS]
        def get(self):return sim.contacts()
        def turn_off(self):self.off=True
    board=Board();board.off=False
    class Clock:
        def monotonic(self):return float(d.time)
        def sleep(self,t):
            for j in range(round(t/.002)):
                mj.mj_step(m,d)
                if j%5==4:track.update_heading(sim.sensor('gyro'),grav(),d.time)
    clock=Clock(); trace=[]; base=None; start_key=0.; stop_key=0.; times=[]
    names={'arcL':'wa','arcR':'wd','left':'a','right':'d','forward':'w','back':'s','sideL':'q','sideR':'e','up':['shift','w'],'down':['shift','s']}
    names['idle']=''
    class Keys:
        command_timeout=.25;speeds=(.025,.020,.025,.20);dance_requested=False
        def __init__(self):self.intent=FieldIntent(1 if key in ('up','down') else 0);self.start=None
        def stop(self):pass
        def get_last_command(self):
            nonlocal start_key,stop_key
            t=d.time
            if self.start is None:self.start=t; ev='arm';start_key=t+1.3+lead;stop_key=start_key+duration
            elif t-self.start<1.3:ev='idle'
            elif t<start_key:ev='forward'
            elif t<stop_key:
                ev=classify(names[key])
                if sequence:
                    end=start_key
                    for segment,length in sequence:
                        end+=length
                        if t<end: ev=classify(names[segment]);break
            else:ev='idle'
            if mark_cue:
                # Evaluation-only stand-in for a human watching the approach/exit markers:
                # neither the physical board nor the live GUI reads position for terrain.
                assist.name=profile if .10<=d.qpos[0]<.98 else None
            if operator is not None:
                ev, assist.name=operator(sim,t)
                if assist.name is not None:
                    from assist import PROFILES
                    if assist.name not in PROFILES: raise ValueError("unknown terrain cue")
            if easing is not None: easing.input(ev,t,assist.name)
            if observe is not None: observe(sim,t,ev)
            arm=self.intent.receive(ev,t)
            vec,self.dance_requested=self.intent.commands(t,self.speeds)
            pose=[*d.qpos[:3],math.atan2(d.site_xmat[sim.imu,3],d.site_xmat[sim.imu,0])]
            trace.append((float(t),ev,*pose,track.heading))
            return assist.command(self.intent.motion,vec),NS(A=NS(triggered=arm)),None,None
    class Log:
        def __init__(self):self.rows=[]
        def write(self,s):
            if s.strip():self.rows.append(json.loads(s))
        def flush(self):pass
    log=Log();k=Keys();error=None;original=fp.field_infer
    from pitch_trim import PitchTrim
    trim=PitchTrim() if pitch_trim else None
    guard_original=fp.Guard
    guard_detail=None
    class MeasuredGuard(guard_original):
        def check(self,packet,targets,now):
            nonlocal guard_detail
            if trim is not None:
                trim.sample(packet["gravity"],now)
                if k.intent.motion!="forward": trim.idle()
            try:
                return super().check(packet,targets,now)
            except RuntimeError:
                err=np.abs(packet["q"]-targets)
                idx=int(np.argmax(err))
                guard_detail=dict(x_m=float(d.qpos[0]),time_s=float(now),joint=fp.JOINTS[idx],
                    joint_error_rad=float(err[idx]),
                    tracking_over_s=float(now-self.tracking_since) if self.tracking_since is not None else 0.,
                    tilt_delta_deg=float(np.max(np.abs(np.array([packet["pitch"],packet["roll"]])-self.attitude))),
                    tilt_over_s=float(now-self.tilt_since) if self.tilt_since is not None else 0.)
                raise
    fp.Guard=MeasuredGuard
    if trim is not None:
        if variant: raise ValueError("Compare one intervention at a time")
        fp.field_infer=lambda actor,obs,motion: trim.apply(original(actor,obs,motion),motion)
    if variant: fp.field_infer=variant(p,k,amplitude)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fp.run_keyboard(p,board,board,board,k,log,max_seconds=1.3+lead+duration+release+.02,clock=clock)
    except (RuntimeError,ValueError) as e:error=str(e)
    finally:fp.field_infer=original;fp.Guard=guard_original
    sel=[r for r in trace if r[0]>=start_key-1e-6 and r[0]<stop_key+.001]
    def metrics(sel):
        if len(sel)<2:return (0.,)*4
        arr=np.array([r[2:6] for r in sel]);ang=np.unwrap(arr[:,3]);delta=np.diff(arr[:,:2],axis=0)
        fwd=sum(np.cos(ang[:-1])*delta[:,0]+np.sin(ang[:-1])*delta[:,1])
        side=sum(-np.sin(ang[:-1])*delta[:,0]+np.cos(ang[:-1])*delta[:,1])
        return tuple(round(float(x),5) for x in (fwd,side,np.linalg.norm(arr[-1,:2]-arr[0,:2]),np.rad2deg(ang[-1]-ang[0])))
    fwd,side,drift,yaw=metrics(sel); post=metrics([r for r in trace if r[0]>=stop_key-1e-6])
    rows=[r for r in log.rows if r.get('event')=='control' or r.get('key_motion') is not None]
    steps=sum(r.get('gait_active',False) and r.get('key_motion')==key for r in rows)
    full=error is None and steps>=int(duration*50)-8 and post[2]<=.025
    if key in ('arcL','arcR','left','right'):
        sign=1 if key in ('arcL','left') else -1
        ok=(full and sign*yaw>=8 and sign*(yaw+post[3])>=8 and
            (fwd>=.025 if key.startswith('arc') else drift<=.04 and sign*metrics(sel[len(sel)//2:])[3]>=2))
    elif key in ('sideL','sideR'):ok=full and side*(1 if key=='sideL' else -1)>=.02 and abs(yaw)<=15
    else:ok=full and fwd*(-1 if key=='back' else 1)>=.02
    if ridge is not None:
        xs=[r[2] for r in sel]
        last=xs[-1] if xs else None
        released=[r for r in trace if r[0]>=stop_key-1e-6]
        arrived=bool(last is not None and last>=1.03 and released and released[-1][2]>=1.03)
        return dict(pitch_trim=pitch_trim,ridge_deg=ridge,roll=roll,friction=friction,profile=profile,seconds_held=duration,
                    cue="approach_marker" if mark_cue else "whole_run",guard_detail=guard_detail, max_x=max(xs,default=None),last_x=last,active_profile_ticks=assist.active_ticks,guard=error,
                    forward_writes=steps,release_frames=len(released),release_shift_m=post[2],
                    off=board.off,passed=bool(full and arrived and board.off and len(released)>=round(release*50)-1))
    if endurance:
        return endurance_report(trace,rows,metrics,start_key,sequence or [(key,duration)],release,post,error,board.off)
    if sequence:
        segments=[];start=start_key
        for name,length in sequence:
            frames=[r for r in trace if start-1e-7<=r[0]<start+length-1e-7]
            forward,lateral,_,angle=metrics(frames)
            # Consecutive live key changes: a forward segment must make forward progress,
            # and each arc must travel forward and rotate in the requested direction.
            good=len(frames)>=round(50*length)-1 and forward>=(.025 if name.startswith('arc') else .003)
            if name.startswith('arc'): good=good and angle*(1 if name=='arcL' else -1)>=8
            segments.append(dict(key=name,seconds=length,frames=len(frames),fwd_m=forward,side_m=lateral,yaw_deg=angle,passed=good))
            start+=length
        last=segments[-1];retained=last['yaw_deg']+post[3]
        return dict(sequence=segments,grade=grade,roll=roll,friction=friction,guard=error,post_shift_m=post[2],last_retained_deg=retained,
            passed=bool(not error and board.off and len([r for r in trace if r[0]>=stop_key-1e-6])>=round(release*50)-1 and
                        all(s['passed'] for s in segments) and post[2]<=.025 and
                        (last['key'] not in ('arcL','arcR') or retained*(1 if last['key']=='arcL' else -1)>=8)))
    points=np.array([r[2:4] for r in sel])
    peak=float(np.max(np.linalg.norm(points-points[0],axis=1))) if len(points) else 0.
    return dict(model=model,key=key,roll=roll,friction=friction,grade=grade,lead=lead,guard=error,actual_steps=steps,max_excursion_m=round(peak,5),
                body_fwd_m=fwd,body_left_m=side,drift_m=drift,turn_deg=yaw,post_shift_m=post[2],post_yaw_deg=post[3],retained_yaw_deg=round(yaw+post[3],4),late_yaw_deg=metrics(sel[len(sel)//2:])[3],off=board.off,passed=bool(ok))
def endurance_report(trace,rows,metrics,start,sequence,release,post,error,off):
    # World XY is used ONLY here after simulation. No controller sees it.
    out=[];start0=start; eps=1e-7
    t0=trace[0][0] if trace else 0.
    traffic=[(r['time_s']+t0,r) for r in rows if 'time_s' in r]
    for k,length in sequence:
        group=[r for r in trace if start-eps<=r[0]<start+length-eps]
        written=[r for t,r in traffic if start-eps<=t<start+length-eps]
        steps=sum(r['gait_active'] and r['key_motion']==k for r in written)
        reverse_entry=bool(out and {out[-1]['key'],k}=={'forward','back'})
        max_entry=8+(20 if reverse_entry else 0)
        active=[j for j,r in enumerate(written) if r['gait_active'] and r['key_motion']==k]
        complete=(len(group)>=round(50*length)-1 and len(written)>=round(50*length)-1 and
                  (steps>=round(50*length)-max_entry and bool(active) and active[-1]-active[0]+1==len(active)
                   if k!='idle' else not any(r['gait_active'] for r in written)))
        windows=[]
        for i in range(0,int(length),5):
            n=min(5,length-i)
            w=[r for r in group if start+i-eps<=r[0]<start+i+n-eps]
            f,side,disp,y=metrics(w);tol=1 if k in ('left','arcL') else -1
            good=len(w)>=round(50*n)-1
            if k in ('forward','back','arcL','arcR'):good=good and f*(1 if k!='back' else -1)>=.005*n
            if k in ('left','right','arcL','arcR'):good=good and y*tol>=.8*n
            windows.append(dict(seconds=n,dx_body_m=f,dy_body_m=side,yaw_deg=y,pass_window=bool(good)))
        xy=np.array([r[2:4] for r in group]);f,side,net,y=metrics(group)
        if len(xy):
            a=group[0][5];delta=xy-xy[0];cross=abs(-np.sin(a)*delta[:,0]+np.cos(a)*delta[:,1]).max()
            peak=np.max(np.linalg.norm(delta,axis=1))
        else:cross=peak=0
        path_ok=True
        if k in ('left','right'):path_ok=net<=.04 and peak<=.08
        if k in ('forward','back'):path_ok=cross<=max(.05,.2*abs(f))
        out.append(dict(key=k,seconds=length,frames=len(group),active_writes=steps,windows=windows,
                        cross_m=round(float(cross),5),peak_m=round(float(peak),5),end_m=net,forward_m=f,
                        yaw_deg=y,pass_path=bool(path_ok),passed=bool(complete and path_ok and all(w['pass_window'] for w in windows))))
        start+=length
    # Use the first sampled neutral input, rather than classifying a held tick
    # microscopically before the ideal boundary as a post-release motor write.
    neutral=next((r[0] for r in trace if r[0]>=start-eps and r[1]=='idle'),None)
    settle=[r for t,r in traffic if neutral is not None and t>=neutral-eps]
    ok_release=(neutral is not None and neutral-start<=.02001 and len(settle)>=round(50*release)-1 and
                not any(r['gait_active'] for r in settle) and post[2]<=.025)
    return dict(segments=out,guard=error,release_ok=bool(ok_release),release_shift_m=post[2],
                torque_off=off,passed=bool(all(s['passed'] for s in out) and ok_release and off and not error))
