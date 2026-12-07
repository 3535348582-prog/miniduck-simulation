"""Paired original NPZ vs board ONNX on archived V103 map states. No live robot."""
import argparse,hashlib,json,sys,math
from pathlib import Path
import numpy as np
from board import verify,MODEL,PINS,KIT
sys.path.insert(0,str(KIT/'deployment/mini_bdx_runtime'))
from mini_bdx_runtime.mujoco_heading_policy import HeadingPolicy
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('project','classroom','assets','out'):
        ap.add_argument('--'+key,type=lambda p:Path(p).resolve(),required=True)
    a=ap.parse_args();verify()
    if a.out.exists():ap.error('Choose a new file')
    sys.path[:0]=[str(a.project/'work/steel_will_cold_start_20261202/tools')]
    from miniduck_next_wave import configure
    configure(a.project,a.classroom,a.assets)
    sys.path.insert(0,str(a.assets))
    import evaluate as ev
    from probe_valley_reentry import init_model
    from probe_finish_and_climb import restore
    if sha(ev.BASE)!=PINS['reference.npz']:raise ValueError('Wrong reference actor')
    orig=ev.RebuiltHeadingPolicy.load(ev.BASE,ev.CONTRACT)
    board=HeadingPolicy.load(MODEL)
    result=[]
    for seed in (619002,619011,619012,619013):
        case=a.project/'results/steel-will-20261204-three-recovery/cases'/str(seed)
        transition=load(case/'transition.json')
        trace=case/'precision/trace.npz'
        if sha(trace)!=transition['trace_sha256'] or transition['actor_sha256']!=sha(ev.BASE):
            raise ValueError(f'Wrong trace {seed}')
        init_model(load(case/'precision/layout.json'),ev)
        for geom,(_,live) in load(case/'friction_model_receipt.json')['geom_sliding_prediction_and_live'].items():
            ev.A.model.geom(geom).friction[0]=float(live)
        with np.load(trace,allow_pickle=False) as z:
            states, actions, metadata=[z[k] for k in ('snapshot_state','snapshot_actions','snapshot_metadata')]
        active=np.flatnonzero(metadata[:,6]>.01)
        pick=active[np.linspace(0,len(active)-1,32).round().astype(int)]
        if len(set(pick))!=32:raise ValueError('Too few independent start snapshots')
        worst=np.zeros(3); times=[]
        for i in pick:
            t,x,y,head,phase,rate,vx,vy,wz=metadata[i]
            current=[]
            for policy in (orig,board):
                restore(ev,policy,states[i],phase,actions[i],1.)
                data=ev.A.data; yaw=ev.A.heading()
                obs=policy.build(ev.A.sensor('gyro'),ev.A.sensor('accelerometer'),[vx,vy,wz],
                                 data.qpos[ev.A.qaddr],data.qvel[ev.A.daddr],ev.A.contacts(),heading=yaw)
                # Exactly the fixed-reference override in native_tick(). Real hardware cannot query this oracle.
                if vx>.01 and wz==0.:
                    err=float(np.clip(ev.wrap(yaw-head),-.4,.4));obs[-2:]=[math.sin(err),math.cos(err)]
                act=policy.infer(obs);target=policy.target(act)
                current.append((obs,act,target))
            diff=np.array([np.max(np.abs(l-r)) for l,r in zip(*current)])
            if not np.isfinite(diff).all():raise ValueError('Non-finite snapshot result')
            worst=np.maximum(worst,diff);times.append(round(float(t),2))
        result.append(dict(seed=seed,snapshot_time_s=times,trace_sha256=transition['trace_sha256'],
                           max_obs_error=float(worst[0]),max_action_error=float(worst[1]),max_target_error_rad=float(worst[2])))
    passed=all(r['max_obs_error']<1e-6 and max(r['max_action_error'],r['max_target_error_rad'])<1e-5 for r in result)
    with a.out.open('x',encoding='utf-8') as f:json.dump(dict(scope='independent one-step restorations, shared native sensors/reference; not closed-loop or hardware',
        pins=PINS,passed=passed,rows=result),f,indent=2,allow_nan=False)
    print('V103 archived 4 x 32 native snapshots:',passed)
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
