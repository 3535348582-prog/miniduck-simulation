"""Short physical handovers at real V103 bridge entries, not cold starts or full routes."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from trace_parity import verify,MODEL,PINS,HeadingPolicy,load,sha

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('project','classroom','assets','out'):
        ap.add_argument('--'+k,required=True,type=lambda v:Path(v).resolve())
    a=ap.parse_args();verify()
    if a.out.exists():ap.error('Use a new output file')
    sys.path.insert(0,str(a.project/'work/steel_will_cold_start_20261202/tools'))
    from miniduck_next_wave import configure
    configure(a.project,a.classroom,a.assets);sys.path.insert(0,str(a.assets))
    import evaluate as ev
    from probe_finish_and_climb import native_tick,restore
    from probe_valley_reentry import init_model
    results=[]
    for seed in (619002,619012,619013):
        case=a.project/'results/steel-will-20261204-three-recovery/cases'/str(seed)
        tr=case/'precision/trace.npz';t=load(case/'transition.json')
        if t['trace_sha256']!=sha(tr) or t['actor_sha256']!=PINS['reference.npz']:raise ValueError('wrong archived trajectory')
        events=[e for e in load(case/'precision/report.json')['events'] if e['event']=='v101_bridge_enter']
        with np.load(tr,allow_pickle=False) as z:
            meta,states,hist=[z[k] for k in ('snapshot_metadata','snapshot_state','snapshot_actions')]
        init_model(load(case/'precision/layout.json'),ev)
        for name,(_,physical) in load(case/'friction_model_receipt.json')['geom_sliding_prediction_and_live'].items():
            ev.A.model.geom(name).friction[0]=float(physical)
        for e in events:
            ids=np.flatnonzero((meta[:,0]>=e['time_s']-1e-5)&(meta[:,0]<=e['time_s']+.4))
            if not len(ids):raise ValueError('No nearby post-entry state')
            i=int(ids[0]);vx,vy,rate,heading=e['profile']
            for mode in ('reference_profile','held_w','cued_profile'):
                p=HeadingPolicy.load(MODEL)
                restore(ev,p,states[i],meta[i,4],hist[i],1.)
                data=ev.A.data;start=data.qpos[:2].copy()
                if mode!='reference_profile':
                    # Human elects the profile. No map scan or pose forecast; infer relative
                    # yaw from gyro and gravity at 50 Hz, not from world XY or global yaw.
                    tracker=HeadingPolicy(p.contract);raw_build=p.build
                    def estimated(*args,**kwargs):
                        gravity=ev.A.data.site_xmat[ev.A.imu].reshape(3,3)[2]*9.81
                        kwargs['heading']=tracker.update_heading(args[0],gravity,float(data.time))
                        return raw_build(*args,**kwargs)
                    p.build=estimated
                speed,cadence=(.025,1.) if mode=='held_w' else (vx,rate)
                reference=heading if mode=='reference_profile' else None
                peak=0.;fault=None;steps=0;failed=False
                for tick in range(100):
                    try:tilt,failed=native_tick(ev,p,(speed,vy,0.),reference,cadence)
                    except ValueError as err:
                        if str(err)!='Unsafe attitude for relative heading reconstruction':raise
                        fault=str(err);break
                    steps+=1
                    peak=max(peak,tilt)
                    if failed:break
                delta=data.qpos[:2]-start
                results.append(dict(seed=seed,bridge=e['kind'],snapshot_s=round(float(meta[i,0]),2),
                    mode=mode,command_m_s=speed,cadence=cadence,ticks=steps,sensor_guard=fault,
                    native_failure=bool(failed),peak_tilt_deg=peak,dx_m=float(delta[0]),dy_m=float(delta[1])))
    with a.out.open('x',encoding='utf8') as f:
        json.dump(dict(scope='2 s from archived in-motion states, matched layout, copied history; manual cue uses recorded selection, no online recognition, no board guard or physical test', rows=results),f,indent=2,allow_nan=False)
    for r in results:print(r['seed'],r['bridge'],r['mode'],r['native_failure'],round(r['peak_tilt_deg'],2),round(r['dx_m'],3))
if __name__=='__main__':main()
