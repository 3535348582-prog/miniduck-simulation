"""No hardware. Group consecutive sent targets by PC request, to match with measured video."""
import argparse, json,itertools,math
from pathlib import Path
def review(path):
    result=[];last=None;manifest={};stops=[];off=False;misses=0;worst_gap=0.;prior=None
    with path.open(encoding='utf-8-sig') as src:
        for line in src:
            if not line.strip():continue
            r=json.loads(line);event=r.get('event')
            if event=='manifest':manifest=r
            if event=='stopped':stops.append(r.get('reason'))
            if event=='torque_off':off=True
            if event=='deadline_miss':misses+=1
            if event!='control':continue
            t=r['time_s'];heading=r['heading']
            if prior is not None:worst_gap=max(worst_gap,t-prior)
            prior=t;label=r.get('pc_requested'),r.get('key_motion'),r.get('gait_active')
            if label!=last:
                last=label;first=heading
                g=dict(pc_request=label[0],board_mode=label[1],gait=label[2],start_s=round(t,3),written_samples=0,
                       max_joint_target_error_rad=0.,ground_dx_cm=None,ground_dy_cm=None,ground_turn_after_release_deg=None)
                if label[0] not in (None,'idle') or label[2]:result.append(g)
            g.update(end_s=round(t,3),command_last=r['command'],written_samples=g['written_samples']+1,
                     imu_relative_yaw_change_deg=round(math.degrees(heading-first),2))
            err=max((abs(a-b) for a,b in zip(r['q'],r['target'])),default=0)
            g['max_joint_target_error_rad']=max(g['max_joint_target_error_rad'],round(err,3))
    return dict(model_hash=manifest.get('onnx_sha256'),segments=result,deadline_misses=misses,
                max_write_gap_ms=round(worst_gap*1000,2),stops=stops,saw_torque_off=off,ground_motion_verified=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('log',type=Path);a=p.parse_args()
    print(json.dumps(review(a.log),ensure_ascii=False,indent=2))
