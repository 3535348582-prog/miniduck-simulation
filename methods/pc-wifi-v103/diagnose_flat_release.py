"""Optional diagnostic: eight release times on the same flat floor and initial pose.
Records data only. Never feeds physics coordinates or future contacts into the policy.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import bench_loop as b
from board import KIT,verify

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();out=a.out.resolve()
    if out.exists():p.error("Choose a new output file")
    pins=verify();b.setup(KIT/'sim_bench');rows=[]
    for i in range(8):
        events=[];t=30+i*.1
        def observe(sim,now,key):
            rot=sim.data.site_xmat[sim.imu].reshape(3,3)
            events.append((now,key,sim.data.qpos[:2].copy(),math.atan2(rot[1,0],rot[0,0]),np.asarray(sim.contacts()).copy()))
        r=b.run('v103','forward',0,0.,1.,duration=t,release=2.,soft_stop=True,observe=observe,profile='flat_endurance')
        i0=next(j for j,x in enumerate(events) if x[1]=='forward')
        j=next(j for j in range(i0+1,len(events)) if events[j][1]=='idle')
        assert not r['guard']
        d=np.array([x[2]-events[j][2] for x in events[j:]])*100
        c,s=math.cos(events[i0][3]),math.sin(events[i0][3]);f=c*d[:,0]+s*d[:,1];l=-s*d[:,0]+c*d[:,1]
        k=int(np.argmax(np.hypot(f,l)))
        row=dict(key_up_s=t,contacts_on_key_up=events[j][4].tolist(),watch_s=round(events[-1][0]-events[j][0],3),
                 peak_s=round(events[j+k][0]-events[j][0],3),peak_cm=float(np.hypot(f[k],l[k])),
                 forward_at_peak_cm=float(f[k]),left_at_peak_cm=float(l[k]),
                 end_forward_cm=float(f[-1]),end_left_cm=float(l[-1]),guard=r['guard'])
        rows.append(row);print(t,round(f[k],2),round(l[k],2),round(row['peak_cm'],2),flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as dest: json.dump(dict(profile='flat_endurance',model=pins,roll=0,friction=1.,rows=rows),dest,indent=2);dest.write('\n')
if __name__=='__main__':main()
