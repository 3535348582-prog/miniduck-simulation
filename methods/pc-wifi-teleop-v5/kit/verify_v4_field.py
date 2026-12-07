"""Independent terrain/entry perturbations and real tap lengths. No motors. Do not tune against these conditions."""
import argparse, json, sys
from pathlib import Path
import numpy as np
def main():
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=base/'sim_bench')
    p.add_argument('--controller',type=Path,default=base)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();dst=a.out.resolve();ctrl=a.controller.resolve()
    sys.path.insert(0,str(ctrl/'deployment/scripts'))
    import field_pilot, board_physics as b
    assert Path(field_pilot.__file__).parent==ctrl/'deployment/scripts'
    b.ROOT=ctrl;b.setup(a.repo.resolve())
    rng=np.random.default_rng(572004)
    with dst.open('x',encoding='utf8') as f:
        for i in range(8):
            roll,mu=round(rng.uniform(-2.3,2.3),3),round(rng.uniform(.90,1.10),3)
            lead=0. if i<3 else round(rng.uniform(.25,2.),2)
            short,long=round(rng.uniform(3.65,4.35),2),round(rng.uniform(9.55,10.45),2)
            for g,dur,keys in [('short',short,('left','right')),('long',long,('left','right')),('travel',4.,('forward','back'))]+(
                [('tap05',.5,('left','right')),('tap10',1.,('left','right'))] if i<3 else []):
                for k in keys:
                    r=b.run('v35',k,lead if g not in ('travel','tap05','tap10') else 0,roll,mu,duration=dur)
                    if g.startswith('tap'):
                        sign=1 if k=='left' else -1
                        r['standard_4s_gate_not_applicable']=r.pop('passed')
                        r['passed']=bool(r['off'] and not r['guard'] and r['actual_steps']>=int(dur*50)-2 and
                            min(sign*r['turn_deg'],sign*r['retained_yaw_deg'])>=2 and r['drift_m']<=.04 and r['post_shift_m']<=.025)
                    print(json.dumps(dict(group=g,case=i,duration_s=dur,**r)),file=f,flush=True)
if __name__=='__main__':main()
