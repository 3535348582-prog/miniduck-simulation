"""Paired real MuJoCo ridge crossings, no network, optimizer, GPIO or real motors."""
import argparse,json
from pathlib import Path
import bench_loop as b
from board import KIT,verify

DEV=((0.,1.),(-1.,1.05),(1.,.90))
EXTRA=((.5,.96),(-.5,.94),(.75,1.04),(-.75,1.02))
# Fixed before the first test of the deployed sensor precision on these pairs.
FRESH=((-1.25,.985),(.25,1.015),(1.25,.925),(-.25,1.075))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    dest=ap.parse_args().out.resolve()
    if dest.exists():ap.error('choose a new output file')
    pins=verify(); b.setup(KIT/'sim_bench')
    import numpy,onnxruntime
    rows=[]
    for grade,group,conditions,variants in ((10,'original',DEV,(False,True)),(10,'extra',EXTRA,(False,True)),
                                            (10,'withheld',FRESH,(False,True)),(5,'default-regression',DEV+EXTRA,(False,))):
        for roll,mu in conditions:
            for trim in variants:
                r=b.run('v103','forward',0,roll,mu,duration=50.,ridge=grade,soft_stop=True,pitch_trim=trim)
                rows.append(dict(group=group,result=r))
                print(grade,group,roll,mu,trim,round(r['max_x'],3),r['passed'],r['guard'],flush=True)
    with dest.open('x',encoding='utf8') as f:
        json.dump(dict(model=pins,engine=b.mj.__version__,numpy=numpy.__version__,onnxruntime=onnxruntime.__version__,
                   command='scripted held W 50 s, release 0.8 s; not human input or hardware',rows=rows),f,indent=2,allow_nan=False)
if __name__=='__main__':main()
