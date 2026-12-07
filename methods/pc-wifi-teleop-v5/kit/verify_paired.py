"""Repeatable full board-loop MuJoCo bench. --controller may be an extracted V2 or V3 package."""
import argparse, importlib, json, sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True,type=Path);p.add_argument('--controller',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    dest=a.out.resolve(); controller=a.controller.resolve(); repo=a.repo.resolve()
    sys.path.insert(0,str(controller/'deployment/scripts'))
    import field_pilot
    import board_physics as b
    assert Path(b.fp.__file__).parent==controller/'deployment/scripts'
    b.ROOT=controller
    b.setup(repo)
    configs=((0,0,1.),(2.1,0,.94),(-1.9,.48,1.08),(.9,.74,.93),(-2.1,1.22,1.04),(1.7,1.62,1.06))
    with dest.open('x',encoding='utf8') as f:
        for key in ('left','right','arcL','arcR','forward','back','sideL','sideR','up','down'):
            for idx,(roll,lead,mu) in enumerate(configs if key in ('left','right','arcL','arcR') else configs[:3]):
                model='v16' if key in ('up','down') else 'v35'
                grade={'up':1,'down':-1}.get(key,0)
                row=b.run(model,key,lead if key in ('left','right','arcL','arcR') else 0,roll,mu,grade)
                f.write(json.dumps(dict(group='four_seconds',case=idx,**row))+'\n');f.flush()
        for key in ('left','right','arcL','arcR'):
            for idx,(roll,lead,mu) in enumerate(((0.6,0,1.03),(-1.,.56,1.07))):
                row=b.run('v35',key,lead,roll,mu,duration=10.)
                f.write(json.dumps(dict(group='ten_seconds',case=idx,**row))+'\n');f.flush()
if __name__=='__main__': main()
