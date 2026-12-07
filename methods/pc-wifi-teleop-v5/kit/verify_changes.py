"""Uninterrupted key choreography with native dynamics; never opens a keyboard or motors."""
import argparse,json
from pathlib import Path
import board_physics as b
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    dest=a.out.resolve();b.setup(a.repo.resolve())
    with dest.open('x') as out:
        for first,second in (('arcL','arcR'),('arcR','arcL')):
            seq=[('forward',1.2),(first,4.),('forward',1.5),(second,4.)]
            for scope,conditions in [('development',((0,1.),(.75,.96),(-1.25,1.05))),
                                     ('new',((-.55,.985),(1.35,1.025),(-1.65,.955),(2.25,1.065)))]:
                for r,mu in conditions:
                    row=b.run('v35','forward',0,roll=r,friction=mu,sequence=seq)
                    print(json.dumps(dict(scope=scope,**row)),file=out,flush=True)
