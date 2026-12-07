"""Pair the archived V103 0.45s brake-to-home against the current key-release behavior."""
from pathlib import Path
import json,argparse
from board import KIT,verify
import bench_loop as b

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--additional',action='store_true');args=ap.parse_args();dest=args.out.resolve()
    if dest.exists():ap.error('Use a fresh output')
    verify();b.setup(KIT/'sim_bench')
    rows=[]
    for route in ('flat','ridge5'):
        for roll,friction in (((.5,.96),(-.5,.94),(.75,1.04),(-.75,1.02)) if args.additional else ((0,1.),(-1,1.05),(1,.9))):
            for soft in (False,True):
                row=b.run('v103','forward',0,roll,friction,duration=6. if route=='flat' else 50.,
                          ridge=None if route=='flat' else 5,soft_stop=soft)
                rows.append(dict(route=route,soft_stop=soft,result=row))
    with dest.open('x',encoding='utf8') as f:json.dump(rows,f,indent=2,allow_nan=False)
    print([(r['route'],r['soft_stop'],r['result']['passed']) for r in rows])
if __name__=='__main__':main()
