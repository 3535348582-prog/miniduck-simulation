import argparse, json
from pathlib import Path
from board import KIT, verify
import bench_loop as b
def main():
    a=argparse.ArgumentParser();a.add_argument("--out",required=True,type=Path)
    out=a.parse_args().out.resolve()
    if out.exists(): a.error("Choose a new output")
    verify(); b.setup(KIT/"sim_bench")
    rows=[]
    for deg in (5,10):
        for roll,fric in ((0,1.),(-1,1.05),(1,.90)):
            for profile,cue in ((None,False),("valley",False),("crest",True)):
                rows.append(b.run("v103","forward",0,roll,fric,duration=50.,ridge=deg,profile=profile,mark_cue=cue))
    with out.open("x",encoding="utf-8") as f: json.dump(rows,f,allow_nan=False,indent=2)
    print("Continuous ridge:",sum(r["passed"] for r in rows),"/",len(rows))
if __name__=="__main__":main()
