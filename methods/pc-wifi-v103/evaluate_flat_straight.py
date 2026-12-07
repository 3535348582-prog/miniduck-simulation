"""Paired flat-ground straightness with locked params; only the evaluator reads world XY."""
import argparse,json
from pathlib import Path
import evaluate_flat_speed as e

NEW=[(-1.32,.951),(1.32,1.049),(-1.04,1.024),(1.04,.976),(-.72,.918),(.72,1.082),
     (-.46,1.056),(.46,.944),(-.25,.966),(.25,1.034),(-.08,1.072),(.08,.928)]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--group",choices=("previous23","new12","long3","all"),default="all")
    a=ap.parse_args();out=a.out.resolve()
    if out.exists():ap.error("Use a new output path")
    pins=e.verify();e.b.setup(e.KIT/"sim_bench");rows=[]
    for group,cases,duration in (("previous23",e.DEV+e.EXTRA+e.FRESH+e.BLIND,30),("new12",NEW,30),("long3",e.DEV,60)):
        if a.group not in (group,"all"):continue
        for roll,mu in cases:
            for name in ("flat_fast","flat_straight"):
                row=e.once(name,roll,mu,duration)
                row.update(profile=name,group=group);rows.append(row)
                print(group,roll,mu,name,round(row.get("max_side_cm",0),2),round(row["avg_cm_s"],3),row["target_pass"],flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf8") as f:
        json.dump(dict(model=pins,mujoco=e.b.mj.__version__,command="held W then 0.8 s release",
            gate="full duration, native guards and <=2.5cm release displacement, 4.5-5.5 cm/s forward, <=10cm peak absolute side and <=10deg final yaw change",
            axes="all lateral/forward distance is relative to the heading at key-down, not body frame at key-up",rows=rows),f,indent=2,allow_nan=False);f.write("\n")
if __name__=="__main__":main()
