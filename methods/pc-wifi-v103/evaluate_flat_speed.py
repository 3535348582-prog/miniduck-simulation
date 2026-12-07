"""Compare two optional V103 keyboard commands on a native flat floor, no hardware or PPO."""
import argparse,json,math
from pathlib import Path
import numpy as np
import bench_loop as b
from board import KIT,verify
DEV=[(0,1.),(-1.,1.05),(1.,.9)]
EXTRA=[(.35,.94),(-.35,1.08),(.8,1.01),(-.8,.96),(1.25,.925),(-1.25,1.075)]
FRESH=[(-1.4,.93),(1.4,1.07),(.6,.98),(-.6,1.02),(.2,1.09),(-.2,.91)]
# Untouched when comparing .038 with .0365 on the first fifteen conditions.
BLIND=[(-1.15,.97),(1.15,1.03),(-.55,.935),(.55,1.065),(-.1,1.045),(.1,.955),(-.95,1.085),(.95,.915)]
def once(name,roll,mu,duration,release=.8):
    ev=[]
    def observe(sim,t,key):
        mat=sim.data.site_xmat[sim.imu].reshape(3,3)
        ev.append((float(t),key,float(sim.data.qpos[0]),float(sim.data.qpos[1]),math.atan2(float(mat[1,0]),float(mat[0,0])),
                   float(np.linalg.norm(sim.data.ctrl-sim.data.qpos[sim.qaddr],ord=np.inf))))
    r=b.run("v103","forward",0,roll,mu,duration=duration,release=release,soft_stop=True,observe=observe,profile=name)
    i=next((i for i,x in enumerate(ev) if x[1]=="forward"),None)
    if i is None:
        return dict(roll=roll,friction=mu,held_s=0.,forward_cm=0.,avg_cm_s=0.,guard=r["guard"],full=False,board_pass=False,target_pass=False)
    start=ev[i]
    j=next((j for j in range(i+1,len(ev)) if ev[j][1]=="idle"),len(ev)-1)
    dx=np.array([x[2]-start[2] for x in ev[i:j+1]]);dy=np.array([x[3]-start[3] for x in ev[i:j+1]])
    c,s=math.cos(start[4]),math.sin(start[4]);f=100*(dx*c+dy*s);l=100*(-dx*s+dy*c)
    ts=np.array([x[0]-start[0] for x in ev[i:j+1]]); full=ev[j][1]=='idle' and abs(ts[-1]-duration)<=.025
    speed=float(f[-1]/ts[-1]) if ts[-1]>0 else 0.
    segments=[float((np.interp(t+10,ts,f)-np.interp(t,ts,f))/10) for t in range(0,int(duration),10) if ts[-1]+.001>=t+10]
    after=ev[j:] if ev[j][1]=='idle' else []
    release_dist=[100*math.hypot(x[2]-ev[j][2],x[3]-ev[j][3]) for x in after]
    row=dict(roll=roll,friction=mu,held_s=float(ts[-1]),forward_cm=float(f[-1]),avg_cm_s=speed,
             release_observed_s=float(after[-1][0]-after[0][0]) if after else None,
             release_peak_cm=max(release_dist,default=None),release_end_from_key_up_cm=release_dist[-1] if after else None,
             final_side_cm=float(l[-1]),side_at_5_10_20_30_cm=[float(np.interp(t,ts,l)) if ts[-1]+.001>=t else None for t in (5,10,20,30)],
             segments_10s_cm_s=segments,max_side_cm=float(np.max(np.abs(l))),heading_delta_deg=r["turn_deg"],
             max_joint_error_rad=max(x[5] for x in ev[i:j+1]),release_drift_cm=100*r["post_shift_m"],guard=r["guard"],
             full=bool(full),board_pass=r["passed"])
    row["target_pass"]=bool(full and r["passed"] and 4.5<=speed<=5.5 and row["max_side_cm"]<=10 and abs(r["turn_deg"])<=10)
    return row

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True,help="New JSON path (will not overwrite)")
    ap.add_argument("--set",choices=("dev","extra","fresh","blind","all"),default="all")
    args=ap.parse_args();dest=args.out.resolve()
    if dest.exists(): ap.error("Output already exists")
    dest.parent.mkdir(parents=True,exist_ok=True)
    pins=verify();b.setup(KIT/"sim_bench");rows=[]
    for group,cases in (("dev",DEV),("extra",EXTRA),("fresh",FRESH),("blind",BLIND)):
        if args.set not in (group,"all"):continue
        for roll,mu in cases:
            for name in (None,"flat_fast"):
                row=once(name,roll,mu,30)
                row.update(profile=name or "normal",group=group)
                rows.append(row)
                print(group,roll,mu,row["profile"],round(row["avg_cm_s"],3),row["target_pass"],flush=True)
    report=dict(mujoco=b.mj.__version__,model=pins,held_key="W",nominal_held_s=30,
                gate="complete, native pass, speed 4.5-5.5 cm/s, max lateral <=10 cm, absolute final heading drift <=10 deg; native release displacement <=2.5 cm over 0.8 s",
                rows=rows)
    with dest.open("x",encoding="utf8") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
if __name__=="__main__":main()
