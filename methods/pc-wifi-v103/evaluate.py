"""No GPIO/actuators. Maps physical keyboard chords to native MuJoCo actions."""
import argparse, json, os
from pathlib import Path
import numpy as np
from board import HERE, KIT, MODEL, PINS, verify
import bench_loop as bench

def parity():
    verify()
    p=bench.fp.HeadingPolicy.load(MODEL)
    with np.load(MODEL.parent/"reference.npz",allow_pickle=False) as z:
        rng=np.random.default_rng(103)
        errors=[]
        for _ in range(512):
            obs=(z["mean"]+rng.normal(size=75).astype("f")*z["std"]).astype("f")
            x=(obs-z["mean"])/z["std"]
            for i in range(3):
                v=x@z[f"w{i}"]+z[f"b{i}"]
                x=v/(1+np.exp(-v))
            ref=np.tanh((x@z["w3"]+z["b3"])[:10])
            errors.append(float(np.abs(ref-p.infer(obs)).max()))
    if not max(errors)<1e-5: raise ValueError(f"Actor parity failed: {max(errors)}")
    return {"observations":len(errors),"max_abs_action_error":max(errors),"tolerance":1e-5}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--soft-stop",action="store_true",help="Test 0.45 second release-to-home")
    a=parser.parse_args()
    out=a.out.resolve()
    if out.exists(): parser.error("Use a fresh output file")
    agreement=parity()
    bench.setup(KIT/"sim_bench")
    from importlib.metadata import version
    rows=[]
    for roll, friction in [(0.,1.),(1.,.9),(-1.,1.05)]:
        for key,grade in ([(k,0.) for k in ("forward","back","left","right","arcL","arcR","sideL","sideR")]+
                          [(k,d*s) for d in (1.,5.,8.,10.) for k,s in (("up",1),("down",-1))]):
            row=bench.run("v103",key,0,roll,friction,grade,duration=6.,soft_stop=a.soft_stop)
            rows.append(row)
    result=dict(actor=PINS,parity=agreement,mujoco=version("mujoco"),onnxruntime=version("onnxruntime"),
                soft_stop=a.soft_stop,seconds_held=6, scope="independent sustained key episodes on a plane; not a full route, not hardware",rows=rows)
    with out.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2,allow_nan=False)
    print("Episodes:",len(rows),"passed:",sum(r["passed"] for r in rows),agreement)
if __name__=="__main__": main()
