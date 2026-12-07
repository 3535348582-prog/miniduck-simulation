"""Matched V103 profiles, same terrain/initial pose. World XY is an evaluator only."""
import argparse,json
from pathlib import Path
import evaluate_flat_speed as e
from evaluate_flat_straight import NEW

# Locked before this batch. Do not tune or select good runs from these twelve.
HOLD=[(-1.21,.927),(1.21,1.073),(-.89,1.038),(.89,.962),(-.63,.947),(.63,1.053),
      (-.30,1.088),(.30,.912),(-.145,1.012),(.145,.988),(-1.09,.981),(1.09,1.019)]
GROUPS={
    "short35":[(r,m,30,.8) for r,m in e.DEV+e.EXTRA+e.FRESH+e.BLIND+NEW],
    "long3":[(r,m,60,.8) for r,m in e.DEV],
    "extra60":[(r,m,60,.8) for r,m in NEW],
    "holdout60":[(r,m,60,.8) for r,m in HOLD],
    # Alternate key-up phases across one full 40-tick stride; monitor two seconds after release.
    "release_phase":[(r,m,30+i*.1,2.) for i,(r,m) in enumerate(HOLD[:8])]
}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--group',choices=['all',*GROUPS],default='all')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    if out.exists():p.error('Use a fresh output filename')
    model=e.verify();e.b.setup(e.KIT/'sim_bench');rows=[]
    for group,cases in GROUPS.items():
        if a.group not in ('all',group):continue
        for r,m,t,watch in cases:
            for profile in ('flat_straight','flat_endurance'):
                row=e.once(profile,r,m,t,release=watch)
                row.update(group=group,profile=profile,planned_hold_s=t,planned_release_s=watch)
                rows.append(row)
                print(group,profile,r,m,t,round(row.get('max_side_cm',0),2),
                      round(row.get('release_drift_cm',0),2),row.get('release_peak_cm'),row['target_pass'],flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f:
        json.dump(dict(model=model,mujoco=e.b.mj.__version__,
            gate="full duration, native guards, speed 4.5-5.5 cm/s, peak side <=10cm, abs final yaw change <=10deg, native post-release net <=2.5cm",
            release_metrics="native net uses the existing benchmark; peak is maximum XY displacement measured from first idle sample; monitor 0.8s in regular runs and 2s in phase stress",
            rows=rows),f,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
