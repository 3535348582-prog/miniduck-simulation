"""Paired finite upstream-revisit penalty, isolated from the frozen lead controller."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefer_local(early_factory):
    import numpy as np
    from five_junction_maze import plan

    def factory(network, limit):
        names=list(network["nodes"])
        positions=np.array([network["nodes"][node] for node in names])
        coords=dict(zip(names,positions))

        class LocalPilot(early_factory(network, limit)):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self.visited_waypoints=set()
                self.last_visit_check=-1.

            def command(self,pose,t,hits=None):
                if t-self.last_visit_check >= .08:
                    near=np.flatnonzero(((positions-pose[:2])**2).sum(axis=1)<=.22**2)
                    self.visited_waypoints.update(names[i] for i in near)
                    self.last_visit_check=t
                return super().command(pose,t,hits)

            def choose(self,here,pose,t):
                if len(self.confirmed_now)<2:
                    return super().choose(here,pose,t)
                forward=coords["finish"]-coords[here]
                norm=np.linalg.norm(forward)
                if norm<1.e-6:
                    return super().choose(here,pose,t)
                forward/=norm
                biased=[]; affected=[]
                for edge in network["edges"]:
                    a,b=edge["a"],edge["b"]
                    target=b if a==here else a if b==here else None
                    if (target in self.visited_waypoints and
                            float((coords[target]-coords[here])@forward)<-.15):
                        biased.append(dict(edge,seconds=edge["seconds"]+6.))
                        affected.append(target)
                    else:
                        biased.append(edge)
                if not affected:
                    return super().choose(here,pose,t)
                blocked=self.closed | self.rough_edges
                default,original_cost=plan(network,here,blocked)
                self.path,cost=plan(dict(network,edges=biased),here,blocked)
                self.event("prefer_local_known_junction",t,pose,from_node=here,
                           physical_confirmed_edges=[list(e) for e in sorted(self.confirmed_now)],
                           physically_visited=sorted(self.visited_waypoints),upstream_neighbors=affected,
                           penalty_seconds=6.,default_route=default[:4],selected_route=self.path[:4],
                           default_cost_s=original_cost,selected_penalized_cost_s=cost)
                self.event("planned",t,pose,from_node=here,remaining=list(self.path),expected_seconds=cost)
                self.phase="explore" if self.path else "hold"
        return LocalPilot
    return factory


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",required=True,type=Path);cli.add_argument("--modules",required=True,type=Path)
    cli.add_argument("--classroom",required=True,type=Path);cli.add_argument("--seed",type=int,required=True)
    args=cli.parse_args()
    os.environ["MINIDUCK_TRAINING"]=str(args.classroom)
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"
    sys.path.insert(0,str(args.modules))
    from steel_will_memory_recheck_trial import run
    import steel_will_curriculum as course
    frozen=args.root.parent/"route_memory_choice_v3_20261130/source/sample_seeds.py"
    spec=importlib.util.spec_from_file_location("frozen_early",frozen)
    early=importlib.util.module_from_spec(spec);spec.loader.exec_module(early)
    template=args.root/"lead_300/b_closed"/str(args.seed)
    entry=template/"input"; out=args.root/"route_choice"/str(args.seed)
    if (out/"local/summary.json").exists():
        print("Already has complete candidate"); return
    out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(template/"memory_before.json",out/"memory_before.json")
    network=json.loads((entry/"network.json").read_text(encoding="utf-8"))
    assert network["merge_turn_lead_m"]==.10 and network["merge_speed_m_s"]==.055
    config=dict(scope="physical candidate, frozen actor and lead navigation; conditional finite +6s prior to revisiting previously approached upstream neighbors after two distinct locally observed blocked edges",
                seed=args.seed,classroom=str(args.classroom),window_s=300,baseline=str(template/"lead"),
                script_sha256=sha(Path(__file__)), detector_sha256=sha(frozen),
                network_sha256=sha(entry/"network.json"),layout_sha256=sha(entry/"layout.json"),
                initial_memory_sha256=sha(out/"memory_before.json"))
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    with patch.object(course,"make_pilot",prefer_local(early.early_factory(network))):
        result=run(("local",entry,out,args.classroom,args.seed,300))
    print(json.dumps({key:result[key] for key in ("seed","mode","trial_s","fell","collision","gate_time_s")}),flush=True)


if __name__=="__main__":
    main()
