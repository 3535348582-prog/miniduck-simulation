"""Export sensor-time-only fork features and replay a fresh process after learning."""
import argparse
import hashlib
from pathlib import Path
import shutil
import numpy as np
from steel_will_learned_edges_probe import load, save
from steel_will_memory_recheck_trial import run
from steel_will_revisable_memory import RoadMemory
from five_junction_maze import edge_id


def crossing(path, x, max_y=None):
    k=np.flatnonzero((path[:-1,1]<x)&(path[1:,1]>=x))
    for i in k:
        f=(x-path[i,1])/(path[i+1,1]-path[i,1])
        y=path[i,2]+f*(path[i+1,2]-path[i,2])
        if max_y is None or abs(y)<=max_y:
            return dict(t_s=float(path[i,0]+f*(path[i+1,0]-path[i,0])), y_m=float(y))
    return None


def export(root, scene):
    network=load(scene/"network.json")
    prior=RoadMemory.load(network,root/"memory_before.json")
    after=RoadMemory.load(network,root/"adaptive/memory_after.json")
    events=load(root/"adaptive/report.json")["events"]
    revision=next(e for e in events if e["event"]=="reconsider_local_memory")
    blocked=edge_id(*revision["blocked"])
    plan=next(e for e in events if e["time_s"]>revision["time_s"] and e["event"]=="planned")
    seen_blocked={edge_id(*e["edge"]) for e in events if e["time_s"]<=revision["time_s"] and e["event"]=="blocked_connector"}
    # Geometric neighbors of each end alone include cross-links; restrict to edges
    # parallel to the observed long corridor and connecting the same pair of forks.
    nodes={k:np.asarray(v) for k,v in network["nodes"].items()}
    direction=nodes[blocked[1]]-nodes[blocked[0]]
    candidates=[]
    for e in network["edges"]:
        k=edge_id(e["a"],e["b"])
        v=nodes[k[1]]-nodes[k[0]]
        alignment=abs(v @ direction)/(np.linalg.norm(v)*np.linalg.norm(direction))
        along=direction/np.linalg.norm(direction)
        reference_span=np.sort([nodes[x] @ along for x in blocked])
        branch_span=np.sort([nodes[x] @ along for x in k])
        same_decision_span=np.max(np.abs(branch_span-reference_span))<=.25*np.linalg.norm(direction)
        if k!=blocked and (not prior.parallel_choice(blocked,k) or alignment<.95 or not same_decision_span):
            continue
        candidates.append((k,e["seconds"]))
    candidates.sort()
    ids=[k for k,_ in candidates]
    planned=list(zip(plan["remaining"],plan["remaining"][1:]))
    selected=next(k for a,b in planned if (k:=edge_id(a,b)) in ids)
    base_cost=np.array([s for _,s in candidates])
    pit_delay=np.array([prior.pit_delays.get(k,0.) for k in ids])
    last=[1 if k in prior.walls else -1 if k in prior.open else 0 for k in ids]
    values=dict(branch_ids=ids, last=last, age=[int(bool(v)) for v in last],
                confirmations=[int(bool(v)) for v in last], observations=[int(k in seen_blocked) for k in ids],
                base_seconds=base_cost.tolist(), past_pit_delay_seconds=pit_delay.tolist(),
                cost_seconds=(base_cost+pit_delay).tolist(), current_node=plan["from_node"],
                destination="finish", native_choice=selected, native_plan=plan["remaining"],
                current_time_s=revision["time_s"], decision_time_s=plan["time_s"],
                updated_state_after_episode=[1 if k in after.walls else -1 if k in after.open else 0 for k in ids],
                note="Prior is exactly one completed visit. age=1 and confirmations=1 per known edge; age=0 for no history. Observations +1 is two current agreeing wall scans; 0 is no new occupancy information. A sensed optional pit is a finite traversal penalty, not a solid wall.")
    assert len(ids)==3
    save(root/"native_branch_inputs.json",values)
    locations={}
    j1=network["nodes"]["J1"][0]
    for m in ("permanent","adaptive","same_map_adaptive"):
        with np.load(root/m/"trace.npz",allow_pickle=False) as z:
            p=z["path"]
            locations[m]=dict(merge_junction_x=crossing(p,j1,.25),strict_gate=crossing(p,j1+.12,.25),
                              all_lateral_ordinates_at_gate=crossing(p,j1+.12))
    if (root/"cross_sections.json").exists():
        assert load(root/"cross_sections.json")==locations
    else:
        save(root/"cross_sections.json",locations)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","changed","classroom"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--export-only", action="store_true")
    args=cli.parse_args()
    export(args.root,args.changed)
    if args.export_only:
        raise SystemExit(0)
    out=args.root/"return_after_reload"
    out.mkdir()
    learned=args.root/"adaptive/memory_after.json"
    shutil.copyfile(learned,out/"memory_before.json")
    row=run(("adaptive_reload",args.changed,out,args.classroom,146301,76.))
    save(out/"reload_result.json",dict(loaded_sha256=hashlib.sha256(learned.read_bytes()).hexdigest(),
                                       source="prior changed-layout traversal",result=row))
    print(row["mode"], row["gate_time_s"], row["fell"], row["collision"],flush=True)
