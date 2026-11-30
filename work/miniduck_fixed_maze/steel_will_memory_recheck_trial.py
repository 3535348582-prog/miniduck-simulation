"""Native paired test of persistent fork memory after the physical map changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import shutil
from unittest.mock import patch

for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[n] = "1"
import numpy as np
from steel_will_learned_edges_probe import load, save
from steel_will_revisable_memory import RoadMemory


def run(spec, *, full_course=False):
    mode, scene, output, classroom, seed, horizon = spec
    os.environ["MINIDUCK_TRAINING"] = str(classroom)
    import evaluate as ev
    from steel_will import assemble
    import steel_will_curriculum as course
    graph, layout = load(scene/"network.json"), load(scene/"layout.json")
    target = output/mode
    target.mkdir()
    shutil.copy2(scene/"layout.json", target/"layout.json")
    memory = RoadMemory.load(graph, output/"memory_before.json")
    if full_course:
        from steel_will_fullcourse_audit import course_requirements, summarize_navigation
        prior_walls = set(memory.walls)
        barriers, targets = course_requirements(layout, graph)
    else:
        barriers, targets = set(), []
    for edge in graph["edges"]:
        edge["seconds"] += memory.pit_delays.get(tuple(sorted([edge["a"],edge["b"]])), 0.)
    save(target/"network.json", graph)
    model = assemble(layout, ev.build_world)
    make = course.make_pilot
    def make_pilot(network, limit):
        return memory.pilot(make(network, limit), adaptive=mode!="permanent")
    with patch.object(course,"make_pilot", make_pilot):
        row, trace = course.trial(layout, graph, barriers, targets, model, seed, horizon, target/"progress.jsonl")
    path = trace["path"]
    if full_course:
        row["full_course_audit"] = summarize_navigation(layout, barriers, prior_walls, row, path)
    gate = graph["nodes"]["J1"][0] + .12
    idx = np.flatnonzero((path[:-1,1]<gate) & (path[1:,1]>=gate) & (abs(path[1:,2])<=.25))
    gate_time = None
    if len(idx):
        i = idx[0]
        gate_time = float(np.interp(gate, path[i:i+2,1],path[i:i+2,0]))
    until = gate_time if gate_time is not None else row["seconds"]
    events = [e for e in row["events"] if e["time_s"]<=until]
    np.savez_compressed(target/"trace.npz",**trace)
    memory.observe_log(graph, row["events"], path)
    memory.store(target/"memory_after.json")
    reloaded = RoadMemory.load(graph,target/"memory_after.json")
    assert (memory.open,memory.walls)==(reloaded.open,reloaded.walls)
    save(target/"report.json",row)
    summary = dict(mode=mode,seed=seed,start=row["start_xyz"],gate_time_s=gate_time,
                   trial_s=row["seconds"],fell=row["fell"],collision=row["collision"],
                   actor_sha256=ev.sha(ev.BASE),trace_sha256=ev.sha(target/"trace.npz"),
                   source_map=ev.sha(scene/"layout.json"),
                   plans=[dict(t=e["time_s"],node=e["from_node"],path=e["remaining"][:5]) for e in events if e["event"]=="planned"],
                   replans=sum(e["event"]=="planned" for e in events)-1,
                   blocked=[e for e in events if e["event"]=="blocked_connector"],
                   local_returns=[e for e in events if e["event"]=="returned_to_local_junction"],
                   revisions=[e for e in events if e["event"]=="reconsider_local_memory"],
                   local_pits=[e for e in events if e["event"]=="depression_connector_bypassed"])
    if full_course:
        summary["full_course_audit"] = row["full_course_audit"]
    save(target/"summary.json",summary)
    return summary


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for n in ("reference","changed","classroom","out"):
        cli.add_argument(n,type=Path)
    cli.add_argument("--seed",type=int,default=146301)
    cli.add_argument("--seconds",type=float,default=220.)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=False)
    reference=load(args.reference/"report.json")
    assert reference["strict_run_passed"] and reference["seed"]!=args.seed
    graph=load(args.reference/"network.json")
    before=RoadMemory(graph)
    with np.load(args.reference/"trace.npz",allow_pickle=False) as src:
        before.observe_log(graph,reference["events"],src["path"])
    before.store(args.out/"memory_before.json")
    for file in (Path(__file__),Path(__file__).with_name("steel_will_revisable_memory.py")):
        shutil.copy2(file,args.out/file.name)
    jobs=[(mode,scene,args.out,args.classroom,args.seed,duration) for mode,scene,duration in
          [("permanent",args.changed,args.seconds),("adaptive",args.changed,args.seconds),
           ("same_map_adaptive",args.reference,82.)]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(run,jobs))
    assert all(r["start"]==results[0]["start"] and r["actor_sha256"]==reference["actor_sha256"] for r in results)
    save(args.out/"comparison.json",dict(scope="first merge only, native from shared start",trials=results))
    for r in results:
        print(r["mode"],r["gate_time_s"],r["fell"],r["collision"],flush=True)
