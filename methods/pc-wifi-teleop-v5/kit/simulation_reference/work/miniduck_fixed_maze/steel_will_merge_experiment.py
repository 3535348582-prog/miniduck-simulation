"""Run isolated native lane-merge tests against the frozen Steel Will fork memory."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("variant", choices=["lead", "early", "adaptive"])
    cli.add_argument("scene", choices=["b_closed", "a_closed"])
    cli.add_argument("seeds", type=int, nargs="+")
    cli.add_argument("--seconds", type=int, default=300)
    cli.add_argument("--full-course", action="store_true")
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--classroom", type=Path, required=True)
    args = cli.parse_args()
    os.environ["MINIDUCK_TRAINING"] = str(args.classroom)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    import numpy as np
    from steel_will_memory_recheck_trial import run
    from steel_will_memory_native_cases import crossing
    import steel_will_curriculum as course

    source = args.data / "level_10_choice_v3_native_swapped_sides_20261130"
    snapshot = args.data / "route_memory_choice_v3_20261130/source/sample_seeds.py"
    spec = importlib.util.spec_from_file_location("frozen_early", snapshot)
    early = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(early)
    original = source / args.scene / "network.json"
    if sha(original) != "76f755bb5c47d6a7ba0e38ccf171d988b16a7ce87d2b82cff1f56396168655b9":
        raise ValueError("Unexpected source graph")
    graph = json.loads(original.read_text(encoding="utf8"))
    if args.variant != "adaptive" and args.scene == "b_closed":
        graph.update(merge_slow=True, merge_lateral_m=.15, merge_speed_m_s=.055)
    if args.variant == "lead":
        graph.update(merge_turn_lead_m=.10)
    for seed in args.seeds:
        tag = args.variant + "_" + str(args.seconds) + ("_full" if args.full_course else "")
        folder = args.out / tag / args.scene / str(seed)
        inp = folder / "input"
        target = folder / args.variant
        if not (target / "summary.json").is_file():
            inp.mkdir(parents=True, exist_ok=False)
            (inp / "network.json").write_text(json.dumps(graph), encoding="utf8")
            shutil.copy2(source / args.scene / "layout.json", inp / "layout.json")
            shutil.copy2(source / "memory_before.json", folder / "memory_before.json")
            change = nullcontext() if args.variant == "adaptive" else patch.object(
                course, "make_pilot", early.early_factory(graph))
            with change:
                case = (args.variant, inp, folder, args.classroom, seed, args.seconds)
                if args.full_course:
                    run(case, full_course=True)
                else:
                    run(case)
        elif json.loads((inp / "network.json").read_text(encoding="utf8")) != graph:
            raise ValueError("Already completed case has different inputs")
        summary = json.loads((target / "summary.json").read_text(encoding="utf8"))
        report = json.loads((target / "report.json").read_text(encoding="utf8"))
        with np.load(target / "trace.npz", allow_pickle=False) as trace:
            path = trace["path"]
            gate = graph["nodes"]["J1"][0] + .12
            outcome = dict(seed=seed, scene=args.scene, variant=args.variant,
                           strict_gate=crossing(path, gate, .25), junction=crossing(path,gate),
                           wave_exit=crossing(path,-18.26), end_x=float(path[-1,1]),
                           events=[e for e in report["events"] if e["event"]=="completed_merge_lead_in"],
                           seconds=report["seconds"], fell=report["fell"], collision=report["collision"],
                           full_pass=report["strict_run_passed"], actor=summary["actor_sha256"],
                           input_memory=sha(folder / "memory_before.json"), detector=sha(snapshot),
                           controller=sha(Path(__file__).with_name("steel_will_dp6.py")))
        (folder / "outcome.json").write_text(json.dumps(outcome, indent=2), encoding="utf8")
        print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
