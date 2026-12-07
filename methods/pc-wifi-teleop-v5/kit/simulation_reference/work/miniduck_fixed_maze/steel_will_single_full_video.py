"""Render and verify the complete recorded native trial, including a recorded dance."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from steel_will_replay import select_dance


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def sha(file):
    with file.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ("classroom","run","out-dir"):
        cli.add_argument("--"+flag,type=Path,required=True)
    cli.add_argument("--memory-finish",action="store_true",help="Use same-process independently scored terminal dance traces")
    cli.add_argument("--variant",help="Short policy name in the filename and receipt (defaults to the run directory)")
    cli.add_argument("--policy-caption",help="Display name identifying the actual policy")
    args=cli.parse_args()
    run=args.run.resolve()
    report,summary,layout=(read(run/name) for name in ("report.json","summary.json","layout.json"))
    trace=run/"trace.npz"
    trace_hash=sha(trace)
    if trace_hash!=summary["trace_sha256"]:
        raise ValueError("Trace differs from the physical trial receipt")
    with np.load(trace,allow_pickle=False) as data:
        path,qpos=data["path"],data["qpos"]
        dance,dance_times,cel=select_dance(report,data,args.memory_finish)
        assert len(qpos)==len(path) and len(path)>1 and np.allclose(qpos[:,:2],path[:,1:3])
        assert np.isfinite(qpos).all() and np.isfinite(path).all() and np.all(np.diff(path[:,0])>0)
        assert path[0,0]<=.041 and abs(report["seconds"]-path[-1,0])<=.041
        if dance is not None:
            assert np.isfinite(dance).all() and dance.shape[1]==qpos.shape[1]
        dance_poses=len(dance) if dance is not None else 0
    duration=float(cel["ended_s"] if dance_poses else report["seconds"])
    if dance_poses and not math.isclose(duration-report["seconds"],.02*dance_poses,abs_tol=.001):
        raise ValueError("Recorded dance pose count and duration disagree")
    crossing=np.flatnonzero((path[:,1]>=layout["finish_line_x"]) & (np.abs(path[:,2]-layout["goal_xy"][1])<=.13))
    memory=report.get("independent_memory_finish") if args.memory_finish else None
    verification_file=run.parent.parent/"verified.json"
    verified_source=None
    if memory and verification_file.is_file():
        verified_source=read(verification_file)
        if memory["passed"] and verified_source.get("verified_same_navigation_and_continuous_celebration") is False:
            raise ValueError("Saved same-navigation and dance verification failed")
    if memory and memory["passed"] and cel.get("pass") and dance_poses:
        verdict="memory_route_passed_with_dance"
    elif report["strict_run_passed"] and cel.get("pass") and dance_poses:
        verdict="passed_with_dance"
    elif report["fell"] or cel.get("fell"):
        verdict="fell"
    elif report["collision"] or cel.get("wall_hit") or cel.get("body_ground_hit"):
        verdict="collision"
    elif len(crossing):
        verdict="crossed_line"
    else:
        verdict="recorded_end"
    args.out_dir.mkdir(parents=True,exist_ok=True)
    variant=args.variant or run.name
    if not re.fullmatch(r"[A-Za-z0-9_-]+",variant):
        raise ValueError("The policy name must be a filename-safe identifier")
    out=args.out_dir/f"seed{report['seed']}_{variant}_fullcourse_{verdict}_1x.mp4"
    receipt=out.with_suffix(".json")
    if out.exists() or receipt.exists():
        if out.is_file() and receipt.is_file():
            old=read(receipt)
            if old.get("trace_sha256")==trace_hash and old.get("video_sha256")==sha(out) and old.get("decoded_frames")==math.ceil(duration*16):
                print(json.dumps(old,ensure_ascii=True));return
        raise FileExistsError(out)
    partial=out.with_name(f".{out.stem}.{uuid4().hex}.partial.mp4")
    renderer=Path(__file__).with_name("steel_will_replay.py")
    quiet=getattr(subprocess,"CREATE_NO_WINDOW",0)
    caption="全程试跑"
    if memory:
        memory_grade="通过" if memory["passed"] else "未通过"
        original_grade="通过" if report["strict_run_passed"] else "未通过"
        seen,total=memory["navigation"]["wall_coverage_this_run"]
        caption=f"记忆路线验收{memory_grade} · 原全墙验收{original_grade}（本次核实 {seen}/{total}）"
    if args.policy_caption:
        caption=f"{args.policy_caption} · {caption}"
    extra=["--memory-finish"] if args.memory_finish else []
    subprocess.run([sys.executable,"-B",str(renderer),"--classroom",str(args.classroom),"--curriculum",
                    "--run",str(run),"--speed","1","--third-person","--finish-line","--last-recorded-frame",
                    *extra,"--caption",caption,"--out",str(partial)],check=True,creationflags=quiet)
    decode=subprocess.run([get_ffmpeg_exe(),"-v","error","-xerror","-nostdin","-nostats","-progress",
                           "pipe:1","-i",str(partial),"-map","0:v:0","-f","null","-"],
                          check=True,capture_output=True,text=True,creationflags=quiet)
    frames=int([s.split("=",1)[1] for s in decode.stdout.splitlines() if s.startswith("frame=")][-1])
    if frames!=math.ceil(duration*16):
        raise ValueError(f"Expected {math.ceil(duration*16)} frames, got {frames}")
    result=dict(seed=report["seed"],variant=variant,policy_caption=args.policy_caption,verdict=verdict,strict_run_passed=report["strict_run_passed"],
                native_navigation_seconds=report["seconds"],native_end_s=duration,recorded_path_end_s=float(path[-1,0]),
                real_qpos_samples=len(path),observed_finish_line_s=float(path[crossing[0],0]) if len(crossing) else None,
                finish_line_x=layout["finish_line_x"],finish_lane_y_bounds=[layout["goal_xy"][1]-.13,layout["goal_xy"][1]+.13],
                final_xy=report["final_xy"],nav_goal_reached=report.get("goal_reached"),settled_s=report.get("strict_settle_s"),
                fell=report["fell"],collision=report["collision"],fall_reason=report.get("fall_reason"),dance_poses=dance_poses,
                celebration=cel,full_course_audit=report.get("full_course_audit"),fps=16,decoded_frames=frames,
                video_seconds=frames/16,playback_speed=1,continuous=True,source=str(run),
                trace_sha256=trace_hash,actor_sha256=summary["actor_sha256"],layout_sha256=sha(run/"layout.json"),
                native_report_sha256=sha(run/"report.json"),renderer_sha256=sha(renderer),file=str(out),
                video_sha256=sha(partial),bytes=partial.stat().st_size)
    if memory:
        result.update(independent_memory_finish=memory,first_dance_record_mission_s=float(dance_times[0]) if dance_poses else None,
                      last_dance_record_mission_s=float(dance_times[-1]) if dance_poses else None,
                      original_celebration=report.get("celebration"))
    if verified_source:
        result.update(source_verification=str(verification_file),source_verification_sha256=sha(verification_file),
                      navigation_unchanged=verified_source.get("navigation_unchanged"),
                      verified_same_navigation_and_continuous_celebration=verified_source.get("verified_same_navigation_and_continuous_celebration"))
    partial.rename(out)
    receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({key:result[key] for key in ("seed","verdict","native_end_s","decoded_frames","video_sha256","bytes","file")},ensure_ascii=True))


if __name__=="__main__":
    main()
