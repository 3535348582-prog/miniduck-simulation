"""Build deterministic V103-only team kit. Two Git download names, one payload."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import hashlib, subprocess
from io import BytesIO
H=Path(__file__).resolve().parent
ROOT=H.parents[1]; LEG=H.parent/'pc-wifi-teleop-v5'; KIT=LEG/'kit'
def files():
    # A source allowlist: never include a teammate's local calibration or run outputs.
    index=subprocess.check_output(['git','-C',str(ROOT),'ls-files','-z','--',str(KIT.relative_to(ROOT).as_posix())])
    tracked={ROOT/p.decode('utf8') for p in index.split(b'\0') if p}
    common=[p for p in tracked if (KIT/'sim_bench' in p.parents or
        KIT/'deployment/mini_bdx_runtime' in p.parents and p.suffix=='.py') and p.suffix.lower() not in ('.onnx','.npz')]
    common += [KIT/'deployment/scripts'/s for s in [
      'check_mujoco_forward_candidate.py','field_pilot.py','probe_mujoco_forward.py','precision_turn.py','mirror_turn.py','field_keys.py','pilot_skills.py','keymap.py','wifi_keys.py','foot_order.py',
      'control/__init__.py','control/victory_dance.py','control/victory_dance_10s.py']]
    common += [KIT/'pc_control.py',KIT/'队友上机提示词.txt',KIT/'environment/robot.txt']
    method=[H/s for s in ['board.py','pc.py','assist.py','cues.py','shadow.py','release.py','bench_loop.py','ridge.py','pitch_trim.py','keyboard_sim.py','evaluate_pitch.py','test_contract.py','test_pitch_trim.py','model/policy.json','model/policy.onnx','model/reference.npz','pitch-paired.json']]
    method += [H/s for s in ['evaluate_flat_speed.py','render_flat_speed.py','flat-speed-30s.json','FLAT-SPEED.md']]
    method += [H/s for s in ['evaluate_flat_straight.py','flat-straight-paired.json','FLAT-STRAIGHT.md']]
    method += [H/s for s in ['evaluate_flat_endurance.py','diagnose_flat_release.py','flat-endurance-paired.json','flat-release-phases.json','FLAT-ENDURANCE.md']]
    out={p.relative_to(ROOT).as_posix():p.read_bytes() for p in common+method}
    for path in method:
        if path.parent == H and path.suffix in ('.py','.json'):
            key=path.relative_to(ROOT).as_posix()
            out[key]=out[key].replace(b'\r\n',b'\n')
    # Top-level wrapper for the old flat-layout download.
    out['pc_control.py']=b'from pathlib import Path\nimport runpy,sys\np=Path(__file__).resolve().parent/"methods/pc-wifi-v103/pc.py"\nsys.path.insert(0,str(p.parent))\nrunpy.run_path(str(p),run_name="__main__")\n'
    out['README.txt']=(KIT/'队友上机提示词.txt').read_bytes()
    out['methods/pc-wifi-v103/README.md']=(KIT/'队友上机提示词.txt').read_bytes()+b"\nFull GitHub guide and source: https://github.com/3535348582-prog/miniduck-simulation/tree/method/pc-wifi-v103/methods/pc-wifi-v103\n"
    out['SHA256SUMS.txt']=''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k,v in sorted(out.items())).encode()
    return out
def build():
    new=H/'downloads/miniduck-pc-wifi-v103.zip'
    old=LEG/'downloads/miniduck-wifi-teleop-v5.zip'
    new.parent.mkdir(exist_ok=True)
    payload=BytesIO()
    with ZipFile(payload,'w') as z:
        for k,v in sorted(files().items()):
            zi=ZipInfo(k,(2026,12,7,0,0,0));zi.create_system=3;zi.external_attr=0o100644<<16
            z.writestr(zi,v,compress_type=ZIP_DEFLATED,compresslevel=9)
    with ZipFile(payload) as z:
        assert z.testzip() is None
        assert {n for n in z.namelist() if n.endswith(('.npz','.onnx'))}=={'methods/pc-wifi-v103/model/policy.onnx','methods/pc-wifi-v103/model/reference.npz'}
    for path in (new,old):
        path.write_bytes(payload.getvalue())
    print(hashlib.sha256(new.read_bytes()).hexdigest(),new.stat().st_size)
if __name__=='__main__':build()
