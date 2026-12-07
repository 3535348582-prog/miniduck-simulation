"""Uncut, 1x native-physics playback of a held W and release. No hardware/GUI input."""
import argparse
from pathlib import Path
import shutil
import uuid
import numpy as np
import mujoco
import imageio_ffmpeg as ff
from PIL import Image, ImageDraw
from board import KIT,verify
import bench_loop as b

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--pitch-pair',action='store_true',help='Same nominal 10-degree ridge before/after experimental IMU ankle feedback')
    a=ap.parse_args(); dest=a.out.resolve()
    if dest.exists():ap.error('Use a new output path')
    verify(); b.setup(KIT/'sim_bench')
    p=dest.with_name('.render-'+uuid.uuid4().hex+'.mp4')
    try:
        enc=ff.write_frames(str(p),(640,384),fps=25,codec='libx264',quality=7,
                            output_params=['-movflags','+faststart'])
        enc.send(None)
        try:
            for grade,trim in (((10,False),(10,True)) if a.pitch_pair else ((5,False),(10,False))):
                rnd=None;frame=0;last=None;start=None
                cam=mujoco.MjvCamera()
                mujoco.mjv_defaultCamera(cam)
                cam.distance=.92;cam.azimuth=94;cam.elevation=-15
                def paint(sim,t,key):
                    nonlocal rnd,frame,last,start
                    if start is None:start=t
                    if (t-start)*25+1e-6<frame:return
                    if rnd is None:rnd=mujoco.Renderer(sim.model,height=384,width=640)
                    cam.lookat[:]=[sim.data.qpos[0]+.08,sim.data.qpos[1],.095]
                    rnd.update_scene(sim.data,camera=cam)
                    img=Image.fromarray(rnd.render());dr=ImageDraw.Draw(img)
                    dr.rectangle((0,0,639,32),fill='#111827')
                    dr.text((8,1),f'V103 / {grade} deg ridge / scripted PC key: {key} / pitch assist: {trim} / 1x',fill='white')
                    dr.text((8,16),f't={t-start:.2f}s    measured x={sim.data.qpos[0]:.3f}m  | ramp entry .18 / exit .98 m',fill='white')
                    enc.send(np.ascontiguousarray(img).tobytes());last=img;frame+=1
                try:
                    res=b.run('v103','forward',0,0,1.0,duration=50,ridge=grade,observe=paint,soft_stop=True,pitch_trim=trim)
                finally:
                    if rnd:rnd.close()
                if last is None:raise RuntimeError('No rendered physics frames')
                dr=ImageDraw.Draw(last);dr.rectangle((0,328,639,383),fill='#14232d')
                dr.text((8,335),f"END | gate: {'PASS' if res['passed'] else 'FAIL'} | max x={res['max_x']:.3f} m",fill='white')
                dr.text((8,354),res['guard'] or f"Release shift: {res['release_shift_m']:.3f}m",fill='white')
                for _ in range(45):enc.send(np.ascontiguousarray(last).tobytes())
                print(grade,frame,res['passed'],res['guard'],flush=True)
        finally:enc.close()
        with p.open('rb') as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst)
    finally:
        p.unlink(missing_ok=True)
if __name__=='__main__':main()
