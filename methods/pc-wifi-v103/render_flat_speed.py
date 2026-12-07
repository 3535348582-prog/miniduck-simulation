"""Render paired raw physics runs at 1x. The camera and yardstick do not move."""
import json, math, sys, subprocess
from pathlib import Path
import mujoco
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
from board import KIT,verify
import bench_loop as b
R=Path(__file__).resolve().parent
def main(out):
    if out.exists():raise SystemExit("Refusing to overwrite output")
    rows=json.loads((R/"flat-speed-30s.json").read_text(encoding="utf8"))["rows"]
    verify();b.setup(KIT/"sim_bench")
    dest=out.parent;dest.mkdir(parents=True,exist_ok=True)
    from contextlib import contextmanager
    from uuid import uuid4
    @contextmanager
    def clip_folder(dest):
        tmp=dest/("render-work-"+uuid4().hex);tmp.mkdir()
        try:yield tmp
        finally:
            for filename in ("normal.mp4","flat_fast.mp4"):
                (tmp/filename).unlink(missing_ok=True)
            tmp.rmdir()
    width,height,fps=512,288,20
    with clip_folder(dest) as tmp:
        clips=[]
        for profile in ('normal','flat_fast'):
            ref=next(r for r in rows if r['roll']==0 and r['profile']==profile)
            clip=Path(tmp)/(profile+'.mp4');clips.append(clip)
            wr=ff.write_frames(str(clip),(width,height),fps=fps,codec="libx264",quality=8,output_params=['-threads','1']);wr.send(None)
            ren=None;t0=None;start=None;first_idle=None;frames=0
            cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=[.75,0,.10];cam.distance=2.08;cam.azimuth=90;cam.elevation=-18
            def paint(sim,t,key):
                nonlocal ren,t0,start,first_idle,frames
                if t0 is None:t0=t
                x,y=map(float,sim.data.qpos[:2])
                if key=='forward' and start is None:
                    mat=sim.data.site_xmat[sim.imu].reshape(3,3);ang=math.atan2(float(mat[1,0]),float(mat[0,0]))
                    start=(t,x,y,math.cos(ang),math.sin(ang))
                dist=(100*((x-start[1])*start[3]+(y-start[2])*start[4])) if start else 0.
                if start and key=='idle' and first_idle is None:first_idle=dist
                if (t-t0)*fps+1e-6<frames:return
                if ren is None:ren=mujoco.Renderer(sim.model,height=height,width=width)
                ren.update_scene(sim.data,camera=cam);pic=Image.fromarray(ren.render());dr=ImageDraw.Draw(pic)
                dr.rectangle((0,0,width-1,44),fill='#132532');dr.text((10,4),f"V103   |   {profile.upper()}   |   FLAT   |   1x",fill='white')
                phase='HELD W' if key=='forward' else 'RELEASE' if start else 'PREP'
                dr.text((10,23),f"{phase}   t={t-t0:05.2f}s   forward: {dist:6.1f} cm",fill='#c9ffea')
                wr.send(pic.tobytes());frames+=1
            try:
                row=b.run("v103","forward",0,duration=30.,soft_stop=True,profile=None if profile=='normal' else profile,observe=paint)
            finally:
                if ren:ren.close()
                wr.close()
            if row["guard"] or first_idle is None or abs(first_idle-ref['forward_cm'])>.01:raise ValueError("render did not reproduce reference")
            print(profile,frames,round(first_idle,2),flush=True)
        exe=ff.get_ffmpeg_exe()
        subprocess.run([exe,'-hide_banner','-loglevel','error','-nostdin','-n','-i',str(clips[0]),'-i',str(clips[1]),'-filter_complex','hstack=inputs=2:shortest=1','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart','-an',str(out)],check=True)
        subprocess.run([exe,'-hide_banner','-loglevel','error','-i',str(out),'-f','null','-'],check=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
