"""Human-in-the-loop native simulation. No SSH, GPIO, autonomous route or synthetic key presses."""
import argparse
import ctypes
import sys
import time
import tkinter as tk
from board import KIT, verify
import bench_loop as b
from keymap import classify

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    terrain=parser.add_mutually_exclusive_group()
    terrain.add_argument("--grade",type=int,choices=(1,5,8,10),default=5)
    terrain.add_argument("--flat",action="store_true",help="Level floor: 1 normal / 7 fast / 8 straight / 9 endurance. Select with motion keys up.")
    parser.add_argument("--legacy-stop",action="store_true",help="Compare with immediate return home")
    parser.add_argument("--pitch-trim",action="store_true",help="Experimental IMU ankle feedback on straight W only")
    a=parser.parse_args()
    if sys.platform!="win32":parser.error("Windows PC keyboard required")
    verify();b.setup(KIT/"sim_bench")
    import mujoco.viewer
    root=tk.Tk();root.title("V103 | keyboard control | simulation only")
    msg=tk.StringVar(value="Click here, press and release Space to arm, then hold W after one second.")
    tk.Label(root,textvariable=msg,padx=16,pady=16).pack()
    modes=((None,"crest","valley","runout","plateau","crest_fast","flat_fast","flat_straight","flat_endurance") if a.flat else (None,"crest","valley","runout","plateau","crest_fast"))
    tk.Label(root,text="W/S / A/D / WA/WD / Q/E / Shift+W/S / Space pause / Esc quit\n1 normal / 2 crest / 3 valley / 4 runout / 5 plateau / 6 crest_fast"+(" / 7 flat_fast / 8 flat_straight / 9 flat_endurance" if a.flat else "")+" (select with motion keys released)").pack()
    root.update()
    viewer=None; wall=None; started=None;focused=False;mode=None;closed=False
    def close():
        nonlocal closed
        closed=True
    root.protocol("WM_DELETE_WINDOW",close)
    def operator(sim,t):
        nonlocal viewer,wall,started,focused,mode
        if viewer is None:
            viewer=mujoco.viewer.launch_passive(sim.model,sim.data)
            viewer.cam.distance=1.8;viewer.cam.azimuth=90;viewer.cam.elevation=-24
            root.lift();root.focus_force()
            wall=time.monotonic();started=t
        root.update()
        if closed or not viewer.is_running():return "quit",None
        focus=root.focus_displayof() is not None
        if focused and not focus:return "quit",None
        focused|=focus
        pressed=lambda vk: bool(ctypes.windll.user32.GetAsyncKeyState(vk)&0x8000)
        keys={k for k,n in dict(w=87,a=65,s=83,d=68,q=81,e=69,shift=16,space=32,tab=9,esc=27).items() if focus and pressed(n)}
        key=classify(keys)
        if focus and key=="idle":
            for i,name in enumerate(modes,49):
                if pressed(i):mode=name;break
        msg.set(f"V103 | held={key} | operator profile={mode or 'normal'} | sim t={t:.1f}s")
        viewer.cam.lookat[:]=sim.data.qpos[:3];viewer.sync()
        time.sleep(max(0,wall+t-started-time.monotonic()))
        return key,mode
    try:
        result=b.run("v103","forward" if a.flat else "up",0,duration=180.,ridge=None if a.flat else a.grade,operator=operator,soft_stop=not a.legacy_stop,pitch_trim=a.pitch_trim)
        if result.get('guard'): raise SystemExit('Physics guard: '+result['guard'])
    except KeyboardInterrupt: pass
    finally:
        if viewer is not None:viewer.close()
        root.destroy()
if __name__=="__main__":main()
