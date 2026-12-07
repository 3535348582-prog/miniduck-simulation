"""Windows physical keyboard -> authenticated SSH -> board-local 50 Hz controller."""
import argparse, ctypes, json, os, pathlib, queue, re, subprocess, sys, threading, time
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'pc-wifi-teleop-v5/kit/deployment/scripts'))
from keymap import classify

TABLE="""W / S        前进 / 后退
1 / 7 / 8 / 9    普通 / 原平地快走 / 纠偏 / 长直行（松方向键选档；仅单独 W，板端无动力）
A / D        向左转 / 向右转（不下横移指令）
W+A / W+D    向前同时左转 / 右转（真实双轴指令）
Q / E        左横移 / 右横移（不下转向指令）
Shift+W      面朝坡上，向前上坡
Shift+S      面朝坡下，向前下坡，不倒车
Tab          确认终点在平地，申请/取消 10 秒庆祝
Space        解锁 / 暂停；松方向键 = 停止移动、回归位
Esc          退出；现场须有人扶护并掌握物理断力"""
VK={'w':87,'a':65,'s':83,'d':68,'q':81,'e':69,'shift':16,'space':32,'tab':9,'esc':27}

def board_message(line):
    if line.startswith('@LINK '):
        d=json.loads(line[6:])
        return f"板端无动力：收到 {d['received']}，板端档位 {d.get('profile','normal')}，持续 {d['held_s']} s；有效回包 {d['valid_frames']}，最大间隔 {d['max_gap_ms']} ms"
    if line.startswith('NOT ENABLED in this session:'):
        return '板端已拒绝：本次模式未开放 '+line.partition(':')[2].strip()
    if not line.startswith('@FIELD '): return line
    d=json.loads(line[7:])
    state={'blocked':'未开放','release_keys':'换档互锁／冲突，请全松键后重选','neutral_dwell':'平地换向：保持新键，中性过渡至少 0.4 秒','gait':'步态目标已写入','no_command':'已归零／保持站姿',
           'paused':'暂停','warmup':'解锁后等待','waiting_for_start_pose':'等待姿态或足底稳定',
           'dance':'庆祝','dance_post_hold':'舞后站稳'}.get(d['state'],d['state'])
    return (f"板端：{state} | 收到 {d['requested']} | 指令 {d['command']} | "
            f"IMU 相对航向 {d['imu_yaw_deg']}° | 关节目标差 {d['joint_error_rad']} rad"+
            (f" | 有效回包 {d['valid_frames']}，板端持续 {d['held_s']} s" if 'valid_frames' in d else ''))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('host',nargs='?')
    p.add_argument('--port',type=int,default=22);p.add_argument('--python',default='python3')
    p.add_argument('--seconds',type=int,default=60);p.add_argument('--grade',type=int,choices=(0,1),default=0)
    p.add_argument('--flat-fast',action='store_true')
    p.add_argument('--trial-keys',action='store_true',help='Enable attended experimental flat turning and lateral motion')
    g=p.add_mutually_exclusive_group();g.add_argument('--live',action='store_true');g.add_argument('--link-check',action='store_true');g.add_argument('--desk-test',action='store_true');g.add_argument('--keys',action='store_true')
    g.add_argument('--shadow',action='store_true',help='Real board reads sensors, no servo writes')
    p.add_argument("--pitch-trim",action="store_true",help="Experimental IMU pitch feedback; --shadow only")
    a=p.parse_args()
    if a.pitch_trim and not a.shadow:p.error("--pitch-trim requires --shadow")
    if a.keys: print(TABLE);return 0
    if a.live: p.error('V103 hardware motion has not passed acceptance; use --shadow or --link-check')
    if a.grade or a.flat_fast or a.trial_keys:p.error('New method: no legacy grade, speed or trial overrides')
    if not a.desk_test and not re.fullmatch(r'[A-Za-z0-9_][\w.-]*@[A-Za-z0-9][\w.-]*',a.host or '',re.ASCII):p.error('provide the robot user@host')
    if not re.fullmatch(r'(?:python3?|/[\w./-]+)',a.python,re.ASCII) or not(1<=a.port<=65535 and 1<=a.seconds<=1800):p.error('invalid port, seconds (1..1800) or remote Python')
    ssh=['ssh','-T','-p',str(a.port),'-o','StrictHostKeyChecking=yes','-o','ServerAliveInterval=3','-o','ServerAliveCountMax=2']
    remote=(f'cd "$HOME/miniduck-simulation/methods/pc-wifi-v103" && exec {a.python} -u board.py --max-seconds {a.seconds} ')
    if not (a.live or a.desk_test or a.link_check or a.shadow):
        return subprocess.call(ssh+[a.host,remote+'--check'])
    if sys.platform!='win32':p.error('PC key window requires Windows; the robot runs Linux')
    import tkinter as tk
    root=tk.Tk();root.title('MiniDuck | '+('实机 · 有动力' if a.live else '无电机测试'))
    root.resizable(False,False)
    cap='V103 | 1 normal / 2 crest / 3 valley / 4 runout / 5 plateau / 6 crest_fast / 7 flat_fast / 8 flat_straight / 9 flat_endurance | no motors'
    tk.Label(root,text=TABLE+'\n'+cap,justify='left',padx=18,pady=10,font=('Microsoft YaHei',12)).pack()
    info=tk.StringVar(value='点击本窗口以取得焦点，再操作；切换窗口将退出。')
    tk.Label(root,textvariable=info,wraplength=650,justify='left',padx=10,pady=10).pack()
    root.update(); root.focus_force()
    proc=None; q=queue.Queue(); closed=False; was_focused=False; note=''; rc=0
    getkey=ctypes.windll.user32.GetAsyncKeyState
    def close(failure=False):
        nonlocal closed,rc
        if closed:return
        closed=True
        if failure:rc=1
        if proc is not None:
            try:proc.stdin.close()
            except OSError:pass
            if proc.poll() is None:proc.terminate()
        root.destroy()
    if not a.desk_test:
        proc=subprocess.Popen(ssh+['-o','BatchMode=yes',a.host,remote+('--enable-motors' if a.live else ('--shadow --pitch-trim' if a.pitch_trim else '--shadow') if a.shadow else '--link-check')],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
        def reader():
            for line in proc.stdout:q.put(line.strip())
            q.put(None)
        threading.Thread(target=reader,daemon=True).start()
    cue='normal'
    cue_names=('normal','crest','valley','runout','plateau','crest_fast','flat_fast','flat_straight','flat_endurance')
    last_key,held_since=None,time.monotonic()
    def poll():
        nonlocal was_focused,note,last_key,held_since,cue
        focused=root.focus_displayof() is not None
        if was_focused and not focused:close();return
        was_focused|=focused
        keys={k for k,v in VK.items() if getkey(v)&0x8000} if focused else set()
        state=classify(keys)
        if focused and state=='idle':
            for i,name in enumerate(cue_names,49):
                if getkey(i)&0x8000: cue=name;break
        now=time.monotonic()
        if state!=last_key:last_key,held_since=state,now
        if state=='quit':close();return
        while not q.empty():
            line=q.get()
            if line is None:
                code=proc.wait(); print('SSH exited:',code,flush=True);close(bool(code));return
            if re.fullmatch(r'@DUCK2 [0-9a-f]{24}',line):
                try:proc.stdin.write(line.split()[1]+' '+state+':'+cue+'\n');proc.stdin.flush()
                except (OSError,ValueError):close(True);return
            elif line:
                note=board_message(line); print(line,flush=True)
        info.set(f'电脑按键：{state} | 地形提示：{cue}（持续 {now-held_since:.1f} s） | '+('本机显示，不连机器人' if a.desk_test else note))
        root.after(10,poll)
    root.protocol('WM_DELETE_WINDOW',close);root.after(10,poll)
    try:root.mainloop()
    finally:
        if not closed:close()
    return rc

if __name__=='__main__':raise SystemExit(main())
