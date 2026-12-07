"""Drive the actual pilot loop with ONNX, a simulated clock and fake IO; never uses GPIO."""
import io, json, math, sys, unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
BASE=Path(__file__).resolve().parent/'deployment'
sys.path.insert(0,str(BASE/'scripts'))
import field_pilot as fp
from pilot_skills import Intent
S=(.025,.02,.025,.20)
class Clock:
    def __init__(self): self.t=0.
    def monotonic(self): return self.t
    def sleep(self,t): self.t+=t
class SimBoard:
    def __init__(self,p,c):
        self.p,self.c=p,c
        self.q=p.default.copy()
        self.off=False
        self.lost=False
        w,x,y,z=p.contract['initial_qpos_wxyz'][3:7]
        self.g=9.81*np.array([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)])
    def get_data(self):return dict(gravity=self.g,gyro=np.zeros(3),accelero=self.g,
                                   relative_yaw=0.,sample_monotonic=self.c.t)
    def get_present_positions(self):return self.q.copy()
    def get_present_velocities(self):return np.zeros(10)
    def get(self):return [0 if self.lost and self.c.t>7 else 1,1]
    def set_position_all(self,val):self.q=np.array([val[j] for j in fp.JOINTS])
    def turn_off(self):self.off=True
class Keys:
    def __init__(self,c):
        self.intent,self.clock,self.speeds=Intent(),c,S
        self.armed=self.stopped=False
        self.command_timeout=.25
        self.dance_requested=False
    def stop(self):self.stopped=True
    def get_last_command(self):
        t=self.clock.t
        arm=not self.armed
        self.armed=True
        k='f' if 2<t<2.1 else ('g' if t>=5 else '')
        self.intent.feed(list(k),t,.25)
        cmd,self.dance_requested=self.intent.request(t,S)
        return cmd,NS(A=NS(triggered=arm)),None,None
class Tests(unittest.TestCase):
    def test_real_actors_in_control_loop(self):
        class WalkKeys(Keys):
            def get_last_command(self):
                t=self.clock.t
                arm=not self.armed; self.armed=True
                # First second after arming is still warmup.
                key='w' if 2<=t<2.6 else 's' if 3.6<=t<4.2 else 'q' if 5.4<=t<6 else ''
                self.intent.feed(list(key),t,.25)
                cmd,self.dance_requested=self.intent.request(t,S)
                return cmd,NS(A=NS(triggered=arm)),None,None
        for m in ('v16','v35'):
            c=Clock();p=fp.HeadingPolicy.load(BASE/f'policies/{m}/policy.onnx')
            b=SimBoard(p,c);k=WalkKeys(c);out=io.StringIO()
            fp.run_keyboard(p,b,b,b,k,out,8,clock=c)
            rows=[json.loads(s) for s in out.getvalue().splitlines()]
            moving=[r for r in rows if r.get('gait_active')]
            self.assertTrue(any(r['command'][0]>0 for r in moving))
            self.assertTrue(any(r['command'][0]<0 for r in moving))
            self.assertTrue(any(r['command'][2]>0 for r in moving))
            self.assertTrue(any(np.linalg.norm(r['target']-p.default)>1.e-3 for r in moving))
            self.assertTrue(b.off and k.stopped)
    def test_feet_and_ceiling(self):
        from foot_order import infer_order
        self.assertEqual(infer_order([0,0],[1,0],[0,1],[1,1]),[0,1])
        self.assertEqual(infer_order([0,0],[0,1],[1,0],[1,1]),[1,0])
        with self.assertRaises(ValueError):infer_order([0,0],[1,0],[1,0],[1,1])
        i=Intent(0);i.feed(['u','w'],0,.25)
        self.assertFalse(i.request(0,S)[0].any())
    def test_profiles_and_deadman(self):
        for angle in range(1,11):
            key=str(angle) if angle<10 else 't'
            for mode in ['u','n']:
                i=Intent();i.feed([key,mode,'w'],0,.25)
                for j in range(12): cmd=i.request(j*.02,S)[0]
                self.assertEqual(i.grade,angle)
                self.assertTrue(.01<cmd[0]<=S[0])
                self.assertFalse(i.request(.26,S)[0].any())
        i=Intent()
        for k,axis,sign in [('w',0,1),('s',0,-1),('q',2,1),('e',2,-1),('a',1,1),('d',1,-1)]:
            i.feed([k],0,.25)
            self.assertEqual(np.sign(i.request(0,S)[0][axis]),sign)
        for k,sign in [('j',1),('l',-1)]:
            i.feed([k],0,.25)
            self.assertEqual(np.sign(i.heading_turn(np.zeros(3),0.,0.,.2)[2]),sign)
            self.assertEqual(i.heading_turn(np.zeros(3),sign*math.pi/6,0.,.2)[2],0.)
        i.feed(['f','r','w'],0,.25)
        for _ in range(15):cmd=i.request(0,S)[0]
        self.assertAlmostEqual(cmd[0],S[0]); i.feed(['c','w'],0,.25)
        self.assertFalse(i.request(0,S)[0].any())
        i.feed(['u','r'],0,.25); self.assertEqual(i.mode,'up')
        with self.assertRaises(KeyboardInterrupt):i.feed(['w','\x1b'],0,.25)
    def test_loop(self):
        for lost in (False,True):
            c=Clock(); p=fp.HeadingPolicy.load(BASE/'policies/v35/policy.onnx')
            b=SimBoard(p,c); k=Keys(c); out=io.StringIO(); b.lost=lost
            if lost:
                with self.assertRaisesRegex(RuntimeError,'support'):
                    fp.run_keyboard(p,b,b,b,k,out,18,clock=c)
            else:
                fp.run_keyboard(p,b,b,b,k,out,18,clock=c)
                rows=[json.loads(s) for s in out.getvalue().splitlines()]
                ticks=[r['dance_tick'] for r in rows if r.get('dance_tick') is not None]
                self.assertEqual(ticks,list(range(600)))
                self.assertGreaterEqual(sum(r.get('holding_reason')=='dance_post_hold' for r in rows),100)
            self.assertTrue(b.off and k.stopped)
if __name__=='__main__': unittest.main()
