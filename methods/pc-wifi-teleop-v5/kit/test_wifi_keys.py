"""No GPIO, no network, no motor commands. Real group ONNX files in loop tests."""
import io,json,sys,unittest
from types import SimpleNamespace as NS
import numpy as np
from test_no_motors import Clock,SimBoard,BASE,fp,S
from field_keys import FieldIntent,classify
from wifi_keys import Lease
from mirror_turn import observation,legs

class WifiTests(unittest.TestCase):
    def test_chords(self):
        for key,expect,sign in [('a','left',(0,0,1)),('d','right',(0,0,-1)),
            ('wa','arcL',(1,0,1)),('wd','arcR',(1,0,-1)),('q','sideL',(0,1,0)),
            ('e','sideR',(0,-1,0)),('w','forward',(1,0,0)),('s','back',(-1,0,0)),
            (['shift','w'],'up',(1,0,0)),(['shift','s'],'down',(1,0,0))]:
            i=FieldIntent(1); self.assertEqual(classify(key),expect)
            for t in range(15):
                i.receive(expect,t*.02); cmd,_=i.commands(t*.02,S)
            np.testing.assert_array_equal(np.sign(cmd),sign)
            i.receive('idle',.31);self.assertFalse(i.commands(.31,S)[0].any())
        self.assertEqual(classify('ws'),'conflict');self.assertEqual(classify(['space','w']),'brake')
        self.assertEqual(classify(['esc','w']),'quit')
    def test_slope_reverse_interlock(self):
        for grade,expected in [(0,False),(1,True)]:
            i=FieldIntent(grade); i.receive('down',0)
            self.assertEqual(bool(i.commands(0,S)[0][0]>0),expected)
            i.receive('back',.02);self.assertFalse(i.commands(.02,S)[0].any())
            i.receive('idle',.04);i.receive('back',.50);self.assertLess(i.commands(.50,S)[0][0],0)
    def test_lease(self):
        l=Lease();nonce=l.issue(0);self.assertIsNone(l.issue(.02))
        self.assertEqual(l.accept(nonce+' arcL',.04),'arcL');l.issue(.04)
        with self.assertRaises(RuntimeError):l.accept(nonce+' forward',.06)
        with self.assertRaises(RuntimeError):l.check(.30)
        l=Lease();nonce=l.issue(0)
        with self.assertRaises(RuntimeError):l.accept(nonce+' back',.26)
    def test_mirror_involution(self):
        x=np.arange(75,dtype=np.float32)
        np.testing.assert_array_equal(observation(observation(x)),x)
        np.testing.assert_array_equal(legs(legs(x[:10])),x[:10])
    def test_board_loop(self):
        for name in ('arcL','arcR','dance','link_loss'):
            p=fp.HeadingPolicy.load(BASE/'policies/v35/policy.onnx');clock=Clock();board=SimBoard(p,clock)
            class Inputs:
                command_timeout=.25
                speeds=S
                def __init__(self):
                    self.intent=FieldIntent();self.dance_requested=False;self.stopped=False;self.armed=False
                def get_last_command(self):
                    t=clock.t; key='idle'
                    if not self.armed:key='arm'; self.armed=True
                    elif name=='dance' and 4<t<4.15:key='dance'
                    elif name in ('arcL','arcR') and 2<t<3:key=name
                    elif name=='link_loss' and t>2.3:raise RuntimeError('PC heartbeat timeout')
                    arm=self.intent.receive(key,t)
                    vec,self.dance_requested=self.intent.commands(t,S)
                    return vec,NS(A=NS(triggered=arm)),None,None
                def stop(self):self.stopped=True
            k=Inputs();out=io.StringIO()
            if name=='link_loss':
                with self.assertRaisesRegex(RuntimeError,'heartbeat'):fp.run_keyboard(p,board,board,board,k,out,5,clock=clock)
            else:fp.run_keyboard(p,board,board,board,k,out,18 if name=='dance' else 5,clock=clock)
            self.assertTrue(board.off and k.stopped)
            rows=[json.loads(s) for s in out.getvalue().splitlines()]
            if name.startswith('arc'):
                used=[r for r in rows if r.get('gait_active') and r['command'][0]>.01 and abs(r['command'][2])>.01]
                self.assertTrue(used)
                self.assertTrue(all((r['command'][2]>0)==(name=='arcL') and r['command'][1]==0 for r in used))
                self.assertTrue(all(r['mirrored']==(name=='arcR') for r in used))
            if name=='dance':
                self.assertEqual([r['dance_tick'] for r in rows if r.get('dance_tick') is not None],list(range(600)))

if __name__=='__main__':unittest.main()
