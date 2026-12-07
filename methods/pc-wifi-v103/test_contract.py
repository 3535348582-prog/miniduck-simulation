"""No network, GPIO or actuator writes. Run with python test_contract.py."""
import unittest,contextlib,io,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import board,pc,shadow,field_pilot as fp
from wifi_keys import Lease
from keymap import classify
class Contract(unittest.TestCase):
    def test_identity_and_wrong_bytes(self):
        self.assertEqual(len(board.verify()),3)
        with patch.object(Path,'read_bytes',return_value=b'wrong actor'):
            with self.assertRaisesRegex(ValueError,'no fallback'):board.verify()
    def test_both_live_requests_fail(self):
        for mod,argv in ((board,['board.py','--enable-motors']),(pc,['pc.py','robot@duck','--live'])):
            with patch.object(sys,'argv',argv),contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:mod.main()
            self.assertEqual(e.exception.code,2)
    def test_chords_and_expiry(self):
        for keys,action in (({'w','a'},'arcL'),({'w','d'},'arcR'),({'shift','w'},'up'),
                            ({'shift','s'},'down'),({'a','d'},'conflict'),(set(),'idle')):
            self.assertEqual(classify(keys),action)
        l=Lease();t=l.issue(0.);self.assertEqual(l.accept(t+' arcR',.02),'arcR')
        t=l.issue(.03)
        with self.assertRaises(RuntimeError):l.accept(t+' forward',.40)
    def test_cue_protocol(self):
        from cues import ProfileLease
        p=ProfileLease()
        for i,(wire,expected,profile) in enumerate((('forward:crest','conflict','normal'),('idle:crest','idle','crest'),('forward:crest','forward','crest'),('forward:valley','conflict','crest'),('brake:valley','brake','crest'),('quit:valley','quit','crest'))):
            t=i*.04;token=p.issue(t)
            self.assertEqual(p.accept(token+' '+wire,t+.01),expected)
            self.assertEqual(p.profile,profile)
        token=p.issue(.25)
        with self.assertRaises(ValueError):p.accept(token+' idle:fake',.26)
    def test_shadow(self):
        p=fp.HeadingPolicy.load(board.MODEL)
        data=dict(q=p.default.copy(),dq=np.zeros(10),gyro=[0,0,0],accel=[0,0,9.81],contacts=np.ones(2),heading=0)
        out=shadow.proposal(p,data,[.025,0,0],'forward',True,False)
        self.assertEqual(out['servo_position_writes'],0);self.assertEqual(len(out['proposed_target']),10)
        for armed,dance in ((False,False),(True,True)):
            self.assertEqual(shadow.proposal(p,data,[.025,0,0],'forward',armed,dance)['command'],[0.,0.,0.])
    def test_flat_fast_only_changes_pure_w(self):
        from assist import ManualAssist
        from cues import ProfileLease
        a=ManualAssist('flat_fast'); normal=ManualAssist(None)
        w=np.array([.025,0.,0.]); test=lambda motion,v:a.command(motion,v)
        self.assertAlmostEqual(test('forward',w)[0],.0255)
        for _ in range(50):out=test('forward',w)
        self.assertAlmostEqual(out[0],.038)
        self.assertEqual(a.rate,1.);np.testing.assert_array_equal(normal.command('forward',w),w)
        for motion,v in [('arcL',[.025,0,.1]),('arcR',[.025,0,-.1]),('back',[-.02,0,0]),('up',w),('down',w),('forward',[.025,.001,0]),('idle',[0.,0,0])]:
            vec=np.asarray(v);np.testing.assert_array_equal(test(motion,vec),vec)
            self.assertEqual(a.last,0.)
        self.assertAlmostEqual(test('forward',w)[0],.0255)
        l=ProfileLease()
        for i,(m,expected) in enumerate([('forward:flat_fast','conflict'),('idle:flat_fast','idle'),('forward:flat_fast','forward')]):
            t=.04*i;self.assertEqual(l.accept(l.issue(t)+' '+m,t+.01),expected)
    def test_straight_reference_only_no_sensor_or_guard_mutation(self):
        from assist import ManualAssist
        from cues import ProfileLease
        w=np.array([.038,0.,0.]);obs=np.zeros(75,np.float32);obs[6]=.038;obs[-1]=1.
        a=ManualAssist('flat_straight'); pristine=obs.copy()
        np.testing.assert_array_equal(a.command('forward',w),w)
        steered=a.steering_observation(obs)
        self.assertAlmostEqual(np.degrees(np.arctan2(steered[-2],steered[-1])),-2.,places=5)
        np.testing.assert_array_equal(steered[:-2],obs[:-2]);np.testing.assert_array_equal(obs,pristine)
        for m in ('idle','arcL','arcR','left','right','sideL','sideR','back','up','down','brake','conflict'):
            a.command(m,w);self.assertIs(a.steering_observation(obs),obs)
        a.name='flat_fast';a.command('forward',w);self.assertIs(a.steering_observation(obs),obs)
        l=ProfileLease();self.assertEqual(l.accept(l.issue(0.)+' forward:flat_straight',.01),'conflict')
        self.assertEqual(l.accept(l.issue(.03)+' idle:flat_straight',.04),'idle')
        self.assertEqual(l.accept(l.issue(.06)+' forward:flat_straight',.07),'forward')
    def test_endurance_profile_and_release_isolation(self):
        from assist import ManualAssist
        from release import NativeRelease
        from cues import ProfileLease
        a=ManualAssist('flat_endurance');w=np.array([.038,0.,0.]);obs=np.zeros(75,np.float32);obs[6]=w[0];obs[-1]=1.
        np.testing.assert_array_equal(a.command('forward',w),w)
        q=a.steering_observation(obs); self.assertAlmostEqual(float(np.degrees(np.arctan2(q[-2],q[-1]))),-1.25,places=5)
        for key in ('idle','brake','conflict','up','down','back','arcR','arcL','sideR','sideL','left','right'):
            a.command(key,w);self.assertIs(a.steering_observation(obs),obs)
        lease=ProfileLease();self.assertEqual(lease.accept(lease.issue(0.)+' forward:flat_endurance',.01),'conflict')
        self.assertEqual(lease.accept(lease.issue(.03)+' idle:flat_endurance',.04),'idle')
        p=fp.HeadingPolicy.load(board.MODEL);s=NativeRelease(p);t=0.
        for old,key,expected in [('flat_endurance','forward',.60),('flat_straight','forward',.45),('flat_endurance','arcL',.45),('flat_endurance','up',.45)]:
            s.input(key,t,old);s.input('idle',t+.02,'normal')
            self.assertEqual(s.transition_s,expected)
            s.input('idle',t+.04);self.assertEqual(s.transition_s,expected)
            s.input('brake',t+.06);self.assertIsNone(s.at);t+=1
if __name__=='__main__':unittest.main()
