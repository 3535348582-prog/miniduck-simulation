"""Continuous pressed state (not repeated OS key-down events), switch and watchdog tests."""
import unittest,math
import test_no_motors
from field_keys import FieldIntent,classify
from wifi_keys import Lease
S=(.025,.02,.025,.20)
class Held(unittest.TestCase):
    def test_board_transport_fragmentation_and_unplug(self):
        # Execute the board protocol, including its actual get_last_command().
        # Only stdin/stdout, polling time, and the peer are simulated (no SSH).
        import io
        import wifi_keys as m
        from unittest.mock import patch
        from types import SimpleNamespace as NS
        from contextlib import ExitStack
        t=0.;buf=[];out=io.StringIO()
        class Stream(io.StringIO):
            def fileno(self):return 77
        out=Stream()
        def read(fd,n):
            if not buf:raise BlockingIOError
            return buf.pop(0)
        with ExitStack() as stack:
            for target,sub in [('os',NS(set_blocking=lambda *a:None,read=read)),
                               ('time',NS(monotonic=lambda:t)),('sys',NS(stdin=Stream(),stdout=out))]:
                stack.enter_context(patch.object(m,target,sub))
            stack.enter_context(patch('sys.stdout',out))
            k=m.WifiKeyboard(S,0,False);n=0
            for tick in range(6000):
                t=tick*.02
                cmd,_,_,_=k.get_last_command()
                line=out.getvalue();out.seek(0);out.truncate()
                if line:
                    token=line.strip().split()[-1]
                    name='arcL' if tick<2500 else ('arcR' if tick<5900 else 'idle')
                    raw=(token+' '+name+'\n').encode()
                    buf.extend([raw[:11],raw[11:]]);n+=1
                if tick>3 and tick<2500:self.assertGreater(cmd[2],0)
                if 2510<tick<5900:self.assertLess(cmd[2],0)
                if tick>5910:self.assertFalse(any(cmd))
            self.assertGreater(k.valid_frames,2900)
            self.assertLessEqual(k.max_gap_ms,40.01)
            buf.clear();t+=.26
            with self.assertRaisesRegex(RuntimeError,'heartbeat'):k.get_last_command()
    def test_3min_renewed_lease_per_key(self):
        for chord in ('w','a','s','d','wa','wd'):
            l=Lease(.25);i=FieldIntent();name=classify(chord);last=None
            for j in range(9000):
                t=j*.02
                # Board controls at 50 Hz. Only some ticks receive a fresh PC response.
                if j%4==0:
                    token=l.issue(t);last=l.accept(token+' '+name,t+.007)
                    arm=i.receive(last,t+.007); self.assertFalse(arm)
                else:l.check(t)
                cmd,_=i.commands(t+.008,S)
                if j>10:self.assertTrue(any(cmd))
            token=l.issue(180.);i.receive(l.accept(token+' idle',180.01),180.01)
            self.assertFalse(any(i.commands(180.01,S)[0]))
            with self.assertRaisesRegex(RuntimeError,'timeout'):l.check(180.27)
    def test_reverse_handoff_no_queued_movement(self):
        i=FieldIntent();i.receive('forward',0);i.receive('back',.02)
        self.assertEqual(i.motion,'idle')
        self.assertFalse(any(i.commands(.51,S)[0])) # no fresh packet, no timed autoplay
        i.receive('back',.52);self.assertEqual(i.motion,'back')
        i.receive('forward',.54);i.receive('idle',.74)
        self.assertFalse(any(i.commands(3,S)[0]))
        i.receive('forward',3.02);self.assertEqual(i.motion,'forward')
        i.receive('conflict',3.04);i.receive('forward',3.82);self.assertEqual(i.motion,'idle')
    def test_late_wrong_way_after_large_turn(self):
        i=FieldIntent()
        for j in range(300):
            i.heading_turn([0,0,.2],.3*j*.02,j*.02,.2)
        with self.assertRaisesRegex(RuntimeError,'opposite'):
            for j in range(100):i.heading_turn([0,0,.2],1.794-.35*j*.02,6+j*.02,.2)
if __name__=='__main__':unittest.main()
