"""Test software state transitions, bounds and model isolation; no robot or network."""
import unittest,numpy as np
from test_no_motors import fp,BASE
from precision_turn import field_infer,accepted_tick,reset_turn
from mirror_turn import observation,legs
class Tests(unittest.TestCase):
    def test_dual_inference_signed_phase(self):
        p=fp.HeadingPolicy.load(BASE/'policies/v35/policy.onnx')
        o=np.linspace(-.3,.3,75,dtype=np.float32)
        for k in ('forward','back'):
            reset_turn(p)
            for i in range(100):
                actual=field_infer(p,o,k)
                if i==0 or (k=='forward' and i<=80):np.testing.assert_array_equal(actual,p.infer(o))
                if i>=92 or (k=='back' and i>=12):
                    ob=observation(o);ob[71:73]*=-1
                    w=.42 if k=='back' else .5
                    np.testing.assert_allclose(actual,(1-w)*p.infer(o)+w*legs(p.infer(ob)),atol=1e-6)
                self.assertTrue(np.isfinite(actual).all() and abs(actual).max()<=1.)
                accepted_tick(p)
            reset_turn(p);np.testing.assert_array_equal(field_infer(p,o,k),p.infer(o))
    def test_board_check_resource_reset(self):
        for model in ('v16','v35'):
            p=fp.HeadingPolicy.load(BASE/f'policies/{model}/policy.onnx')
            r=fp.benchmark_field_tracking(p)
            if model=='v16':
                self.assertIsNone(r)
                o=np.zeros(75,dtype=np.float32)
                for k in ('forward','back','left','right'):np.testing.assert_array_equal(field_infer(p,o,k),p.infer(o))
            else:
                self.assertEqual(r['samples'],120);self.assertFalse(r['includes_hardware_io'])
                self.assertEqual(p.phase,0);self.assertIsNone(p._turn_v3)
if __name__=='__main__':unittest.main()
