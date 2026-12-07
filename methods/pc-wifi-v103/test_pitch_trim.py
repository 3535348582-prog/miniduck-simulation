"""Checks that optional pitch feedback honours key release and ignores non-forward keys."""
import unittest, numpy as np
from pitch_trim import PitchTrim
class TestPitch(unittest.TestCase):
    def test_only_ankles_while_w(self):
        t=PitchTrim();a=np.zeros(10,np.float32)
        t.sample([0,0,9.81],1);out=t.apply(a,'forward')
        self.assertEqual(np.flatnonzero(out).tolist(),[4,9])
        self.assertLessEqual(float(out[4]),.025001)
        self.assertEqual(np.count_nonzero(a),0)
        self.assertTrue(np.array_equal(t.apply(a,'arcL'),a));self.assertEqual(t.trim,0)
    def test_refused_bad_samples(self):
        t=PitchTrim()
        with self.assertRaises(ValueError):t.sample([0,float('nan'),1],0.)
        t.sample([0,0,9.81],.02);t.apply(np.zeros(10),'forward')
        with self.assertRaises(ValueError): t.apply(np.zeros(10),'forward')
        with self.assertRaises(ValueError): t.sample([0,0,9.81],.02)
        with self.assertRaises(ValueError): t.sample([0,0,9.81],.20)
    def test_output_bounded(self):
        t=PitchTrim()
        for i in range(100):
            t.sample([0,0,9.81],i*.02)
            self.assertTrue((t.apply(np.full(10,.99),'forward')<=1).all())
if __name__=='__main__':unittest.main()
