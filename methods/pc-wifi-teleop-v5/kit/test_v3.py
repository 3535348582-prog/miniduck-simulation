"""V3 software-only control regressions. No SSH, GPIO or actuators."""
import json,unittest
from test_no_motors import fp, BASE
from precision_turn import reset_turn,accepted_tick,load_table,field_infer
from pc_control import board_message
from keymap import classify
import numpy as np
class V3Tests(unittest.TestCase):
    def test_caps(self):
        for sha in (fp.V35,fp.V16,'unknown'):
            for trial in (False,True):
                for grade in (0,1):
                    blocked=fp.blocked_keys(sha,trial,grade)
                    self.assertEqual('up' not in blocked,sha==fp.V16 and grade==1)
                    self.assertEqual('arcR' not in blocked,trial and sha==fp.V35)
                    self.assertEqual('forward' not in blocked,True)
    def test_controller_progress_advances_on_write_only(self):
        p=fp.HeadingPolicy.load(BASE/'policies/v35/policy.onnx')
        ob=np.zeros(75,np.float32);ob[71]=ob[74]=1
        for key in ['left','right','arcL','arcR','forward']:
            a=field_infer(p,ob,key);np.testing.assert_array_equal(a,field_infer(p,ob,key))
            accepted_tick(p);self.assertEqual(p._turn_v3[1],1)
            self.assertTrue(np.isfinite(a).all() and np.max(np.abs(a))<=1.00001)
        reset_turn(p);np.testing.assert_array_equal(field_infer(p,ob,'forward'),p.infer(ob))
        self.assertEqual(load_table().shape,(50,10))
    def test_pc_strings_and_chord_release(self):
        self.assertEqual([classify(keys) for keys in ('w','wa','w','wd','w','')],['forward','arcL','forward','arcR','forward','idle'])
        m=dict(requested='arcR',mode='idle',state='blocked',command=[0,0,0],imu_yaw_deg=0,joint_error_rad=.01)
        self.assertIn('未开放',board_message('@FIELD '+json.dumps(m)))
        m['state']='gait';self.assertIn('已写入',board_message('@FIELD '+json.dumps(m)))
if __name__=='__main__':unittest.main()
