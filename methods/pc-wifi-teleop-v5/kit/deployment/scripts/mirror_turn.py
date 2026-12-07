"""Sagittal reflection of the existing 75->10 actor's I/O, not new weights.

At home the MuJoCo hinge axes reflect with signs (-,-,-,+,+) in JOINTS
order. The IMU frame's y axis is lateral. Do not use with another contract.
"""
import numpy as np
V35="92b86868eb78f28ca42cc693d13bc42b1c90e2b0857cab89a26ac5c75653a674"
SIGN=np.array([-1,-1,-1,1,1]*2,dtype=np.float32)
def legs(x):
    return np.concatenate((x[5:],x[:5]))*SIGN
def observation(o):
    a=np.array(o,dtype=np.float32,copy=True)
    a[:3]*=(-1,1,-1)  # gyro is axial
    a[3:6]*=(1,-1,1) # acceleration is polar
    a[6:9]*=(1,-1,-1)
    for i in (9,19,29,39,49,59):
        a[i:i+10]=legs(o[i:i+10])
    a[69:71]=o[69:71][::-1]
    a[73]=-o[73]
    return a

def field_infer(policy,obs,motion):
    if motion=="arcR" and policy.contract["onnx_sha256"]==V35:
        return legs(policy.infer(observation(obs)))
    return policy.infer(obs)
