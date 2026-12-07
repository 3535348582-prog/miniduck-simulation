"""Continuous 0.18m flat approach, 0.32m climb, 0.16m top, 0.32m descent, flat exit."""
import numpy as np
import mujoco as mj
def make(pv,degrees):
    spec=mj.MjSpec.from_file(str(pv.MODEL))
    x=np.linspace(-2,4,301)
    z=np.maximum(0,np.minimum(np.minimum(x-.18,.32),.98-x))*np.tan(np.deg2rad(degrees))
    spec.add_hfield(name="ridge",nrow=5,ncol=len(x),size=[3.,1.,float(z.max()),.05],
                    userdata=np.tile(z/z.max(),5).tolist())
    floor=spec.geom("floor")
    floor.type=mj.mjtGeom.mjGEOM_HFIELD
    floor.hfieldname="ridge"
    floor.pos=[1.,0,0]
    sim=pv.Preview.__new__(pv.Preview)
    m=sim.model=spec.compile()
    m.opt.timestep=.002
    sim.data=mj.MjData(m)
    joints=m.actuator_trnid[:,0]
    sim.qaddr=m.jnt_qposadr[joints];sim.daddr=m.jnt_dofadr[joints]
    sim.imu=m.site("imu").id
    sim.feet=[m.geom(n).id for n in ("left_foot_bottom_tpu","right_foot_bottom_tpu")]
    sim.floor=m.geom("floor").id; sim.session=None;sim.reset()
    return sim
