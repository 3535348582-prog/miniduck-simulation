"""Offline 5-DOF leg IK; generate bounded repeating small-turn reference, not robot calibration."""
import math,numpy as np
from pathlib import Path
import board_physics as bp
def rz(a):return np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1.]])
def generate(rock,lift,T=1.0,omega=.28,fraction=.60,cx=0.,side=0.,fore=0.,lean=0.,anticipate=0.,height=0.,toe=1.):
    mj=bp.mj
    sim=bp.pv.Preview(None,[],[]);m,d=sim.model,sim.data;h=d.qpos[sim.qaddr].copy();f=sim.feet
    init=d.qpos.copy();feet=d.geom_xpos[f].copy();R0=d.geom_xmat[f].copy().reshape((2,3,3));center=feet.mean(0);center[0]+=cx;out=[]
    for tick in range(round(T*50)):
        u=tick/(T*50)
        d.qpos[:]=init
        # COM shift towards the supporting foot during the opposite foot's swing.
        bodyshift=lean+rock*np.cos(2*np.pi*(u-(fraction/2)+anticipate))
        for leg in range(2):
            phase=(u+leg*.5)%1.;v=0 if phase<fraction else (phase-fraction)/(1-fraction)
            smooth=(3-2*v)*v*v
            a=omega*T*(fraction/2-phase+smooth)
            target=center+rz(a)@(feet[leg]-center);target[1]-=bodyshift;target[1]+=side*(fraction/2-phase+smooth);target[0]+=fore*(fraction/2-phase+smooth)
            target[2]+=height+lift*math.sin(math.pi*v)**2
            orientation=rz(a*toe)@R0[leg]; cols=sim.daddr[5*leg:5*leg+5];addrs=sim.qaddr[5*leg:5*leg+5]
            for _ in range(9):
                mj.mj_kinematics(m,d);mj.mj_comPos(m,d);g=f[leg];R=d.geom_xmat[g].reshape(3,3)
                err_ang=.5*sum(np.cross(R[:,a0],orientation[:,a0]) for a0 in range(3))
                e=np.r_[target-d.geom_xpos[g],.045*err_ang[[1,2]]]
                if np.linalg.norm(e)<.00002:break
                Jp,Jr=np.zeros((3,m.nv)),np.zeros((3,m.nv));mj.mj_jacGeom(m,d,Jp,Jr,g)
                J=np.vstack((Jp[:,cols],.045*Jr[[1,2]][:,cols]))
                dq=np.linalg.solve(J.T@J+np.eye(5)*1e-5,J.T@e)
                delta=d.qpos[addrs]-h[5*leg:5*leg+5]+np.clip(dq,-.09,.09)
                d.qpos[addrs]=h[5*leg:5*leg+5]+np.clip(delta,-.245,.245)
        out.append(np.clip((d.qpos[sim.qaddr]-h)/.25,-1,1))
    return np.asarray(out,dtype=np.float32)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);args=p.parse_args()
    source=Path(__file__).resolve().parent/'deployment/scripts/control/pivot_v4.npz'
    bp.setup(args.repo.resolve())
    ref=np.roll(generate(.025,.005,1.,.44,.60,cx=-.04,side=.009,fore=-.009,lean=-.010,height=-.005,toe=.7),-4,axis=0)
    with np.load(source,allow_pickle=False) as z:
        np.testing.assert_allclose(z['table'],ref,atol=1e-6,rtol=0)
    steady=np.roll(generate(.025,.005,1.,.44,.60,cx=-.018,side=.009,fore=0.,lean=0.,height=-.005,toe=.7),-4,axis=0)
    with np.load(source.with_name('pivot_sustain_v5.npz'),allow_pickle=False) as z:
        np.testing.assert_allclose(z['table'],steady,atol=1e-6,rtol=0)
    print('Verified both sets of 50 x 10 offline IK targets; no motor access')


