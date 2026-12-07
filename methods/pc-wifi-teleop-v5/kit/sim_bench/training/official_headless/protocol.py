"""Headless layout and bounded sender shared by the standalone native viewer."""

import numpy as np

LAYOUT = dict(gyro=[0,3],accelerometer=[3,6],command=[6,9],q_minus_home=[9,19],
    dq_scaled=[19,29],last_action=[29,39],last_last_action=[39,49],
    last_last_last_action=[49,59],last_motor_targets=[59,69],contacts=[69,71],phase=[71,73])


class Protocol:
    def __init__(self,home,limits,period_steps=27):
        self.home = np.asarray(home,np.float32)
        self.limits = np.asarray(limits,np.float32)
        if self.home.shape != (10,) or self.limits.shape != (10,2) or period_steps != 27:
            raise ValueError('This original-style headless actor is73-input/10-output/27-tick only')
        self.reset()

    def reset(self):
        self.actions = np.zeros((3,10),np.float32)
        self.targets = self.home.copy()
        self.phase = 0
        self.started = False

    def build(self,gyro,accel,command,q,dq,contacts):
        phase = [np.cos(2*np.pi*self.phase/27),np.sin(2*np.pi*self.phase/27)] if self.started else [0.,0.]
        obs = np.concatenate([gyro,accel,command,np.asarray(q)-self.home,
            np.asarray(dq)*.05,*self.actions,self.targets,contacts,phase]).astype(np.float32)
        if obs.shape != (73,) or not np.isfinite(obs).all():
            raise ValueError('Invalid original-style observation')
        return obs

    def target(self,action):
        action = np.asarray(action,np.float32)
        if action.shape != (10,) or not np.isfinite(action).all():
            raise ValueError('Expected ten finite bounded actor actions')
        request = self.home+.25*np.clip(action,-1.,1.)
        request = np.clip(request,self.targets-5.24*.02,self.targets+5.24*.02)
        return np.clip(request,self.limits[:,0],self.limits[:,1])

    def commit(self,action,target):
        np.testing.assert_allclose(target,self.target(action),atol=1e-6,rtol=0.)
        self.actions = np.stack([np.clip(action,-1.,1.),*self.actions[:2]])
        self.targets = np.asarray(target,np.float32).copy()
        self.phase = (self.phase+1)%27
        self.started = True
