"""Original MuJoCo passive window and arrow/Q/E controls, without hardware."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort

from official_headless.paths import MODEL, ROOT, verify_sources
from official_headless.protocol import Protocol


class Preview:
    def __init__(self,policy,speeds,command):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.model.opt.timestep = .002
        self.model.vis.global_.offwidth = 800
        self.model.vis.global_.offheight = 600
        self.data = mujoco.MjData(self.model)
        self.command = np.asarray(command,np.float32)
        self.speeds = speeds
        self.joints = self.model.actuator_trnid[:,0]
        self.qaddr = self.model.jnt_qposadr[self.joints]
        self.daddr = self.model.jnt_dofadr[self.joints]
        self.imu = self.model.site('imu').id
        self.feet = [self.model.geom(name).id for name in ('left_foot_bottom_tpu','right_foot_bottom_tpu')]
        self.floor = self.model.geom('floor').id
        self.session = None
        self.mode = 'model_only'
        self.metadata = None
        if policy:
            policy = Path(policy).resolve()
            self.metadata = json.loads(policy.with_suffix('.json').read_text())
            if hashlib.sha256(policy.read_bytes()).hexdigest() != self.metadata.get('onnx_sha256'):
                raise ValueError('Policy checksum does not match its contract')
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(policy),options,providers=['CPUExecutionProvider'])
            shape = self.session.get_inputs()[0].shape
            if shape == [1,75] and self.metadata.get('schema') == 'miniduck_mujoco_headless_75_heading':
                self.mode = 'existing75_not_new_baseline'
                from portable_policy import RUNTIME
                source = RUNTIME
                spec = importlib.util.spec_from_file_location('preserved_heading_protocol',source)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.protocol = module.HeadingPolicy(self.metadata)
            elif shape == [1,73] and self.metadata.get('schema') == 'official_headless_73':
                self.mode = 'official_headless73'
                self.protocol = Protocol(self.metadata['default_joint_positions'],self.metadata['joint_limits'])
            else:
                raise ValueError('Do not mix a headed/legacy actor with this headless model')
            np.testing.assert_allclose(self.protocol.home if self.mode.endswith('73') else self.protocol.default,
                                       self.model.key('home').ctrl,atol=1e-6,rtol=0.)
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model,self.data,0)
        mujoco.mj_forward(self.model,self.data)
        # Match the actual sole surface rather than drawing a floor above it.
        vertices = []
        for geom in self.feet:
            mesh = self.model.geom_dataid[geom]
            start,count = self.model.mesh_vertadr[mesh],self.model.mesh_vertnum[mesh]
            rot = self.data.geom_xmat[geom].reshape(3,3)
            vertices.append(self.data.geom_xpos[geom,2]+np.min(self.model.mesh_vert[start:start+count]@rot[2]))
        self.data.qpos[2] += .0005-min(vertices)
        mujoco.mj_forward(self.model,self.data)
        if self.session:
            self.protocol.reset()

    def key(self,keycode):
        # Same locomotion keys as the GitHub MjInfer.key_callback. No head mode
        # or untrained gait-frequency change is exposed for a headless policy.
        mapping = {265:[self.speeds[0],0,0],264:[-self.speeds[0],0,0],
                   263:[0,self.speeds[1],0],262:[0,-self.speeds[1],0],
                   81:[0,0,self.speeds[2]],69:[0,0,-self.speeds[2]]}
        self.command = np.asarray(mapping.get(keycode,[0.,0.,0.]),np.float32)
        if keycode == 82:
            self.reset()

    def contacts(self):
        result = np.zeros(2,np.float32)
        for foot,geom in enumerate(self.feet):
            result[foot] = any(set(contact.geom)=={geom,self.floor} and contact.dist<=0.
                               for contact in self.data.contact)
        return result

    def sensor(self,name):
        sensor = self.model.sensor(name)
        start,dim = sensor.adr[0],sensor.dim[0]
        return self.data.sensordata[start:start+dim].copy()

    def tick(self):
        if self.session:
            values = [self.sensor('gyro'),self.sensor('accelerometer'),self.command,
                      self.data.qpos[self.qaddr],self.data.qvel[self.daddr],self.contacts()]
            if self.mode == 'existing75_not_new_baseline':
                rotation = self.data.site_xmat[self.imu].reshape(3,3)
                obs = self.protocol.build(*values,heading=np.arctan2(rotation[1,0],rotation[0,0]))
            else:
                obs = self.protocol.build(*values)
            action = self.session.run(None,{self.session.get_inputs()[0].name:obs[None]})[0][0]
            targets = self.protocol.target(action)
            self.protocol.commit(action,targets)
            self.data.ctrl[:] = targets
        for _ in range(10):
            mujoco.mj_step(self.model,self.data)
        if not np.isfinite(self.data.qpos).all():
            raise ValueError('Nonfinite simulation')

    def run(self,seconds,headless,screenshot=None):
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.distance,camera.azimuth,camera.elevation = .7,135.,-12.
        camera.lookat[:] = self.data.qpos[:3]+[0.,0.,.06]
        if headless:
            for _ in range(max(0,int(seconds/.02))):
                self.tick()
            if screenshot:
                from PIL import Image
                with mujoco.Renderer(self.model,height=600,width=800) as renderer:
                    renderer.update_scene(self.data,camera=camera)
                    Image.fromarray(renderer.render()).save(screenshot)
        else:
            from mujoco import viewer as native_viewer
            with native_viewer.launch_passive(self.model,self.data,show_left_ui=False,
                    show_right_ui=False,key_callback=self.key) as viewer:
                viewer.cam.distance,viewer.cam.azimuth,viewer.cam.elevation = camera.distance,camera.azimuth,camera.elevation
                viewer.cam.lookat[:] = camera.lookat
                started = time.monotonic()
                while viewer.is_running() and (not seconds or time.monotonic()-started<seconds):
                    tick = time.monotonic()
                    self.tick()
                    viewer.sync()
                    time.sleep(max(0.,.02-(time.monotonic()-tick)))
        print(json.dumps(dict(mode=self.mode,root_position=self.data.qpos[:3].tolist(),
                              hardware_access=False,seconds=seconds)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-o','--policy',type=Path)
    parser.add_argument('--seconds',type=float,default=0.)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--screenshot',type=Path)
    parser.add_argument('--command',nargs=3,type=float,default=[0.,0.,0.])
    parser.add_argument('--speeds',nargs=3,type=float,default=[.06,.08,.35])
    args = parser.parse_args()
    if args.seconds<0 or (args.headless and not args.seconds) or not np.isfinite([*args.command,*args.speeds,args.seconds]).all():
        parser.error('Headless runs need a finite positive duration')
    verify_sources()
    Preview(args.policy,args.speeds,args.command).run(args.seconds,args.headless,args.screenshot)


if __name__ == '__main__':
    main()
