"""Hardware-free adapter for the frozen 75-input native MuJoCo actor."""

import hashlib
import json
from pathlib import Path

import numpy as np

JOINTS = [f"{side}_{joint}" for side in ("left", "right")
          for joint in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
LAYOUT = dict(gyro=[0, 3], accelerometer=[3, 6], command_xyz_yaw=[6, 9],
              q_minus_default=[9, 19], dq_scaled=[19, 29], last_action=[29, 39],
              last_last_action=[39, 49], last_last_last_action=[49, 59],
              last_motor_targets=[59, 69], contacts_left_right=[69, 71],
              phase=[71, 73], relative_heading_sin_cos=[73, 75])


def vector(value, size, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Invalid {name}; expected {size} finite values")
    return value


class HeadingPolicy:
    def __init__(self, contract):
        self.contract = contract
        if (contract.get("schema") != "miniduck_mujoco_headless_75_heading"
                or contract.get("joint_order") != JOINTS
                or contract.get("observation_layout") != LAYOUT
                or contract.get("phase_order") != ["cos", "sin"]):
            raise ValueError("Unsupported policy observation contract")
        for name, expected in dict(dt=.02, action_clip=1., action_scale=.25,
                                    phase_period_steps=40, dof_vel_scale=.05,
                                    max_motor_velocity=5.24).items():
            if not np.isclose(contract.get(name, np.nan), expected):
                raise ValueError(f"Unsupported policy setting: {name}")
        self.default = vector(contract["default_joint_positions"], 10, "home")
        self.limits = np.asarray(contract["joint_limits"], dtype=np.float32)
        if (self.limits.shape != (10, 2) or not np.isfinite(self.limits).all()
                or np.any(self.limits[:, 0] >= self.limits[:, 1])
                or np.any(self.default < self.limits[:, 0]) or np.any(self.default > self.limits[:, 1])):
            raise ValueError("Invalid joint limits/home")
        self.session = None
        self.reset()

    @classmethod
    def load(cls, path):
        import onnxruntime as ort
        path = Path(path)
        contract = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != contract.get("onnx_sha256"):
            raise ValueError("ONNX hash mismatch")
        policy = cls(contract)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        policy.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        inputs, outputs = policy.session.get_inputs(), policy.session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].shape != [1, 75]
                or outputs[0].shape != [1, 10] or inputs[0].type != "tensor(float)"):
            raise ValueError("ONNX input/output mismatch")
        return policy

    def reset(self):
        self.actions = np.zeros((3, 10), dtype=np.float32)
        self.targets = self.default.copy()
        self.phase = 0
        self.heading = self.reference_heading = 0.
        self.last_heading_time = None
        self.last_yaw_rate = None
        self.mode = None

    def update_heading(self, gyro, gravity, timestamp):
        gyro, gravity = vector(gyro, 3, "gyro"), vector(gravity, 3, "gravity")
        norm = float(np.linalg.norm(gravity))
        if not np.isfinite(timestamp) or not 7. < norm < 12.:
            raise ValueError("Invalid IMU timestamp/gravity")
        projected = -gravity / norm
        denom = float(projected[1] ** 2 + projected[2] ** 2)
        if denom < .25:
            raise ValueError("Unsafe attitude for relative heading reconstruction")
        yaw_rate = float(-(projected[1] * gyro[1] + projected[2] * gyro[2]) / denom)
        if self.last_heading_time is not None:
            dt = timestamp - self.last_heading_time
            if not 0 <= dt <= .10:
                raise ValueError("Invalid/stale IMU heading interval")
            self.heading += .5 * (yaw_rate + self.last_yaw_rate) * dt
        self.last_heading_time, self.last_yaw_rate = timestamp, yaw_rate
        return self.heading

    def build(self, gyro, accel, command, q, dq, contacts, heading=None):
        gyro, accel = vector(gyro, 3, "gyro"), vector(accel, 3, "accelerometer")
        command, q, dq = vector(command, 3, "command"), vector(q, 10, "q"), vector(dq, 10, "dq")
        contacts = vector(contacts, 2, "contacts")
        if not np.isin(contacts, [0, 1]).all():
            raise ValueError("Contacts must be left/right booleans")
        if heading is not None:
            if not np.isfinite(heading):
                raise ValueError("Invalid heading")
            self.heading = float(heading)
        translating = np.linalg.norm(command[:2]) > .01 and abs(command[2]) < .01
        axis = int(np.argmax(np.abs(command)))
        mode = (axis, int(np.sign(command[axis]))) if np.max(np.abs(command)) > .01 else (-1, 0)
        if mode != self.mode:
            self.reference_heading, self.mode = self.heading, mode
        error = self.heading - self.reference_heading if translating else 0.
        angle = 2 * np.pi * self.phase / self.contract["phase_period_steps"]
        return np.concatenate([gyro, accel, command, q - self.default, dq * self.contract["dof_vel_scale"],
                               *self.actions, self.targets, contacts, [np.cos(angle), np.sin(angle)],
                               [np.sin(error), np.cos(error)]]).astype(np.float32)

    def infer(self, obs):
        obs = vector(obs, 75, "observation")
        action = vector(self.session.run(None, {self.session.get_inputs()[0].name: obs[None]})[0][0], 10, "action")
        if np.max(np.abs(action)) > 1.00001:
            raise ValueError("Actor violated bounded output contract")
        return np.clip(action, -1., 1.)

    def target(self, action):
        action = vector(action, 10, "action")
        if np.max(np.abs(action)) > 1.00001:
            raise ValueError("Unbounded action")
        requested = self.default + self.contract["action_scale"] * np.clip(action, -1., 1.)
        delta = self.contract["max_motor_velocity"] * self.contract["dt"]
        requested = np.clip(requested, self.targets - delta, self.targets + delta)
        return np.clip(requested, self.limits[:, 0], self.limits[:, 1])

    def commit(self, action, target):
        action, target = vector(action, 10, "action"), vector(target, 10, "target")
        if not np.all(np.abs(target - self.target(action)) <= 1e-6):
            raise ValueError("Committed target differs from the constrained action target")
        self.actions = np.stack([action, self.actions[0], self.actions[1]])
        self.targets = target.copy()
        self.phase = (self.phase + 1) % self.contract["phase_period_steps"]

    def warmup(self, steps=20):
        """Initialize the entire CPU path without hardware; leave reset state."""
        self.reset()
        try:
            for _ in range(steps):
                obs = self.build([0, 0, 0], [0, 0, 9.81], [0, 0, 0],
                                 self.default, np.zeros(10), [1, 1], heading=0.)
                action = self.infer(obs)
                self.commit(action, self.target(action))
        finally:
            self.reset()
