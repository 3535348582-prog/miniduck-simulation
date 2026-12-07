import time

import numpy as np
import rustypot
from mini_bdx_runtime.duck_config import DuckConfig
from mini_bdx_runtime.no_head_constants import LEG_INIT_POS, LEG_JOINT_IDS, LEG_ZERO_POS


class HWI:
    def __init__(self, duck_config: DuckConfig, usb_port: str = "/dev/ttyACM0"):

        self.duck_config = duck_config

        # Fully no-head runtime: only the 10 leg actuators exist here.
        self.joints = LEG_JOINT_IDS.copy()
        self.zero_pos = LEG_ZERO_POS.copy()
        self.init_pos = LEG_INIT_POS.copy()

        self.joints_offsets = self.duck_config.joints_offset

        self.kps = np.ones(len(self.joints)) * 32  # default kp
        self.kds = np.ones(len(self.joints)) * 0  # default kd
        self.low_torque_kps = np.ones(len(self.joints)) * 2

        self.io = rustypot.feetech(usb_port, 1000000)

    @staticmethod
    def _wrap_to_reference(position, reference):
        return reference + (position - reference + np.pi) % (2 * np.pi) - np.pi

    def logical_to_servo_position(self, joint_name, position):
        # Keep this target continuous across +/-pi. Rustypot converts the
        # STS3215 signed position register itself; wrapping here can turn a
        # small logical step into a full-turn discontinuity when an offset is
        # close to the angular boundary.
        return position + self.joints_offsets.get(joint_name, 0.0)

    def set_kps(self, kps):
        self.kps = kps
        self.io.set_kps(list(self.joints.values()), self.kps)

    def set_kds(self, kds):
        self.kds = kds
        self.io.set_kds(list(self.joints.values()), self.kds)

    def set_kp(self, id, kp):
        self.io.set_kps([id], [kp])

    def turn_on(self, init_pos=None, transition_duration=3.0, control_freq=50.0):
        target_positions = self.init_pos if init_pos is None else init_pos
        missing = [joint for joint in self.joints if joint not in target_positions]
        if missing:
            raise ValueError(f"Missing turn-on targets for joints: {missing}")

        current_positions = self.get_present_positions()
        if current_positions is None or len(current_positions) != len(self.joints):
            raise RuntimeError("Could not read all joints before turn-on.")

        current_positions = {
            joint: float(position)
            for joint, position in zip(self.joints, current_positions)
        }
        target_positions = {
            joint: float(target_positions[joint]) for joint in self.joints
        }
        steps = max(1, int(round(transition_duration * control_freq)))
        period = 1.0 / control_freq

        try:
            self.io.set_kps(list(self.joints.values()), self.low_torque_kps)
            print("turn on: low KPs set")
            self.set_position_all(current_positions)
            time.sleep(0.2)

            for step in range(1, steps + 1):
                linear = step / steps
                alpha = linear * linear * (3.0 - 2.0 * linear)
                command = {
                    joint: current_positions[joint]
                    + alpha * (target_positions[joint] - current_positions[joint])
                    for joint in self.joints
                }
                self.set_position_all(command)
                time.sleep(period)

            self.set_position_all(target_positions)
            self.io.set_kps(list(self.joints.values()), self.kps)
            print(
                "turn on: reached policy init pose and enabled normal KPs "
                f"over {transition_duration:.1f} s"
            )
        except BaseException:
            self.turn_off()
            raise

    def turn_off(self):
        self.io.disable_torque(list(self.joints.values()))

    def set_position(self, joint_name, pos):
        """
        pos is in radians
        """
        id = self.joints[joint_name]
        pos = self.logical_to_servo_position(joint_name, pos)
        self.io.write_goal_position([id], [pos])

    def set_position_all(self, joints_positions):
        """
        joints_positions is a dictionary with joint names as keys and joint positions as values
        Warning: expects radians
        """
        ids_positions = {
            self.joints[joint]: self.logical_to_servo_position(joint, position)
            for joint, position in joints_positions.items()
        }

        self.last_servo_targets = ids_positions.copy()

        self.io.write_goal_position(
            list(ids_positions.keys()), list(ids_positions.values())
        )

    def get_present_positions(self, ignore=[]):
        """
        Returns the present positions in radians
        """

        try:
            present_positions = self.io.read_present_position(
                list(self.joints.values())
            )
        except Exception as e:
            print(e)
            return None

        present_positions = [
            self._wrap_to_reference(
                pos - self.joints_offsets.get(joint, 0.0),
                self.init_pos.get(joint, 0.0),
            )
            for joint, pos in zip(self.joints.keys(), present_positions)
            if joint not in ignore
        ]
        return np.asarray(present_positions, dtype=np.float32)

    def get_present_position_debug(self):
        try:
            raw_positions = self.io.read_present_position(list(self.joints.values()))
        except Exception as e:
            print(e)
            return None

        rows = []
        for joint, raw in zip(self.joints.keys(), raw_positions):
            offset = self.joints_offsets.get(joint, 0.0)
            init = self.init_pos.get(joint, 0.0)
            adjusted = raw - offset
            wrapped = self._wrap_to_reference(adjusted, init)
            rows.append(
                {
                    "joint": joint,
                    "id": self.joints[joint],
                    "raw": raw,
                    "offset": offset,
                    "adjusted": adjusted,
                    "wrapped": wrapped,
                    "init": init,
                    "delta": wrapped - init,
                }
            )
        return rows

    def get_present_velocities(self, rad_s=True, ignore=[]):
        """
        Returns the present velocities in rad/s (default) or rev/min
        """
        try:
            present_velocities = self.io.read_present_velocity(
                list(self.joints.values())
            )
        except Exception as e:
            print(e)
            return None

        present_velocities = [
            vel
            for joint, vel in zip(self.joints.keys(), present_velocities)
            if joint not in ignore
        ]

        return np.array(np.around(present_velocities, 3))
