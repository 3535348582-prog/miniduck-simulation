LEG_JOINTS = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
]

LEG_JOINT_IDS = {
    "left_hip_yaw": 20,
    "left_hip_roll": 21,
    "left_hip_pitch": 22,
    "left_knee": 23,
    "left_ankle": 24,
    "right_hip_yaw": 10,
    "right_hip_roll": 11,
    "right_hip_pitch": 12,
    "right_knee": 13,
    "right_ankle": 14,
}

LEG_ZERO_POS = {joint: 0.0 for joint in LEG_JOINTS}

LEG_INIT_POS = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": 0.0,
    "left_hip_pitch": -0.399379879236,
    "left_knee": 1.5,
    "left_ankle": -0.623843669891,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0,
    "right_hip_pitch": 0.399379879236,
    "right_knee": 1.5,
    "right_ankle": -0.623843669891,
}

MINIDUCK_POLICY_NAME = "miniduck_measured_sim2real_policy"
OBS_DIM_NO_HEAD_WALK = 75
ACTION_DIM_NO_HEAD = len(LEG_JOINTS)
ACTION_SCALE_NO_HEAD_WALK = 0.25
ACTION_CLIP_NO_HEAD_WALK = 1.0
POLICY_DT_NO_HEAD_WALK = 0.02
CONTROL_FREQ_NO_HEAD_WALK = int(1 / POLICY_DT_NO_HEAD_WALK)
GAIT_PHASE_PERIOD_STEPS = 40
NOMINAL_MOTOR_VELOCITY = 5.24

LEG_POSITION_LIMITS = {
    "left_hip_yaw": [-0.523598775598, 0.523598775598],
    "left_hip_roll": [-0.436332312999, 0.436332312999],
    "left_hip_pitch": [-1.2217304764, 0.523598775598],
    "left_knee": [-1.57079632679, 1.57079632679],
    "left_ankle": [-1.57079632679, 1.57079632679],
    "right_hip_yaw": [-0.523598775598, 0.523598775598],
    "right_hip_roll": [-0.436332312999, 0.436332312999],
    "right_hip_pitch": [-0.523598775598, 1.2217304764],
    "right_knee": [-1.57079632679, 1.57079632679],
    "right_ankle": [-1.57079632679, 1.57079632679],
}

OBS_SCALE_ANG_VEL = 0.25
OBS_SCALE_ACCEL = 0.10
OBS_SCALE_COMMAND = [2.0, 2.0, 0.25]
OBS_SCALE_DOF_POS = 1.0
OBS_SCALE_DOF_VEL = 0.05

# Conservative first-deployment command envelope. The trained policy supports
# wider commands, but these defaults keep the initial real-robot test guarded.
X_RANGE = [-0.05, 0.05]
Y_RANGE = [-0.10, 0.10]
YAW_RANGE = [-0.50, 0.50]
