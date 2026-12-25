"""Primebot Q1 v3 (22-DoF) robot definition for MimicNow (drop-in for mimicnow/robot.py).

Exports both canonical ``Q1_*`` symbols and ``G1_*`` compatibility aliases so
upstream MimicNow modules importing ``G1_JOINT_NAMES`` / ``G1_CFG`` work
without breaking during migration.
"""

from __future__ import annotations

import os
import re

try:
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
except ImportError:  # Allow offline unit tests / tooling imports without Isaac Lab
    sim_utils = None
    ImplicitActuatorCfg = None
    ArticulationCfg = None

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ROBOT_DESC_DIR = os.path.join(DATA_DIR, "q1_description")
MJCF_PATH = os.path.join(ROBOT_DESC_DIR, "q1_v3.xml")
USD_PATH = os.path.join(DATA_DIR, "q1_usd", "q1_v3", "q1_v3.usda")

# Primebot Q1 v3 exact 22-DoF joint order (matches q1_frax.model.JOINT_NAMES)
Q1_JOINT_NAMES: list[str] = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

# Compatibility alias for upstream MimicNow imports
G1_JOINT_NAMES = Q1_JOINT_NAMES
NUM_JOINTS = len(Q1_JOINT_NAMES)  # 22

# 14 tracked bodies (identical link naming to q1_frax.model.TRACKED_BODIES)
TRACKED_BODIES: list[str] = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]

# Primebot Q1 v3 motor & PD specs (from q1_frax.model.motor):
#   waist_roll_joint:              kp=80.0, kd=3.5, effort=36.0 Nm
#   ankle / shoulder / elbow:      kp=20.0, kd=0.8, effort=21.0 Nm
#   remaining (hip, knee, waist_yaw): kp=30.0, kd=1.5, effort=36.0 Nm
#   uniform armature = 0.002 kg*m^2
Q1_ARMATURE: float = 0.002
Q1_DEFAULT_VEL_LIMIT: float = 20.0

DEFAULT_JOINT_POS: dict[str, float] = {
    ".*_hip_pitch_joint": -0.20,
    ".*_knee_joint": 0.42,
    ".*_ankle_pitch_joint": -0.22,
    ".*_elbow_joint": 0.35,
    "left_shoulder_roll_joint": 0.15,
    "right_shoulder_roll_joint": -0.15,
}


def pd_of(joint_name: str) -> tuple[float, float, float, float, float]:
    """Return (kp, kd, effort_limit, velocity_limit, armature) for a Q1 joint."""
    if joint_name == "waist_roll_joint":
        return (80.0, 3.5, 36.0, Q1_DEFAULT_VEL_LIMIT, Q1_ARMATURE)
    if any(k in joint_name for k in ("ankle", "shoulder", "elbow")):
        return (20.0, 0.8, 21.0, Q1_DEFAULT_VEL_LIMIT, Q1_ARMATURE)
    return (30.0, 1.5, 36.0, Q1_DEFAULT_VEL_LIMIT, Q1_ARMATURE)


def motor_of(joint_name: str) -> tuple[float, float, float]:
    """Upstream-compatible signature returning (effort_limit, velocity_limit, armature)."""
    _, _, effort, vel, arm = pd_of(joint_name)
    return (effort, vel, arm)


def action_scale(joint_name: str) -> float:
    """MimicNow convention: 0.25 * effort_limit / stiffness (rad per unit action)."""
    kp, _, effort, _, _ = pd_of(joint_name)
    return 0.25 * effort / kp


def default_joint_pos_list() -> list[float]:
    """Default joint angles ordered by Q1_JOINT_NAMES."""
    out: list[float] = []
    for name in Q1_JOINT_NAMES:
        val = 0.0
        for pattern, pos in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                val = pos
                break
        out.append(val)
    return out


def _actuators() -> dict[str, object]:
    if ImplicitActuatorCfg is None:
        return {}
    acts: dict[str, ImplicitActuatorCfg] = {}
    for name in Q1_JOINT_NAMES:
        kp, kd, effort, vel, arm = pd_of(name)
        acts[name.replace("_joint", "")] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            effort_limit_sim=effort,
            velocity_limit_sim=vel,
            stiffness=kp,
            damping=kd,
            armature=arm,
        )
    return acts


if ArticulationCfg is not None and sim_utils is not None:
    Q1_CFG = ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH,
            variants={"Physics": "mujoco"},
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.72),
            joint_pos=DEFAULT_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators=_actuators(),
    )
else:
    Q1_CFG = None

G1_CFG = Q1_CFG
