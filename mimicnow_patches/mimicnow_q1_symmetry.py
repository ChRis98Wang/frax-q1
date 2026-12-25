"""Exact sagittal-plane reflection equivariance for Primebot Q1 v3 (22-DoF).

Drop-in replacement for ``mimicnow/symmetry.py``.
Parameterized dynamically by ``NUM_J`` (22 for Primebot Q1 v3):
  - Observation dim: 3 * NUM_J + 12 = 78
      [0:22]   q - q0
      [22:44]  qd
      [44:47]  body angular velocity (AXIAL)
      [47:50]  body projected gravity (VEC)
      [50:72]  prev_action
      [72:78]  rel_rot 6D (ROT6)
  - Goal frame dim: 15 + 2 * NUM_J = 59
      [0:3]    dp (VEC)
      [3:9]    rot 6D (ROT6)
      [9:12]   v (VEC)
      [12:15]  w (AXIAL)
      [15:37]  q
      [37:59]  qd * 0.1
  - Action dim: NUM_J = 22
"""

from __future__ import annotations

import torch

try:
    from .mdp import NUM_J, OBS_DIM
    from .robot import Q1_JOINT_NAMES as JOINT_NAMES
except ImportError:
    from mimicnow_q1_robot import Q1_JOINT_NAMES as JOINT_NAMES

    NUM_J = len(JOINT_NAMES)  # 22
    OBS_DIM = 3 * NUM_J + 12  # 78

GOAL_FRAME_DIM: int = 15 + 2 * NUM_J  # 59

VEC = (1.0, -1.0, 1.0)
AXIAL = (-1.0, 1.0, -1.0)
ROT6 = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)


def _joint_maps() -> tuple[list[int], list[float]]:
    name_to_idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    perm: list[int] = []
    sign: list[float] = []
    for name in JOINT_NAMES:
        if name.startswith("left_"):
            partner = "right_" + name[len("left_") :]
        elif name.startswith("right_"):
            partner = "left_" + name[len("right_") :]
        else:
            # waist_roll_joint, waist_yaw_joint stay in place and negate
            partner = name
        if partner not in name_to_idx:
            raise ValueError(f"Mirror partner '{partner}' missing for joint '{name}'")
        perm.append(name_to_idx[partner])
        sign.append(-1.0 if ("_roll_" in name or "_yaw_" in name) else 1.0)
    return perm, sign


JOINT_PERM, JOINT_SIGN = _joint_maps()


class Mirror:
    """Precomputed index permutations and sign tensors for pi(M o, M g) = M pi(o, g)."""

    def __init__(self, goal_frames: int, device: torch.device | str):
        j = NUM_J
        assert len(JOINT_PERM) == j

        # Observation layout (78 dims for Q1 22-DoF):
        # q-q0 [0:j], qd [j:2j], ang_vel [2j:2j+3], gravity [2j+3:2j+6],
        # prev_act [2j+6:3j+6], rel_rot [3j+6:3j+12]
        obs_perm: list[int] = []
        obs_sign: list[float] = []

        # q - q0
        obs_perm.extend(JOINT_PERM)
        obs_sign.extend(JOINT_SIGN)
        # qd
        obs_perm.extend([j + p for p in JOINT_PERM])
        obs_sign.extend(JOINT_SIGN)
        # body ang vel (AXIAL)
        base = 2 * j
        obs_perm.extend([base + 0, base + 1, base + 2])
        obs_sign.extend(AXIAL)
        # body gravity (VEC)
        base += 3
        obs_perm.extend([base + 0, base + 1, base + 2])
        obs_sign.extend(VEC)
        # prev action
        base += 3
        obs_perm.extend([base + p for p in JOINT_PERM])
        obs_sign.extend(JOINT_SIGN)
        # rel rot 6D (ROT6)
        base += j
        obs_perm.extend([base + k for k in range(6)])
        obs_sign.extend(ROT6)

        assert len(obs_perm) == OBS_DIM, f"obs_perm {len(obs_perm)} != OBS_DIM {OBS_DIM}"

        # Single goal frame layout (59 dims for Q1 22-DoF):
        # dp [0:3], rot6 [3:9], v [9:12], w [12:15], q [15:15+j], qd*0.1 [15+j:15+2j]
        g_perm: list[int] = []
        g_sign: list[float] = []
        g_perm.extend([0, 1, 2])
        g_sign.extend(VEC)
        g_perm.extend([3, 4, 5, 6, 7, 8])
        g_sign.extend(ROT6)
        g_perm.extend([9, 10, 11])
        g_sign.extend(VEC)
        g_perm.extend([12, 13, 14])
        g_sign.extend(AXIAL)
        g_perm.extend([15 + p for p in JOINT_PERM])
        g_sign.extend(JOINT_SIGN)
        g_perm.extend([15 + j + p for p in JOINT_PERM])
        g_sign.extend(JOINT_SIGN)

        assert len(g_perm) == GOAL_FRAME_DIM

        full_goal_perm: list[int] = []
        full_goal_sign: list[float] = []
        for f in range(goal_frames):
            off = f * GOAL_FRAME_DIM
            full_goal_perm.extend([off + idx for idx in g_perm])
            full_goal_sign.extend(g_sign)

        self.obs_perm = torch.tensor(obs_perm, dtype=torch.long, device=device)
        self.obs_sign = torch.tensor(obs_sign, dtype=torch.float32, device=device)
        self.goal_perm = torch.tensor(full_goal_perm, dtype=torch.long, device=device)
        self.goal_sign = torch.tensor(full_goal_sign, dtype=torch.float32, device=device)
        self.act_perm = torch.tensor(JOINT_PERM, dtype=torch.long, device=device)
        self.act_sign = torch.tensor(JOINT_SIGN, dtype=torch.float32, device=device)
