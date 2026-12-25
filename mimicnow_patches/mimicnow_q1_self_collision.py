"""Reliable-Region Barrier loader for Primebot Q1 v3 (22-DoF).

Drop-in replacement for ``mimicnow/self_collision.py``:
  - Loads ``data/q1_description/{leg_gap_net.pt, body_gap_net.pt}`` (or ``ROBOT_DESC_DIR``)
  - Removes hardcoded 29-DoF / 87-dim assumptions in ``BodyGapNet`` (uses ``NUM_J=22``, ``66``)
  - Keeps ``LegGapNet`` (12 leg joints -> 36-dim input) with analytical ``value_and_grad``
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F

try:
    from .mdp import MAX_STEP_REWARD, NUM_J
    from .robot import Q1_JOINT_NAMES as JOINT_NAMES
    from .robot import ROBOT_DESC_DIR
except ImportError:
    from mimicnow_q1_robot import Q1_JOINT_NAMES as JOINT_NAMES
    from mimicnow_q1_robot import ROBOT_DESC_DIR

    NUM_J = len(JOINT_NAMES)  # 22
    MAX_STEP_REWARD = 1.0

LEG_KEYWORDS = ("hip", "knee", "ankle")
GAP_OUTPUT_SCALE = 0.05


def _load_gap_net(name: str, desc_dir: str | None = None) -> dict:
    base = desc_dir or ROBOT_DESC_DIR
    path = os.path.join(base, name)
    return torch.load(path, map_location="cpu", weights_only=False)


class LegGapNet(torch.nn.Module):
    """12-DoF leg-to-leg minimum signed-distance MLP (36 -> 3x384 -> 1)."""

    def __init__(self, width: int = 384, n_leg_joints: int = 12):
        super().__init__()
        self.n_leg_joints = n_leg_joints
        self.register_buffer("lo", torch.zeros(n_leg_joints))
        self.register_buffer("span", torch.ones(n_leg_joints))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3 * n_leg_joints, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, 1),
        )

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        x = (q - self.lo) / self.span * 2.0 - 1.0
        feat = torch.cat((x, torch.sin(q), torch.cos(q)), dim=-1)
        return self.net(feat).squeeze(-1) * GAP_OUTPUT_SCALE

    def value_and_grad(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (q - self.lo) / self.span * 2.0 - 1.0
        s = torch.sin(q)
        c = torch.cos(q)
        h = torch.cat((x, s, c), dim=-1)

        zs: list[torch.Tensor] = []
        sigs: list[torch.Tensor] = []
        lins = [m for m in self.net if isinstance(m, torch.nn.Linear)]
        for i, layer in enumerate(lins):
            z = F.linear(h, layer.weight, layer.bias)
            if i < len(lins) - 1:
                sig = torch.sigmoid(z)
                zs.append(z)
                sigs.append(sig)
                h = z * sig
            else:
                out = z.squeeze(-1) * GAP_OUTPUT_SCALE

        gh = lins[-1].weight * GAP_OUTPUT_SCALE
        gh = gh.expand(q.shape[:-1] + (gh.shape[-1],))
        for i in range(len(lins) - 2, -1, -1):
            z, sig = zs[i], sigs[i]
            dsilu = sig * (1.0 + z * (1.0 - sig))
            gh = F.linear(gh * dsilu, lins[i].weight.t())

        gx, gs, gc = gh.split(self.n_leg_joints, dim=-1)
        grad_q = gx * (2.0 / self.span) + gs * c - gc * s
        return out, grad_q


class BodyGapNet(torch.nn.Module):
    """22-DoF all-body-pair signed-distance MLP (66 -> 3x512 -> n_pairs)."""

    def __init__(self, n_pairs: int, width: int = 512, n_joints: int = NUM_J):
        super().__init__()
        self.n_joints = n_joints
        self.register_buffer("lo", torch.zeros(n_joints))
        self.register_buffer("span", torch.ones(n_joints))
        self.register_buffer("pairs", torch.zeros(n_pairs, 2, dtype=torch.long))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3 * n_joints, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, n_pairs),
        )

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        x = (q - self.lo) / self.span * 2.0 - 1.0
        feat = torch.cat((x, torch.sin(q), torch.cos(q)), dim=-1)
        return self.net(feat) * GAP_OUTPUT_SCALE


class LegClearance:
    """Imagined actor penalty keeping left/right legs above ``margin`` meters."""

    def __init__(self, device, margin: float = 0.04, weight: float = 1.0, desc_dir: str | None = None):
        self.margin = float(margin)
        self.scale = float(weight) * MAX_STEP_REWARD
        self.leg_joints = [i for i, n in enumerate(JOINT_NAMES) if any(k in n for k in LEG_KEYWORDS)]

        ck = _load_gap_net("leg_gap_net.pt", desc_dir=desc_dir)
        width = int(ck.get("width", 384))
        self.net = LegGapNet(width=width, n_leg_joints=len(self.leg_joints))
        self.net.load_state_dict(ck["state"])
        self.net.to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def cost(self, S, f=None) -> torch.Tensor:
        q_leg = S[4][..., self.leg_joints]
        g = self.net(q_leg)
        return self.scale * ((self.margin - g) / self.margin).clamp_min(0.0).clamp(max=3.0)


class Admissibility:
    """Imagined actor penalty keeping non-leg body pairs above reference/margin clearance."""

    def __init__(
        self,
        device,
        motion,
        margin: float = 0.01,
        weight: float = 0.1,
        skip_leg_pairs: bool = True,
        floor: float = 0.01,
        desc_dir: str | None = None,
    ):
        self.motion = motion
        self.margin = float(margin)
        self.floor = float(floor)
        self.scale = float(weight) * MAX_STEP_REWARD

        ck = _load_gap_net("body_gap_net.pt", desc_dir=desc_dir)
        n_pairs = int(ck["n_pairs"])
        width = int(ck.get("width", 512))
        n_joints = int(ck.get("n_joints", NUM_J))
        self.net = BodyGapNet(n_pairs=n_pairs, width=width, n_joints=n_joints)
        self.net.load_state_dict(ck["state"])
        self.net.to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

        pair_names = ck["pair_names"]
        structural = set(int(i) for i in ck.get("structural", []))
        keep: list[int] = []
        for i, (a, b) in enumerate(pair_names):
            if i in structural:
                continue
            if skip_leg_pairs:
                a_leg = (a.startswith("left_") or a.startswith("right_")) and any(k in a for k in LEG_KEYWORDS)
                b_leg = (b.startswith("left_") or b.startswith("right_")) and any(k in b for k in LEG_KEYWORDS)
                if a_leg and b_leg and a.split("_", 1)[0] != b.split("_", 1)[0]:
                    continue
            keep.append(i)
        self.keep = torch.tensor(keep, dtype=torch.long, device=device)

    def cost(self, S, f) -> torch.Tensor:
        g = self.net(S[4])[..., self.keep]
        with torch.no_grad():
            g_ref = self.net(self.motion.q[f])[..., self.keep]
            target = g_ref.clamp(min=self.floor, max=self.margin)
        return self.scale * ((target - g) / self.margin).clamp_min(0.0).sum(dim=-1).clamp(max=3.0)


class SumCost:
    def __init__(self, *parts):
        self.parts = parts

    def cost(self, S, f=None) -> torch.Tensor:
        total = self.parts[0].cost(S, f)
        for p in self.parts[1:]:
            total = total + p.cost(S, f)
        return total
