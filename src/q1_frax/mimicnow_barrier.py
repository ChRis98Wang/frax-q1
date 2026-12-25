"""Sample MuJoCo self-collision distances and train Q1 LegGapNet & BodyGapNet.

Generates the three robot-specific self-collision artifacts required by MimicNow's
Reliable-Region Barrier (``mimicnow/self_collision.py``) for Primebot Q1 v3:
  1. ``collision_pairs.json``: active self-collision body pairs from Q1 MJCF
  2. ``leg_gap_net.pt``: 12-DoF leg-to-leg minimum signed-distance MLP (36 -> 3x384 -> 1)
  3. ``body_gap_net.pt``: 22-DoF all-pair signed-distance MLP (66 -> 3x512 -> n_pairs)

Checkpoint keys and network architecture match ``mimicnow/self_collision.py`` verbatim:
  - Input normalization: x = (q - lo) / span * 2 - 1, concat [x, sin(q), cos(q)]
  - Output scaling: raw_mlp_out * 0.05 (meters), targets clamped to [-0.08, 0.10] m
  - LegGapNet checkpoint keys: {"state": ...}
  - BodyGapNet checkpoint keys: {"state", "pair_names", "structural", "n_pairs", "width"}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import mujoco
except ImportError:  # Allows importing network definitions without MuJoCo installed
    mujoco = None

try:
    from q1_frax.model import JOINT_NAMES as Q1_JOINT_NAMES
    from q1_frax.model import MJCF_PATH as DEFAULT_MJCF_PATH
    from q1_frax.model import build_model as frax_build_model
except ImportError:
    Q1_JOINT_NAMES = (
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
    )
    DEFAULT_MJCF_PATH = Path("data/q1/q1.xml")
    frax_build_model = None

GAP_CLAMP_MIN: float = -0.08
GAP_CLAMP_MAX: float = 0.10
GAP_OUTPUT_SCALE: float = 0.05
LEG_KEYWORDS = ("hip", "knee", "ankle")


def get_leg_joint_indices(joint_names: Sequence[str] = Q1_JOINT_NAMES) -> list[int]:
    return [i for i, n in enumerate(joint_names) if any(k in n for k in LEG_KEYWORDS)]


# ---------------------------------------------------------------------------
# Networks (exact architecture & analytical gradient matching mimicnow/self_collision.py)
# ---------------------------------------------------------------------------


def _build_silu_mlp(in_dim: int, width: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, out_dim),
    )


class LegGapNet(nn.Module):
    """12-DoF leg-to-leg minimum signed-distance network (input dim = 36)."""

    def __init__(self, width: int = 384, n_leg_joints: int = 12):
        super().__init__()
        self.n_leg_joints = n_leg_joints
        self.register_buffer("lo", torch.zeros(n_leg_joints))
        self.register_buffer("span", torch.ones(n_leg_joints))
        self.net = _build_silu_mlp(3 * n_leg_joints, width, 1)

    def _features(self, q: torch.Tensor) -> torch.Tensor:
        x = (q - self.lo) / self.span * 2.0 - 1.0
        return torch.cat((x, torch.sin(q), torch.cos(q)), dim=-1)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return self.net(self._features(q)).squeeze(-1) * GAP_OUTPUT_SCALE

    def value_and_grad(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Analytical forward value and d(gap)/dq without autograd overhead."""
        x = (q - self.lo) / self.span * 2.0 - 1.0
        s = torch.sin(q)
        c = torch.cos(q)
        h = torch.cat((x, s, c), dim=-1)

        # Forward pass caching pre-activations for SiLU layers
        zs: list[torch.Tensor] = []
        sigmas: list[torch.Tensor] = []
        lin_layers = [m for m in self.net if isinstance(m, nn.Linear)]
        for idx, layer in enumerate(lin_layers):
            z = F.linear(h, layer.weight, layer.bias)
            if idx < len(lin_layers) - 1:
                sig = torch.sigmoid(z)
                zs.append(z)
                sigmas.append(sig)
                h = z * sig
            else:
                out = z.squeeze(-1) * GAP_OUTPUT_SCALE

        # Backward pass through MLP
        grad_h = lin_layers[-1].weight * GAP_OUTPUT_SCALE  # (1, width)
        grad_h = grad_h.expand(q.shape[:-1] + (grad_h.shape[-1],))
        for idx in range(len(lin_layers) - 2, -1, -1):
            z = zs[idx]
            sig = sigmas[idx]
            dsilu = sig * (1.0 + z * (1.0 - sig))
            grad_z = grad_h * dsilu
            grad_h = F.linear(grad_z, lin_layers[idx].weight.t())

        d = self.n_leg_joints
        gx = grad_h[..., :d]
        gs = grad_h[..., d : 2 * d]
        gc = grad_h[..., 2 * d :]
        grad_q = gx * (2.0 / self.span) + gs * c - gc * s
        return out, grad_q


class BodyGapNet(nn.Module):
    """22-DoF all-body-pair signed-distance network (input dim = 66 for Q1)."""

    def __init__(self, n_pairs: int, width: int = 512, n_joints: int = 22):
        super().__init__()
        self.n_joints = n_joints
        self.n_pairs = n_pairs
        self.width = width
        self.register_buffer("lo", torch.zeros(n_joints))
        self.register_buffer("span", torch.ones(n_joints))
        self.register_buffer("pairs", torch.zeros(n_pairs, 2, dtype=torch.long))
        self.net = _build_silu_mlp(3 * n_joints, width, n_pairs)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        x = (q - self.lo) / self.span * 2.0 - 1.0
        feat = torch.cat((x, torch.sin(q), torch.cos(q)), dim=-1)
        return self.net(feat) * GAP_OUTPUT_SCALE


# ---------------------------------------------------------------------------
# MuJoCo collision pair discovery & distance sampling
# ---------------------------------------------------------------------------


def extract_collision_pairs(model) -> tuple[list[tuple[str, str]], dict[tuple[str, str], list[tuple[int, int]]]]:
    """Extract active self-collision body pairs and their geom pairs from Q1 MjModel."""
    if mujoco is None:
        raise RuntimeError("mujoco is required to extract collision pairs.")

    excluded: set[tuple[int, int]] = set()
    for i in range(model.nexclude):
        sig = int(model.exclude_signature[i])
        b1 = sig >> 16
        b2 = sig & 0xFFFF
        excluded.add((min(b1, b2), max(b1, b2)))

    # Collect non-visual, non-world geoms
    active_geoms: list[int] = []
    for g in range(model.ngeom):
        body_id = int(model.geom_bodyid[g])
        if body_id == 0:
            continue
        if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
            continue
        active_geoms.append(g)

    pair_to_geoms: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for idx_a in range(len(active_geoms)):
        ga = active_geoms[idx_a]
        ba = int(model.geom_bodyid[ga])
        for idx_b in range(idx_a + 1, len(active_geoms)):
            gb = active_geoms[idx_b]
            bb = int(model.geom_bodyid[gb])
            if ba == bb:
                continue
            if (min(ba, bb), max(ba, bb)) in excluded:
                continue
            # MuJoCo bitmask compatibility check
            ca, aa = int(model.geom_contype[ga]), int(model.geom_conaffinity[ga])
            cb, ab = int(model.geom_contype[gb]), int(model.geom_conaffinity[gb])
            if not ((ca & ab) or (cb & aa)):
                continue
            na = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, ba)
            nb = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bb)
            key = (na, nb) if na < nb else (nb, na)
            pair_to_geoms.setdefault(key, []).append((ga, gb))

    sorted_pairs = sorted(pair_to_geoms.keys())
    return sorted_pairs, pair_to_geoms


def _is_leg_body(body_name: str, side: str) -> bool:
    return body_name.startswith(f"{side}_") and any(k in body_name for k in LEG_KEYWORDS)


def is_cross_leg_pair(a: str, b: str) -> bool:
    return (_is_leg_body(a, "left") and _is_leg_body(b, "right")) or (
        _is_leg_body(a, "right") and _is_leg_body(b, "left")
    )


def get_q1_joint_limits(model, joint_names: Sequence[str] = Q1_JOINT_NAMES) -> tuple[np.ndarray, np.ndarray]:
    """Read (lo, hi) joint limits in radians for Q1_JOINT_NAMES from MjModel."""
    lo = np.empty(len(joint_names), dtype=np.float32)
    hi = np.empty(len(joint_names), dtype=np.float32)
    for i, name in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise ValueError(f"Joint '{name}' not found in MuJoCo model.")
        r0, r1 = model.jnt_range[jid]
        if r1 <= r0:
            r0, r1 = -np.pi, np.pi
        lo[i], hi[i] = float(r0), float(r1)
    return lo, hi


def sample_joint_configs(
    n_samples: int,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    rng: np.random.Generator,
    states_npy: Path | None = None,
    motion_share: float = 0.35,
    motion_noise_std: float = 0.25,
) -> np.ndarray:
    """Sample hybrid joint configurations (uniform range + perturbed reference poses)."""
    n_j = lo.shape[0]
    n_motion = 0
    chunks: list[np.ndarray] = []

    if states_npy is not None and states_npy.exists() and motion_share > 0.0:
        states = np.load(states_npy, mmap_mode="r")
        q_ref = states[:, 18 : 18 + n_j]
        n_motion = int(n_samples * motion_share)
        idx = rng.integers(0, q_ref.shape[0], size=n_motion)
        q_m = np.asarray(q_ref[idx], dtype=np.float32)
        q_m = q_m + rng.normal(0.0, motion_noise_std, size=q_m.shape).astype(np.float32)
        q_m = np.clip(q_m, lo, hi)
        chunks.append(q_m)

    n_uniform = n_samples - n_motion
    # 70% full range uniform, 30% concentrated near neutral pose
    n_near = int(n_uniform * 0.3)
    n_full = n_uniform - n_near
    q_full = rng.uniform(lo, hi, size=(n_full, n_j)).astype(np.float32)
    span = hi - lo
    q_near = np.clip(
        rng.normal(0.0, 0.25 * span, size=(n_near, n_j)).astype(np.float32),
        lo,
        hi,
    )
    chunks.extend([q_full, q_near])
    q_all = np.concatenate(chunks, axis=0)
    rng.shuffle(q_all)
    return q_all


def compute_pair_distances(
    model,
    q_samples: np.ndarray,
    pairs: Sequence[tuple[str, str]],
    pair_to_geoms: dict[tuple[str, str], list[tuple[int, int]]],
    *,
    distmax: float = GAP_CLAMP_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact MuJoCo signed distances for all pairs and min cross-leg gap."""
    data = mujoco.MjData(model)
    n_samples = q_samples.shape[0]
    n_pairs = len(pairs)
    body_gaps = np.full((n_samples, n_pairs), distmax, dtype=np.float32)
    cross_leg_indices = [i for i, (a, b) in enumerate(pairs) if is_cross_leg_pair(a, b)]
    if not cross_leg_indices:
        raise ValueError("No cross-leg collision pairs found in MuJoCo model.")

    fromto = np.zeros(6, dtype=np.float64)
    # Fix root at neutral upright pose above floor so floor never interferes
    base_root = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for s in range(n_samples):
        data.qpos[:7] = base_root
        data.qpos[7:] = q_samples[s]
        mujoco.mj_fwdPosition(model, data)

        for p_idx, pair in enumerate(pairs):
            min_d = distmax
            for ga, gb in pair_to_geoms[pair]:
                d = mujoco.mj_geomDistance(model, data, ga, gb, distmax, fromto)
                if d < min_d:
                    min_d = d
            body_gaps[s, p_idx] = float(np.clip(min_d, GAP_CLAMP_MIN, GAP_CLAMP_MAX))

    leg_gaps = body_gaps[:, cross_leg_indices].min(axis=1)
    return leg_gaps, body_gaps


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------


def _train_gap_mlp(
    model: nn.Module,
    q_np: np.ndarray,
    y_np: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    val_ratio: float = 0.05,
) -> dict[str, float]:
    n = q_np.shape[0]
    n_val = max(1, int(n * val_ratio))
    q_tr = torch.from_numpy(q_np[n_val:]).to(device)
    y_tr = torch.from_numpy(y_np[n_val:]).to(device)
    q_va = torch.from_numpy(q_np[:n_val]).to(device)
    y_va = torch.from_numpy(y_np[:n_val]).to(device)

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    n_tr = q_tr.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            pred = model(q_tr[idx])
            loss = F.smooth_l1_loss(pred, y_tr[idx], beta=0.005)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(q_va)
        val_mae_mm = float((val_pred - y_va).abs().mean().item() * 1000.0)
        val_p99_mm = float(torch.quantile((val_pred - y_va).abs().reshape(-1), 0.99).item() * 1000.0)
    return {"val_mae_mm": val_mae_mm, "val_p99_mm": val_p99_mm}


def run_barrier_pipeline(
    output_dir: Path,
    *,
    mjcf_path: Path | None = None,
    states_npy: Path | None = None,
    n_samples: int = 80_000,
    epochs: int = 40,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 0,
    device_str: str = "auto",
) -> dict:
    """Full pipeline: extract Q1 collision pairs, sample distances, train & save both nets."""
    if mujoco is None:
        raise RuntimeError("mujoco is not installed in this Python environment.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if mjcf_path is not None:
        mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    elif frax_build_model is not None:
        mj_model = frax_build_model()
    else:
        mj_model = mujoco.MjModel.from_xml_path(str(DEFAULT_MJCF_PATH))

    pairs, pair_to_geoms = extract_collision_pairs(mj_model)
    pairs_json = {
        "description": (
            "Active self-collision body pairs for Primebot Q1 v3 (derived from q1_frax MJCF "
            "including ankle_roll_link_self_volume convex hulls)."
        ),
        "pairs": [[a, b] for a, b in pairs],
    }
    (output_dir / "collision_pairs.json").write_text(
        json.dumps(pairs_json, indent=2) + "\n", encoding="utf-8"
    )

    lo, hi = get_q1_joint_limits(mj_model, Q1_JOINT_NAMES)
    span = np.maximum(hi - lo, 1e-6)
    rng = np.random.default_rng(seed)
    q_samples = sample_joint_configs(n_samples, lo, hi, rng=rng, states_npy=states_npy)
    leg_gaps, body_gaps = compute_pair_distances(mj_model, q_samples, pairs, pair_to_geoms)

    # Pairs whose 99th-percentile gap stays <= 2 mm are marked structural (permanently adjacent)
    p99_per_pair = np.quantile(body_gaps, 0.99, axis=0)
    structural = [int(i) for i, val in enumerate(p99_per_pair) if val <= 0.002]

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )

    # 1. Train LegGapNet (12 leg joints -> 36-dim input)
    leg_idx = get_leg_joint_indices(Q1_JOINT_NAMES)
    leg_net = LegGapNet(width=384, n_leg_joints=len(leg_idx))
    leg_net.lo.copy_(torch.from_numpy(lo[leg_idx]))
    leg_net.span.copy_(torch.from_numpy(span[leg_idx]))
    leg_metrics = _train_gap_mlp(
        leg_net,
        q_samples[:, leg_idx],
        leg_gaps,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
    )
    leg_net.cpu()
    torch.save(
        {
            "state": leg_net.state_dict(),
            "robot": "primebot_q1_v3",
            "joint_names": [Q1_JOINT_NAMES[i] for i in leg_idx],
            "n_leg_joints": len(leg_idx),
            "width": 384,
            "metrics": leg_metrics,
        },
        output_dir / "leg_gap_net.pt",
    )

    # 2. Train BodyGapNet (22 joints -> 66-dim input)
    body_name_to_id = {
        mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, b): b
        for b in range(mj_model.nbody)
    }
    pair_ids = torch.tensor([[body_name_to_id[a], body_name_to_id[b]] for a, b in pairs], dtype=torch.long)

    body_net = BodyGapNet(n_pairs=len(pairs), width=512, n_joints=len(Q1_JOINT_NAMES))
    body_net.lo.copy_(torch.from_numpy(lo))
    body_net.span.copy_(torch.from_numpy(span))
    body_net.pairs.copy_(pair_ids)
    body_metrics = _train_gap_mlp(
        body_net,
        q_samples,
        body_gaps,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
    )
    body_net.cpu()
    torch.save(
        {
            "state": body_net.state_dict(),
            "pair_names": [[a, b] for a, b in pairs],
            "structural": structural,
            "n_pairs": len(pairs),
            "width": 512,
            "robot": "primebot_q1_v3",
            "joint_names": list(Q1_JOINT_NAMES),
            "n_joints": len(Q1_JOINT_NAMES),
            "metrics": body_metrics,
        },
        output_dir / "body_gap_net.pt",
    )

    summary = {
        "n_pairs": len(pairs),
        "n_structural": len(structural),
        "n_samples": n_samples,
        "leg_gap_net": leg_metrics,
        "body_gap_net": body_metrics,
    }
    (output_dir / "barrier_training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sample Q1 MuJoCo self-collision gaps and train MimicNow barrier nets")
    p.add_argument("--output", type=Path, required=True, help="Output dir for collision_pairs.json and .pt weights")
    p.add_argument("--mjcf", type=Path, default=None, help="Optional Q1 MJCF path (defaults to q1_frax.model.build_model)")
    p.add_argument("--states-npy", type=Path, default=None, help="Optional exported states.npy for pose-biased sampling")
    p.add_argument("--samples", type=int, default=80_000, help="Number of joint configurations to sample")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    summary = run_barrier_pipeline(
        args.output,
        mjcf_path=args.mjcf,
        states_npy=args.states_npy,
        n_samples=args.samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device_str=args.device,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
