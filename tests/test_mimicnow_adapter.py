"""Automated verification tests for the frax-q1 MimicNow adaptation branch."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "q1_frax"
PATCH_DIR = REPO_ROOT / "mimicnow_patches"
CONFIG_PATH = REPO_ROOT / "configs" / "mimicnow_q1.yaml"

for _p in (str(SRC_DIR), str(PATCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mimicnow_curricula as mc  # noqa: E402
import mimicnow_domain_rand as mdr  # noqa: E402
import mimicnow_export as me  # noqa: E402
import mimicnow_q1_robot as mr  # noqa: E402


def _make_synthetic_qpos(n_frames: int = 60, fps: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    omega = np.array([0.3, -0.5, 1.2], dtype=np.float64)
    speed = np.linalg.norm(omega)
    axis = omega / speed
    t = np.arange(n_frames, dtype=np.float64) / fps
    half = 0.5 * speed * t
    quats = np.column_stack([np.cos(half), np.sin(half)[:, None] * axis[None, :]])
    pos = np.column_stack([0.5 * t, -0.2 * t, np.full_like(t, 0.8)])
    joints = np.sin(t[:, None] + np.linspace(0.0, 2.0, 22)[None, :]) * 0.3
    return np.concatenate([pos, quats, joints], axis=-1), omega


def test_resample_so3_and_velocities() -> None:
    qpos, omega_true = _make_synthetic_qpos(60, 30.0)
    states = me.resample_qpos_to_mimicnow(qpos, source_fps=30.0, target_fps=50)
    assert states.dtype == np.float32
    assert states.shape == (99, 62)
    assert np.all(np.isfinite(states))
    assert np.max(np.abs(states[2:-2, 12:15] - np.array([0.5, -0.2, 0.0]))) < 1e-5
    assert np.max(np.abs(states[2:-2, 15:18] - omega_true[None, :])) < 1e-4


def test_q1_mirror_involution() -> None:
    qpos, _ = _make_synthetic_qpos(40, 30.0)
    states = me.resample_qpos_to_mimicnow(qpos, source_fps=30.0, target_fps=50)
    m1 = me.mirror_states_q1(states)
    m2 = me.mirror_states_q1(m1)
    assert np.max(np.abs(m2 - states)) < 1e-6


def test_export_and_curricula_end_to_end(tmp_path: Path) -> None:
    qpos, _ = _make_synthetic_qpos(60, 30.0)
    raw_dir = tmp_path / "raw"
    (raw_dir / "npz").mkdir(parents=True)
    (raw_dir / "csv").mkdir(parents=True)
    np.savez(raw_dir / "npz" / "walk1_subject1.npz", q=qpos, fps=30.0, joint_names=np.array(me.Q1_JOINT_NAMES))
    csv_mat = np.column_stack([qpos[:, :3], qpos[:, 4:7], qpos[:, 3:4], qpos[:, 7:]])
    np.savetxt(raw_dir / "csv" / "run2_subject5.csv", csv_mat, delimiter=",", fmt="%.17g")

    clips = me.discover_source_clips(raw_dir, default_fps=30.0)
    assert len(clips) == 2

    out_dir = tmp_path / "mimicnow"
    lib = me.export_dataset(clips, out_dir, include_mirrors=True)
    assert lib["motion_count"] == 4
    assert lib["state_width"] == 62
    assert lib["control_fps"] == 50
    arr = np.load(out_dir / "states.npy")
    assert arr.shape == (lib["num_frames"], 62)

    cur = mc.build_curricula(out_dir / "library.json", out_dir / "curricula.json")
    assert cur["format"] == "bones_categories_v1"
    assert cur["motion_count"] == 4
    assert len(cur["groups"]) == 2
    assert len(cur["families"]) == 2
    assert cur["clip_family_ids"][0] == cur["clip_family_ids"][1]
    assert cur["clip_family_ids"][2] == cur["clip_family_ids"][3]


def test_yaml_config_and_domain_randomizer(tmp_path: Path) -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    # Verify MimicNow validation_envs == search_groups * search_variants (default 8)
    assert raw["validation_envs"] == raw["search_groups"] * 8

    cfg = mdr.DomainRandConfig.from_dict(raw["domain_rand"])
    assert cfg.num_joints == 22

    yml_out = tmp_path / "dr_roundtrip.yaml"
    cfg.save_yaml(yml_out)
    assert mdr.DomainRandConfig.load_yaml(yml_out).to_dict() == cfg.to_dict()

    dr = mdr.Q1DomainRandomizer(cfg, num_envs=8)
    assert dr.update_iteration(100) == 0.0
    assert np.isclose(dr.update_iteration(750), 0.5)
    assert dr.update_iteration(1500) == 1.0
    params = dr.on_reset(np.arange(8))
    assert params["kp_scale"].shape == (8, 22)

    buf = mdr.ActionDelayBuffer(num_envs=3, num_actions=2, max_delay=2)
    buf.reset(np.array([0, 1, 2]), np.array([0, 1, 2]))
    _ = buf.step(np.full((3, 2), 1.0, dtype=np.float32))
    _ = buf.step(np.full((3, 2), 2.0, dtype=np.float32))
    out3 = buf.step(np.full((3, 2), 3.0, dtype=np.float32))
    assert np.allclose(out3[0], 3.0)
    assert np.allclose(out3[1], 2.0)
    assert np.allclose(out3[2], 1.0)


def test_q1_robot_specs() -> None:
    assert len(mr.Q1_JOINT_NAMES) == 22
    assert len(mr.default_joint_pos_list()) == 22
    assert len(mr.TRACKED_BODIES) == 14
    assert mr.pd_of("waist_roll_joint")[:3] == (80.0, 3.5, 36.0)
    assert mr.pd_of("left_ankle_pitch_joint")[:3] == (20.0, 0.8, 21.0)
    assert mr.pd_of("left_hip_pitch_joint")[:3] == (30.0, 1.5, 36.0)


def test_barrier_and_symmetry_if_torch_installed() -> None:
    torch = pytest.importorskip("torch")
    import mimicnow_barrier as mb
    import mimicnow_q1_symmetry as ms

    assert len(mb.get_leg_joint_indices()) == 12
    leg_net = mb.LegGapNet(width=64, n_leg_joints=12).double()
    leg_net.lo.copy_(torch.full((12,), -1.5, dtype=torch.float64))
    leg_net.span.copy_(torch.full((12,), 3.0, dtype=torch.float64))
    q = torch.randn(8, 12, dtype=torch.float64, requires_grad=True)
    v_auto = leg_net(q)
    g_auto = torch.autograd.grad(v_auto.sum(), q)[0]
    v_ana, g_ana = leg_net.value_and_grad(q.detach())
    assert torch.allclose(v_auto.detach(), v_ana, atol=1e-10)
    assert torch.allclose(g_auto, g_ana, atol=1e-10)

    mirror = ms.Mirror(goal_frames=1, device="cpu")
    assert mirror.obs_perm.shape == (78,)
    assert mirror.goal_perm.shape == (59,)
    assert mirror.act_perm.shape == (22,)
