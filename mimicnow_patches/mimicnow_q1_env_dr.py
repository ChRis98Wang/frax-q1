"""Isaac Lab (Newton backend) Domain Randomization adapter & 22-DoF env.py hooks for Q1.

Plugs ``Q1DomainRandomizer`` (from ``mimicnow_domain_rand.py``) directly into
MimicNow's ``TrackingSim`` lifecycle on GPU with zero CPU-GPU sync in the hot
``step()`` loop:
  - Replaces hardcoded G1 dimensions in ``mimicnow/env.py``:
      * ``self.xi``: ``(N, 33)`` -> ``(N, 26)`` ([friction(1), joint_offsets(22), torso_com(3)])
      * ``self.a_prev``: ``(N, 29)`` -> ``(N, 22)``
  - Implements ``IsaacLabNewtonDRBackend`` over Newton / Isaac Lab 3 APIs:
      * Ground friction via ``backend_manager.get_model()`` + ``ModelFlags.SHAPE_PROPERTIES``
      * Torso/pelvis CoM offset via ``robot.set_coms_index(...)``
      * Per-env actuator ``kp_scale`` / ``kd_scale`` / ``torque_scale`` / ``joint_zero_offset``
      * GPU-native ``TorchActionDelayBuffer`` (0..max_delay_steps at 50 Hz)
      * Periodic root velocity impulse via ``robot.write_root_link_velocity_to_sim_index(...)``
  - Provides ``apply_policy_obs_noise_torch(...)`` for the downstream policy obs
    builder (``mdp.py`` / collector) while keeping ``s`` / ``s1`` clean for World Model ``f_phi``.

IMPORTANT: MimicNow's training loop subclasses ``TrackingSim`` via
``mimicnow.training_reset.training_sim_class`` and overrides ``step()``.
Call ``self.dr_pre_step(a)`` before computing ``target`` and ``self.dr_post_step()``
inside BOTH ``TrackingSim.step`` and the training-reset subclass's ``step``.
"""

from __future__ import annotations

import numpy as np
import torch

from mimicnow_domain_rand import DomainRandConfig, Q1DomainRandomizer

try:
    import warp as wp
    from newton import ModelFlags
except ImportError:
    wp = None
    ModelFlags = None

NUM_Q1_JOINTS: int = 22
XI_DIM: int = 1 + NUM_Q1_JOINTS + 3  # 26: [friction(1), joint_offsets(22), com_offset(3)]


class TorchActionDelayBuffer:
    """GPU-native per-env FIFO action delay buffer (avoids CPU round-trips in step())."""

    def __init__(self, num_envs: int, num_actions: int, max_delay: int, device: torch.device):
        self.num_envs = num_envs
        self.num_actions = num_actions
        self.max_delay = max(0, int(max_delay))
        self.device = device
        self.history = torch.zeros(num_envs, self.max_delay + 1, num_actions, device=device)
        self.delays = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._env_arange = torch.arange(num_envs, device=device)

    def reset(self, env_ids: torch.Tensor, delays: torch.Tensor | None = None) -> None:
        self.history[env_ids] = 0.0
        if delays is not None:
            self.delays[env_ids] = delays.to(device=self.device, dtype=torch.long).clamp(0, self.max_delay)

    def step(self, actions: torch.Tensor) -> torch.Tensor:
        if self.max_delay == 0:
            return actions
        self.history[:, 1:, :] = self.history[:, :-1, :].clone()
        self.history[:, 0, :] = actions
        return self.history[self._env_arange, self.delays, :]


class IsaacLabNewtonDRBackend:
    """Concrete ``SimBackendAdapter`` bridging Q1DomainRandomizer to Isaac Lab 3 + Newton."""

    def __init__(self, env) -> None:
        """``env`` is a ``TrackingSim`` instance (with ``sim``, ``robot``, ``xi``, ``torso_id``)."""
        self.env = env
        self.device = env.xi.device
        self.N = env.N

        # Cache nominal body CoM & actuator properties once at startup
        self.base_com = env.robot.data.body_com_pose_b.torch[:, env.torso_id, :3].clone()
        self.kp_scale = torch.ones(self.N, NUM_Q1_JOINTS, device=self.device)
        self.kd_scale = torch.ones(self.N, NUM_Q1_JOINTS, device=self.device)
        self.torque_scale = torch.ones(self.N, NUM_Q1_JOINTS, device=self.device)
        self.joint_offset = torch.zeros(self.N, NUM_Q1_JOINTS, device=self.device)

    def set_ground_material(self, env_ids: np.ndarray, friction: np.ndarray, restitution: np.ndarray) -> None:
        ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        fric_t = torch.as_tensor(friction, dtype=torch.float32, device=self.device)
        # Store in xi[:, 0] (matches upstream TrackingSim convention)
        self.env.xi[ids_t, 0] = fric_t

        if wp is None or ModelFlags is None:
            return
        mgr = self.env.sim.backend_manager
        model = mgr.get_model()
        mu_view = wp.to_torch(self.env.robot._root_view.get_attribute("shape_material_mu", model))
        # Broadcast per-env friction across that env's robot collision shapes
        mu_view[ids_t] = fric_t[:, None]
        mgr.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    def set_body_masses(
        self,
        env_ids: np.ndarray,
        mass_scale: np.ndarray,
        pelvis_payload: np.ndarray,
        pelvis_com_offset: np.ndarray,
    ) -> None:
        ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        com_off_t = torch.as_tensor(pelvis_com_offset, dtype=torch.float32, device=self.device)
        # Store CoM offset in xi[:, 23:26]
        self.env.xi[ids_t, 1 + NUM_Q1_JOINTS : XI_DIM] = com_off_t

        new_coms = self.base_com[ids_t] + com_off_t
        self.env.robot.set_coms_index(coms=new_coms, body_ids=[self.env.torso_id], env_ids=ids_t)
        # Optional mass scaling hook if Newton exposes body_mass view in your Isaac Lab build:
        # if hasattr(self.env.robot, "set_masses_index"): ...

    def set_actuator_params(
        self,
        env_ids: np.ndarray,
        kp_scale: np.ndarray,
        kd_scale: np.ndarray,
        torque_scale: np.ndarray,
        joint_offset: np.ndarray,
    ) -> None:
        ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.kp_scale[ids_t] = torch.as_tensor(kp_scale, dtype=torch.float32, device=self.device)
        self.kd_scale[ids_t] = torch.as_tensor(kd_scale, dtype=torch.float32, device=self.device)
        self.torque_scale[ids_t] = torch.as_tensor(torque_scale, dtype=torch.float32, device=self.device)
        off_t = torch.as_tensor(joint_offset, dtype=torch.float32, device=self.device)
        self.joint_offset[ids_t] = off_t
        # Store joint zero offsets in xi[:, 1:23] (replaces upstream xi[:, 1:30])
        self.env.xi[ids_t, 1 : 1 + NUM_Q1_JOINTS] = off_t

        # If your Isaac Lab articulation exposes per-env PD setters, write them here:
        if hasattr(self.env.robot, "write_joint_stiffness_to_sim"):
            base_kp = self.env.robot.data.default_joint_stiffness[ids_t]
            base_kd = self.env.robot.data.default_joint_damping[ids_t]
            self.env.robot.write_joint_stiffness_to_sim(base_kp * self.kp_scale[ids_t], env_ids=ids_t)
            self.env.robot.write_joint_damping_to_sim(base_kd * self.kd_scale[ids_t], env_ids=ids_t)

    def add_root_velocity_impulse(self, env_ids: np.ndarray, dv_world: np.ndarray, dw_world: np.ndarray) -> None:
        ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        dv_t = torch.as_tensor(dv_world, dtype=torch.float32, device=self.device)
        dw_t = torch.as_tensor(dw_world, dtype=torch.float32, device=self.device)
        vel = self.env.robot.data.root_link_vel_w.torch[ids_t].clone()  # (K, 6): [lin_vel, ang_vel]
        vel[:, 0:3] += dv_t
        vel[:, 3:6] += dw_t
        self.env.robot.write_root_link_velocity_to_sim_index(vel, env_ids=ids_t)


class Q1EnvDRMixin:
    """Mixin to attach to ``TrackingSim`` (and its ``training_reset`` subclass) in ``mimicnow/env.py``."""

    def init_q1_dr(self, dr_cfg: DomainRandConfig | None, eval_mode: bool = False) -> None:
        dev = self.xi.device
        # Enforce 22-DoF buffer shapes (replaces G1's 33 and 29)
        assert self.xi.shape == (self.N, XI_DIM), f"Expected xi shape ({self.N}, {XI_DIM}), got {self.xi.shape}"
        assert self.a_prev.shape == (self.N, NUM_Q1_JOINTS), f"Expected a_prev ({self.N}, {NUM_Q1_JOINTS})"

        self._dr_eval_mode = eval_mode
        self._dr_step_counter = 0
        if dr_cfg is None or eval_mode or not dr_cfg.enabled:
            self.dr = None
            self.dr_backend = None
            self.gpu_delay_buf = None
            return

        self.dr = Q1DomainRandomizer(dr_cfg, num_envs=self.N)
        self.dr_backend = IsaacLabNewtonDRBackend(self)
        max_delay = dr_cfg.latency.max_delay_steps if dr_cfg.latency.enabled else 0
        self.gpu_delay_buf = TorchActionDelayBuffer(self.N, NUM_Q1_JOINTS, max_delay, device=dev)

    def set_dr_iteration(self, iteration: int) -> float:
        """Call once per training iteration from ``mimicnow/train.py``."""
        if self.dr is None:
            return 0.0
        return self.dr.update_iteration(iteration)

    def dr_on_reset(self, env_ids: torch.Tensor) -> None:
        """Call at the end of ``TrackingSim.reset(env_ids, frames)``."""
        if self.dr is None or env_ids.numel() == 0:
            return
        ids_np = env_ids.detach().cpu().numpy()
        params = self.dr.on_reset(ids_np, backend=self.dr_backend)
        if self.gpu_delay_buf is not None:
            delays_t = torch.from_numpy(params["action_delay_steps"]).to(self.xi.device)
            self.gpu_delay_buf.reset(env_ids, delays_t)

    def dr_pre_step(self, a: torch.Tensor) -> torch.Tensor:
        """Call at the start of ``step(a)`` BEFORE computing joint position targets.

        Returns delayed action tensor and applies periodic root velocity pushes.
        """
        self._dr_step_counter += 1
        if self.dr is None:
            return a
        a_eff = self.gpu_delay_buf.step(a) if self.gpu_delay_buf is not None else a
        self.dr.maybe_perturb(self._dr_step_counter, backend=self.dr_backend)
        return a_eff

    def compute_q1_joint_targets(self, a_eff: torch.Tensor) -> torch.Tensor:
        """Compute PD position targets with 22-DoF joint offsets (replaces xi[:, 1:30])."""
        return self.default_q + self.xi[:, 1 : 1 + NUM_Q1_JOINTS] + self.alpha * a_eff


def apply_policy_obs_noise_torch(
    obs: torch.Tensor,
    dr: Q1DomainRandomizer | None,
    *,
    num_joints: int = NUM_Q1_JOINTS,
) -> torch.Tensor:
    """Inject sensor noise ONLY into Policy (pi_theta) obs, keeping WM state clean.

    Call inside ``mdp.py`` or the actor rollout path on Q1's 78-dim observation:
      [0:22] q-q0 | [22:44] qd | [44:47] ang_vel | [47:50] gravity | [50:72] prev_act | [72:78] rel_rot
    """
    if dr is None or not (dr.cfg.enabled and dr.cfg.sensor_noise.enabled and dr.alpha > 0.0):
        return obs
    sn = dr.cfg.sensor_noise
    a = dr.alpha
    j = num_joints
    out = obs.clone()
    out[..., 0:j] += torch.randn_like(out[..., 0:j]) * (a * sn.joint_pos_std_rad)
    out[..., j : 2 * j] += torch.randn_like(out[..., j : 2 * j]) * (a * sn.joint_vel_std_rad_s)
    out[..., 2 * j : 2 * j + 3] += torch.randn_like(out[..., 2 * j : 2 * j + 3]) * (a * sn.ang_vel_std_rad_s)
    out[..., 2 * j + 3 : 2 * j + 6] += torch.randn_like(out[..., 2 * j + 3 : 2 * j + 6]) * (a * sn.gravity_std)
    return out
