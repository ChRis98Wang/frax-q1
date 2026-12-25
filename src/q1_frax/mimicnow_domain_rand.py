"""Domain Randomization (DR) configuration, scheduler, and hook interface for Q1 MimicNow.

Designed so that:
  1. ``frax-q1`` exports a versioned DR config alongside Q1 assets/datasets.
  2. ``MimicNow`` (Isaac Lab Newton backend) plugs directly into ``DomainRandomizerHook``
     without coupling DR logic into core world-model or BPTT loops.
  3. World Model (f_phi) vs Policy (pi_theta) information boundaries stay explicit:
     - Physical/actuator DR alters true simulator transitions (affects both WM and policy).
     - Sensor noise and action latency can be applied to policy observations/actions
       while keeping privileged clean states available for world-model supervision.
  4. ``DRScheduler`` ramps DR intensity alpha in [0, 1] after MimicNow's initial
     world-model warmup (``wm_only_iters``) so fast convergence is preserved.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

NUM_Q1_JOINTS: int = 22


# ---------------------------------------------------------------------------
# Configuration dataclasses (YAML-serializable)
# ---------------------------------------------------------------------------


@dataclass
class Range2:
    low: float
    high: float

    def interp(self, alpha: float, neutral: float = 1.0) -> tuple[float, float]:
        """Scale range smoothly around ``neutral`` by curriculum factor alpha in [0, 1]."""
        a = float(np.clip(alpha, 0.0, 1.0))
        return (
            neutral + a * (self.low - neutral),
            neutral + a * (self.high - neutral),
        )


@dataclass
class PhysicsRandConfig:
    enabled: bool = True
    ground_friction: Range2 = field(default_factory=lambda: Range2(0.45, 1.25))
    ground_restitution: Range2 = field(default_factory=lambda: Range2(0.0, 0.08))
    link_mass_scale: Range2 = field(default_factory=lambda: Range2(0.88, 1.12))
    pelvis_payload_kg: Range2 = field(default_factory=lambda: Range2(-0.5, 1.5))
    pelvis_com_offset_m: Range2 = field(default_factory=lambda: Range2(-0.025, 0.025))
    joint_armature_scale: Range2 = field(default_factory=lambda: Range2(0.85, 1.15))
    joint_damping_add: Range2 = field(default_factory=lambda: Range2(0.0, 0.15))
    joint_friction_add: Range2 = field(default_factory=lambda: Range2(0.0, 0.08))


@dataclass
class ActuatorRandConfig:
    """Calibrated to Primebot Q1 v3 PD tiers (20/30/80 Nm/rad, 21/36 Nm limits)."""

    enabled: bool = True
    kp_scale: Range2 = field(default_factory=lambda: Range2(0.85, 1.15))
    kd_scale: Range2 = field(default_factory=lambda: Range2(0.85, 1.15))
    torque_limit_scale: Range2 = field(default_factory=lambda: Range2(0.90, 1.05))
    joint_zero_offset_rad: Range2 = field(default_factory=lambda: Range2(-0.02, 0.02))


@dataclass
class LatencyRandConfig:
    """Discrete control-step action delay at 50 Hz (1 step = 20 ms)."""

    enabled: bool = True
    min_delay_steps: int = 0
    max_delay_steps: int = 2
    resample_on_reset: bool = True


@dataclass
class SensorNoiseConfig:
    """Zero-mean Gaussian observation noise applied to Policy (pi_theta) inputs."""

    enabled: bool = True
    apply_to_world_model: bool = False  # Keep WM on clean/privileged state by default
    joint_pos_std_rad: float = 0.015
    joint_vel_std_rad_s: float = 0.25
    ang_vel_std_rad_s: float = 0.10
    gravity_std: float = 0.03


@dataclass
class PerturbationConfig:
    """Periodic external velocity pushes in simulation for Sim2Real robustness."""

    enabled: bool = True
    interval_steps: int = 250  # Every 5.0 s at 50 Hz
    probability: float = 0.5
    vel_xy_range_m_s: Range2 = field(default_factory=lambda: Range2(-0.45, 0.45))
    vel_z_range_m_s: Range2 = field(default_factory=lambda: Range2(-0.10, 0.10))
    ang_vel_yaw_range_rad_s: Range2 = field(default_factory=lambda: Range2(-0.35, 0.35))


@dataclass
class DRScheduleConfig:
    """Curriculum ramp for DR intensity alpha in [0, 1]."""

    warmup_iters: int = 250  # Align with MimicNow wm_only_iters
    ramp_iters: int = 1000
    min_alpha: float = 0.0
    max_alpha: float = 1.0


@dataclass
class DomainRandConfig:
    enabled: bool = True
    seed: int = 0
    num_joints: int = NUM_Q1_JOINTS
    physics: PhysicsRandConfig = field(default_factory=PhysicsRandConfig)
    actuator: ActuatorRandConfig = field(default_factory=ActuatorRandConfig)
    latency: LatencyRandConfig = field(default_factory=LatencyRandConfig)
    sensor_noise: SensorNoiseConfig = field(default_factory=SensorNoiseConfig)
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    schedule: DRScheduleConfig = field(default_factory=DRScheduleConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DomainRandConfig":
        def _r2(v: dict[str, float]) -> Range2:
            return Range2(float(v["low"]), float(v["high"]))

        phys = d.get("physics", {})
        act = d.get("actuator", {})
        lat = d.get("latency", {})
        sen = d.get("sensor_noise", {})
        per = d.get("perturbation", {})
        sch = d.get("schedule", {})

        return cls(
            enabled=bool(d.get("enabled", True)),
            seed=int(d.get("seed", 0)),
            num_joints=int(d.get("num_joints", NUM_Q1_JOINTS)),
            physics=PhysicsRandConfig(
                enabled=bool(phys.get("enabled", True)),
                ground_friction=_r2(phys["ground_friction"]) if "ground_friction" in phys else PhysicsRandConfig().ground_friction,
                ground_restitution=_r2(phys["ground_restitution"]) if "ground_restitution" in phys else PhysicsRandConfig().ground_restitution,
                link_mass_scale=_r2(phys["link_mass_scale"]) if "link_mass_scale" in phys else PhysicsRandConfig().link_mass_scale,
                pelvis_payload_kg=_r2(phys["pelvis_payload_kg"]) if "pelvis_payload_kg" in phys else PhysicsRandConfig().pelvis_payload_kg,
                pelvis_com_offset_m=_r2(phys["pelvis_com_offset_m"]) if "pelvis_com_offset_m" in phys else PhysicsRandConfig().pelvis_com_offset_m,
                joint_armature_scale=_r2(phys["joint_armature_scale"]) if "joint_armature_scale" in phys else PhysicsRandConfig().joint_armature_scale,
                joint_damping_add=_r2(phys["joint_damping_add"]) if "joint_damping_add" in phys else PhysicsRandConfig().joint_damping_add,
                joint_friction_add=_r2(phys["joint_friction_add"]) if "joint_friction_add" in phys else PhysicsRandConfig().joint_friction_add,
            ),
            actuator=ActuatorRandConfig(
                enabled=bool(act.get("enabled", True)),
                kp_scale=_r2(act["kp_scale"]) if "kp_scale" in act else ActuatorRandConfig().kp_scale,
                kd_scale=_r2(act["kd_scale"]) if "kd_scale" in act else ActuatorRandConfig().kd_scale,
                torque_limit_scale=_r2(act["torque_limit_scale"]) if "torque_limit_scale" in act else ActuatorRandConfig().torque_limit_scale,
                joint_zero_offset_rad=_r2(act["joint_zero_offset_rad"]) if "joint_zero_offset_rad" in act else ActuatorRandConfig().joint_zero_offset_rad,
            ),
            latency=LatencyRandConfig(**lat) if lat else LatencyRandConfig(),
            sensor_noise=SensorNoiseConfig(**sen) if sen else SensorNoiseConfig(),
            perturbation=PerturbationConfig(
                enabled=bool(per.get("enabled", True)),
                interval_steps=int(per.get("interval_steps", 250)),
                probability=float(per.get("probability", 0.5)),
                vel_xy_range_m_s=_r2(per["vel_xy_range_m_s"]) if "vel_xy_range_m_s" in per else PerturbationConfig().vel_xy_range_m_s,
                vel_z_range_m_s=_r2(per["vel_z_range_m_s"]) if "vel_z_range_m_s" in per else PerturbationConfig().vel_z_range_m_s,
                ang_vel_yaw_range_rad_s=_r2(per["ang_vel_yaw_range_rad_s"]) if "ang_vel_yaw_range_rad_s" in per else PerturbationConfig().ang_vel_yaw_range_rad_s,
            ),
            schedule=DRScheduleConfig(**sch) if sch else DRScheduleConfig(),
        )

    @classmethod
    def load_yaml(cls, path: Path) -> "DomainRandConfig":
        return cls.from_dict(yaml.safe_load(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Runtime scheduler, delay buffer, and simulator hook protocol
# ---------------------------------------------------------------------------


class DRScheduler:
    """Linear curriculum scheduler mapping training iteration -> alpha in [0, 1]."""

    def __init__(self, cfg: DRScheduleConfig):
        self.cfg = cfg

    def alpha(self, iteration: int) -> float:
        if iteration < self.cfg.warmup_iters:
            return self.cfg.min_alpha
        if self.cfg.ramp_iters <= 0:
            return self.cfg.max_alpha
        progress = (iteration - self.cfg.warmup_iters) / float(self.cfg.ramp_iters)
        t = float(np.clip(progress, 0.0, 1.0))
        return self.cfg.min_alpha + t * (self.cfg.max_alpha - self.cfg.min_alpha)


class ActionDelayBuffer:
    """Per-environment FIFO ring buffer implementing integer-step action latency."""

    def __init__(self, num_envs: int, num_actions: int, max_delay: int):
        self.num_envs = num_envs
        self.num_actions = num_actions
        self.max_delay = max(0, int(max_delay))
        self.history = np.zeros((num_envs, self.max_delay + 1, num_actions), dtype=np.float32)
        self.delays = np.zeros((num_envs,), dtype=np.int64)

    def reset(self, env_ids: np.ndarray, delays: np.ndarray | None = None) -> None:
        self.history[env_ids] = 0.0
        if delays is not None:
            self.delays[env_ids] = np.clip(delays, 0, self.max_delay)

    def step(self, actions: np.ndarray) -> np.ndarray:
        """Push newest actions at index 0 and return delayed actions per env."""
        if self.max_delay == 0:
            return actions
        self.history[:, 1:, :] = self.history[:, :-1, :]
        self.history[:, 0, :] = actions
        env_idx = np.arange(self.num_envs)
        return self.history[env_idx, self.delays, :]


class SimBackendAdapter(Protocol):
    """Minimal protocol that MimicNow's Isaac Lab / Newton env implements for DR hooks."""

    def set_ground_material(self, env_ids: np.ndarray, friction: np.ndarray, restitution: np.ndarray) -> None: ...
    def set_body_masses(self, env_ids: np.ndarray, mass_scale: np.ndarray, pelvis_payload: np.ndarray, pelvis_com_offset: np.ndarray) -> None: ...
    def set_actuator_params(self, env_ids: np.ndarray, kp_scale: np.ndarray, kd_scale: np.ndarray, torque_scale: np.ndarray, joint_offset: np.ndarray) -> None: ...
    def add_root_velocity_impulse(self, env_ids: np.ndarray, dv_world: np.ndarray, dw_world: np.ndarray) -> None: ...


class Q1DomainRandomizer:
    """Stateful DR manager ready to hook into MimicNow's env lifecycle."""

    def __init__(self, cfg: DomainRandConfig, num_envs: int):
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(cfg.seed)
        self.scheduler = DRScheduler(cfg.schedule)
        self.delay_buffer = ActionDelayBuffer(
            num_envs=self.num_envs,
            num_actions=cfg.num_joints,
            max_delay=cfg.latency.max_delay_steps if (cfg.enabled and cfg.latency.enabled) else 0,
        )
        self._alpha: float = 0.0

    @property
    def alpha(self) -> float:
        return self._alpha

    def update_iteration(self, iteration: int) -> float:
        self._alpha = self.scheduler.alpha(iteration) if self.cfg.enabled else 0.0
        return self._alpha

    def sample_reset_params(self, env_ids: np.ndarray) -> dict[str, np.ndarray]:
        """Sample per-env physics, actuator, and latency parameters at reset."""
        n = len(env_ids)
        j = self.cfg.num_joints
        a = self._alpha
        out: dict[str, np.ndarray] = {}

        if self.cfg.enabled and self.cfg.physics.enabled and a > 0.0:
            p = self.cfg.physics
            f_lo, f_hi = p.ground_friction.interp(a, neutral=1.0)
            r_lo, r_hi = p.ground_restitution.interp(a, neutral=0.0)
            m_lo, m_hi = p.link_mass_scale.interp(a, neutral=1.0)
            pl_lo, pl_hi = p.pelvis_payload_kg.interp(a, neutral=0.0)
            c_lo, c_hi = p.pelvis_com_offset_m.interp(a, neutral=0.0)
            out["ground_friction"] = self.rng.uniform(f_lo, f_hi, size=(n,)).astype(np.float32)
            out["ground_restitution"] = self.rng.uniform(r_lo, r_hi, size=(n,)).astype(np.float32)
            out["link_mass_scale"] = self.rng.uniform(m_lo, m_hi, size=(n,)).astype(np.float32)
            out["pelvis_payload_kg"] = self.rng.uniform(pl_lo, pl_hi, size=(n,)).astype(np.float32)
            out["pelvis_com_offset_m"] = self.rng.uniform(c_lo, c_hi, size=(n, 3)).astype(np.float32)
        else:
            out["ground_friction"] = np.ones((n,), dtype=np.float32)
            out["ground_restitution"] = np.zeros((n,), dtype=np.float32)
            out["link_mass_scale"] = np.ones((n,), dtype=np.float32)
            out["pelvis_payload_kg"] = np.zeros((n,), dtype=np.float32)
            out["pelvis_com_offset_m"] = np.zeros((n, 3), dtype=np.float32)

        if self.cfg.enabled and self.cfg.actuator.enabled and a > 0.0:
            ac = self.cfg.actuator
            kp_lo, kp_hi = ac.kp_scale.interp(a, neutral=1.0)
            kd_lo, kd_hi = ac.kd_scale.interp(a, neutral=1.0)
            tq_lo, tq_hi = ac.torque_limit_scale.interp(a, neutral=1.0)
            zo_lo, zo_hi = ac.joint_zero_offset_rad.interp(a, neutral=0.0)
            out["kp_scale"] = self.rng.uniform(kp_lo, kp_hi, size=(n, j)).astype(np.float32)
            out["kd_scale"] = self.rng.uniform(kd_lo, kd_hi, size=(n, j)).astype(np.float32)
            out["torque_limit_scale"] = self.rng.uniform(tq_lo, tq_hi, size=(n, j)).astype(np.float32)
            out["joint_zero_offset_rad"] = self.rng.uniform(zo_lo, zo_hi, size=(n, j)).astype(np.float32)
        else:
            out["kp_scale"] = np.ones((n, j), dtype=np.float32)
            out["kd_scale"] = np.ones((n, j), dtype=np.float32)
            out["torque_limit_scale"] = np.ones((n, j), dtype=np.float32)
            out["joint_zero_offset_rad"] = np.zeros((n, j), dtype=np.float32)

        if self.cfg.enabled and self.cfg.latency.enabled and a > 0.0:
            max_d = int(round(a * self.cfg.latency.max_delay_steps))
            min_d = min(self.cfg.latency.min_delay_steps, max_d)
            delays = self.rng.integers(min_d, max_d + 1, size=(n,), dtype=np.int64)
        else:
            delays = np.zeros((n,), dtype=np.int64)
        out["action_delay_steps"] = delays
        return out

    def on_reset(self, env_ids: np.ndarray, backend: SimBackendAdapter | None = None) -> dict[str, np.ndarray]:
        params = self.sample_reset_params(env_ids)
        self.delay_buffer.reset(env_ids, params["action_delay_steps"])
        if backend is not None:
            backend.set_ground_material(env_ids, params["ground_friction"], params["ground_restitution"])
            backend.set_body_masses(
                env_ids,
                params["link_mass_scale"],
                params["pelvis_payload_kg"],
                params["pelvis_com_offset_m"],
            )
            backend.set_actuator_params(
                env_ids,
                params["kp_scale"],
                params["kd_scale"],
                params["torque_limit_scale"],
                params["joint_zero_offset_rad"],
            )
        return params

    def apply_action_delay(self, actions: np.ndarray) -> np.ndarray:
        return self.delay_buffer.step(actions)

    def apply_policy_obs_noise(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        ang_vel: np.ndarray,
        gravity: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Inject scaled sensor noise into Policy observations (leaving WM state clean)."""
        if not (self.cfg.enabled and self.cfg.sensor_noise.enabled and self._alpha > 0.0):
            return q, qd, ang_vel, gravity
        sn = self.cfg.sensor_noise
        a = self._alpha
        q_n = q + self.rng.normal(0.0, a * sn.joint_pos_std_rad, size=q.shape).astype(q.dtype)
        qd_n = qd + self.rng.normal(0.0, a * sn.joint_vel_std_rad_s, size=qd.shape).astype(qd.dtype)
        w_n = ang_vel + self.rng.normal(0.0, a * sn.ang_vel_std_rad_s, size=ang_vel.shape).astype(ang_vel.dtype)
        g_n = gravity + self.rng.normal(0.0, a * sn.gravity_std, size=gravity.shape).astype(gravity.dtype)
        return q_n, qd_n, w_n, g_n

    def maybe_perturb(self, step_count: int, backend: SimBackendAdapter | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Apply periodic root velocity pushes across a random subset of envs."""
        p = self.cfg.perturbation
        if not (self.cfg.enabled and p.enabled and self._alpha > 0.0):
            return None
        if step_count <= 0 or (step_count % p.interval_steps) != 0:
            return None
        mask = self.rng.random(self.num_envs) < p.probability
        env_ids = np.nonzero(mask)[0]
        if env_ids.size == 0:
            return None

        a = self._alpha
        xy_lo, xy_hi = p.vel_xy_range_m_s.interp(a, neutral=0.0)
        z_lo, z_hi = p.vel_z_range_m_s.interp(a, neutral=0.0)
        yaw_lo, yaw_hi = p.ang_vel_yaw_range_rad_s.interp(a, neutral=0.0)

        dv = np.zeros((env_ids.size, 3), dtype=np.float32)
        dv[:, 0:2] = self.rng.uniform(xy_lo, xy_hi, size=(env_ids.size, 2))
        dv[:, 2] = self.rng.uniform(z_lo, z_hi, size=(env_ids.size,))

        dw = np.zeros((env_ids.size, 3), dtype=np.float32)
        dw[:, 2] = self.rng.uniform(yaw_lo, yaw_hi, size=(env_ids.size,))

        if backend is not None:
            backend.add_root_velocity_impulse(env_ids, dv, dw)
        return env_ids, dv, dw


if __name__ == "__main__":
    cfg = DomainRandConfig()
    print(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
