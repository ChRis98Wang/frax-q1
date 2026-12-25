"""Export Primebot Q1 v3 motions from frax-q1 to MimicNow 50 Hz format.

Converts frax-q1 sealed/raw motions (30 Hz, 29-dim qpos: [xyz, wxyz, 22 joints])
into MimicNow's contiguous float32 ``states.npy`` (50 Hz, 62-dim per frame) and
``library.json`` index, with optional exact sagittal-plane mirroring (``_M``).

State layout per frame (62 floats, float32, 50 Hz / dt = 0.02 s):
    [0:3]   pelvis position (m, world Z-up)
    [3:12]  pelvis rotation matrix (3x3 column-vector convention, row-major)
    [12:15] pelvis linear velocity (m/s, world frame)
    [15:18] pelvis angular velocity (rad/s, world frame, left-multiplied so3_log)
    [18:40] joint positions q (22 rad, q1_frax.model.JOINT_NAMES order)
    [40:62] joint velocities qd (22 rad/s, central difference)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

try:
    from q1_frax.model import JOINT_NAMES as Q1_JOINT_NAMES
    from q1_frax.motion_io import load_motion as frax_load_motion
except ImportError:  # Standalone fallback when run outside editable install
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
    frax_load_motion = None

CONTROL_FPS: int = 50
CONTROL_DT: float = 1.0 / CONTROL_FPS
NUM_JOINTS: int = len(Q1_JOINT_NAMES)  # 22
STATE_WIDTH: int = 18 + 2 * NUM_JOINTS  # 62


# ---------------------------------------------------------------------------
# SO(3) / Quaternion math matching mimicnow/rotations.py (wxyz, column-vector)
# ---------------------------------------------------------------------------


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, eps)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Shortest-arc SLERP for wxyz quaternions matching mimicnow/rotations.py."""
    q0 = _normalize(np.asarray(q0, dtype=np.float64))
    q1 = _normalize(np.asarray(q1, dtype=np.float64))
    t = np.asarray(t, dtype=np.float64)[..., None]

    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    small = sin_theta < 1e-6

    w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, sin_theta))
    w1 = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, sin_theta))
    return _normalize(w0 * q0 + w1 * q1)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion(s) to (..., 3, 3) column-vector rotation matrices."""
    q = _normalize(np.asarray(q, dtype=np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    mat = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    mat[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    mat[..., 0, 1] = 2.0 * (xy - wz)
    mat[..., 0, 2] = 2.0 * (xz + wy)
    mat[..., 1, 0] = 2.0 * (xy + wz)
    mat[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    mat[..., 1, 2] = 2.0 * (yz - wx)
    mat[..., 2, 0] = 2.0 * (xz - wy)
    mat[..., 2, 1] = 2.0 * (yz + wx)
    mat[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return mat


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Shepperd branch conversion from (..., 3, 3) rotation matrix to wxyz quat (w >= 0)."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape[:-2]
    Rm = R.reshape(-1, 3, 3)
    n = Rm.shape[0]
    q = np.empty((n, 4), dtype=np.float64)

    r00, r01, r02 = Rm[:, 0, 0], Rm[:, 0, 1], Rm[:, 0, 2]
    r10, r11, r12 = Rm[:, 1, 0], Rm[:, 1, 1], Rm[:, 1, 2]
    r20, r21, r22 = Rm[:, 2, 0], Rm[:, 2, 1], Rm[:, 2, 2]
    trace = r00 + r11 + r22

    # Branch 0: trace > 0
    m0 = trace > 0.0
    s0 = 2.0 * np.sqrt(np.maximum(trace[m0] + 1.0, 1e-10))
    q[m0, 0] = 0.25 * s0
    q[m0, 1] = (r21[m0] - r12[m0]) / s0
    q[m0, 2] = (r02[m0] - r20[m0]) / s0
    q[m0, 3] = (r10[m0] - r01[m0]) / s0

    # Branch 1: r00 largest diagonal
    m1 = (~m0) & (r00 >= r11) & (r00 >= r22)
    s1 = 2.0 * np.sqrt(np.maximum(1.0 + r00[m1] - r11[m1] - r22[m1], 1e-10))
    q[m1, 0] = (r21[m1] - r12[m1]) / s1
    q[m1, 1] = 0.25 * s1
    q[m1, 2] = (r01[m1] + r10[m1]) / s1
    q[m1, 3] = (r02[m1] + r20[m1]) / s1

    # Branch 2: r11 largest diagonal
    m2 = (~m0) & (~m1) & (r11 >= r22)
    s2 = 2.0 * np.sqrt(np.maximum(1.0 + r11[m2] - r00[m2] - r22[m2], 1e-10))
    q[m2, 0] = (r02[m2] - r20[m2]) / s2
    q[m2, 1] = (r01[m2] + r10[m2]) / s2
    q[m2, 2] = 0.25 * s2
    q[m2, 3] = (r12[m2] + r21[m2]) / s2

    # Branch 3: r22 largest diagonal
    m3 = (~m0) & (~m1) & (~m2)
    s3 = 2.0 * np.sqrt(np.maximum(1.0 + r22[m3] - r00[m3] - r11[m3], 1e-10))
    q[m3, 0] = (r10[m3] - r01[m3]) / s3
    q[m3, 1] = (r02[m3] + r20[m3]) / s3
    q[m3, 2] = (r12[m3] + r21[m3]) / s3
    q[m3, 3] = 0.25 * s3

    q = _normalize(q)
    q = np.where(q[:, :1] < 0.0, -q, q)
    return q.reshape(shape + (4,))


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> R^3 rotation vector matching mimicnow/rotations.py."""
    q = mat_to_quat(R)
    w = q[..., 0:1]
    v = q[..., 1:4]
    neg = w < 0.0
    w = np.where(neg, -w, w)
    v = np.where(neg, -v, v)

    sin_half = np.linalg.norm(v, axis=-1, keepdims=True)
    half = np.arctan2(sin_half, w)
    small = sin_half < 1e-6
    scale = np.where(
        small,
        2.0 / np.maximum(w, 1e-6),
        2.0 * half / (sin_half + 1e-12),
    )
    return v * scale


# ---------------------------------------------------------------------------
# Exact sagittal-plane mirroring for Primebot Q1 v3 (22-DoF)
# ---------------------------------------------------------------------------


def build_q1_joint_mirror(
    joint_names: Sequence[str] = Q1_JOINT_NAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Build permutation indices and sign vector for y -> -y sagittal reflection.

    Rules for Primebot Q1 v3 (22-DoF):
    - left_* <-> right_* swap
    - waist_roll_joint and waist_yaw_joint stay in place and negate
    - Any joint containing '_roll_' or '_yaw_' negates; pitch/knee/elbow keep sign
    """
    name_to_idx = {name: i for i, name in enumerate(joint_names)}
    perm = np.empty(len(joint_names), dtype=np.int64)
    sign = np.ones(len(joint_names), dtype=np.float64)

    for i, name in enumerate(joint_names):
        if name.startswith("left_"):
            partner = "right_" + name[len("left_") :]
        elif name.startswith("right_"):
            partner = "left_" + name[len("right_") :]
        else:
            partner = name
        if partner not in name_to_idx:
            raise ValueError(f"Mirror partner '{partner}' not found for joint '{name}'")
        perm[i] = name_to_idx[partner]
        if "_roll_" in name or "_yaw_" in name:
            sign[i] = -1.0
    return perm, sign


def mirror_states_q1(
    states: np.ndarray,
    joint_names: Sequence[str] = Q1_JOINT_NAMES,
) -> np.ndarray:
    """Apply exact sagittal-plane reflection (y -> -y) to (T, 62) MimicNow states."""
    if states.ndim != 2 or states.shape[1] != STATE_WIDTH:
        raise ValueError(f"Expected states shape (T, {STATE_WIDTH}), got {states.shape}")
    perm, sign = build_q1_joint_mirror(joint_names)
    M = np.diag([1.0, -1.0, 1.0])
    vec_sign = np.array([1.0, -1.0, 1.0], dtype=np.float64)
    axial_sign = np.array([-1.0, 1.0, -1.0], dtype=np.float64)

    s = states.astype(np.float64, copy=True)
    pos = s[:, 0:3] * vec_sign
    R = s[:, 3:12].reshape(-1, 3, 3)
    R_m = (M @ R @ M).reshape(-1, 9)
    vel = s[:, 12:15] * vec_sign
    ang_vel = s[:, 15:18] * axial_sign
    q = s[:, 18 : 18 + NUM_JOINTS][:, perm] * sign
    qd = s[:, 18 + NUM_JOINTS :][:, perm] * sign

    return np.concatenate([pos, R_m, vel, ang_vel, q, qd], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Resampling and velocity differentiation
# ---------------------------------------------------------------------------


def _central_diff(arr: np.ndarray, dt: float) -> np.ndarray:
    """Central finite difference with one-sided endpoints, matching prepare_bones_seed.py."""
    n = arr.shape[0]
    out = np.zeros_like(arr, dtype=np.float64)
    if n < 2:
        return out
    out[0] = (arr[1] - arr[0]) / dt
    out[-1] = (arr[-1] - arr[-2]) / dt
    if n > 2:
        out[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * dt)
    return out


def resample_qpos_to_mimicnow(
    qpos: np.ndarray,
    source_fps: float,
    target_fps: int = CONTROL_FPS,
) -> np.ndarray:
    """Convert (T_src, 29) wxyz qpos at source_fps into (T_tgt, 62) float32 MimicNow states."""
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != 7 + NUM_JOINTS:
        raise ValueError(f"Expected qpos shape (T, {7 + NUM_JOINTS}), got {qpos.shape}")
    n_src = qpos.shape[0]
    if n_src < 2:
        raise ValueError(f"Motion clip must have at least 2 frames, got {n_src}")

    dt_tgt = 1.0 / float(target_fps)
    duration = (n_src - 1) / float(source_fps)
    n_tgt = int(np.floor(duration * target_fps)) + 1
    src_idx = np.minimum(np.arange(n_tgt, dtype=np.float64) * (float(source_fps) / float(target_fps)), n_src - 1.0)
    i0 = np.floor(src_idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_src - 1)
    alpha = src_idx - i0

    pos0, pos1 = qpos[i0, 0:3], qpos[i1, 0:3]
    pos = (1.0 - alpha[:, None]) * pos0 + alpha[:, None] * pos1

    quat = quat_slerp(qpos[i0, 3:7], qpos[i1, 3:7], alpha)
    R = quat_to_mat(quat)  # (T_tgt, 3, 3)

    q0, q1 = qpos[i0, 7:], qpos[i1, 7:]
    q = (1.0 - alpha[:, None]) * q0 + alpha[:, None] * q1

    lin_vel = _central_diff(pos, dt_tgt)
    qd = _central_diff(q, dt_tgt)

    ang_vel = np.zeros((n_tgt, 3), dtype=np.float64)
    if n_tgt >= 2:
        ang_vel[0] = so3_log(R[1] @ R[0].T) / dt_tgt
        ang_vel[-1] = so3_log(R[-1] @ R[-2].T) / dt_tgt
    if n_tgt > 2:
        dR = np.einsum("tij,tkj->tik", R[2:], R[:-2])  # R[t+1] @ R[t-1].T
        ang_vel[1:-1] = so3_log(dR) / (2.0 * dt_tgt)

    states = np.concatenate(
        [pos, R.reshape(n_tgt, 9), lin_vel, ang_vel, q, qd],
        axis=-1,
    )
    if not np.all(np.isfinite(states)):
        raise ValueError("Non-finite values encountered while resampling motion.")
    return states.astype(np.float32)


# ---------------------------------------------------------------------------
# Input discovery (frax-q1 manifest / sealed split / NPZ / CSV)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceClip:
    name: str
    filename: str
    path: Path
    source_fps: float
    qpos: np.ndarray  # (T, 29), float64, wxyz
    sha256: str


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_qpos_fallback(path: Path, default_fps: float = 30.0) -> tuple[np.ndarray, float]:
    """Load raw NPZ (wxyz) or CSV (xyzw -> wxyz) when q1_frax is not installed."""
    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=False)
        qpos = np.asarray(data["q"], dtype=np.float64)
        fps = float(data["fps"]) if "fps" in data else default_fps
        return qpos, fps
    if path.suffix.lower() == ".csv":
        raw = np.loadtxt(path, delimiter=",", dtype=np.float64)
        if raw.ndim == 1:
            raw = raw[None, :]
        # frax-q1 CSV stores root quat in XYZW at cols [3:7] -> convert to WXYZ
        qpos = np.column_stack([raw[:, :3], raw[:, 6], raw[:, 3:6], raw[:, 7:]])
        return qpos, default_fps
    raise ValueError(f"Unsupported motion file extension: {path}")


def discover_source_clips(
    input_path: Path,
    *,
    split: str = "all",
    default_fps: float = 30.0,
) -> list[SourceClip]:
    """Discover and load frax-q1 motions from a manifest, split dir, or npz/csv dir."""
    input_path = input_path.resolve()
    clips: list[SourceClip] = []

    manifest_path: Path | None = None
    if input_path.is_file() and input_path.name == "manifest.json":
        manifest_path = input_path
    elif input_path.is_dir():
        if split in ("walk_train", "walk_eval") and (input_path / split / "manifest.json").exists():
            manifest_path = input_path / split / "manifest.json"
        elif (input_path / "manifest.json").exists():
            manifest_path = input_path / "manifest.json"

    if manifest_path is not None:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        base_dir = manifest_path.parent
        fps = float(meta.get("fps", default_fps))
        entries = meta.get("clips", [])
        for entry in entries:
            if "file" in entry:
                # Sealed split manifest (walk_train / walk_eval)
                file_rel = entry["file"]
                clip_path = base_dir / file_rel
                name = Path(file_rel).stem
            else:
                # Top-level dataset manifest.json
                if split in ("train", "eval") and entry.get("split") != split:
                    continue
                files_map = entry.get("files", {})
                if "npz" in files_map:
                    file_rel = files_map["npz"]["file"]
                elif "csv" in files_map:
                    file_rel = files_map["csv"]["file"]
                else:
                    file_rel = f"npz/{entry['name']}.npz"
                clip_path = base_dir / file_rel
                name = entry["name"]

            if not clip_path.exists():
                raise FileNotFoundError(f"Motion file referenced in manifest not found: {clip_path}")

            if frax_load_motion is not None:
                m = frax_load_motion(clip_path)
                qpos, clip_fps, digest = np.asarray(m.qpos, dtype=np.float64), float(m.fps), m.sha256
            else:
                qpos, clip_fps = _load_qpos_fallback(clip_path, default_fps=fps)
                digest = _file_sha256(clip_path)

            rel_str = str(clip_path.relative_to(base_dir))
            clips.append(SourceClip(name=name, filename=rel_str, path=clip_path, source_fps=clip_fps, qpos=qpos, sha256=digest))
        return clips

    # Directory of .npz / .csv files without manifest
    if input_path.is_dir():
        candidates = sorted(
            [p for p in input_path.rglob("*") if p.suffix.lower() in (".npz", ".csv") and p.parent.name != "quality"]
        )
    elif input_path.is_file():
        candidates = [input_path]
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    for p in candidates:
        if frax_load_motion is not None:
            m = frax_load_motion(p)
            qpos, clip_fps, digest = np.asarray(m.qpos, dtype=np.float64), float(m.fps), m.sha256
        else:
            qpos, clip_fps = _load_qpos_fallback(p, default_fps=default_fps)
            digest = _file_sha256(p)
        rel_str = p.name if input_path.is_file() else str(p.relative_to(input_path))
        clips.append(SourceClip(name=p.stem, filename=rel_str, path=p, source_fps=clip_fps, qpos=qpos, sha256=digest))
    return clips


# ---------------------------------------------------------------------------
# Export pipeline
# ---------------------------------------------------------------------------


def export_dataset(
    clips: Sequence[SourceClip],
    output_dir: Path,
    *,
    dataset_name: str = "frax-q1/lafan1",
    revision: str = "q1_v3",
    target_fps: int = CONTROL_FPS,
    include_mirrors: bool = True,
    min_frames: int = 10,
) -> dict:
    """Export clips to MimicNow ``states.npy`` + ``library.json`` in output_dir."""
    if not clips:
        raise ValueError("No source clips found to export.")

    output_dir.mkdir(parents=True, exist_ok=True)
    all_arrays: list[np.ndarray] = []
    motions_meta: list[dict] = []
    raw_hasher = hashlib.sha256()
    cursor = 0

    for clip in clips:
        raw_hasher.update(f"{clip.filename}:{clip.sha256}\n".encode("utf-8"))
        states = resample_qpos_to_mimicnow(clip.qpos, clip.source_fps, target_fps=target_fps)
        if states.shape[0] < min_frames:
            continue

        n = int(states.shape[0])
        all_arrays.append(states)
        motions_meta.append(
            {
                "name": clip.name,
                "filename": clip.filename,
                "source_frames": int(clip.qpos.shape[0]),
                "resampled_frames": n,
                "start": cursor,
                "end_inclusive": cursor + n - 1,
                "sha256": clip.sha256,
            }
        )
        cursor += n

        if include_mirrors:
            mirrored = mirror_states_q1(states)
            m_name = f"{clip.name}_M"
            p = Path(clip.filename)
            m_filename = str(p.with_name(f"{p.stem}_M{p.suffix}"))
            all_arrays.append(mirrored)
            motions_meta.append(
                {
                    "name": m_name,
                    "filename": m_filename,
                    "source_frames": int(clip.qpos.shape[0]),
                    "resampled_frames": n,
                    "start": cursor,
                    "end_inclusive": cursor + n - 1,
                    "sha256": hashlib.sha256(mirrored.tobytes()).hexdigest(),
                }
            )
            cursor += n

    if not all_arrays:
        raise ValueError(f"All clips were shorter than min_frames={min_frames}.")

    packed = np.ascontiguousarray(np.concatenate(all_arrays, axis=0), dtype=np.float32)
    states_path = output_dir / "states.npy"
    np.save(states_path, packed)
    states_sha256 = _file_sha256(states_path)

    source_fps_values = {round(c.source_fps, 6) for c in clips}
    source_fps = clips[0].source_fps if len(source_fps_values) == 1 else float(clips[0].source_fps)

    library = {
        "dataset": dataset_name,
        "revision": revision,
        "robot": "primebot_q1_v3",
        "joint_names": list(Q1_JOINT_NAMES),
        "source_fps": float(source_fps),
        "control_fps": int(target_fps),
        "num_frames": int(packed.shape[0]),
        "motion_count": len(motions_meta),
        "state_width": int(packed.shape[1]),
        "dtype": "float32",
        "raw_archive_sha256": raw_hasher.hexdigest(),
        "states_sha256": states_sha256,
        "motions": motions_meta,
    }
    lib_path = output_dir / "library.json"
    lib_path.write_text(json.dumps(library, indent=2) + "\n", encoding="utf-8")
    return library


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export frax-q1 motions to MimicNow 50 Hz states.npy + library.json")
    p.add_argument("--input", type=Path, required=True, help="frax-q1 dataset dir, manifest.json, or npz/csv dir")
    p.add_argument("--output", type=Path, required=True, help="Output directory for states.npy and library.json")
    p.add_argument("--split", choices=["all", "train", "eval", "walk_train", "walk_eval"], default="all")
    p.add_argument("--dataset-name", default="frax-q1/lafan1")
    p.add_argument("--revision", default="q1_v3")
    p.add_argument("--target-fps", type=int, default=CONTROL_FPS)
    p.add_argument("--default-source-fps", type=float, default=30.0)
    p.add_argument("--min-frames", type=int, default=10)
    p.add_argument("--no-mirrors", action="store_true", help="Disable exact sagittal-plane _M mirrored clips")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    clips = discover_source_clips(args.input, split=args.split, default_fps=args.default_source_fps)
    lib = export_dataset(
        clips,
        args.output,
        dataset_name=args.dataset_name,
        revision=args.revision,
        target_fps=args.target_fps,
        include_mirrors=not args.no_mirrors,
        min_frames=args.min_frames,
    )
    print(
        f"Exported {lib['motion_count']} motions ({lib['num_frames']} frames, "
        f"state_width={lib['state_width']}, {lib['control_fps']} Hz) -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
