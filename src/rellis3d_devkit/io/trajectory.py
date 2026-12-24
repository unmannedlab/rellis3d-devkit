"""6-DOF Trajectory loader, exporter (KITTI poses.txt & TUM), and SE(3) interpolation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from rellis3d_devkit.geometry import make_se3, quat_t_from_se3, se3_from_quat_t


@dataclass
class Trajectory:
    """Timestamped sequence of 4x4 SE(3) poses T_world_sensor."""

    timestamps: np.ndarray  # (N,) float64 seconds
    poses: np.ndarray  # (N, 4, 4) float64
    timestamps_synthetic: bool = False

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64).ravel()
        self.poses = np.asarray(self.poses, dtype=np.float64)
        if self.poses.ndim != 3 or self.poses.shape[1:] != (4, 4):
            raise ValueError(f"Expected (N, 4, 4) poses, got {self.poses.shape}")
        if self.timestamps.size != self.poses.shape[0]:
            raise ValueError("timestamps and poses length mismatch.")
        if not np.all(np.isfinite(self.timestamps)) or not np.all(np.isfinite(self.poses)):
            raise ValueError("Trajectory contains non-finite timestamps or pose values.")
        if self.timestamps.size > 1 and np.any(np.diff(self.timestamps) < 0):
            order = np.argsort(self.timestamps, kind="stable")
            self.timestamps = self.timestamps[order]
            self.poses = self.poses[order]

    def __len__(self) -> int:
        return int(self.poses.shape[0])

    @property
    def positions(self) -> np.ndarray:
        return self.poses[:, :3, 3]

    @property
    def rotations(self) -> np.ndarray:
        return self.poses[:, :3, :3]

    @property
    def t_min(self) -> float:
        return float(self.timestamps[0]) if len(self) > 0 else 0.0

    @property
    def t_max(self) -> float:
        return float(self.timestamps[-1]) if len(self) > 0 else 0.0

    def has_strictly_increasing_timestamps(self) -> bool:
        return self.timestamps.size <= 1 or bool(np.all(np.diff(self.timestamps) > 0.0))

    def total_length_m(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(self.positions, axis=0), axis=1)))

    @classmethod
    def from_kitti(
        cls,
        path: str | Path,
        *,
        timestamps: np.ndarray | None = None,
        times_path: str | Path | None = None,
        hz: float = 10.0,
    ) -> Trajectory:
        rows = np.loadtxt(str(path), dtype=np.float64)
        if rows.ndim == 1:
            rows = rows[None, :]
        if rows.shape[1] != 12:
            raise ValueError(f"Expected 12 columns in KITTI poses file {path}, got {rows.shape[1]}")
        n = rows.shape[0]
        poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], n, axis=0)
        poses[:, :3, :4] = rows.reshape(n, 3, 4)

        synthetic = False
        if timestamps is not None:
            ts = np.asarray(timestamps, dtype=np.float64).ravel()
        elif times_path is not None:
            if not Path(times_path).is_file():
                raise FileNotFoundError(f"Timestamps file not found: {times_path}")
            ts = np.loadtxt(str(times_path), dtype=np.float64).ravel()
        else:
            ts = np.arange(n, dtype=np.float64) / float(hz)
            synthetic = True
        if ts.size != n:
            raise ValueError(f"Timestamps count ({ts.size}) != poses count ({n}).")
        return cls(timestamps=ts, poses=poses, timestamps_synthetic=synthetic)

    @classmethod
    def from_tum(cls, path: str | Path, *, strict: bool = True) -> Trajectory:
        ts_list: list[float] = []
        pose_list: list[np.ndarray] = []
        synthetic = False
        with Path(path).open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                s = line.strip()
                if not s:
                    continue
                if s.startswith("#"):
                    if "timestamps_synthetic: true" in s.lower():
                        synthetic = True
                    continue
                parts = s.split()
                if len(parts) < 8:
                    if strict:
                        raise ValueError(f"Malformed TUM line {lineno} in {path}: {s!r}")
                    continue
                vals = [float(x) for x in parts[:8]]
                if not np.all(np.isfinite(vals)):
                    if strict:
                        raise ValueError(f"Non-finite values at line {lineno} in {path}")
                    continue
                ts_list.append(vals[0])
                pose_list.append(se3_from_quat_t(vals[4:8], vals[1:4]))
        if not ts_list:
            raise ValueError(f"No valid poses found in TUM file: {path}")
        ts_arr = np.asarray(ts_list, dtype=np.float64)
        if strict and ts_arr.size > 1 and np.any(np.diff(ts_arr) <= 0.0):
            raise ValueError(f"TUM trajectory {path} must have strictly increasing timestamps in strict mode.")
        return cls(timestamps=ts_arr, poses=np.stack(pose_list, axis=0), timestamps_synthetic=synthetic)

    def to_tum(self, path: str | Path, *, header: str | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            if header:
                for line in header.splitlines():
                    fh.write(f"# {line}\n")
            if self.timestamps_synthetic:
                fh.write("# timestamps_synthetic: true (index-based fallback; supply times.txt for real sensor timestamps)\n")
            fh.write("# timestamp tx ty tz qx qy qz qw\n")
            for ts, T in zip(self.timestamps, self.poses):
                q, t = quat_t_from_se3(T)
                fh.write(
                    f"{ts:.9f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n"
                )
        return out

    def to_kitti(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mat = self.poses[:, :3, :4].reshape(-1, 12)
        np.savetxt(str(out), mat, fmt="%.8f")
        return out

    def interpolate(
        self, query_timestamps: np.ndarray, *, strict_bounds: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate rotations (SLERP) and translations (linear) at ``query_timestamps``."""
        qt = np.asarray(query_timestamps, dtype=np.float64).ravel()
        if strict_bounds and (np.any(qt < self.t_min) or np.any(qt > self.t_max)):
            raise ValueError(
                f"Query timestamps [{qt.min():.3f}, {qt.max():.3f}] exceed trajectory "
                f"bounds [{self.t_min:.3f}, {self.t_max:.3f}]."
            )
        qt_c = np.clip(qt, self.t_min, self.t_max)
        _, uniq_idx = np.unique(self.timestamps, return_index=True)
        ts_u = self.timestamps[uniq_idx]
        pos_u = self.positions[uniq_idx]
        rot_u = Rotation.from_matrix(self.rotations[uniq_idx])
        if ts_u.size == 1:
            return (
                np.repeat(self.rotations[0:1], qt_c.size, axis=0),
                np.repeat(self.positions[0:1], qt_c.size, axis=0),
            )
        slerp = Slerp(ts_u, rot_u)
        R_q = slerp(qt_c).as_matrix()
        t_q = np.column_stack([np.interp(qt_c, ts_u, pos_u[:, i]) for i in range(3)])
        return R_q, t_q

    def at(self, timestamp: float) -> np.ndarray:
        R, t = self.interpolate(np.array([timestamp]))
        return make_se3(R[0], t[0])
