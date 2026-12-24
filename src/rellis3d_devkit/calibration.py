"""Confirmed 2026-12-22 RELLIS-3D multi-sensor calibration, projections, and depth warping."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from rellis3d_devkit.geometry import (
    invert_se3,
    make_se3,
    project_points_pinhole,
    transform_points,
    undistort_pixels_plumb_bob,
)
from rellis3d_devkit.registry import REGISTRY_DIR, get_sequence


def _ro(arr: np.ndarray) -> np.ndarray:
    a = np.array(arr, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class CameraIntrinsics:
    name: str
    width: int
    height: int
    K: np.ndarray
    dist: np.ndarray
    distortion_model: str = "plumb_bob"

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])


@dataclass(frozen=True)
class StereoCalibration:
    width: int
    height: int
    M1: np.ndarray
    D1: np.ndarray
    M2: np.ndarray
    D2: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    focal_px: float
    baseline_m: float
    fB_px_m: float
    static_affine_scale: float
    static_affine_bias_px: float

    @property
    def rect_left_intrinsics(self) -> CameraIntrinsics:
        return CameraIntrinsics(
            name="nerian_left_rect",
            width=self.width,
            height=self.height,
            K=_ro(self.P1[:3, :3]),
            dist=_ro(np.zeros(5, dtype=np.float64)),
            distortion_model="plumb_bob",
        )

    def disparity_to_depth(
        self,
        disp: np.ndarray,
        *,
        apply_static_affine: bool = False,
        min_disp: float = 0.5,
        min_depth: float = 0.5,
        max_depth: float = 65.5,
    ) -> np.ndarray:
        """Convert disparity (px) to metric depth (m); out-of-range depths become 0.0 (invalid)."""
        d = np.asarray(disp, dtype=np.float32)
        valid = np.isfinite(d) & (d >= float(min_disp))
        if apply_static_affine:
            d_use = np.zeros_like(d)
            d_use[valid] = np.maximum(
                self.static_affine_scale * d[valid] + self.static_affine_bias_px, 0.25
            )
        else:
            d_use = d
        out = np.zeros_like(d, dtype=np.float32)
        ok = valid & (d_use > 0.0)
        if np.any(ok):
            z = self.fB_px_m / d_use[ok]
            in_bounds = np.isfinite(z) & (z >= float(min_depth)) & (z <= float(max_depth))
            z_clean = np.where(in_bounds, z, 0.0).astype(np.float32)
            out[ok] = z_clean
        return out


class Calibration:
    """Multi-sensor SE(3) calibration graph and camera/stereo models for RELLIS-3D."""

    def __init__(self, data: dict[str, Any], *, sequence: str | None = None) -> None:
        self.version: str = str(data.get("version", "2026-12-22"))
        self.anchor: str = str(data.get("anchor", "os1_lidar"))
        seq_canonical: str | None = get_sequence(sequence).name if sequence is not None else None
        self.sequence: str | None = seq_canonical
        self.notes: str = str(data.get("notes", ""))

        raw_tfs: dict[str, np.ndarray] = {
            name: np.asarray(mat, dtype=np.float64).reshape(4, 4).copy()
            for name, mat in data["transforms_T_anchor_sensor"].items()
        }

        # Apply known ~3.22 deg VN-300 yaw offset for 2020-02-13 sequences (00000/00001/00003)
        imu_meta = data.get("imu_time_offsets_ms", {})
        self.imu_time_offsets_ms: dict[str, float] = {
            k: float(v) for k, v in imu_meta.items() if isinstance(v, (int, float))
        }
        diag_path = REGISTRY_DIR / "timing_diagnostics.yaml"
        custom_diag = data.get("timing_diagnostics") or imu_meta.get("per_sequence_timing_diagnostics_ms")
        if isinstance(custom_diag, dict) and custom_diag:
            diag_raw = custom_diag if "sequences" in custom_diag else {"sequences": custom_diag}
        elif diag_path.is_file():
            diag_raw = yaml.safe_load(diag_path.read_text(encoding="utf-8"))
        else:
            diag_raw = {}
        raw_seqs = diag_raw.get("sequences") if isinstance(diag_raw, dict) else None
        diag_seqs = raw_seqs if isinstance(raw_seqs, dict) else {}
        raw_grid = diag_raw.get("grid_step_ms", 5.0) if isinstance(diag_raw, dict) else 5.0
        grid_step_val = (
            float(raw_grid)
            if isinstance(raw_grid, (int, float)) and not isinstance(raw_grid, bool)
            else 5.0
        )
        self.timing_diagnostics_meta: dict[str, Any] = (
            {
                "timestamp_reference": str(diag_raw.get("timestamp_reference") or ""),
                "sign_convention": str(diag_raw.get("sign_convention") or ""),
                "grid_step_ms": grid_step_val,
            }
            if isinstance(diag_raw, dict) and diag_raw
            else {}
        )
        self.all_sequence_timing_diagnostics_ms: dict[str, dict[str, float]] = {
            str(sk): {
                str(mk): float(mv)
                for mk, mv in sv.items()
                if isinstance(mv, (int, float)) and not isinstance(mv, bool)
            }
            for sk, sv in diag_seqs.items()
            if isinstance(sv, dict)
        }
        self.sequence_timing_diagnostics_ms: dict[str, float] | None = (
            dict(self.all_sequence_timing_diagnostics_ms[seq_canonical])
            if seq_canonical is not None and seq_canonical in self.all_sequence_timing_diagnostics_ms
            else None
        )
        if seq_canonical is not None and "vectornav_imu" in raw_tfs:
            day_group = get_sequence(seq_canonical).imu_day_group
            yaw_map = imu_meta.get("vn300_day_yaw_shift_deg", {})
            yaw_deg = float(yaw_map.get(day_group, 0.0))
            if abs(yaw_deg) > 1e-6:
                R_yaw = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
                T_vn = raw_tfs["vectornav_imu"].copy()
                T_vn[:3, :3] = T_vn[:3, :3] @ R_yaw
                raw_tfs["vectornav_imu"] = T_vn

        self._T_anchor_sensor: dict[str, np.ndarray] = {k: _ro(v) for k, v in raw_tfs.items()}

        c_pyl = data["cameras"]["pylon_camera"]
        self.basler = CameraIntrinsics(
            name="pylon_camera",
            width=int(c_pyl["width"]),
            height=int(c_pyl["height"]),
            K=_ro(np.asarray(c_pyl["K"], dtype=np.float64).reshape(3, 3)),
            dist=_ro(np.asarray(c_pyl["dist"], dtype=np.float64).ravel()),
            distortion_model=str(c_pyl.get("distortion_model", "plumb_bob")),
        )

        st = data["stereo"]
        aff = st.get("static_rig_disparity_affine", {})
        self.stereo = StereoCalibration(
            width=int(st["width"]),
            height=int(st["height"]),
            M1=_ro(np.asarray(st["M1"], dtype=np.float64).reshape(3, 3)),
            D1=_ro(np.asarray(st["D1"], dtype=np.float64).ravel()),
            M2=_ro(np.asarray(st["M2"], dtype=np.float64).reshape(3, 3)),
            D2=_ro(np.asarray(st["D2"], dtype=np.float64).ravel()),
            R1=_ro(np.asarray(st["R1"], dtype=np.float64).reshape(3, 3)),
            R2=_ro(np.asarray(st["R2"], dtype=np.float64).reshape(3, 3)),
            P1=_ro(np.asarray(st["P1"], dtype=np.float64).reshape(3, 4)),
            P2=_ro(np.asarray(st["P2"], dtype=np.float64).reshape(3, 4)),
            R=_ro(np.asarray(st["R"], dtype=np.float64).reshape(3, 3)),
            T=_ro(np.asarray(st["T"], dtype=np.float64).reshape(3)),
            focal_px=float(st["focal_px"]),
            baseline_m=float(st["baseline_m"]),
            fB_px_m=float(st["fB_px_m"]),
            static_affine_scale=float(aff.get("scale", 1.0)),
            static_affine_bias_px=float(aff.get("bias_px", 0.0)),
        )

        gps = data.get("gps", {})
        self.gps_lever_arm_os1_m = _ro(
            np.asarray(gps.get("lever_arm_in_os1_xyz_m", [0.4075, -0.0554, -0.0801]), dtype=np.float64)
        )

    @classmethod
    @lru_cache(maxsize=8)
    def load(cls, path: str | Path | None = None, *, sequence: str | None = None) -> Calibration:
        p = Path(path) if path is not None else (REGISTRY_DIR / "calib_20261222.yaml")
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        return cls(data, sequence=sequence)

    @classmethod
    def for_sequence(cls, sequence: str) -> Calibration:
        meta = get_sequence(sequence)
        return cls.load(sequence=meta.name)

    @property
    def frames(self) -> list[str]:
        return sorted(self._T_anchor_sensor.keys()) + ["nerian_left_rect"]

    def get_transform(self, target_frame: str, source_frame: str) -> np.ndarray:
        """Return a fresh writable 4x4 SE(3) matrix ``T_target_source``."""
        T_a_tgt = self._resolve_T_anchor(target_frame)
        T_a_src = self._resolve_T_anchor(source_frame)
        return (invert_se3(T_a_tgt) @ T_a_src).copy()

    def _resolve_T_anchor(self, frame: str) -> np.ndarray:
        if frame in self._T_anchor_sensor:
            return self._T_anchor_sensor[frame]
        if frame == "nerian_left_rect":
            T_left_rect = make_se3(self.stereo.R1.T, np.zeros(3))
            return self._T_anchor_sensor["nerian_left"] @ T_left_rect
        raise KeyError(f"Unknown calibration frame '{frame}'. Available: {self.frames}")

    def project_points_to_basler(
        self,
        points: np.ndarray,
        *,
        source_frame: str = "os1_lidar",
        min_depth: float = 0.5,
        margin: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D points from ``source_frame`` into Basler RGB (1920x1200)."""
        T = self.get_transform("pylon_camera", source_frame)
        return project_points_pinhole(
            points,
            T,
            self.basler.K,
            self.basler.dist,
            width=self.basler.width,
            height=self.basler.height,
            min_depth=min_depth,
            margin=margin,
        )

    def project_points_to_nerian_rect(
        self,
        points: np.ndarray,
        *,
        source_frame: str = "os1_lidar",
        min_depth: float = 0.5,
        margin: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D points from ``source_frame`` into rectified Nerian Left (800x592)."""
        T = self.get_transform("nerian_left_rect", source_frame)
        cam = self.stereo.rect_left_intrinsics
        return project_points_pinhole(
            points,
            T,
            cam.K,
            None,
            width=cam.width,
            height=cam.height,
            min_depth=min_depth,
            margin=margin,
        )

    def backproject_basler_depth(
        self,
        depth_m: np.ndarray,
        *,
        target_frame: str = "pylon_camera",
        min_depth: float = 0.5,
        max_depth: float = 65.5,
        stride: int = 1,
        undistort: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Back-project Basler 1920x1200 depth map into 3D points in ``target_frame``.

        Inverts the 5-parameter Basler ``plumb_bob`` distortion model by default so
        forward-backward projection round-trips to sub-millipixel accuracy even at corners.
        Returns ``(pts_xyz (N, 3), u (N,), v (N,))``.
        """
        if int(stride) < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        s = int(stride)
        d = np.asarray(depth_m, dtype=np.float32)[::s, ::s]
        h_s, w_s = d.shape
        vv, uu = np.mgrid[0:h_s, 0:w_s]
        uu = (uu * s).astype(np.float64)
        vv = (vv * s).astype(np.float64)
        valid = np.isfinite(d) & (d >= float(min_depth)) & (d <= float(max_depth))
        z = d[valid].astype(np.float64)
        u_v, v_v = uu[valid], vv[valid]
        if z.size == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

        dist = self.basler.dist if undistort else None
        xn, yn = undistort_pixels_plumb_bob(u_v, v_v, self.basler.K, dist)
        pts_cam = np.column_stack([xn * z, yn * z, z])
        if target_frame != "pylon_camera":
            T = self.get_transform(target_frame, "pylon_camera")
            pts_cam = transform_points(T, pts_cam)
        return pts_cam, u_v.astype(np.int32), v_v.astype(np.int32)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "anchor": self.anchor,
            "sequence": self.sequence,
            "frames": self.frames,
            "basler": {
                "resolution": [self.basler.width, self.basler.height],
                "fx": round(self.basler.fx, 3),
                "fy": round(self.basler.fy, 3),
                "cx": round(self.basler.cx, 3),
                "cy": round(self.basler.cy, 3),
                "dist": [round(float(v), 6) for v in self.basler.dist],
            },
            "stereo": {
                "resolution": [self.stereo.width, self.stereo.height],
                "focal_px": round(self.stereo.focal_px, 3),
                "baseline_m": round(self.stereo.baseline_m, 5),
                "fB_px_m": round(self.stereo.fB_px_m, 3),
                "static_affine": {
                    "scale": self.stereo.static_affine_scale,
                    "bias_px": self.stereo.static_affine_bias_px,
                },
            },
            "T_os1_vel_xyz_m": self._T_anchor_sensor["velodyne"][:3, 3].round(4).tolist(),
            "T_os1_pylon_xyz_m": self._T_anchor_sensor["pylon_camera"][:3, 3].round(4).tolist(),
            "T_os1_nerian_left_xyz_m": self._T_anchor_sensor["nerian_left"][:3, 3].round(4).tolist(),
            "gps_lever_arm_os1_xyz_m": self.gps_lever_arm_os1_m.round(4).tolist(),
            "imu_time_offsets_ms": dict(self.imu_time_offsets_ms),
            "sequence_timing_diagnostics_ms": (
                dict(self.sequence_timing_diagnostics_ms)
                if self.sequence_timing_diagnostics_ms is not None
                else None
            ),
            "timing_diagnostics_meta": dict(self.timing_diagnostics_meta),
        }
