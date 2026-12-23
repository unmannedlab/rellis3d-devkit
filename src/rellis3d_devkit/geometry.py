"""Rigid SE(3) geometry and pure-NumPy pinhole + plumb-bob camera projection utilities."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def make_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) points array, got {pts.shape}")
    T = np.asarray(T, dtype=np.float64)
    return pts[:, :3] @ T[:3, :3].T + T[:3, 3][None, :]


def se3_from_quat_t(quat_xyzw: np.ndarray | list[float], t: np.ndarray | list[float]) -> np.ndarray:
    R = Rotation.from_quat(np.asarray(quat_xyzw, dtype=np.float64)).as_matrix()
    return make_se3(R, np.asarray(t, dtype=np.float64))


def quat_t_from_se3(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, dtype=np.float64)
    q = Rotation.from_matrix(T[:3, :3]).as_quat()  # xyzw
    return q, T[:3, 3].copy()


def project_points_pinhole(
    points_3d: np.ndarray,
    T_cam_src: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray | None = None,
    width: int = 1920,
    height: int = 1200,
    *,
    min_depth: float = 0.2,
    margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D points into a pinhole camera with optional 5-param plumb_bob distortion.

    Returns ``(uv (N, 2), z (N,), valid (N,) bool)``.
    """
    pts_cam = transform_points(T_cam_src, points_3d)
    z = pts_cam[:, 2]
    in_front = np.isfinite(z) & (z > float(min_depth))
    z_safe = np.where(in_front, z, 1.0)
    x = pts_cam[:, 0] / z_safe
    y = pts_cam[:, 1] / z_safe

    if dist is not None and np.any(np.asarray(dist) != 0.0):
        d = np.zeros(5, dtype=np.float64)
        d_in = np.asarray(dist, dtype=np.float64).ravel()
        d[: min(5, d_in.size)] = d_in[:5]
        k1, k2, p1, p2, k3 = d
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    else:
        xd, yd = x, y

    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    u = K[0, 0] * xd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    uv = np.column_stack([u, v])
    valid = (
        in_front
        & np.isfinite(u)
        & np.isfinite(v)
        & (u >= float(margin))
        & (u < float(width) - float(margin))
        & (v >= float(margin))
        & (v < float(height) - float(margin))
    )
    return uv, z, valid
