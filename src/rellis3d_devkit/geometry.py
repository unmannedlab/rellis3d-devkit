"""Rigid SE(3) geometry and pure-NumPy pinhole + plumb-bob camera projection & undistortion."""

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


def distort_normalized_plumb_bob(
    x: np.ndarray, y: np.ndarray, dist: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Apply 5-parameter Brown-Conrady (`plumb_bob`) distortion to normalized rays `(x, y)`."""
    if dist is None or not np.any(np.asarray(dist) != 0.0):
        return x, y
    d = np.zeros(5, dtype=np.float64)
    d_in = np.asarray(dist, dtype=np.float64).ravel()
    d[: min(5, d_in.size)] = d_in[:5]
    k1, k2, p1, p2, k3 = d
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def undistort_pixels_plumb_bob(
    u: np.ndarray,
    v: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray | None = None,
    *,
    max_iter: int = 12,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert 5-parameter Brown-Conrady (`plumb_bob`) distortion to normalized rays `(x, y)`.

    Uses Newton-Raphson inversion in pure NumPy (matches `cv2.undistortPoints` to < 1e-6 px).
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    xd = (np.asarray(u, dtype=np.float64) - K[0, 2]) / K[0, 0]
    yd = (np.asarray(v, dtype=np.float64) - K[1, 2]) / K[1, 1]
    if dist is None or not np.any(np.asarray(dist) != 0.0):
        return xd, yd

    d = np.zeros(5, dtype=np.float64)
    d_in = np.asarray(dist, dtype=np.float64).ravel()
    d[: min(5, d_in.size)] = d_in[:5]
    k1, k2, p1, p2, k3 = d

    x = xd.copy()
    y = yd.copy()
    for _ in range(max_iter):
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        drad_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4

        fx = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd
        fy = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd

        if float(np.max(np.abs(fx))) < tol and float(np.max(np.abs(fy))) < tol:
            break

        # Exact 2x2 Jacobian J = d(fx, fy) / d(x, y)
        j11 = rad + 2.0 * x * x * drad_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
        j12 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        j21 = j12
        j22 = rad + 2.0 * y * y * drad_dr2 + 6.0 * p1 * y + 2.0 * p2 * x
        det = j11 * j22 - j12 * j21
        det_safe = np.where(np.abs(det) > 1e-12, det, 1e-12)
        dx = (j22 * fx - j12 * fy) / det_safe
        dy = (-j21 * fx + j11 * fy) / det_safe
        x -= dx
        y -= dy

    return x, y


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
    xd, yd = distort_normalized_plumb_bob(x, y, dist)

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


def rear_comoving_cluster_mask(
    points_os1: np.ndarray,
    *,
    x_min: float = 2.25,
    abs_y_max: float = 1.2,
    abs_z_max: float = 0.65,
) -> np.ndarray:
    """Flag Ouster OS1-64 returns in the rear sensor-relative box for separate diagnostic reporting.

    On the RELLIS-3D Warthog rig, Ouster ``+X`` points rearward (behind the robot), where a
    co-moving rear cluster (labeled ``void`` under 3 m and ``person``/``void`` from 3-3.5 m in
    sequence ``00003``) persists in sensor coordinates. Returns a boolean mask without dropping
    any measured points so clearance/all-ray benchmarks remain unaltered.
    """
    pts = np.asarray(points_os1, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) Ouster points array, got {pts.shape}")
    return (
        (pts[:, 0] > float(x_min))
        & (np.abs(pts[:, 1]) < float(abs_y_max))
        & (np.abs(pts[:, 2]) < float(abs_z_max))
    )


def deskew_os1_scan(
    points_os1: np.ndarray,
    trajectory: object,
    scan_index: int,
    *,
    midpoint_row_offset: float = 0.0,
    scan_duration_s: float = 0.10,
    column_times_s: np.ndarray | None = None,
    output_frame: str = "world",
    preserve_zero_returns: bool = True,
    layout: str = "col_major",
) -> np.ndarray:
    """Apply per-column SE(3) scan motion compensation (SLERP + linear translation) to an Ouster OS1-64 scan.

    RELLIS-3D SemanticKITTI ``.bin`` Ouster OS1-64 clouds store ``131,072`` points in
    azimuth-major ``(n_cols, 64)`` order (``layout="col_major"``, where column ``0`` is at
    ``+X`` rear and column ``1024`` is at ``-X`` forward). For each azimuth column ``c``,
    looks up the sensor pose at fractional pose row:
        ``row(c) = scan_index + midpoint_row_offset + (t_c - 0.5 * scan_duration_s) / scan_duration_s``
    where ``t_c`` defaults to uniform azimuth sweep ``[0, scan_duration_s)`` across columns.

    Parameters
    ----------
    points_os1 : (N, >=3) array
        Ordered Ouster OS1-64 point cloud in sensor coordinates.
    trajectory : Trajectory
        6-DOF ``T_world_os1`` trajectory (e.g., ``seq.trajectory``).
    scan_index : int
        Nominal integer pose row index ``i`` corresponding to the scan.
    midpoint_row_offset : float, default 0.0
        Fractional row shift applied to the scan midpoint relative to ``scan_index``
        (e.g., ``0.0`` baseline or ``+0.75`` to test the ~84 ms camera-to-forward-LiDAR lag
        observed across RELLIS-3D sequences).
    scan_duration_s : float, default 0.10
        Total sweep duration in seconds (~99.93 ms for Ouster OS1-64 at 10 Hz).
    column_times_s : optional (n_cols,) array
        Recorded per-column timestamps relative to column 0 in seconds.
    output_frame : {"world", "scan_pose"}, default "world"
        If ``"world"``, returns deskewed points in world coordinates. If ``"scan_pose"``,
        transforms deskewed points back into the nominal pose frame ``T_world_os1[scan_index]``.
    preserve_zero_returns : bool, default True
        Keep missing Ouster returns encoded as ``(0, 0, 0)`` unchanged at ``(0, 0, 0)`` rather
        than transforming them into spurious near-origin points.
    layout : {"col_major", "row_major"}, default "col_major"
        Memory layout of the ordered ``64``-ring cloud: ``"col_major"`` for ``(n_cols, 64)``
        (RELLIS-3D ``.bin`` default) or ``"row_major"`` for ``(64, n_cols)``.
    """
    if output_frame not in ("world", "scan_pose"):
        raise ValueError("output_frame must be 'world' or 'scan_pose'.")
    if layout not in ("col_major", "row_major"):
        raise ValueError("layout must be 'col_major' or 'row_major'.")
    if float(scan_duration_s) <= 0.0:
        raise ValueError(f"scan_duration_s must be positive, got {scan_duration_s}.")
    pts = np.asarray(points_os1, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) Ouster points array, got {pts.shape}")
    n_pts = pts.shape[0]
    if n_pts % 64 != 0 or n_pts == 0:
        raise ValueError(
            f"deskew_os1_scan requires an ordered 64-ring Ouster cloud (N divisible by 64), got N={n_pts}."
        )
    n_cols = n_pts // 64
    if column_times_s is not None:
        t_col = np.asarray(column_times_s, dtype=np.float64).ravel()
        if t_col.size != n_cols:
            raise ValueError(f"column_times_s length {t_col.size} != n_cols {n_cols}.")
    else:
        t_col = np.linspace(0.0, float(scan_duration_s), n_cols, endpoint=False, dtype=np.float64)

    n_poses = len(trajectory)  # type: ignore[arg-type]
    if not (0 <= int(scan_index) < n_poses):
        raise IndexError(f"scan_index {scan_index} out of trajectory bounds [0, {n_poses}).")

    zero_mask = (pts[:, 0] == 0.0) & (pts[:, 1] == 0.0) & (pts[:, 2] == 0.0)

    # Map fractional row index onto trajectory timestamps linearly between adjacent pose rows
    row_f = float(scan_index) + float(midpoint_row_offset) + (t_col - 0.5 * float(scan_duration_s)) / float(scan_duration_s)
    row_grid = np.arange(n_poses, dtype=np.float64)
    ts_query = np.interp(row_f, row_grid, trajectory.timestamps)  # type: ignore[attr-defined]
    R_cols, t_cols = trajectory.interpolate(ts_query, strict_bounds=False)  # type: ignore[attr-defined]

    if layout == "col_major":
        # (n_cols, 64, 3): p_world[c, r] = R_cols[c] @ p_sensor[c, r] + t_cols[c]
        xyz_grid = pts[:, :3].reshape(n_cols, 64, 3)
        xyz_world = np.einsum("cij,crj->cri", R_cols, xyz_grid) + t_cols[:, None, :]
    else:
        # (64, n_cols, 3): p_world[r, c] = R_cols[c] @ p_sensor[r, c] + t_cols[c]
        xyz_grid = pts[:, :3].reshape(64, n_cols, 3)
        xyz_world = np.einsum("cij,rcj->rci", R_cols, xyz_grid) + t_cols[None, :, :]
    xyz_flat = xyz_world.reshape(n_pts, 3)

    if output_frame == "scan_pose":
        T_inv = invert_se3(trajectory.poses[int(scan_index)])  # type: ignore[attr-defined]
        xyz_flat = transform_points(T_inv, xyz_flat)

    if preserve_zero_returns and np.any(zero_mask):
        xyz_flat[zero_mask] = 0.0

    if pts.shape[1] > 3:
        return np.column_stack([xyz_flat, pts[:, 3:]]).astype(points_os1.dtype, copy=False)
    return xyz_flat.astype(points_os1.dtype, copy=False)
