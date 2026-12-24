"""Rigid SE(3) geometry and pure-NumPy pinhole + plumb-bob camera projection & undistortion."""

from __future__ import annotations

import warnings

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


def plumb_bob_max_radius_sq(dist: np.ndarray | None) -> float:
    """Squared normalized radius up to which radial `plumb_bob` distortion keeps growing outward.

    Beyond it the polynomial folds back, so rays far outside the field of view would land inside
    the image again. Returns ``inf`` when the model never folds.
    """
    if dist is None:
        return float("inf")
    d = np.zeros(5, dtype=np.float64)
    d_in = np.asarray(dist, dtype=np.float64).ravel()
    d[: min(5, d_in.size)] = d_in[:5]
    # d/dr [r (1 + k1 r^2 + k2 r^4 + k3 r^6)] = 1 + 3 k1 s + 5 k2 s^2 + 7 k3 s^3, with s = r^2
    roots = np.roots([7.0 * d[4], 5.0 * d[1], 3.0 * d[0], 1.0])
    real = roots.real[(np.abs(roots.imag) < 1e-9) & (roots.real > 0.0)]
    return float(real.min()) if real.size else float("inf")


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

    Returns ``(uv (N, 2), z (N,), valid (N,) bool)``. Rays outside the range where the distortion
    model is one-to-one are marked invalid (see :func:`plumb_bob_max_radius_sq`).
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
        & (x * x + y * y < plumb_bob_max_radius_sq(dist))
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
    x_max: float | None = 4.0,
    abs_y_max: float = 1.2,
    abs_z_max: float = 0.65,
) -> np.ndarray:
    """Flag Ouster OS1-64 returns in the near-field rear sensor-relative box for separate diagnostic reporting.

    On the RELLIS-3D Warthog rig, Ouster ``+X`` points rearward (behind the robot). Across all
    five sequences (``00000``-``00004``), returns in ``2.25 < x < 4.0 m, |y| < 1.2 m, |z| < 0.65 m``
    exhibit a sharp ``3.00 m`` label transition from 100% ``void`` (``2.25-3.00 m``) to
    ``93.2%-99.8%`` ``person`` (``3.00-3.50 m``).

    Pass ``x_max=None`` only if you explicitly want the unbounded rear corridor (which adds
    ~5.01M returns beyond 4 m across all 5 sequences: ~3.54M ``person``-labeled and ~1.47M
    other/terrain returns; bounding at ``x_max=4.0`` trades away distant ``person`` returns
    to avoid mixing distant terrain into near-field diagnostics). Returns a boolean mask
    without dropping any measured points so clearance/all-ray benchmarks remain unaltered.
    """
    pts = np.asarray(points_os1, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) Ouster points array, got {pts.shape}")
    mask = (
        (pts[:, 0] > float(x_min))
        & (np.abs(pts[:, 1]) < float(abs_y_max))
        & (np.abs(pts[:, 2]) < float(abs_z_max))
    )
    if x_max is not None:
        if float(x_max) <= float(x_min):
            raise ValueError(f"x_max ({x_max}) must be greater than x_min ({x_min}).")
        mask &= pts[:, 0] < float(x_max)
    return mask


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
    boundary_mode: str = "clamp",
) -> np.ndarray:
    """Apply per-column SE(3) scan motion compensation (SLERP + linear translation) to an Ouster OS1-64 scan.

    RELLIS-3D SemanticKITTI ``.bin`` Ouster OS1-64 clouds store ``131,072`` points in
    azimuth-major ``(n_cols, 64)`` order (``layout="col_major"``, where column ``0`` sits near
    ``+X`` rear and column ``1024`` near ``-X`` forward). Computes the midpoint pose timestamp at
    ``scan_index + midpoint_row_offset`` and adds physical column-time offsets
    ``(t_c - 0.5 * scan_duration_s)`` in seconds before interpolating ``trajectory``.

    Parameters
    ----------
    points_os1 : (N, >=3) array_like
        Ordered Ouster OS1-64 point cloud in sensor coordinates.
    trajectory : Trajectory
        6-DOF ``T_world_os1`` trajectory (e.g., ``seq.trajectory``).
    scan_index : int
        Nominal integer pose row index ``i`` corresponding to the scan.
    midpoint_row_offset : float, default 0.0
        Fractional row shift applied to the scan midpoint relative to ``scan_index``
        (e.g., ``0.0`` baseline or ``+0.75`` corresponding to the empirical ~0.50-0.75 row
        LiDAR scan-to-scan alignment optimum observed across ``00000``-``00004``, where
        recorded forward points trail camera headers by ~68-92 ms).
    scan_duration_s : float, default 0.10
        Total sweep duration in seconds (~99.94 ms for Ouster OS1-64 at 10 Hz).
    column_times_s : optional (n_cols,) array_like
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
    boundary_mode : {"clamp", "raise"}, default "clamp"
        How to handle column query timestamps outside ``[trajectory.t_min, trajectory.t_max]``:
        ``"clamp"`` clamps to endpoint poses and emits a ``UserWarning``; ``"raise"`` raises
        ``ValueError``.
    """
    if output_frame not in ("world", "scan_pose"):
        raise ValueError("output_frame must be 'world' or 'scan_pose'.")
    if layout not in ("col_major", "row_major"):
        raise ValueError("layout must be 'col_major' or 'row_major'.")
    if boundary_mode not in ("clamp", "raise"):
        raise ValueError("boundary_mode must be 'clamp' or 'raise'.")
    if isinstance(scan_index, (bool, float, np.floating)) or not isinstance(scan_index, (int, np.integer)):
        raise TypeError(f"scan_index must be an integer, got {type(scan_index).__name__}.")
    if not np.isfinite(float(scan_duration_s)) or float(scan_duration_s) <= 0.0:
        raise ValueError(f"scan_duration_s must be positive and finite, got {scan_duration_s}.")

    pts_in = np.asarray(points_os1)
    pts = np.asarray(pts_in, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) Ouster points array, got {pts.shape}")
    out_dtype = pts_in.dtype if np.issubdtype(pts_in.dtype, np.floating) else np.float64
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
        if not np.all(np.isfinite(t_col)):
            raise ValueError("column_times_s contains non-finite values.")
    else:
        t_col = np.linspace(0.0, float(scan_duration_s), n_cols, endpoint=False, dtype=np.float64)

    n_poses = len(trajectory)  # type: ignore[arg-type]
    scan_i = int(scan_index)
    if not (0 <= scan_i < n_poses):
        raise IndexError(f"scan_index {scan_i} out of trajectory bounds [0, {n_poses}).")

    zero_mask = (pts[:, 0] == 0.0) & (pts[:, 1] == 0.0) & (pts[:, 2] == 0.0)

    # Resolve physical midpoint timestamp at fractional row (scan_index + midpoint_row_offset).
    # For out-of-range mid_row, extrapolate linearly from the endpoint step so column timestamps
    # retain their true physical ordering before per-column endpoint clamping in interpolate().
    row_grid = np.arange(n_poses, dtype=np.float64)
    ts_arr = np.asarray(trajectory.timestamps, dtype=np.float64)  # type: ignore[attr-defined]
    mid_row = float(scan_i) + float(midpoint_row_offset)
    if mid_row < 0.0:
        if boundary_mode == "raise":
            raise ValueError(f"Midpoint row {mid_row} exceeds trajectory row bounds [0, {n_poses - 1}].")
        dt_start = float(ts_arr[1] - ts_arr[0]) if n_poses > 1 else float(scan_duration_s)
        ts_mid = float(ts_arr[0]) + mid_row * dt_start
        warnings.warn(
            f"deskew_os1_scan: midpoint row {mid_row:.2f} precedes trajectory start; endpoint columns will be clamped.",
            UserWarning,
            stacklevel=2,
        )
    elif mid_row > float(n_poses - 1):
        if boundary_mode == "raise":
            raise ValueError(f"Midpoint row {mid_row} exceeds trajectory row bounds [0, {n_poses - 1}].")
        dt_end = float(ts_arr[-1] - ts_arr[-2]) if n_poses > 1 else float(scan_duration_s)
        ts_mid = float(ts_arr[-1]) + (mid_row - float(n_poses - 1)) * dt_end
        warnings.warn(
            f"deskew_os1_scan: midpoint row {mid_row:.2f} exceeds trajectory end; endpoint columns will be clamped.",
            UserWarning,
            stacklevel=2,
        )
    else:
        ts_mid = float(np.interp(mid_row, row_grid, ts_arr))
    ts_query = ts_mid + (t_col - 0.5 * float(scan_duration_s))

    t_min, t_max = float(ts_arr[0]), float(ts_arr[-1])
    if np.any(ts_query < t_min) or np.any(ts_query > t_max):
        if boundary_mode == "raise":
            raise ValueError(
                f"Column query timestamps [{ts_query.min():.4f}, {ts_query.max():.4f}] exceed "
                f"trajectory bounds [{t_min:.4f}, {t_max:.4f}]."
            )
        warnings.warn(
            f"deskew_os1_scan: scan_index={scan_i} has column timestamps outside "
            f"[{t_min:.3f}, {t_max:.3f}]; clamping endpoint columns.",
            UserWarning,
            stacklevel=2,
        )

    R_cols, t_cols = trajectory.interpolate(ts_query, strict_bounds=(boundary_mode == "raise"))  # type: ignore[attr-defined]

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
        T_inv = invert_se3(trajectory.poses[scan_i])  # type: ignore[attr-defined]
        xyz_flat = transform_points(T_inv, xyz_flat)

    if preserve_zero_returns and np.any(zero_mask):
        xyz_flat[zero_mask] = 0.0

    if pts.shape[1] > 3:
        return np.column_stack([xyz_flat, pts[:, 3:]]).astype(out_dtype, copy=False)
    return xyz_flat.astype(out_dtype, copy=False)
