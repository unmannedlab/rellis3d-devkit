"""Odometry and SLAM trajectory evaluator (monotonic 1:1 association, SE3/Sim3 ATE, full SE3 RPE)."""

from __future__ import annotations

from typing import Any

import numpy as np

from rellis3d_devkit.geometry import invert_se3, make_se3
from rellis3d_devkit.io.trajectory import Trajectory


def _umeyama_alignment(
    src: np.ndarray, dst: np.ndarray, *, with_scale: bool = False
) -> tuple[np.ndarray, np.ndarray, float]:
    """Find R, t, s minimizing ||s * R @ src + t - dst||_2^2."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xc = src - mu_s
    yc = dst - mu_d
    cov = (yc.T @ xc) / float(src.shape[0])
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = float(np.sum(xc * xc) / float(src.shape[0]))
        s = float(np.sum(D * np.diag(S)) / max(var_s, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return R, t, s


def _associate_one_to_one(
    est_ts: np.ndarray, gt_ts: np.ndarray, max_dt_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Monotonic one-to-one nearest timestamp matching within ``max_dt_s``.

    Every GT pose can be matched at most once, preventing duplicate-timestamp forgery.
    """
    candidates: list[tuple[float, int, int]] = []
    idx = np.searchsorted(gt_ts, est_ts)
    n_gt = gt_ts.size
    for i, pos in enumerate(idx):
        for j in (pos - 1, pos):
            if 0 <= j < n_gt:
                dt = abs(float(est_ts[i]) - float(gt_ts[j]))
                if dt <= max_dt_s:
                    candidates.append((dt, i, j))
    candidates.sort(key=lambda x: x[0])

    used_est: set[int] = set()
    used_gt: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, i, j in candidates:
        if i not in used_est and j not in used_gt:
            used_est.add(i)
            used_gt.add(j)
            pairs.append((i, j))
    pairs.sort(key=lambda x: x[1])
    if not pairs:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return (
        np.array([p[0] for p in pairs], dtype=np.int64),
        np.array([p[1] for p in pairs], dtype=np.int64),
    )


def _rot_angle_deg(R: np.ndarray) -> float:
    tr = float(np.trace(R))
    return float(np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))


def evaluate_odometry(
    est: Trajectory,
    gt: Trajectory,
    *,
    align: str = "se3",
    max_dt_s: float = 0.05,
    rpe_delta_frames: int = 1,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate an estimated trajectory against RELLIS-3D GT poses (ATE 3D/2D + full SE(3) RPE)."""
    if align not in ("se3", "sim3", "start", "none"):
        raise ValueError("align must be one of 'se3', 'sim3', 'start', 'none'.")
    if int(rpe_delta_frames) < 1:
        raise ValueError("rpe_delta_frames must be >= 1.")

    if strict and not est.has_strictly_increasing_timestamps():
        raise ValueError("Estimated trajectory must have strictly increasing timestamps in strict mode.")
    if strict and not gt.has_strictly_increasing_timestamps():
        raise ValueError("GT trajectory must have strictly increasing timestamps in strict mode.")

    est_idx, gt_idx = _associate_one_to_one(est.timestamps, gt.timestamps, float(max_dt_s))
    n_matched = int(est_idx.size)
    if n_matched < 3:
        raise ValueError(f"Only {n_matched} unique 1:1 matched poses within {max_dt_s}s; cannot evaluate.")

    p_est = est.positions[est_idx]
    p_gt = gt.positions[gt_idx]
    coverage = float(n_matched) / float(max(len(gt), 1))
    gt_matched_set = set(gt_idx.tolist())
    endpoints_covered = bool(0 in gt_matched_set and (len(gt) - 1) in gt_matched_set)

    if align == "se3":
        R, t, scale = _umeyama_alignment(p_est, p_gt, with_scale=False)
    elif align == "sim3":
        R, t, scale = _umeyama_alignment(p_est, p_gt, with_scale=True)
    elif align == "start":
        R = gt.rotations[gt_idx[0]] @ est.rotations[est_idx[0]].T
        scale = 1.0
        t = p_gt[0] - R @ p_est[0]
    else:
        R, t, scale = np.eye(3), np.zeros(3), 1.0

    # Align full 6-DOF poses: R_al = R @ R_est, t_al = scale * (R @ t_est) + t
    poses_est_al = np.empty((n_matched, 4, 4), dtype=np.float64)
    poses_gt_m = gt.poses[gt_idx]
    for k in range(n_matched):
        T_e = est.poses[est_idx[k]]
        poses_est_al[k] = make_se3(R @ T_e[:3, :3], scale * (R @ T_e[:3, 3]) + t)

    err_3d = np.linalg.norm(poses_est_al[:, :3, 3] - poses_gt_m[:, :3, 3], axis=1)
    err_2d = np.linalg.norm(poses_est_al[:, :2, 3] - poses_gt_m[:, :2, 3], axis=1)

    # True SE(3) Relative Pose Error: E_k = inv(T_gt_rel) @ T_est_rel
    delta = int(rpe_delta_frames)
    rpe_t_list: list[float] = []
    rpe_r_list: list[float] = []
    rpe_dt_list: list[float] = []
    for k in range(n_matched - delta):
        T_gt_rel = invert_se3(poses_gt_m[k]) @ poses_gt_m[k + delta]
        T_est_rel = invert_se3(poses_est_al[k]) @ poses_est_al[k + delta]
        E = invert_se3(T_gt_rel) @ T_est_rel
        rpe_t_list.append(float(np.linalg.norm(E[:3, 3])))
        rpe_r_list.append(_rot_angle_deg(E[:3, :3]))
        rpe_dt_list.append(float(gt.timestamps[gt_idx[k + delta]] - gt.timestamps[gt_idx[k]]))

    rpe_t = np.asarray(rpe_t_list, dtype=np.float64)
    rpe_r = np.asarray(rpe_r_list, dtype=np.float64)

    submittable = bool(
        strict
        and coverage >= 0.95
        and endpoints_covered
        and est.has_strictly_increasing_timestamps()
        and not gt.timestamps_synthetic
    )
    return {
        "task": "odometry",
        "align": align,
        "scale": round(float(scale), 6),
        "strict": bool(strict),
        "submittable": submittable,
        "gt_timestamps_synthetic": bool(gt.timestamps_synthetic),
        "num_gt_poses": len(gt),
        "num_est_poses": len(est),
        "num_matched_poses": n_matched,
        "coverage_ratio": round(min(coverage, 1.0), 6),
        "endpoints_covered": endpoints_covered,
        "gt_length_m": round(gt.total_length_m(), 3),
        "ate_3d": {
            "rmse_m": round(float(np.sqrt(np.mean(err_3d**2))), 4),
            "mean_m": round(float(np.mean(err_3d)), 4),
            "median_m": round(float(np.median(err_3d)), 4),
            "max_m": round(float(np.max(err_3d)), 4),
        },
        "ate_2d": {
            "rmse_m": round(float(np.sqrt(np.mean(err_2d**2))), 4),
            "mean_m": round(float(np.mean(err_2d)), 4),
            "median_m": round(float(np.median(err_2d)), 4),
        },
        "rpe_trans": {
            "delta_frames": delta,
            "rmse_m": round(float(np.sqrt(np.mean(rpe_t**2))), 4) if rpe_t.size else 0.0,
            "mean_m": round(float(np.mean(rpe_t)), 4) if rpe_t.size else 0.0,
        },
        "rpe_rot": {
            "delta_frames": delta,
            "rmse_deg": round(float(np.sqrt(np.mean(rpe_r**2))), 4) if rpe_r.size else 0.0,
            "mean_deg": round(float(np.mean(rpe_r)), 4) if rpe_r.size else 0.0,
        },
        "rpe_mean_dt_s": round(float(np.mean(rpe_dt_list)), 4) if rpe_dt_list else 0.0,
    }
