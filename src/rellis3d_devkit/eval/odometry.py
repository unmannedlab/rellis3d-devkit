"""Odometry and SLAM trajectory evaluator (Umeyama SE3/Sim3 ATE and RPE)."""

from __future__ import annotations

from typing import Any

import numpy as np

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


def evaluate_odometry(
    est: Trajectory,
    gt: Trajectory,
    *,
    align: str = "se3",
    max_dt_s: float = 0.05,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate an estimated trajectory against RELLIS-3D GT poses (ATE 3D/2D + RPE)."""
    if align not in ("se3", "sim3", "start", "none"):
        raise ValueError("align must be one of 'se3', 'sim3', 'start', 'none'.")

    # Associate by nearest timestamp within max_dt_s
    idx = np.searchsorted(gt.timestamps, est.timestamps)
    idx = np.clip(idx, 0, len(gt) - 1)
    idx_prev = np.clip(idx - 1, 0, len(gt) - 1)
    dt_cur = np.abs(gt.timestamps[idx] - est.timestamps)
    dt_prev = np.abs(gt.timestamps[idx_prev] - est.timestamps)
    best = np.where(dt_prev < dt_cur, idx_prev, idx)
    best_dt = np.minimum(dt_cur, dt_prev)
    matched = best_dt <= float(max_dt_s)
    n_matched = int(np.count_nonzero(matched))
    if n_matched < 3:
        raise ValueError(f"Only {n_matched} matched poses within {max_dt_s}s; cannot evaluate odometry.")

    p_est = est.positions[matched]
    p_gt = gt.positions[best[matched]]
    coverage = float(n_matched) / float(max(len(gt), 1))
    endpoints_covered = bool(matched[0] and matched[-1])

    if align == "se3":
        R, t, scale = _umeyama_alignment(p_est, p_gt, with_scale=False)
    elif align == "sim3":
        R, t, scale = _umeyama_alignment(p_est, p_gt, with_scale=True)
    elif align == "start":
        R = gt.rotations[best[matched][0]] @ est.rotations[matched][0].T
        scale = 1.0
        t = p_gt[0] - R @ p_est[0]
    else:
        R, t, scale = np.eye(3), np.zeros(3), 1.0

    p_aligned = scale * (p_est @ R.T) + t[None, :]
    err_3d = np.linalg.norm(p_aligned - p_gt, axis=1)
    err_2d = np.linalg.norm(p_aligned[:, :2] - p_gt[:, :2], axis=1)

    # Frame-to-frame RPE translation
    dp_est = np.diff(p_aligned, axis=0)
    dp_gt = np.diff(p_gt, axis=0)
    rpe_t = np.linalg.norm(dp_est - dp_gt, axis=1)

    submittable = bool(strict and coverage >= 0.95 and endpoints_covered)
    return {
        "task": "odometry",
        "align": align,
        "scale": round(float(scale), 6),
        "strict": bool(strict),
        "submittable": submittable,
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
            "rmse_m": round(float(np.sqrt(np.mean(rpe_t**2))), 4),
            "mean_m": round(float(np.mean(rpe_t)), 4),
        },
    }
