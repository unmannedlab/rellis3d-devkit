"""Official dense depth and stereo depth benchmark evaluator for RELLIS-3D 16-bit mm PNGs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rellis3d_devkit.io.depth import load_depth_png16

DEFAULT_RANGE_BINS: tuple[tuple[float, float], ...] = (
    (1.5, 5.0),
    (5.0, 10.0),
    (10.0, 20.0),
    (20.0, 40.0),
)


def _summarize_depth_vectors(zp: np.ndarray, zg: np.ndarray) -> dict[str, Any]:
    if zg.size == 0:
        return {"n": 0}
    dz = zp - zg
    abs_dz = np.abs(dz)
    ratio = np.maximum(zp / zg, zg / zp)
    return {
        "n": int(zg.size),
        "mae_m": round(float(np.mean(abs_dz)), 4),
        "med_err_m": round(float(np.median(abs_dz)), 4),
        "rmse_m": round(float(np.sqrt(np.mean(dz * dz))), 4),
        "abs_rel": round(float(np.mean(abs_dz / zg)), 4),
        "delta_105_pct": round(float(100.0 * np.mean(ratio < 1.05)), 2),
        "delta_110_pct": round(float(100.0 * np.mean(ratio < 1.10)), 2),
        "delta_125_pct": round(float(100.0 * np.mean(ratio < 1.25)), 2),
        "within_25cm_pct": round(float(100.0 * np.mean(abs_dz < 0.25)), 2),
        "within_50cm_pct": round(float(100.0 * np.mean(abs_dz < 0.50)), 2),
    }


def evaluate_depth_arrays(
    pred_m: np.ndarray,
    gt_m: np.ndarray,
    *,
    min_depth_m: float = 1.5,
    max_depth_m: float = 40.0,
    range_bins: Sequence[tuple[float, float]] = DEFAULT_RANGE_BINS,
) -> dict[str, Any]:
    """Evaluate a predicted metric depth map (m) against a GT metric depth map (m)."""
    p = np.asarray(pred_m, dtype=np.float64)
    g = np.asarray(gt_m, dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"Depth shape mismatch: pred {p.shape} vs gt {g.shape}")

    gt_valid = np.isfinite(g) & (g >= float(min_depth_m)) & (g <= float(max_depth_m))
    n_gt = int(np.count_nonzero(gt_valid))
    if n_gt == 0:
        return {"n_gt": 0, "n_valid": 0, "coverage_pct": 0.0, "overall": {"n": 0}, "by_range": {}}

    both = gt_valid & np.isfinite(p) & (p > 0.05)
    n_valid = int(np.count_nonzero(both))
    cov = 100.0 * n_valid / float(n_gt)
    if n_valid == 0:
        return {"n_gt": n_gt, "n_valid": 0, "coverage_pct": 0.0, "overall": {"n": 0}, "by_range": {}}

    zp = p[both]
    zg = g[both]
    by_range = {}
    for lo, hi in range_bins:
        m = (zg >= lo) & (zg < hi)
        if np.any(m):
            by_range[f"{lo:.1f}-{hi:.1f}m"] = _summarize_depth_vectors(zp[m], zg[m])
    return {
        "n_gt": n_gt,
        "n_valid": n_valid,
        "coverage_pct": round(cov, 2),
        "overall": _summarize_depth_vectors(zp, zg),
        "by_range": by_range,
    }


def evaluate_depth_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    *,
    min_depth_m: float = 1.5,
    max_depth_m: float = 40.0,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate a directory of predicted 16-bit mm PNG depth maps against GT 16-bit mm PNGs."""
    gt_map = {p.stem: p for p in sorted(Path(gt_dir).rglob("*.png")) if p.is_file()}
    pred_map = {p.stem: p for p in sorted(Path(pred_dir).rglob("*.png")) if p.is_file()}
    if not gt_map:
        raise ValueError(f"No GT depth PNGs found in {gt_dir}")

    missing = sorted(set(gt_map.keys()) - set(pred_map.keys()))
    if strict and missing:
        raise ValueError(f"Missing {len(missing)} predicted depth PNGs (first 5: {missing[:5]}).")

    zp_all: list[np.ndarray] = []
    zg_all: list[np.ndarray] = []
    covs: list[float] = []
    evaluated = 0
    for stem, gt_p in gt_map.items():
        if stem not in pred_map:
            continue
        g = load_depth_png16(gt_p).astype(np.float64)
        p = load_depth_png16(pred_map[stem]).astype(np.float64)
        if p.shape != g.shape:
            raise ValueError(f"Shape mismatch on '{stem}': pred {p.shape} vs gt {g.shape}")
        gt_valid = np.isfinite(g) & (g >= min_depth_m) & (g <= max_depth_m)
        n_gt = int(np.count_nonzero(gt_valid))
        if n_gt == 0:
            continue
        both = gt_valid & np.isfinite(p) & (p > 0.05)
        covs.append(100.0 * float(np.count_nonzero(both)) / float(n_gt))
        if np.any(both):
            zp_all.append(p[both])
            zg_all.append(g[both])
        evaluated += 1

    if zp_all:
        zp = np.concatenate(zp_all)
        zg = np.concatenate(zg_all)
        overall = _summarize_depth_vectors(zp, zg)
        by_range = {}
        for lo, hi in DEFAULT_RANGE_BINS:
            m = (zg >= lo) & (zg < hi)
            if np.any(m):
                by_range[f"{lo:.1f}-{hi:.1f}m"] = _summarize_depth_vectors(zp[m], zg[m])
    else:
        overall = {"n": 0}
        by_range = {}

    return {
        "task": "depth_estimation",
        "strict": bool(strict),
        "submittable": bool(strict and len(missing) == 0 and evaluated > 0),
        "num_gt_frames": len(gt_map),
        "num_evaluated_frames": evaluated,
        "missing_predictions": len(missing),
        "coverage_pct": round(float(np.mean(covs)), 2) if covs else 0.0,
        "metrics": overall,
        "by_range": by_range,
    }
