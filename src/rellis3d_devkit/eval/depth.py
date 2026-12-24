"""Official dense depth and stereo depth benchmark evaluator for RELLIS-3D 16-bit mm PNGs."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rellis3d_devkit.eval.segmentation import (
    CANONICAL_DEPTH_SPLITS,
    CANONICAL_IMAGE_SPLIT_PAIRS,
    CANONICAL_IMAGE_SPLITS,
    classify_split_source,
    load_manifest_keys,
    normalize_manifest_key,
)
from rellis3d_devkit.io.depth import load_depth_png16

DEFAULT_RANGE_EDGES: tuple[float, ...] = (0.5, 1.5, 5.0, 10.0, 20.0, 40.0, 65.5)
OFFICIAL_DEPTH_MIN_M: float = 1.5
OFFICIAL_DEPTH_MAX_M: float = 40.0
MIN_OFFICIAL_DEPTH_COVERAGE_PCT: float = 95.0


def _build_range_bins(min_depth_m: float, max_depth_m: float) -> list[tuple[float, float]]:
    lo, hi = float(min_depth_m), float(max_depth_m)
    edges = [lo] + [e for e in DEFAULT_RANGE_EDGES if lo < e < hi] + [hi]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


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


def _compute_by_range(
    zp: np.ndarray, zg: np.ndarray, range_bins: Sequence[tuple[float, float]]
) -> dict[str, Any]:
    by_range: dict[str, Any] = {}
    last_idx = len(range_bins) - 1
    for i, (lo, hi) in enumerate(range_bins):
        # Half-open [lo, hi) except final bin which is closed [lo, hi] so exact max_depth is included
        m = (zg >= lo) & (zg <= hi if i == last_idx else zg < hi)
        if np.any(m):
            by_range[f"{lo:g}-{hi:g}m"] = _summarize_depth_vectors(zp[m], zg[m])
    return by_range


def evaluate_depth_arrays(
    pred_m: np.ndarray,
    gt_m: np.ndarray,
    *,
    min_depth_m: float = 1.5,
    max_depth_m: float = 40.0,
    range_bins: Sequence[tuple[float, float]] | None = None,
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
    bins = list(range_bins) if range_bins is not None else _build_range_bins(min_depth_m, max_depth_m)
    return {
        "n_gt": n_gt,
        "n_valid": n_valid,
        "coverage_pct": round(cov, 2),
        "overall": _summarize_depth_vectors(zp, zg),
        "by_range": _compute_by_range(zp, zg, bins),
    }


def _collect_depth_rel(directory: Path) -> dict[str, Path]:
    root = directory.resolve()
    out: dict[str, Path] = {}
    for p in sorted(root.rglob("*.png")):
        if not p.is_file():
            continue
        key = p.relative_to(root).with_suffix("").as_posix()
        if key in out:
            raise ValueError(f"Duplicate logical depth key '{key}' under {root}")
        out[key] = p
    return out


def evaluate_depth_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    *,
    min_depth_m: float = 1.5,
    max_depth_m: float = 40.0,
    min_coverage_pct: float = 95.0,
    expected_keys: Iterable[str] | None = None,
    split_manifest: str | Path | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate predicted 16-bit mm PNG depth maps against GT depth PNGs keyed by relative path.

    Enforces pooled valid-pixel coverage >= ``min_coverage_pct`` so abstaining submissions
    (e.g., predicting a single pixel and setting the rest to 0) cannot pass strict/submittable gates.
    """
    if not math.isfinite(float(min_coverage_pct)) or not (0.0 <= float(min_coverage_pct) <= 100.0):
        raise ValueError(f"min_coverage_pct must be finite in [0, 100], got {min_coverage_pct!r}")
    gt_map = _collect_depth_rel(Path(gt_dir))
    pred_map = _collect_depth_rel(Path(pred_dir))
    if not gt_map:
        raise ValueError(f"No GT depth PNGs found in {gt_dir}")

    official_keys: set[str] | None = None
    if split_manifest is not None:
        raw_manifest_keys = load_manifest_keys(split_manifest)
        # Official Basler `.lst` manifests store `/pylon_camera_node_label_id/` keys while native
        # RELLIS-3D depth directories use `/pylon_camera_node_depth/`. Prefer the translated native
        # depth key set whenever native depth files exist in `gt_map` (even in mixed RGB-D trees
        # that also contain semantic PNGs under `/pylon_camera_node_label_id/`).
        if any("/pylon_camera_node_label_id/" in k for k in raw_manifest_keys):
            depth_translated = {
                k.replace("/pylon_camera_node_label_id/", "/pylon_camera_node_depth/")
                for k in raw_manifest_keys
            }
            if depth_translated & set(gt_map.keys()):
                official_keys = depth_translated
            else:
                official_keys = raw_manifest_keys
        else:
            official_keys = raw_manifest_keys
    elif expected_keys is not None:
        official_keys = {normalize_manifest_key(k) for k in expected_keys}

    if official_keys is not None:
        missing_gt = sorted(official_keys - set(gt_map.keys()))
        if strict and missing_gt:
            raise ValueError(
                f"GT directory missing {len(missing_gt)} official manifest keys (first 5: {missing_gt[:5]})."
            )
        target_keys = sorted(official_keys & set(gt_map.keys()))
    else:
        target_keys = sorted(gt_map.keys())

    target_set = set(target_keys)
    missing = sorted(target_set - set(pred_map.keys()))
    extra = sorted(set(pred_map.keys()) - target_set)
    if strict and missing:
        raise ValueError(f"Missing {len(missing)} predicted depth PNGs (first 5: {missing[:5]}).")
    if strict and extra:
        raise ValueError(f"Found {len(extra)} unexpected predicted depth PNGs (first 5: {extra[:5]}).")

    zp_all: list[np.ndarray] = []
    zg_all: list[np.ndarray] = []
    total_gt_px = 0
    total_valid_px = 0
    evaluated = 0
    for key in target_keys:
        if key not in pred_map:
            continue
        g = load_depth_png16(gt_map[key]).astype(np.float64)
        p = load_depth_png16(pred_map[key]).astype(np.float64)
        if p.shape != g.shape:
            raise ValueError(f"Shape mismatch on '{key}': pred {p.shape} vs gt {g.shape}")
        gt_valid = np.isfinite(g) & (g >= float(min_depth_m)) & (g <= float(max_depth_m))
        n_gt = int(np.count_nonzero(gt_valid))
        if n_gt == 0:
            continue
        both = gt_valid & np.isfinite(p) & (p > 0.05)
        n_val = int(np.count_nonzero(both))
        total_gt_px += n_gt
        total_valid_px += n_val
        if n_val > 0:
            zp_all.append(p[both])
            zg_all.append(g[both])
        evaluated += 1

    pooled_cov = round(100.0 * total_valid_px / float(total_gt_px), 4) if total_gt_px > 0 else 0.0
    bins = _build_range_bins(min_depth_m, max_depth_m)
    if zp_all:
        zp = np.concatenate(zp_all)
        zg = np.concatenate(zg_all)
        overall = _summarize_depth_vectors(zp, zg)
        by_range = _compute_by_range(zp, zg, bins)
    else:
        overall = {"n": 0}
        by_range = {}

    # Match canonical official Basler splits (either native depth-folder keys or label-folder keys;
    # when a 2-column `.lst` manifest is supplied, full canonical input-label pair integrity is required).
    split_source, canonical_name, canonical_match, keyset_sha = classify_split_source(
        split_manifest=split_manifest,
        expected_keys=expected_keys,
        resolved_keys=official_keys,
        canonical_splits=CANONICAL_DEPTH_SPLITS,
        canonical_pairs=CANONICAL_IMAGE_SPLIT_PAIRS if split_manifest is not None else None,
    )
    if not canonical_match:
        split_source_img, canonical_name_img, canonical_match_img, keyset_sha_img = classify_split_source(
            split_manifest=split_manifest,
            expected_keys=expected_keys,
            resolved_keys=official_keys,
            canonical_splits=CANONICAL_IMAGE_SPLITS,
            canonical_pairs=CANONICAL_IMAGE_SPLIT_PAIRS if split_manifest is not None else None,
        )
        if canonical_match_img:
            split_source, canonical_name, canonical_match, keyset_sha = (
                split_source_img,
                canonical_name_img,
                canonical_match_img,
                keyset_sha_img,
            )

    caller_split_complete = bool(
        official_keys is not None
        and len(missing) == 0
        and len(extra) == 0
        and evaluated == len(official_keys)
    )
    official_verified = bool(canonical_match and caller_split_complete)
    # Enforce coverage strictly on UNROUNDED pixel counts (never rounded pooled_cov!)
    effective_min_cov = max(MIN_OFFICIAL_DEPTH_COVERAGE_PCT, float(min_coverage_pct))
    coverage_ok = bool(
        total_gt_px > 0 and (100.0 * float(total_valid_px) >= float(min_coverage_pct) * float(total_gt_px))
    )
    official_coverage_ok = bool(
        total_gt_px > 0
        and (total_valid_px * 100 >= 95 * total_gt_px)
        and (100.0 * float(total_valid_px) >= effective_min_cov * float(total_gt_px))
    )
    official_range_ok = bool(
        float(min_depth_m) == OFFICIAL_DEPTH_MIN_M and float(max_depth_m) == OFFICIAL_DEPTH_MAX_M
    )
    submittable = bool(
        strict and official_verified and official_coverage_ok and official_range_ok and overall.get("n", 0) > 0
    )
    return {
        "task": "depth_estimation",
        "strict": bool(strict),
        "split_verification_source": split_source,
        "split_keyset_sha256": keyset_sha,
        "canonical_split_name": canonical_name,
        "canonical_split_match": canonical_match,
        "caller_split_complete": caller_split_complete,
        "official_split_verified": official_verified,
        "coverage_ok": coverage_ok,
        "submittable": submittable,
        "min_depth_m": float(min_depth_m),
        "max_depth_m": float(max_depth_m),
        "min_coverage_pct_required": float(min_coverage_pct),
        "num_gt_frames": len(target_keys),
        "num_evaluated_frames": evaluated,
        "missing_predictions": len(missing),
        "extra_predictions": len(extra),
        "total_gt_pixels": total_gt_px,
        "total_valid_pixels": total_valid_px,
        "coverage_pct": pooled_cov,
        "metrics": overall,
        "by_range": by_range,
    }
