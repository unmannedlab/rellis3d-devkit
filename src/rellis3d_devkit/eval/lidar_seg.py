"""Official 3D LiDAR SemanticKITTI `.label` semantic segmentation evaluator for RELLIS-3D."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from rellis3d_devkit.eval.segmentation import (
    CANONICAL_LIDAR_SPLITS,
    ConfusionMatrix,
    classify_split_source,
    load_manifest_keys,
)
from rellis3d_devkit.io.sequence import load_kitti_bin, load_semantickitti_label
from rellis3d_devkit.ontology import Ontology

# Exact 4 startup scans in official Rellis_3D_os1_cloud_node_semantickitti_label_id_20210614.zip
# that assign nonzero class IDs (202,491 points total) to missing (0, 0, 0) returns.
KNOWN_GHOST_ZERO_RETURN_SCANS: tuple[str, ...] = (
    "00000/000000",
    "00002/000000",
    "00002/000001",
    "00003/000000",
)


def _collect_files_rel(directory: Path, suffix: str) -> dict[str, Path]:
    root = directory.resolve()
    out: dict[str, Path] = {}
    for p in sorted(root.rglob(f"*{suffix}")):
        if not p.is_file():
            continue
        key = p.relative_to(root).with_suffix("").as_posix()
        if key in out:
            raise ValueError(f"Duplicate logical key '{key}' under {root}")
        out[key] = p
    return out


def _normalize_seq_frame(key: str) -> str:
    """Extract canonical ``<seq>/<frame>`` pair from keys like ``00000/os1_.../000000`` or ``00000/000000``."""
    parts = Path(key).with_suffix("").parts
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[-1]}"
    return parts[-1] if parts else key


def _resolve_points_path(key: str, pts_map: dict[str, Path], pts_by_sf: dict[str, Path]) -> Path | None:
    if key in pts_map:
        return pts_map[key]
    sf = _normalize_seq_frame(key)
    if sf in pts_by_sf:
        return pts_by_sf[sf]
    return None


def evaluate_lidar_segmentation_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    *,
    points_dir: str | Path | None = None,
    filter_zero_returns: bool = True,
    raw_gt_ids: bool = True,
    raw_pred_ids: bool = True,
    expected_keys: Iterable[str] | None = None,
    split_manifest: str | Path | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate predicted 3D `.label` files against RELLIS-3D Ouster/Velodyne GT keyed by relative path.

    Parameters
    ----------
    points_dir : optional directory of corresponding SemanticKITTI ``.bin`` point clouds
        When provided with ``filter_zero_returns=True`` (default), missing ``(0, 0, 0)``
        returns are masked to ``ignore_index`` in ground truth before updating metrics, so
        the 4 official startup scans with nonzero labels on missing returns (``00000/000000``,
        ``00002/000000``, ``00002/000001``, ``00003/000000``) cannot distort scores.
    filter_zero_returns : bool, default True
        Enable zero-return masking when ``points_dir`` is given, and block silent
        ``submittable=True`` certification if any of the 4 known startup ghost scans are
        evaluated without ``points_dir``. Pass ``filter_zero_returns=False`` explicitly to
        reproduce legacy label-only scoring for historical comparison.
    """
    ont = Ontology.load()
    gt_map = _collect_files_rel(Path(gt_dir), ".label")
    pred_map = _collect_files_rel(Path(pred_dir), ".label")
    if not gt_map:
        raise ValueError(f"No GT `.label` files found in {gt_dir}")

    pts_map: dict[str, Path] = {}
    pts_by_sf: dict[str, Path] = {}
    if points_dir is not None:
        pts_map = _collect_files_rel(Path(points_dir), ".bin")
        for k, p in pts_map.items():
            pts_by_sf.setdefault(_normalize_seq_frame(k), p)

    official_keys: set[str] | None = None
    if split_manifest is not None:
        official_keys = load_manifest_keys(split_manifest)
    elif expected_keys is not None:
        official_keys = {Path(k).with_suffix("").as_posix() for k in expected_keys}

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
        raise ValueError(f"Missing {len(missing)} predicted `.label` files (first 5: {missing[:5]}).")
    if strict and extra:
        raise ValueError(f"Found {len(extra)} unexpected predicted `.label` files (first 5: {extra[:5]}).")

    cm = ConfusionMatrix(ont.num_classes, ignore_index=ont.ignore_index)
    cm_trav = ConfusionMatrix(len(ont.traversability_groups), ignore_index=0)
    trav_names = [ont.traversability_groups[i] for i in sorted(ont.traversability_groups)]

    use_xyz_filter = bool(filter_zero_returns and points_dir is not None)
    zero_return_points_ignored = 0
    ghost_nonzero_gt_points_ignored = 0
    ghost_scans_unfiltered: list[str] = []

    evaluated = 0
    for key in target_keys:
        if key not in pred_map:
            continue
        gt_raw = load_semantickitti_label(gt_map[key]).astype(np.int64)
        pred_raw = load_semantickitti_label(pred_map[key]).astype(np.int64)
        if gt_raw.shape != pred_raw.shape:
            raise ValueError(f"Point count mismatch on '{key}': pred {pred_raw.shape} vs gt {gt_raw.shape}")

        gt_c = ont.raw_to_contiguous(gt_raw, strict=strict) if raw_gt_ids else gt_raw.copy()
        pred_c = ont.raw_to_contiguous(pred_raw, strict=strict) if raw_pred_ids else pred_raw

        if use_xyz_filter:
            bin_p = _resolve_points_path(key, pts_map, pts_by_sf)
            if bin_p is None:
                raise ValueError(
                    f"Missing `.bin` point cloud for '{key}' under {points_dir} with filter_zero_returns=True."
                )
            pts = load_kitti_bin(bin_p)
            if pts.shape[0] != gt_c.shape[0]:
                raise ValueError(
                    f"Point cloud count mismatch on '{key}': bin {pts.shape[0]} vs gt {gt_c.shape[0]}"
                )
            zero_mask = (pts[:, 0] == 0.0) & (pts[:, 1] == 0.0) & (pts[:, 2] == 0.0)
            if np.any(zero_mask):
                zero_return_points_ignored += int(np.count_nonzero(zero_mask))
                ghost_nonzero_gt_points_ignored += int(np.count_nonzero(zero_mask & (gt_c != ont.ignore_index)))
                gt_c = np.where(zero_mask, ont.ignore_index, gt_c)
        else:
            sf = _normalize_seq_frame(key)
            if sf in KNOWN_GHOST_ZERO_RETURN_SCANS:
                ghost_scans_unfiltered.append(key)

        cm.update(pred_c, gt_c, strict=strict)
        in_rng = (pred_c >= 0) & (pred_c < ont.num_classes)
        pred_t = np.where(in_rng, ont.to_traversability(np.where(in_rng, pred_c, 0)), -1)
        cm_trav.update(pred_t, ont.to_traversability(gt_c), strict=False)
        evaluated += 1

    metrics = cm.summary(ont.class_names)
    metrics["total_evaluated_points"] = metrics.pop("total_evaluated_pixels")
    metrics["invalid_prediction_points"] = metrics.pop("invalid_prediction_pixels")

    split_source, canonical_name, canonical_match = classify_split_source(
        split_manifest=split_manifest,
        expected_keys=expected_keys,
        resolved_keys=official_keys,
        canonical_splits=CANONICAL_LIDAR_SPLITS,
    )
    official_verified = bool(
        official_keys is not None
        and len(missing) == 0
        and len(extra) == 0
        and evaluated == len(official_keys)
    )
    ghost_blocked = bool(filter_zero_returns and not use_xyz_filter and len(ghost_scans_unfiltered) > 0)
    submittable = bool(
        strict
        and official_verified
        and not ghost_blocked
        and metrics["total_evaluated_points"] > 0
        and metrics["invalid_prediction_points"] == 0
    )
    return {
        "task": "semantic_segmentation_3d",
        "strict": bool(strict),
        "evaluation_protocol": "xyz_zero_return_filtered" if use_xyz_filter else "legacy_label_only",
        "zero_return_filtered": use_xyz_filter,
        "zero_return_points_ignored": zero_return_points_ignored,
        "ghost_nonzero_gt_points_ignored": ghost_nonzero_gt_points_ignored,
        "ghost_scans_unfiltered": ghost_scans_unfiltered,
        "split_verification_source": split_source,
        "canonical_split_name": canonical_name,
        "canonical_split_match": canonical_match,
        "official_split_verified": official_verified,
        "submittable": submittable,
        "num_gt_scans": len(target_keys),
        "num_evaluated_scans": evaluated,
        "missing_predictions": len(missing),
        "extra_predictions": len(extra),
        "metrics": metrics,
        "traversability_metrics": cm_trav.summary(trav_names),
    }
