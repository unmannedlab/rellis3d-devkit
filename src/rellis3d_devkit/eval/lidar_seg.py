"""Official 3D LiDAR SemanticKITTI `.label` semantic segmentation evaluator for RELLIS-3D."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from rellis3d_devkit.eval.segmentation import ConfusionMatrix, load_manifest_keys
from rellis3d_devkit.io.sequence import load_semantickitti_label
from rellis3d_devkit.ontology import Ontology


def _collect_labels_rel(directory: Path) -> dict[str, Path]:
    root = directory.resolve()
    out: dict[str, Path] = {}
    for p in sorted(root.rglob("*.label")):
        if not p.is_file():
            continue
        key = p.relative_to(root).with_suffix("").as_posix()
        if key in out:
            raise ValueError(f"Duplicate logical label key '{key}' under {root}")
        out[key] = p
    return out


def evaluate_lidar_segmentation_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    *,
    raw_gt_ids: bool = True,
    raw_pred_ids: bool = True,
    expected_keys: Iterable[str] | None = None,
    split_manifest: str | Path | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate predicted 3D `.label` files against RELLIS-3D Ouster/Velodyne GT keyed by relative path."""
    ont = Ontology.load()
    gt_map = _collect_labels_rel(Path(gt_dir))
    pred_map = _collect_labels_rel(Path(pred_dir))
    if not gt_map:
        raise ValueError(f"No GT `.label` files found in {gt_dir}")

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

    evaluated = 0
    for key in target_keys:
        if key not in pred_map:
            continue
        gt_raw = load_semantickitti_label(gt_map[key]).astype(np.int64)
        pred_raw = load_semantickitti_label(pred_map[key]).astype(np.int64)
        if gt_raw.shape != pred_raw.shape:
            raise ValueError(f"Point count mismatch on '{key}': pred {pred_raw.shape} vs gt {gt_raw.shape}")

        gt_c = ont.raw_to_contiguous(gt_raw, strict=strict) if raw_gt_ids else gt_raw
        pred_c = ont.raw_to_contiguous(pred_raw, strict=strict) if raw_pred_ids else pred_raw

        cm.update(pred_c, gt_c, strict=strict)
        in_rng = (pred_c >= 0) & (pred_c < ont.num_classes)
        pred_t = np.where(in_rng, ont.to_traversability(np.where(in_rng, pred_c, 0)), -1)
        cm_trav.update(pred_t, ont.to_traversability(gt_c), strict=False)
        evaluated += 1

    metrics = cm.summary(ont.class_names)
    metrics["total_evaluated_points"] = metrics.pop("total_evaluated_pixels")
    metrics["invalid_prediction_points"] = metrics.pop("invalid_prediction_pixels")
    official_verified = bool(
        official_keys is not None
        and len(missing) == 0
        and len(extra) == 0
        and evaluated == len(official_keys)
    )
    submittable = bool(
        strict
        and official_verified
        and metrics["total_evaluated_points"] > 0
        and metrics["invalid_prediction_points"] == 0
    )
    return {
        "task": "semantic_segmentation_3d",
        "strict": bool(strict),
        "official_split_verified": official_verified,
        "submittable": submittable,
        "num_gt_scans": len(target_keys),
        "num_evaluated_scans": evaluated,
        "missing_predictions": len(missing),
        "extra_predictions": len(extra),
        "metrics": metrics,
        "traversability_metrics": cm_trav.summary(trav_names),
    }
