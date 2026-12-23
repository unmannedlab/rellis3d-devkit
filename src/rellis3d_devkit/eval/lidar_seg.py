"""Official 3D LiDAR SemanticKITTI `.label` semantic segmentation evaluator for RELLIS-3D."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rellis3d_devkit.eval.segmentation import ConfusionMatrix
from rellis3d_devkit.io.sequence import load_semantickitti_label
from rellis3d_devkit.ontology import Ontology


def _collect_labels(directory: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(directory.rglob("*.label")) if p.is_file()}


def evaluate_lidar_segmentation_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    *,
    raw_gt_ids: bool = True,
    raw_pred_ids: bool = True,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate predicted 3D `.label` files against RELLIS-3D Ouster/Velodyne GT `.label` files."""
    ont = Ontology.load()
    gt_map = _collect_labels(Path(gt_dir))
    pred_map = _collect_labels(Path(pred_dir))
    if not gt_map:
        raise ValueError(f"No GT `.label` files found in {gt_dir}")

    missing = sorted(set(gt_map.keys()) - set(pred_map.keys()))
    if strict and missing:
        raise ValueError(
            f"Missing {len(missing)} predicted `.label` files (first 5: {missing[:5]})."
        )

    cm = ConfusionMatrix(ont.num_classes, ignore_index=ont.ignore_index)
    cm_trav = ConfusionMatrix(len(ont.traversability_groups), ignore_index=0)
    trav_names = [ont.traversability_groups[i] for i in sorted(ont.traversability_groups)]

    evaluated = 0
    for stem, gt_p in gt_map.items():
        if stem not in pred_map:
            continue
        gt_raw = load_semantickitti_label(gt_p).astype(np.int64)
        pred_raw = load_semantickitti_label(pred_map[stem]).astype(np.int64)
        if gt_raw.shape != pred_raw.shape:
            raise ValueError(f"Point count mismatch on '{stem}': pred {pred_raw.shape} vs gt {gt_raw.shape}")

        gt_c = ont.raw_to_contiguous(gt_raw, strict=strict) if raw_gt_ids else gt_raw
        pred_c = ont.raw_to_contiguous(pred_raw, strict=strict) if raw_pred_ids else pred_raw
        cm.update(pred_c, gt_c)
        cm_trav.update(ont.to_traversability(pred_c), ont.to_traversability(gt_c))
        evaluated += 1

    metrics = cm.summary(ont.class_names)
    metrics["total_evaluated_points"] = metrics.pop("total_evaluated_pixels")
    return {
        "task": "semantic_segmentation_3d",
        "strict": bool(strict),
        "submittable": bool(strict and len(missing) == 0 and evaluated > 0),
        "num_gt_scans": len(gt_map),
        "num_evaluated_scans": evaluated,
        "missing_predictions": len(missing),
        "metrics": metrics,
        "traversability_metrics": cm_trav.summary(trav_names),
    }
