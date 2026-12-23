"""Official 2D semantic segmentation evaluator (20-class RELLIS-3D + traversability mIoU)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rellis3d_devkit.ontology import Ontology


class ConfusionMatrix:
    """Fast vectorized N x N confusion matrix for semantic segmentation."""

    def __init__(self, num_classes: int, *, ignore_index: int = 0) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.mat = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        p = np.asarray(pred, dtype=np.int64).ravel()
        g = np.asarray(gt, dtype=np.int64).ravel()
        if p.shape != g.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
        valid = (g != self.ignore_index) & (g >= 0) & (g < self.num_classes)
        p_v = np.clip(p[valid], 0, self.num_classes - 1)
        g_v = g[valid]
        idx = g_v * self.num_classes + p_v
        self.mat += np.bincount(idx, minlength=self.num_classes * self.num_classes).reshape(
            self.num_classes, self.num_classes
        )

    def summary(self, class_names: list[str]) -> dict[str, Any]:
        tp = np.diag(self.mat).astype(np.float64)
        fp = self.mat.sum(axis=0).astype(np.float64) - tp
        fn = self.mat.sum(axis=1).astype(np.float64) - tp
        denom = tp + fp + fn

        per_class_iou: dict[str, float | None] = {}
        valid_ious: list[float] = []
        for cid, name in enumerate(class_names):
            if cid == self.ignore_index:
                continue
            if denom[cid] > 0:
                val = float(tp[cid] / denom[cid])
                per_class_iou[name] = round(val, 6)
                valid_ious.append(val)
            else:
                per_class_iou[name] = None

        total_eval = int(self.mat.sum())
        pixel_acc = float(tp.sum() / total_eval) if total_eval > 0 else 0.0
        miou = float(np.mean(valid_ious)) if valid_ious else 0.0
        return {
            "mIoU": round(miou, 6),
            "pixel_accuracy": round(pixel_acc, 6),
            "num_present_classes": len(valid_ious),
            "total_evaluated_pixels": total_eval,
            "per_class_iou": per_class_iou,
        }


def _collect_masks(directory: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(directory.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".png", ".tif", ".tiff"):
            continue
        if p.stem not in out or p.suffix.lower() == ".png":
            out[p.stem] = p
    return out


def evaluate_segmentation_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    *,
    raw_gt_ids: bool = True,
    raw_pred_ids: bool = False,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate a directory of predicted 2D semantic masks against RELLIS-3D GT masks."""
    ont = Ontology.load()
    gt_map = _collect_masks(Path(gt_dir))
    pred_map = _collect_masks(Path(pred_dir))
    if not gt_map:
        raise ValueError(f"No GT mask PNGs found in {gt_dir}")

    missing = sorted(set(gt_map.keys()) - set(pred_map.keys()))
    if strict and missing:
        raise ValueError(
            f"Missing {len(missing)} prediction masks (first 5: {missing[:5]}). "
            "Use strict=False for partial evaluation."
        )

    cm = ConfusionMatrix(ont.num_classes, ignore_index=ont.ignore_index)
    cm_trav = ConfusionMatrix(len(ont.traversability_groups), ignore_index=0)
    trav_names = [ont.traversability_groups[i] for i in sorted(ont.traversability_groups)]

    evaluated = 0
    for stem, gt_p in gt_map.items():
        if stem not in pred_map:
            continue
        with Image.open(gt_p) as gim:
            gt_arr = np.asarray(gim, dtype=np.int64)
        with Image.open(pred_map[stem]) as pim:
            pred_arr = np.asarray(pim, dtype=np.int64)
        if gt_arr.ndim == 3:
            gt_arr = gt_arr[:, :, 0]
        if pred_arr.ndim == 3:
            pred_arr = pred_arr[:, :, 0]

        gt_c = ont.raw_to_contiguous(gt_arr, strict=strict) if raw_gt_ids else gt_arr
        pred_c = ont.raw_to_contiguous(pred_arr, strict=strict) if raw_pred_ids else pred_arr
        if strict and (pred_c.min() < 0 or pred_c.max() >= ont.num_classes):
            raise ValueError(f"Predicted mask '{stem}' contains out-of-range class IDs.")

        cm.update(pred_c, gt_c)
        cm_trav.update(ont.to_traversability(pred_c), ont.to_traversability(gt_c))
        evaluated += 1

    metrics = cm.summary(ont.class_names)
    trav_metrics = cm_trav.summary(trav_names)
    return {
        "task": "semantic_segmentation_2d",
        "strict": bool(strict),
        "submittable": bool(strict and len(missing) == 0 and evaluated > 0),
        "num_gt_frames": len(gt_map),
        "num_evaluated_frames": evaluated,
        "missing_predictions": len(missing),
        "metrics": metrics,
        "traversability_metrics": trav_metrics,
    }
