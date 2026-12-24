"""Official 2D semantic segmentation evaluator (20-class RELLIS-3D + traversability mIoU)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rellis3d_devkit.ontology import Ontology


class ConfusionMatrix:
    """Fast vectorized N x N confusion matrix with an explicit invalid-prediction error counter."""

    def __init__(self, num_classes: int, *, ignore_index: int = 0) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        # Last column (index == num_classes) absorbs out-of-range predictions as pure FN errors
        self.mat = np.zeros((self.num_classes, self.num_classes + 1), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray, *, strict: bool = True) -> None:
        p = np.asarray(pred, dtype=np.int64).ravel()
        g = np.asarray(gt, dtype=np.int64).ravel()
        if p.shape != g.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")
        valid_gt = (g != self.ignore_index) & (g >= 0) & (g < self.num_classes)
        if not np.any(valid_gt):
            return
        p_v = p[valid_gt]
        g_v = g[valid_gt]
        in_range = (p_v >= 0) & (p_v < self.num_classes)
        if strict and not np.all(in_range):
            bad = sorted(set(p_v[~in_range].tolist()))[:10]
            raise ValueError(
                f"Predicted labels contain out-of-range class IDs {bad} (expected [0..{self.num_classes - 1}])."
            )
        p_mapped = np.where(in_range, p_v, self.num_classes)
        stride = self.num_classes + 1
        idx = g_v * stride + p_mapped
        self.mat += np.bincount(idx, minlength=self.num_classes * stride).reshape(
            self.num_classes, stride
        )

    def summary(self, class_names: list[str]) -> dict[str, Any]:
        sq = self.mat[:, : self.num_classes]
        tp = np.diag(sq).astype(np.float64)
        fp = sq.sum(axis=0).astype(np.float64) - tp
        # Include invalid-prediction column in fn (each invalid pred on a valid GT pixel is a miss)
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
        invalid_preds = int(self.mat[:, self.num_classes].sum())
        pixel_acc = float(tp.sum() / total_eval) if total_eval > 0 else 0.0
        miou = float(np.mean(valid_ious)) if valid_ious else 0.0
        return {
            "mIoU": round(miou, 6),
            "pixel_accuracy": round(pixel_acc, 6),
            "num_present_classes": len(valid_ious),
            "total_evaluated_pixels": total_eval,
            "invalid_prediction_pixels": invalid_preds,
            "per_class_iou": per_class_iou,
        }


def _collect_masks_rel(directory: Path) -> dict[str, Path]:
    root = directory.resolve()
    out: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".png", ".tif", ".tiff"):
            continue
        key = p.relative_to(root).with_suffix("").as_posix()
        if key in out:
            raise ValueError(f"Duplicate logical mask key '{key}' under {root}")
        out[key] = p
    return out


# Canonical official RELLIS-3D split manifests: filename -> (entry_count, sha256 of sorted normalized label keys).
CANONICAL_IMAGE_SPLITS: dict[str, tuple[int, str]] = {
    "train.lst": (3302, "00848eb79f8d8e84c1f6eb3114f907bf595455602c234df952331726a6ca9110"),
    "val.lst": (983, "53297005268f01038414de327ba75cd33ec428e6990b5b358a8fb43aa81a491a"),
    "test.lst": (1672, "1d371732ee36c03229fe988ebe64a9ea2a672c43d00191e6cccdf752b46c11a9"),
}

CANONICAL_LIDAR_SPLITS: dict[str, tuple[int, str]] = {
    "pt_train.lst": (7800, "4c479bef67d0357d149e031a4b2d0d523d5eff8a546b2b630c6e2dd041a0535c"),
    "pt_val.lst": (2413, "be3b875cc6da09b7d34271db6d81a1d427eb1a1e56a4d1af44d14b4c9eb297b9"),
    "pt_test.lst": (3343, "aa5a2cb4e5f84bf360a78aa2f5e45238f648eaa7596572e527a5b85499094a7b"),
}

# Canonical Basler RGB-D depth splits (same official frames with pylon_camera_node_depth folder).
CANONICAL_DEPTH_SPLITS: dict[str, tuple[int, str]] = {
    "train.lst": (3302, "28b09d892bc7eccda5699f8390cd16ebd725744ebe0876f6d1b956b68e060557"),
    "val.lst": (983, "99ab1662af502ad75435e7e55bf0fe691aa227184fa7d85f3e71d2b343509b06"),
    "test.lst": (1672, "6cce29e7657d75f58f04b85a19aa74bd5d8b9e10fbdc3de9dba93cc76ef88b88"),
}

# Canonical (input_key, label_key) pair SHA-256 digests (`<in_key>\t<lbl_key>`) for full manifest integrity.
CANONICAL_IMAGE_SPLIT_PAIRS: dict[str, tuple[int, str]] = {
    "train.lst": (3302, "78ac5393abe00c13e14e946661cf6e33a9d4f007a47073b8411518ab12a92697"),
    "val.lst": (983, "e50c0cebed581bcdb20849d70797a22c0d50e8ff6769b67385c53d4746a6fff5"),
    "test.lst": (1672, "e141efe3267b0ec2f5d55ee316530e0681bde3369a9ebb7dc22d5d1eaa259206"),
}

CANONICAL_LIDAR_SPLIT_PAIRS: dict[str, tuple[int, str]] = {
    "pt_train.lst": (7800, "2a73269edf9d8126262182d967aca9968758ac6291689b6b0b6528d62ce07571"),
    "pt_val.lst": (2413, "6c3b90161955292b863470bf6dcbcab8790d4b8514f9726af93d2eab9f2864e3"),
    "pt_test.lst": (3343, "e4ed86f31b0f40c771fa937ce5c6e270e1446b6ffbcecf5402443da5d78257f2"),
}

_KNOWN_MANIFEST_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".label", ".bin"}
)


def normalize_manifest_key(token: str) -> str:
    """Normalize a raw manifest path token into a logical relative key, stripping at most ONE known file suffix.

    Unlike chained ``Path.with_suffix("")`` calls, a dotted token such as ``000000.alt.label``
    becomes ``000000.alt`` and will never collapse onto ``000000``.
    """
    raw = str(token).strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    p = Path(raw)
    if p.suffix.lower() in _KNOWN_MANIFEST_SUFFIXES:
        raw = raw[: -len(p.suffix)]
    return raw


def compute_keyset_sha256(keys: Iterable[str]) -> str:
    """Compute canonical SHA-256 digest of already-normalized logical keys without stripping further suffixes."""
    norm = sorted({str(k).strip().replace("\\", "/") for k in keys})
    return hashlib.sha256("\n".join(norm).encode("utf-8")).hexdigest()


def load_manifest_pairs(manifest_path: str | Path) -> tuple[set[str], set[str], list[tuple[str, str]]]:
    """Load and validate ``(input_key, label_key)`` pairs from a RELLIS `.lst` split manifest.

    Rejects empty manifests, malformed lines, duplicate input keys, or duplicate label keys.
    """
    in_keys: set[str] = set()
    lbl_keys: set[str] = set()
    pairs: list[tuple[str, str]] = []
    for lineno, line in enumerate(Path(manifest_path).read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) != 2:
            raise ValueError(
                f"Expected 2 whitespace-separated tokens on line {lineno} of {manifest_path}, got {len(parts)}."
            )
        ik = normalize_manifest_key(parts[0])
        lk = normalize_manifest_key(parts[1])
        if ik in in_keys:
            raise ValueError(f"Duplicate input key '{ik}' in manifest {manifest_path}")
        if lk in lbl_keys:
            raise ValueError(f"Duplicate label key '{lk}' in manifest {manifest_path}")
        in_keys.add(ik)
        lbl_keys.add(lk)
        pairs.append((ik, lk))
    if not pairs:
        raise ValueError(f"Manifest {manifest_path} contains no keys.")
    return in_keys, lbl_keys, pairs


def classify_split_source(
    *,
    split_manifest: str | Path | None,
    expected_keys: Iterable[str] | None,
    resolved_keys: set[str] | None,
    canonical_splits: dict[str, tuple[int, str]],
    canonical_pairs: dict[str, tuple[int, str]] | None = None,
) -> tuple[str, str | None, bool, str | None]:
    """Distinguish canonical official RELLIS-3D split manifests (verified by exact key-set and
    input-label pair SHA-256) from custom manifests or caller key lists.
    """
    keyset_sha = compute_keyset_sha256(resolved_keys) if resolved_keys else None
    if split_manifest is not None:
        if resolved_keys is None:
            return "custom_manifest", None, False, keyset_sha
        pair_count: int | None = None
        pair_sha: str | None = None
        if canonical_pairs is not None:
            try:
                _in_k, _lbl_k, pairs = load_manifest_pairs(split_manifest)
            except (OSError, UnicodeDecodeError, ValueError):
                return "custom_manifest", None, False, keyset_sha
            pair_count = len(pairs)
            pair_sha = compute_keyset_sha256(f"{ik}\t{lk}" for ik, lk in pairs)

        def _matches(cname: str, exp_n: int, exp_sha: str) -> bool:
            if len(resolved_keys) != exp_n or keyset_sha != exp_sha:
                return False
            if canonical_pairs is not None:
                pspec = canonical_pairs.get(cname)
                if pspec is None or pair_count != pspec[0] or pair_sha != pspec[1]:
                    return False
            return True

        name = Path(split_manifest).name
        spec = canonical_splits.get(name)
        if spec is not None and _matches(name, spec[0], spec[1]):
            return "canonical_official_manifest", name, True, keyset_sha
        # Also allow matching by exact key-set + pair digest even if manifest file was renamed
        for cname, (exp_n, exp_sha) in canonical_splits.items():
            if _matches(cname, exp_n, exp_sha):
                return "canonical_official_manifest", cname, True, keyset_sha
        return "custom_manifest", None, False, keyset_sha
    if expected_keys is not None:
        if resolved_keys is not None:
            for cname, (exp_n, exp_sha) in canonical_splits.items():
                if len(resolved_keys) == exp_n and keyset_sha == exp_sha:
                    return "canonical_official_keyset", cname, True, keyset_sha
        return "caller_expected_keys", None, False, keyset_sha
    return "none", None, False, None


def load_manifest_keys(manifest_path: str | Path) -> set[str]:
    """Load expected relative keys (one per line; accepts RELLIS `.lst` format) from a split manifest."""
    keys: set[str] = set()
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        tok = s.split()[-1] if len(s.split()) >= 2 else s.split()[0]
        k = normalize_manifest_key(tok)
        if k in keys:
            raise ValueError(f"Duplicate key '{k}' in manifest {manifest_path}")
        keys.add(k)
    if not keys:
        raise ValueError(f"Manifest {manifest_path} contains no keys.")
    return keys


def evaluate_segmentation_dirs(
    pred_dir: str | Path,
    gt_dir: str | Path,
    *,
    raw_gt_ids: bool = True,
    raw_pred_ids: bool = False,
    expected_keys: Iterable[str] | None = None,
    split_manifest: str | Path | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Evaluate predicted 2D semantic masks against RELLIS-3D GT masks keyed by relative path.

    To produce an officially ``submittable=True`` report, provide ``split_manifest`` or
    ``expected_keys`` so evaluation is bound to a verified split with zero missing/extra files.
    """
    ont = Ontology.load()
    gt_map = _collect_masks_rel(Path(gt_dir))
    pred_map = _collect_masks_rel(Path(pred_dir))
    if not gt_map:
        raise ValueError(f"No GT mask PNGs found in {gt_dir}")

    official_keys: set[str] | None = None
    if split_manifest is not None:
        official_keys = load_manifest_keys(split_manifest)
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
        raise ValueError(
            f"Missing {len(missing)} prediction masks (first 5: {missing[:5]}). "
            "Use strict=False for partial evaluation."
        )
    if strict and extra:
        raise ValueError(
            f"Found {len(extra)} unexpected prediction masks (first 5: {extra[:5]})."
        )

    cm = ConfusionMatrix(ont.num_classes, ignore_index=ont.ignore_index)
    cm_trav = ConfusionMatrix(len(ont.traversability_groups), ignore_index=0)
    trav_names = [ont.traversability_groups[i] for i in sorted(ont.traversability_groups)]

    evaluated = 0
    for key in target_keys:
        if key not in pred_map:
            continue
        with Image.open(gt_map[key]) as gim:
            gt_arr = np.asarray(gim, dtype=np.int64)
        with Image.open(pred_map[key]) as pim:
            pred_arr = np.asarray(pim, dtype=np.int64)
        if gt_arr.ndim != 2:
            raise ValueError(f"GT mask '{key}' must be single-channel 2D, got shape {gt_arr.shape}.")
        if pred_arr.ndim != 2:
            raise ValueError(f"Predicted mask '{key}' must be single-channel 2D, got shape {pred_arr.shape}.")

        gt_c = ont.raw_to_contiguous(gt_arr, strict=strict) if raw_gt_ids else gt_arr
        pred_c = ont.raw_to_contiguous(pred_arr, strict=strict) if raw_pred_ids else pred_arr

        cm.update(pred_c, gt_c, strict=strict)
        # For traversability, preserve out-of-range predictions as invalid (-1) so they never get credit
        in_rng = (pred_c >= 0) & (pred_c < ont.num_classes)
        pred_t = np.where(in_rng, ont.to_traversability(np.where(in_rng, pred_c, 0)), -1)
        cm_trav.update(pred_t, ont.to_traversability(gt_c), strict=False)
        evaluated += 1

    metrics = cm.summary(ont.class_names)
    trav_metrics = cm_trav.summary(trav_names)
    split_source, canonical_name, canonical_match, keyset_sha = classify_split_source(
        split_manifest=split_manifest,
        expected_keys=expected_keys,
        resolved_keys=official_keys,
        canonical_splits=CANONICAL_IMAGE_SPLITS,
        canonical_pairs=CANONICAL_IMAGE_SPLIT_PAIRS,
    )
    caller_split_complete = bool(
        official_keys is not None
        and len(missing) == 0
        and len(extra) == 0
        and evaluated == len(official_keys)
    )
    official_verified = bool(canonical_match and caller_split_complete)
    submittable = bool(
        strict
        and official_verified
        and metrics["total_evaluated_pixels"] > 0
        and metrics["invalid_prediction_pixels"] == 0
    )
    return {
        "task": "semantic_segmentation_2d",
        "strict": bool(strict),
        "split_verification_source": split_source,
        "split_keyset_sha256": keyset_sha,
        "canonical_split_name": canonical_name,
        "canonical_split_match": canonical_match,
        "caller_split_complete": caller_split_complete,
        "official_split_verified": official_verified,
        "submittable": submittable,
        "num_gt_frames": len(target_keys),
        "num_evaluated_frames": evaluated,
        "missing_predictions": len(missing),
        "extra_predictions": len(extra),
        "metrics": metrics,
        "traversability_metrics": trav_metrics,
    }
