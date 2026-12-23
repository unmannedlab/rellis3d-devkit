"""Standardized RELLIS-3D benchmark report builder and strict JSON schema validator."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED_DATASET = "RELLIS-3D"
VALID_TASKS = {
    "semantic_segmentation_2d",
    "semantic_segmentation_3d",
    "depth_estimation",
    "odometry",
}
REQUIRED_REPORT_FIELDS = {
    "dataset",
    "devkit_version",
    "task",
    "method_name",
    "timestamp_utc",
    "submittable",
    "provenance",
    "results",
}


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_finite_recursive(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"Non-finite float at '{path}': {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_recursive(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite_recursive(v, f"{path}[{i}]", errors)


def build_benchmark_report(
    task: str,
    results: dict[str, Any],
    *,
    method_name: str = "unnamed",
    modalities: list[str] | None = None,
    provenance: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    from rellis3d_devkit import __version__

    if task not in VALID_TASKS:
        raise ValueError(f"Unknown task '{task}'. Expected one of {sorted(VALID_TASKS)}.")
    submittable = bool(results.get("submittable", True)) and bool(results.get("strict", True))
    return {
        "dataset": EXPECTED_DATASET,
        "devkit_version": __version__,
        "task": task,
        "method_name": method_name,
        "modalities": modalities or [],
        "submittable": submittable,
        "provenance": provenance or {},
        "notes": notes,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def validate_report(
    path: str | Path, *, require_submittable: bool = True
) -> tuple[bool, list[str]]:
    """Validate a benchmark submission JSON against the RELLIS-3D schema."""
    errors: list[str] = []
    p = Path(path)
    if not p.is_file():
        return False, [f"Report file does not exist: {p}"]
    try:
        data = json.loads(
            p.read_text(encoding="utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-standard JSON constant: {c}")),
        )
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        return False, [f"Failed to parse strict JSON: {exc}"]

    if not isinstance(data, dict):
        return False, ["Top-level JSON must be an object."]
    missing = REQUIRED_REPORT_FIELDS - set(data.keys())
    if missing:
        errors.append(f"Missing required keys: {sorted(missing)}")
    if data.get("dataset") != EXPECTED_DATASET:
        errors.append(f"Unexpected dataset '{data.get('dataset')}', expected '{EXPECTED_DATASET}'.")

    task = data.get("task")
    if task not in VALID_TASKS:
        errors.append(f"Unsupported task '{task}'.")

    results = data.get("results")
    if not isinstance(results, dict) or not results:
        return False, errors + ["'results' must be a non-empty JSON object."]
    if results.get("task") != task:
        errors.append(f"results.task ({results.get('task')!r}) != task ({task!r}).")

    if require_submittable and (
        data.get("submittable") is not True or results.get("submittable") is not True
    ):
        errors.append("Report is not marked submittable=True.")

    _check_finite_recursive(data, "$", errors)

    if task in ("semantic_segmentation_2d", "semantic_segmentation_3d"):
        miou = results.get("metrics", {}).get("mIoU")
        if not _is_number(miou) or not (0.0 <= float(miou) <= 1.0):
            errors.append(f"mIoU out of [0, 1]: {miou!r}")
        if require_submittable and results.get("missing_predictions") != 0:
            errors.append(f"missing_predictions must be 0, got {results.get('missing_predictions')!r}")
    elif task == "depth_estimation":
        mae = results.get("metrics", {}).get("mae_m")
        if not _is_number(mae) or float(mae) < 0.0:
            errors.append(f"mae_m must be >= 0, got {mae!r}")
    elif task == "odometry":
        rmse = results.get("ate_3d", {}).get("rmse_m")
        if not _is_number(rmse) or float(rmse) < 0.0:
            errors.append(f"ate_3d.rmse_m must be >= 0, got {rmse!r}")

    return len(errors) == 0, errors
