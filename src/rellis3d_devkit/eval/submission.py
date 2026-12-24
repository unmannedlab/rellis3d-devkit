"""Standardized RELLIS-3D benchmark report builder, atomic writer, and strict JSON schema validator."""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rellis3d_devkit.eval.depth import (
    MIN_OFFICIAL_DEPTH_COVERAGE_PCT,
    OFFICIAL_DEPTH_MAX_M,
    OFFICIAL_DEPTH_MIN_M,
)
from rellis3d_devkit.eval.segmentation import (
    CANONICAL_DEPTH_SPLITS,
    CANONICAL_IMAGE_SPLITS,
    CANONICAL_LIDAR_SPLITS,
)

EXPECTED_DATASET = "RELLIS-3D"
SCHEMA_VERSION = "1.0"
VALID_TASKS = {
    "semantic_segmentation_2d",
    "semantic_segmentation_3d",
    "depth_estimation",
    "odometry",
}
REQUIRED_REPORT_FIELDS = {
    "schema_version",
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
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _check_finite_recursive(obj: Any, path: str, errors: list[str]) -> None:
    """Iteratively verify all floats in a decoded JSON structure are finite (never hits RecursionError)."""
    stack: list[tuple[Any, str]] = [(obj, path)]
    while stack:
        cur, p = stack.pop()
        if isinstance(cur, bool):
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                errors.append(f"Non-finite float at '{p}': {cur}")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                stack.append((v, f"{p}.{k}"))
        elif isinstance(cur, list):
            for i, v in enumerate(cur):
                stack.append((v, f"{p}[{i}]"))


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
    # Missing safety flags MUST default to False, never True
    submittable = bool(results.get("submittable", False)) and bool(results.get("strict", False))
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": EXPECTED_DATASET,
        "devkit_version": __version__,
        "task": task,
        "method_name": str(method_name),
        "modalities": list(modalities or []),
        "submittable": submittable,
        "provenance": dict(provenance or {}),
        "notes": str(notes),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    """Atomically write benchmark report JSON (same-dir temp file + fsync + os.replace)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out


def _validate_canonical_split_fields(
    results: dict[str, Any],
    *,
    canonical_tables: tuple[dict[str, tuple[int, str]], ...],
    count_gt_key: str,
    count_eval_key: str,
    task_label: str,
    errors: list[str],
) -> None:
    """Cross-check canonical split name, key-set SHA-256, expected count, evaluated count, and completeness."""
    if results.get("missing_predictions") != 0 or results.get("extra_predictions") != 0:
        errors.append("missing_predictions and extra_predictions must both be 0.")
    if results.get("caller_split_complete") is not True:
        errors.append(f"caller_split_complete must be True for official {task_label} submission.")
    if results.get("official_split_verified") is not True:
        errors.append(f"official_split_verified must be True for official {task_label} submission.")
    if results.get("canonical_split_match") is not True:
        errors.append(f"canonical_split_match must be True for official {task_label} submission.")

    cname = results.get("canonical_split_name")
    got_sha = results.get("split_keyset_sha256")
    if not isinstance(cname, str) or not cname:
        errors.append(f"canonical_split_name must be a valid official split name for {task_label}.")
        return
    if not isinstance(got_sha, str) or len(got_sha) != 64:
        errors.append(f"split_keyset_sha256 must be a 64-char SHA-256 hex digest for {task_label}.")
        return

    matched_spec: tuple[int, str] | None = None
    for tbl in canonical_tables:
        spec = tbl.get(cname)
        if spec is not None and spec[1] == got_sha:
            matched_spec = spec
            break
    if matched_spec is None:
        errors.append(
            f"canonical_split_name={cname!r} and split_keyset_sha256={got_sha[:12]!r} "
            f"do not match any canonical official {task_label} split digest."
        )
        return

    exp_count, _exp_sha = matched_spec
    if not _is_int(results.get(count_gt_key)) or results.get(count_gt_key) != exp_count:
        errors.append(
            f"{count_gt_key}={results.get(count_gt_key)!r} != canonical integer {cname} count {exp_count}."
        )
    if not _is_int(results.get(count_eval_key)) or results.get(count_eval_key) != exp_count:
        errors.append(
            f"{count_eval_key}={results.get(count_eval_key)!r} != canonical integer {cname} count {exp_count}."
        )


def validate_report(
    path: str | Path, *, require_submittable: bool = True
) -> tuple[bool, list[str]]:
    """Strictly validate a benchmark submission JSON against the RELLIS-3D v1.0 schema."""
    errors: list[str] = []
    p = Path(path)
    if not p.is_file():
        return False, [f"Report file does not exist: {p}"]
    try:
        data = json.loads(
            p.read_text(encoding="utf-8"),
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-standard JSON constant: {c}")),
        )
    except (OSError, UnicodeDecodeError, ValueError, RecursionError, json.JSONDecodeError) as exc:
        return False, [f"Failed to parse strict JSON: {exc}"]

    if not isinstance(data, dict):
        return False, ["Top-level JSON must be an object."]

    missing = REQUIRED_REPORT_FIELDS - set(data.keys())
    if missing:
        errors.append(f"Missing required keys: {sorted(missing)}")

    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"Unsupported schema_version: {data.get('schema_version')!r} (expected {SCHEMA_VERSION!r}).")
    if data.get("dataset") != EXPECTED_DATASET:
        errors.append(f"Unexpected dataset '{data.get('dataset')}', expected '{EXPECTED_DATASET}'.")
    if not isinstance(data.get("devkit_version"), str) or not data["devkit_version"].strip():
        errors.append("'devkit_version' must be a non-empty string.")
    if not isinstance(data.get("method_name"), str) or not data["method_name"].strip():
        errors.append("'method_name' must be a non-empty string.")
    if not isinstance(data.get("submittable"), bool):
        errors.append("'submittable' must be a boolean.")
    if not isinstance(data.get("provenance"), dict):
        errors.append("'provenance' must be a JSON object.")

    ts_raw = data.get("timestamp_utc")
    if not isinstance(ts_raw, str):
        errors.append("'timestamp_utc' must be an ISO-8601 string.")
    else:
        try:
            datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        except ValueError:
            errors.append(f"Invalid ISO-8601 timestamp_utc: {ts_raw!r}")

    task = data.get("task")
    if not isinstance(task, str) or task not in VALID_TASKS:
        errors.append(f"Unsupported task '{task}'.")

    results = data.get("results")
    if not isinstance(results, dict) or not results:
        return False, errors + ["'results' must be a non-empty JSON object."]
    if results.get("task") != task:
        errors.append(f"results.task ({results.get('task')!r}) != task ({task!r}).")
    if not isinstance(results.get("strict"), bool):
        errors.append("'results.strict' must be an explicit boolean.")
    if not isinstance(results.get("submittable"), bool):
        errors.append("'results.submittable' must be an explicit boolean.")

    if require_submittable and (
        data.get("submittable") is not True
        or results.get("submittable") is not True
        or results.get("strict") is not True
    ):
        errors.append("Official submission requires top-level and results 'submittable=True' and 'strict=True'.")

    _check_finite_recursive(data, "$", errors)

    if task == "semantic_segmentation_2d":
        m = results.get("metrics")
        if not isinstance(m, dict):
            errors.append("semantic_segmentation_2d missing 'metrics' object.")
        else:
            miou = m.get("mIoU")
            if not _is_number(miou) or not (0.0 <= float(miou) <= 1.0):
                errors.append(f"mIoU out of [0, 1]: {miou!r}")
            pix = m.get("total_evaluated_pixels")
            if not _is_int(pix) or pix <= 0:
                errors.append(f"total_evaluated_pixels must be integer > 0, got {pix!r}")
            if require_submittable and m.get("invalid_prediction_pixels") != 0:
                errors.append(f"invalid_prediction_pixels must be 0, got {m.get('invalid_prediction_pixels')!r}")
        for k in ("num_gt_frames", "num_evaluated_frames"):
            if not _is_int(results.get(k)) or results[k] <= 0:
                errors.append(f"'{k}' must be integer > 0, got {results.get(k)!r}")
        if require_submittable:
            _validate_canonical_split_fields(
                results,
                canonical_tables=(CANONICAL_IMAGE_SPLITS,),
                count_gt_key="num_gt_frames",
                count_eval_key="num_evaluated_frames",
                task_label="2D",
                errors=errors,
            )

    elif task == "semantic_segmentation_3d":
        m = results.get("metrics")
        if not isinstance(m, dict):
            errors.append("semantic_segmentation_3d missing 'metrics' object.")
        else:
            miou = m.get("mIoU")
            if not _is_number(miou) or not (0.0 <= float(miou) <= 1.0):
                errors.append(f"mIoU out of [0, 1]: {miou!r}")
            pts = m.get("total_evaluated_points")
            if not _is_int(pts) or pts <= 0:
                errors.append(f"total_evaluated_points must be integer > 0, got {pts!r}")
            if require_submittable and m.get("invalid_prediction_points") != 0:
                errors.append(f"invalid_prediction_points must be 0, got {m.get('invalid_prediction_points')!r}")
        for k in ("num_gt_scans", "num_evaluated_scans"):
            if not _is_int(results.get(k)) or results[k] <= 0:
                errors.append(f"'{k}' must be integer > 0, got {results.get(k)!r}")
        if require_submittable:
            _validate_canonical_split_fields(
                results,
                canonical_tables=(CANONICAL_LIDAR_SPLITS,),
                count_gt_key="num_gt_scans",
                count_eval_key="num_evaluated_scans",
                task_label="3D",
                errors=errors,
            )
            if results.get("evaluation_protocol") != "xyz_zero_return_filtered":
                errors.append(
                    "Official 3D submission requires evaluation_protocol='xyz_zero_return_filtered'."
                )
            if results.get("zero_return_filtered") is not True:
                errors.append("Official 3D submission requires zero_return_filtered=True.")
            if results.get("legacy_submittable") is not False:
                errors.append("Official 3D submission requires explicit legacy_submittable=False.")
            if results.get("ghost_scans_unfiltered"):
                errors.append("Unfiltered startup ghost scans present; supply --points-dir for official 3D submission.")

    elif task == "depth_estimation":
        m = results.get("metrics")
        if not isinstance(m, dict):
            errors.append("depth_estimation missing 'metrics' object.")
        else:
            for k in ("mae_m", "rmse_m"):
                if not _is_number(m.get(k)) or float(m[k]) < 0.0:
                    errors.append(f"metrics.{k} must be finite >= 0, got {m.get(k)!r}")
            if not _is_int(m.get("n")) or m["n"] <= 0:
                errors.append(f"metrics.n must be integer > 0, got {m.get('n')!r}")
        for k in ("num_gt_frames", "num_evaluated_frames"):
            if not _is_int(results.get(k)) or results[k] <= 0:
                errors.append(f"'{k}' must be integer > 0, got {results.get(k)!r}")
        cov = results.get("coverage_pct")
        if not _is_number(cov) or not (0.0 <= float(cov) <= 100.0):
            errors.append(f"coverage_pct out of [0, 100]: {cov!r}")
        raw_req_cov = results.get("min_coverage_pct_required", MIN_OFFICIAL_DEPTH_COVERAGE_PCT)
        if not _is_number(raw_req_cov) or not (0.0 <= float(raw_req_cov) <= 100.0):
            errors.append(f"min_coverage_pct_required must be a finite number in [0, 100], got {raw_req_cov!r}")
            req_cov = MIN_OFFICIAL_DEPTH_COVERAGE_PCT
        else:
            req_cov = max(MIN_OFFICIAL_DEPTH_COVERAGE_PCT, float(raw_req_cov))

        if require_submittable:
            # Exact canonical depth evaluation range (1.5 m - 40.0 m; no endpoint tolerance!)
            min_d = results.get("min_depth_m")
            max_d = results.get("max_depth_m")
            if (
                not _is_number(min_d)
                or not _is_number(max_d)
                or float(min_d) != OFFICIAL_DEPTH_MIN_M
                or float(max_d) != OFFICIAL_DEPTH_MAX_M
            ):
                errors.append(
                    f"Official depth submission requires exact canonical range "
                    f"[{OFFICIAL_DEPTH_MIN_M}, {OFFICIAL_DEPTH_MAX_M}] m, got [{min_d!r}, {max_d!r}]."
                )
            # Reconcile exact unrounded pixel counts, physical frame-pixel bounds, coverage_ok, metrics.n, and 95% floor
            tot_gt = results.get("total_gt_pixels")
            tot_val = results.get("total_valid_pixels")
            n_eval = results.get("num_evaluated_frames")
            if results.get("coverage_ok") is not True:
                errors.append("Official depth submission requires coverage_ok=True.")
            if not _is_int(tot_gt) or tot_gt <= 0:
                errors.append(f"total_gt_pixels must be integer > 0, got {tot_gt!r}")
            if not _is_int(tot_val) or tot_val <= 0:
                errors.append(f"total_valid_pixels must be integer > 0, got {tot_val!r}")
            if _is_int(tot_gt) and tot_gt > 0 and _is_int(tot_val) and tot_val > 0:
                max_possible_px = (n_eval * (1920 * 1200)) if (_is_int(n_eval) and n_eval > 0) else None
                if _is_int(n_eval) and n_eval > 0 and tot_gt < n_eval:
                    errors.append(
                        f"total_gt_pixels ({tot_gt}) < num_evaluated_frames ({n_eval}); impossible for evaluated frames."
                    )
                if max_possible_px is not None and tot_gt > max_possible_px:
                    errors.append(
                        f"total_gt_pixels ({tot_gt}) exceeds maximum Basler frame pixel bound ({max_possible_px})."
                    )
                if tot_val > tot_gt:
                    errors.append(f"total_valid_pixels ({tot_val}) exceeds total_gt_pixels ({tot_gt}).")
                if isinstance(m, dict) and _is_int(m.get("n")) and m["n"] != tot_val:
                    errors.append(f"metrics.n ({m['n']}) != total_valid_pixels ({tot_val}).")
                # Only convert to float once bounded below Basler max pixel ceiling (safe from OverflowError)
                if max_possible_px is None or tot_gt <= max_possible_px:
                    try:
                        exact_cov = 100.0 * float(tot_val) / float(tot_gt)
                    except OverflowError:
                        errors.append("Depth pixel counts overflow float64.")
                    else:
                        if _is_number(cov) and abs(float(cov) - exact_cov) > 1e-4:
                            errors.append(
                                f"coverage_pct ({cov}) inconsistent with pixel counts ({tot_val}/{tot_gt} = {exact_cov:.4f}%)."
                            )
                        if tot_val * 100 < 95 * tot_gt or (100.0 * float(tot_val) < req_cov * float(tot_gt)):
                            errors.append(
                                f"Exact pixel coverage {exact_cov:.6f}% ({tot_val}/{tot_gt}) < required {req_cov}%."
                            )
            elif _is_number(cov) and float(cov) < req_cov:
                errors.append(f"coverage_pct {cov} < required {req_cov}.")

            _validate_canonical_split_fields(
                results,
                canonical_tables=(CANONICAL_DEPTH_SPLITS, CANONICAL_IMAGE_SPLITS),
                count_gt_key="num_gt_frames",
                count_eval_key="num_evaluated_frames",
                task_label="depth",
                errors=errors,
            )

    elif task == "odometry":
        ate = results.get("ate_3d")
        if not isinstance(ate, dict) or not _is_number(ate.get("rmse_m")) or float(ate["rmse_m"]) < 0.0:
            errors.append("odometry missing valid 'ate_3d.rmse_m'.")
        rpe_t = results.get("rpe_trans")
        rpe_r = results.get("rpe_rot")
        if not isinstance(rpe_t, dict) or not _is_number(rpe_t.get("rmse_m")) or float(rpe_t["rmse_m"]) < 0.0:
            errors.append("odometry missing valid 'rpe_trans.rmse_m'.")
        if not isinstance(rpe_r, dict) or not _is_number(rpe_r.get("rmse_deg")) or float(rpe_r["rmse_deg"]) < 0.0:
            errors.append("odometry missing valid 'rpe_rot.rmse_deg'.")
        cov = results.get("coverage_ratio")
        if not _is_number(cov) or not (0.0 < float(cov) <= 1.0):
            errors.append(f"odometry coverage_ratio must be in (0, 1], got {cov!r}")
        elif require_submittable and float(cov) < 0.95:
            errors.append(f"odometry coverage_ratio {cov} < 0.95 required.")
        if require_submittable and results.get("endpoints_covered") is not True:
            errors.append("odometry endpoints_covered must be True for official submission.")

    return len(errors) == 0, errors
