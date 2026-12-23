"""Release-gate dataset integrity, calibration, ontology, and alignment auditor for RELLIS-3D."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rellis3d_devkit.calibration import Calibration
from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.io.sequence import RellisSequence
from rellis3d_devkit.ontology import Ontology
from rellis3d_devkit.registry import list_sequences


def _check(name: str, status: str, detail: str, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"check": name, "status": status, "detail": detail, "metrics": metrics or {}}


def run_dataset_audit(data_root: str | Path | None = None) -> dict[str, Any]:
    """Audit bundled calibration/ontology invariants and local RELLIS-3D data integrity."""
    checks: list[dict[str, Any]] = []

    # 1. Bundled calibration SE(3) & vel2os1 sign check
    cal = Calibration.load()
    max_ortho_err = 0.0
    for f in cal.frames:
        T = cal.get_transform("os1_lidar", f)
        err = float(np.max(np.abs(T[:3, :3].T @ T[:3, :3] - np.eye(3))))
        max_ortho_err = max(max_ortho_err, err)
    T_os1_vel = cal.get_transform("os1_lidar", "velodyne")
    vel_tz = float(T_os1_vel[2, 3])
    if max_ortho_err < 1e-6 and vel_tz < 0.0:
        checks.append(
            _check(
                "calibration_invariants",
                "PASS",
                "All SE(3) frames orthonormal and T_os1_vel.t_z < 0 (non-inverted).",
                {"max_ortho_err": round(max_ortho_err, 9), "T_os1_vel_tz_m": round(vel_tz, 4)},
            )
        )
    else:
        checks.append(
            _check(
                "calibration_invariants",
                "FAIL",
                f"Calibration invariant violation: max_ortho_err={max_ortho_err}, vel_tz={vel_tz}",
            )
        )

    # 2. Ontology raw <-> contiguous bijection check
    ont = Ontology.load()
    raw_ids = np.array([c.raw_id for c in ont.classes], dtype=np.int64)
    rt = ont.contiguous_to_raw(ont.raw_to_contiguous(raw_ids, strict=True))
    if ont.num_classes == 20 and np.array_equal(raw_ids, rt):
        checks.append(_check("ontology_bijection", "PASS", "20-class raw<->contiguous bijection exact."))
    else:
        checks.append(_check("ontology_bijection", "FAIL", "Ontology roundtrip mismatch."))

    # 3. Local dataset inspection (sequences, modality parity, split disjointness)
    paths = DataPaths.resolve(data_root)
    seqs_present = []
    parity_issues = []
    for sm in list_sequences():
        s = RellisSequence(sm.name, root=paths.root)
        mods = s.available_modalities()
        if mods:
            seqs_present.append({"sequence": sm.name, "modalities": mods})
            # Check 1:1 depth vs 2D label parity when both exist
            if (
                "label_2d" in mods
                and "depth_basler" in mods
                and mods["label_2d"] != mods["depth_basler"]
            ):
                parity_issues.append(
                    f"{sm.name}: label_2d({mods['label_2d']}) != depth_basler({mods['depth_basler']})"
                )
            if (
                "os1_bin" in mods
                and "os1_label" in mods
                and mods["os1_bin"] != mods["os1_label"]
            ):
                parity_issues.append(
                    f"{sm.name}: os1_bin({mods['os1_bin']}) != os1_label({mods['os1_label']})"
                )

    if not seqs_present:
        checks.append(
            _check(
                "local_sequences",
                "INCOMPLETE",
                f"No extracted RELLIS-3D sequences found under {paths.root}.",
            )
        )
    elif parity_issues:
        checks.append(
            _check(
                "local_modality_parity",
                "WARN",
                f"Found {len(parity_issues)} modality count differences: {parity_issues[:3]}",
                {"sequences_found": len(seqs_present), "issues": parity_issues},
            )
        )
    else:
        checks.append(
            _check(
                "local_modality_parity",
                "PASS",
                f"Verified {len(seqs_present)} local sequences with exact modality parity.",
                {"sequences_found": len(seqs_present), "sequences": seqs_present},
            )
        )

    # 4. Split disjointness check if train/val/test.lst exist locally
    split_sets: dict[str, set[str]] = {}
    for sp_name in ("train.lst", "val.lst", "test.lst"):
        p = paths.find_split_file(sp_name)
        if p is not None:
            split_sets[sp_name] = {
                ln.strip().split()[0] for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()
            }
    if len(split_sets) >= 2:
        overlaps = {}
        keys = sorted(split_sets)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ov = split_sets[keys[i]] & split_sets[keys[j]]
                if ov:
                    overlaps[f"{keys[i]}&{keys[j]}"] = len(ov)
        if overlaps:
            checks.append(_check("split_disjointness", "FAIL", f"Split overlap detected: {overlaps}"))
        else:
            checks.append(
                _check(
                    "split_disjointness",
                    "PASS",
                    "All present train/val/test split lists are strictly disjoint.",
                    {k: len(v) for k, v in split_sets.items()},
                )
            )

    counts: dict[str, int] = {}
    for c in checks:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    if counts.get("FAIL", 0) > 0:
        overall = "FAIL"
    elif counts.get("WARN", 0) > 0:
        overall = "WARN"
    elif counts.get("INCOMPLETE", 0) > 0:
        overall = "INCOMPLETE"
    else:
        overall = "PASS"

    return {
        "dataset": "RELLIS-3D",
        "data_root": str(paths.root),
        "overall_status": overall,
        "status_counts": counts,
        "checks": checks,
    }


def render_audit_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# RELLIS-3D Dataset Audit Report (`{report['overall_status']}`)",
        "",
        f"- **Data Root**: `{report['data_root']}`",
        f"- **Status Counts**: `{report['status_counts']}`",
        "",
        "| Check | Status | Details |",
        "|-------|--------|---------|",
    ]
    for c in report["checks"]:
        lines.append(f"| `{c['check']}` | **{c['status']}** | {c['detail']} |")
    return "\n".join(lines) + "\n"
