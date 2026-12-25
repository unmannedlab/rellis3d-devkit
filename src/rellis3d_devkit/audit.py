"""Release-gate dataset integrity, calibration, ontology, and alignment auditor for RELLIS-3D."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from rellis3d_devkit.calibration import (
    DEFAULT_CALIBRATION_FILE,
    DEPTH_RELEASE_CALIBRATION_FILES,
    Calibration,
)
from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.eval.segmentation import (
    CANONICAL_IMAGE_SPLIT_PAIRS,
    CANONICAL_IMAGE_SPLITS,
    CANONICAL_LIDAR_SPLIT_PAIRS,
    CANONICAL_LIDAR_SPLITS,
    compute_keyset_sha256,
    load_manifest_pairs,
)
from rellis3d_devkit.io.sequence import RellisSequence
from rellis3d_devkit.ontology import Ontology
from rellis3d_devkit.registry import REGISTRY_DIR, list_sequences


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(name: str, status: str, detail: str, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"check": name, "status": status, "detail": detail, "metrics": metrics or {}}


def run_dataset_audit(data_root: str | Path | None = None) -> dict[str, Any]:
    """Audit calibration constants, local calibration hash, ontology, frame-ID sets, and registry completeness.

    Partial local subsets are reported as ``INCOMPLETE`` rather than ``PASS``.
    """
    checks: list[dict[str, Any]] = []
    paths = DataPaths.resolve(data_root)

    # 1. Bundled 2026-12-24c calibration invariants (orthonormality, det=+1, confirmed constants, VN-300 mounting)
    cal0 = Calibration.for_sequence("00000")
    cal2 = Calibration.for_sequence("00002")
    cal_errs: list[str] = []
    max_ortho_err = 0.0
    for f in cal0.frames:
        T = cal0.get_transform("os1_lidar", f)
        R = T[:3, :3]
        err = float(np.max(np.abs(R.T @ R - np.eye(3))))
        det = float(np.linalg.det(R))
        max_ortho_err = max(max_ortho_err, err)
        if err > 1e-6 or abs(det - 1.0) > 1e-6:
            cal_errs.append(f"Frame {f}: ortho_err={err:.2e}, det={det:.6f}")

    T_os1_vel = cal0.get_transform("os1_lidar", "velodyne")
    vel_tz = float(T_os1_vel[2, 3])
    if not (-0.25 < vel_tz < -0.18):
        cal_errs.append(f"Unexpected T_os1_vel.t_z={vel_tz:.4f}m (expected ~ -0.2086m)")
    if cal0.version != "2026-12-24c":
        cal_errs.append(f"Unexpected calibration version: {cal0.version}")
    if not (167.0 < cal0.stereo.fB_px_m < 168.5):
        cal_errs.append(f"Unexpected stereo fB={cal0.stereo.fB_px_m}")
    if not (0.90 < cal0.stereo.static_affine_scale < 0.98 and 1.5 < cal0.stereo.static_affine_bias_px < 3.5):
        cal_errs.append("Unexpected static stereo affine constants.")
    if not np.any(cal0.basler.dist != 0.0):
        cal_errs.append("Basler distortion vector is zero.")
    R_vn_diff = cal2.get_transform("os1_lidar", "vectornav_imu")[:3, :3].T @ cal0.get_transform(
        "os1_lidar", "vectornav_imu"
    )[:3, :3]
    vn_shift_deg = float(np.degrees(np.arccos(np.clip((np.trace(R_vn_diff) - 1.0) * 0.5, -1.0, 1.0))))
    if vn_shift_deg > 0.01:
        cal_errs.append(f"VN-300 mounting differs between days by {vn_shift_deg:.2f} deg (expected none)")

    # Check local synced calibration YAML hash if present
    for calib_name in sorted({DEFAULT_CALIBRATION_FILE, *DEPTH_RELEASE_CALIBRATION_FILES.values()}):
        local_calib = paths.calibration_dir / calib_name
        if local_calib.is_file() and _sha256_file(local_calib) != _sha256_file(REGISTRY_DIR / calib_name):
            cal_errs.append(f"Local calibration {local_calib} SHA-256 differs from the bundled file.")

    if not cal_errs:
        checks.append(
            _check(
                "calibration_invariants",
                "PASS",
                "Confirmed 2026-12-24c SE(3) transforms, det=+1, distortion, stereo fB/affine, and one VN-300 mounting for both days verified.",
                {
                    "max_ortho_err": round(max_ortho_err, 9),
                    "T_os1_vel_tz_m": round(vel_tz, 4),
                    "vn300_day_shift_deg": round(vn_shift_deg, 3),
                },
            )
        )
    else:
        checks.append(_check("calibration_invariants", "FAIL", "; ".join(cal_errs)))

    # 2. Ontology raw <-> contiguous bijection
    ont = Ontology.load()
    raw_ids = np.array([c.raw_id for c in ont.classes], dtype=np.int64)
    rt = ont.contiguous_to_raw(ont.raw_to_contiguous(raw_ids, strict=True))
    if ont.num_classes == 20 and np.array_equal(raw_ids, rt):
        checks.append(_check("ontology_bijection", "PASS", "20-class raw<->contiguous bijection exact."))
    else:
        checks.append(_check("ontology_bijection", "FAIL", "Ontology roundtrip mismatch."))

    # 3. Local sequence completeness & exact frame-ID set parity
    seqs_present: list[dict[str, Any]] = []
    parity_failures: list[str] = []
    incomplete_notes: list[str] = []
    for sm in list_sequences():
        s = RellisSequence(sm.name, root=paths.root)
        mods = s.available_modalities()
        if not mods:
            incomplete_notes.append(f"{sm.name}: missing")
            continue
        seqs_present.append({"sequence": sm.name, "modalities": mods})

        # Exact frame-ID set parity between paired modalities
        for m_a, m_b in (
            ("label_2d", "depth_basler"),
            ("depth_basler", "depth_fused"),
            ("depth_fused", "depth_pure"),
            ("nerian_left", "nerian_right"),
            ("os1_bin", "os1_label"),
            ("vel_bin", "vel_label"),
        ):
            if m_a in mods and m_b in mods:
                sa = set(s._index[m_a].keys())
                sb = set(s._index[m_b].keys())
                if sa != sb:
                    parity_failures.append(
                        f"{sm.name}: frame-ID set mismatch {m_a}({len(sa)}) vs {m_b}({len(sb)}), "
                        f"diff={len(sa ^ sb)}"
                    )

        # Completeness against registry totals
        if mods.get("os1_bin", 0) != sm.lidar_scans:
            incomplete_notes.append(
                f"{sm.name}: os1_bin={mods.get('os1_bin', 0)}/{sm.lidar_scans}"
            )
        if mods.get("label_2d", 0) != sm.annotated_2d_frames:
            incomplete_notes.append(
                f"{sm.name}: label_2d={mods.get('label_2d', 0)}/{sm.annotated_2d_frames}"
            )

    if parity_failures:
        checks.append(
            _check(
                "local_modality_parity",
                "FAIL",
                f"Frame-ID set mismatches detected: {parity_failures[:3]}",
                {"failures": parity_failures},
            )
        )
    elif not seqs_present:
        checks.append(
            _check("local_sequences", "INCOMPLETE", f"No extracted RELLIS-3D sequences found under {paths.root}.")
        )
    elif incomplete_notes:
        checks.append(
            _check(
                "local_completeness",
                "INCOMPLETE",
                f"Partial local installation ({len(seqs_present)}/5 sequences present; {len(incomplete_notes)} registry counts incomplete).",
                {"sequences_found": len(seqs_present), "incomplete": incomplete_notes[:10]},
            )
        )
    else:
        checks.append(
            _check(
                "local_completeness",
                "PASS",
                "All 5 sequences present with exact registry counts and 1:1 frame-ID set parity.",
                {"sequences_found": len(seqs_present)},
            )
        )

    # 4. Official split presence, canonical count/SHA-256 (both input+label pairs & label sets), and disjointness
    for check_name, canonical_map, pair_map, label in [
        ("split_disjointness", CANONICAL_IMAGE_SPLITS, CANONICAL_IMAGE_SPLIT_PAIRS, "image"),
        ("lidar_split_disjointness", CANONICAL_LIDAR_SPLITS, CANONICAL_LIDAR_SPLIT_PAIRS, "LiDAR"),
    ]:
        file_names = tuple(canonical_map.keys())
        first_sets: dict[str, set[str]] = {}
        last_sets: dict[str, set[str]] = {}
        digest_errs: list[str] = []
        found_files: list[str] = []
        for sp_name in file_names:
            p = paths.find_split_file(sp_name)
            if p is not None:
                found_files.append(sp_name)
                try:
                    in_keys, lbl_keys, pairs = load_manifest_pairs(p)
                except (OSError, UnicodeDecodeError, ValueError) as exc:
                    digest_errs.append(f"{sp_name}: malformed manifest ({exc})")
                    continue
                first_sets[sp_name] = in_keys
                last_sets[sp_name] = lbl_keys
                exp_n, exp_lbl_sha = canonical_map[sp_name]
                exp_pair_n, exp_pair_sha = pair_map[sp_name]
                got_lbl_sha = compute_keyset_sha256(lbl_keys)
                got_pair_sha = compute_keyset_sha256(f"{ik}\t{lk}" for ik, lk in pairs)
                if len(lbl_keys) != exp_n or got_lbl_sha != exp_lbl_sha:
                    digest_errs.append(
                        f"{sp_name}: label keys {len(lbl_keys)} (sha {got_lbl_sha[:12]}), "
                        f"expected {exp_n} (sha {exp_lbl_sha[:12]})"
                    )
                if len(pairs) != exp_pair_n or got_pair_sha != exp_pair_sha:
                    digest_errs.append(
                        f"{sp_name}: input-label pairs {len(pairs)} (sha {got_pair_sha[:12]}), "
                        f"expected {exp_pair_n} (sha {exp_pair_sha[:12]})"
                    )
        if len(found_files) == 3:
            overlaps: dict[str, int] = {}
            keys = sorted(first_sets)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    ov_in = first_sets[keys[i]] & first_sets[keys[j]]
                    ov_lbl = last_sets[keys[i]] & last_sets[keys[j]]
                    if ov_in:
                        overlaps[f"input:{keys[i]}&{keys[j]}"] = len(ov_in)
                    if ov_lbl:
                        overlaps[f"label:{keys[i]}&{keys[j]}"] = len(ov_lbl)
            if overlaps or digest_errs:
                parts_err = []
                if overlaps:
                    parts_err.append(f"split overlap: {overlaps}")
                if digest_errs:
                    parts_err.append(f"canonical manifest mismatch: {'; '.join(digest_errs)}")
                checks.append(_check(check_name, "FAIL", f"{label} " + "; ".join(parts_err)))
            else:
                checks.append(
                    _check(
                        check_name,
                        "PASS",
                        f"All official {label} train/val/test split lists present, canonical input+label pair SHA-256 verified, and strictly disjoint.",
                        {k: len(v) for k, v in last_sets.items()},
                    )
                )
        elif digest_errs:
            checks.append(
                _check(
                    check_name,
                    "FAIL",
                    f"{label} manifest error(s): {'; '.join(digest_errs)}",
                    {"found": sorted(found_files)},
                )
            )
        else:
            checks.append(
                _check(
                    check_name,
                    "INCOMPLETE",
                    f"Found {len(found_files)}/3 official {label} split files ({', '.join(file_names)}).",
                    {"found": sorted(found_files)},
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
