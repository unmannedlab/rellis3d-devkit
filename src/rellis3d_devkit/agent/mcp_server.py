"""Model Context Protocol (MCP) server exposing RELLIS-3D metadata, calibration, and eval tools."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rellis3d_devkit.calibration import Calibration
from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.eval.depth import evaluate_depth_dirs
from rellis3d_devkit.eval.lidar_seg import evaluate_lidar_segmentation_dirs
from rellis3d_devkit.eval.odometry import evaluate_odometry
from rellis3d_devkit.eval.segmentation import evaluate_segmentation_dirs
from rellis3d_devkit.eval.submission import validate_report
from rellis3d_devkit.io.sequence import RellisSequence
from rellis3d_devkit.io.trajectory import Trajectory
from rellis3d_devkit.ontology import Ontology
from rellis3d_devkit.registry import (
    get_sequence,
    list_packages,
    list_sequences,
    load_benchmark_tracks,
)


def _allowed_roots() -> list[Path]:
    """Return filesystem roots explicitly permitted for MCP file/directory tools.

    Never implicitly grants CWD; defaults strictly to ``RELLIS3D_MCP_ALLOWED_ROOTS``
    or (when unset) ``DataPaths.resolve().root``.
    """
    env = os.environ.get("RELLIS3D_MCP_ALLOWED_ROOTS")
    if env:
        roots = [Path(p).expanduser().resolve() for p in env.split(os.pathsep) if p.strip()]
        if roots:
            return roots
    return [DataPaths.resolve().root]


def _is_within_roots(path: Path, roots: list[Path]) -> bool:
    for r in roots:
        if path == r or r in path.parents:
            return True
    return False


def resolve_confined_path(path_str: str, *, check_descendants: bool = False) -> Path:
    """Resolve ``path_str``, reject symlink escapes, and enforce MCP allowed roots."""
    roots = _allowed_roots()
    raw = Path(path_str).expanduser()
    resolved = raw.resolve()
    if not _is_within_roots(resolved, roots):
        raise PermissionError(
            f"Path '{resolved}' is outside permitted MCP roots ({[str(r) for r in roots]}). "
            "Set RELLIS3D_MCP_ALLOWED_ROOTS to explicitly grant additional directories."
        )
    if check_descendants and resolved.is_dir():
        for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
            dp = Path(dirpath)
            for name in list(dirnames) + list(filenames):
                child = dp / name
                if child.is_symlink():
                    target = child.resolve()
                    if not _is_within_roots(target, roots):
                        raise PermissionError(
                            f"Symlink '{child}' points outside permitted MCP roots ('{target}')."
                        )
    return resolved


def inspect_local_dataset(root: str | None = None) -> dict[str, Any]:
    paths = DataPaths.resolve(root)
    seqs_present: list[dict[str, Any]] = []
    for sm in list_sequences():
        seq = RellisSequence(sm.name, root=paths.root)
        mods = seq.available_modalities()
        if mods or seq.bag_path is not None:
            seqs_present.append(seq.summary_dict())
    splits_present = {
        name: str(p)
        for name in ("train.lst", "val.lst", "test.lst", "pt_train.lst", "pt_val.lst", "pt_test.lst")
        if (p := paths.find_split_file(name)) is not None
    }
    return {
        "data_root": str(paths.root),
        "sequences_found": len(seqs_present),
        "sequences": seqs_present,
        "splits": splits_present,
    }


def _import_mcp_server_cls():
    try:
        from mcp.server.mcpserver import MCPServer
        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP
        return FastMCP
    except ImportError as exc:
        raise ImportError(
            "Running the MCP server requires `mcp`. Install with: `pip install 'rellis3d-devkit[mcp]'`"
        ) from exc


def create_mcp_server():
    server_cls = _import_mcp_server_cls()
    mcp = server_cls(
        "rellis3d-devkit",
        instructions=(
            "Tools for querying RELLIS-3D off-road dataset metadata, confirmed 2026-12-22 "
            "multi-sensor calibration, 20-class ontology, 16-bit stereo/RGB-D depth release, "
            "local dataset inventory, and official 2D/3D/depth/odometry benchmark evaluation."
        ),
    )

    @mcp.tool()
    def rellis3d_list_sequences(recording_date: str | None = None) -> list[dict[str, Any]]:
        """List RELLIS-3D sequences (00000-00004) with frame counts, bag URLs, and known caveats."""
        return [s.to_dict() for s in list_sequences(recording_date=recording_date)]

    @mcp.tool()
    def rellis3d_get_sequence_info(sequence: str) -> dict[str, Any]:
        """Return metadata, known issues, and 2026-12-22 calibration summary for one sequence."""
        meta = get_sequence(sequence)
        calib = Calibration.for_sequence(meta.name)
        return {"sequence": meta.to_dict(), "calibration": calib.summary_dict()}

    @mcp.tool()
    def rellis3d_get_calibration(
        sequence: str = "00000",
        target_frame: str | None = None,
        source_frame: str | None = None,
    ) -> dict[str, Any]:
        """Return confirmed 2026-12-22 calibration summary and optional 4x4 SE(3) T_target_source."""
        if (target_frame is None) != (source_frame is None):
            raise ValueError("Provide both `target_frame` and `source_frame`, or omit both.")
        calib = Calibration.for_sequence(sequence)
        out: dict[str, Any] = calib.summary_dict()
        if target_frame is not None and source_frame is not None:
            T = calib.get_transform(target_frame, source_frame)
            out["transform"] = {
                "target_frame": target_frame,
                "source_frame": source_frame,
                "matrix_4x4": T.round(6).tolist(),
            }
        return out

    @mcp.tool()
    def rellis3d_get_ontology() -> dict[str, Any]:
        """Return the official 20-class RELLIS-3D ontology, sparse raw IDs, RGB palette, and traversability groups."""
        return Ontology.load().to_dict()

    @mcp.tool()
    def rellis3d_list_packages(modality: str | None = None) -> list[dict[str, Any]]:
        """List all official RELLIS-3D Hugging Face download packages (RGB, LiDAR, Depth, Stereo, Calibration)."""
        return [p.to_dict() for p in list_packages(modality=modality)]

    @mcp.tool()
    def rellis3d_list_benchmark_tracks() -> dict[str, Any]:
        """List canonical RELLIS-3D benchmark tracks (2D seg, RGB-D seg, 3D LiDAR seg, depth, odometry)."""
        return load_benchmark_tracks()

    @mcp.tool()
    def rellis3d_inspect_local_dataset(root: str | None = None) -> dict[str, Any]:
        """Scan local RELLIS-3D dataset root (unconditionally confined to allowed MCP roots)."""
        target = root if root is not None else str(DataPaths.resolve().root)
        confined = resolve_confined_path(target, check_descendants=True)
        return inspect_local_dataset(str(confined))

    @mcp.tool()
    def rellis3d_evaluate_seg_2d(
        pred_dir: str,
        gt_dir: str,
        raw_gt_ids: bool = True,
        raw_pred_ids: bool = False,
        split_manifest: str | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Evaluate predicted 2D semantic segmentation PNG masks against RELLIS-3D GT masks."""
        manifest_p = resolve_confined_path(split_manifest) if split_manifest is not None else None
        return evaluate_segmentation_dirs(
            resolve_confined_path(pred_dir, check_descendants=True),
            resolve_confined_path(gt_dir, check_descendants=True),
            raw_gt_ids=raw_gt_ids,
            raw_pred_ids=raw_pred_ids,
            split_manifest=manifest_p,
            strict=strict,
        )

    @mcp.tool()
    def rellis3d_evaluate_seg_3d(
        pred_dir: str,
        gt_dir: str,
        points_dir: str | None = None,
        filter_zero_returns: bool = True,
        raw_gt_ids: bool = True,
        raw_pred_ids: bool = True,
        split_manifest: str | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Evaluate predicted 3D SemanticKITTI `.label` files against RELLIS-3D LiDAR GT labels."""
        manifest_p = resolve_confined_path(split_manifest) if split_manifest is not None else None
        points_p = resolve_confined_path(points_dir, check_descendants=True) if points_dir is not None else None
        return evaluate_lidar_segmentation_dirs(
            resolve_confined_path(pred_dir, check_descendants=True),
            resolve_confined_path(gt_dir, check_descendants=True),
            points_dir=points_p,
            filter_zero_returns=filter_zero_returns,
            raw_gt_ids=raw_gt_ids,
            raw_pred_ids=raw_pred_ids,
            split_manifest=manifest_p,
            strict=strict,
        )

    @mcp.tool()
    def rellis3d_evaluate_depth(
        pred_dir: str,
        gt_dir: str,
        min_depth_m: float = 1.5,
        max_depth_m: float = 40.0,
        min_coverage_pct: float = 95.0,
        split_manifest: str | None = None,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Evaluate predicted 16-bit mm PNG depth maps against GT depth PNGs."""
        manifest_p = resolve_confined_path(split_manifest) if split_manifest is not None else None
        return evaluate_depth_dirs(
            resolve_confined_path(pred_dir, check_descendants=True),
            resolve_confined_path(gt_dir, check_descendants=True),
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            min_coverage_pct=min_coverage_pct,
            split_manifest=manifest_p,
            strict=strict,
        )

    @mcp.tool()
    def rellis3d_evaluate_odometry(
        pred_tum_path: str,
        gt_tum_path: str,
        align: str = "se3",
        strict: bool = True,
    ) -> dict[str, Any]:
        """Evaluate predicted TUM trajectory against GT trajectory (3D/2D ATE & full SE(3) RPE)."""
        est = Trajectory.from_tum(resolve_confined_path(pred_tum_path), strict=strict)
        gt = Trajectory.from_tum(resolve_confined_path(gt_tum_path), strict=strict)
        return evaluate_odometry(est, gt, align=align, strict=strict)

    @mcp.tool()
    def rellis3d_validate_report(
        report_path: str, require_submittable: bool = True
    ) -> dict[str, Any]:
        """Validate a RELLIS-3D benchmark report JSON file against the v1.0 submission schema."""
        p = resolve_confined_path(report_path)
        ok, errs = validate_report(p, require_submittable=require_submittable)
        return {"valid": ok, "errors": errs, "path": str(p)}

    return mcp


def run_mcp_stdio() -> None:
    create_mcp_server().run(transport="stdio")


def default_mcp_config(
    python_bin: str = "rellis3d-devkit", data_root: str = "~/rellis3d_dataset"
) -> str:
    cfg = {
        "mcpServers": {
            "rellis3d-devkit": {
                "command": python_bin,
                "args": ["agent", "mcp"],
                "env": {
                    "RELLIS3D_DATA_ROOT": data_root,
                    "RELLIS3D_MCP_ALLOWED_ROOTS": data_root,
                },
            }
        }
    }
    return json.dumps(cfg, indent=2)
