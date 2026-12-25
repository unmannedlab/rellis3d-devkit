"""Unified CLI for the RELLIS-3D Multimodal Off-Road Dataset Devkit (`rellis3d-devkit`)."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

import typer

from rellis3d_devkit import __version__
from rellis3d_devkit.agent.installer import install_agent_skills
from rellis3d_devkit.agent.mcp_server import (
    default_mcp_config,
    inspect_local_dataset,
    run_mcp_stdio,
)
from rellis3d_devkit.audit import render_audit_markdown, run_dataset_audit
from rellis3d_devkit.calibration import Calibration
from rellis3d_devkit.download import TASK_PRESETS, download_bags, download_packages, download_task
from rellis3d_devkit.eval.depth import evaluate_depth_dirs
from rellis3d_devkit.eval.lidar_seg import evaluate_lidar_segmentation_dirs
from rellis3d_devkit.eval.odometry import evaluate_odometry
from rellis3d_devkit.eval.segmentation import evaluate_segmentation_dirs
from rellis3d_devkit.eval.submission import build_benchmark_report, validate_report, write_report
from rellis3d_devkit.export.kitti import export_kitti_sequence
from rellis3d_devkit.export.mcap import export_sequence_mcap
from rellis3d_devkit.export.ply import export_rgbd_ply
from rellis3d_devkit.io.sequence import RellisSequence
from rellis3d_devkit.io.trajectory import Trajectory
from rellis3d_devkit.ontology import Ontology
from rellis3d_devkit.registry import (
    get_sequence,
    list_packages,
    list_sequences,
    load_benchmark_tracks,
)
from rellis3d_devkit.viz.rerun_viewer import visualize_sequence_rerun


class BagKind(str, Enum):
    merged = "merged"
    synced = "synced"


class ColorMode(str, Enum):
    rgb = "rgb"
    semantic = "semantic"


app = typer.Typer(
    name="rellis3d-devkit",
    help="SDK, benchmark harness, exporters, Rerun viewer, and AI agent tools for RELLIS-3D.",
    no_args_is_help=True,
)
eval_app = typer.Typer(help="Run official RELLIS-3D benchmark evaluations.")
export_app = typer.Typer(help="Export sequences to TUM, KITTI, RGB-D PLY, or MCAP.")
agent_app = typer.Typer(help="AI agent integrations: MCP server and skill/plugin installation.")

app.add_typer(eval_app, name="eval")
app.add_typer(export_app, name="export")
app.add_typer(agent_app, name="agent")


@app.command("version")
def cmd_version() -> None:
    """Print rellis3d-devkit version."""
    typer.echo(f"rellis3d-devkit {__version__}")


@app.command("info")
def cmd_info(
    sequence: str | None = typer.Argument(None, help="Optional sequence ID (00000..00004)."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Inspect RELLIS-3D sequences, 2026-12-24c calibration, packages, and ontology."""
    if sequence is not None:
        meta = get_sequence(sequence)
        calib = Calibration.for_sequence(meta.name)
        payload = {"sequence": meta.to_dict(), "calibration": calib.summary_dict()}
        if as_json:
            typer.echo(json.dumps(payload, indent=2))
            return
        typer.echo(f"Sequence : {meta.name} (date={meta.recording_date}, site={meta.site})")
        typer.echo(
            f"Frames   : {meta.lidar_scans} LiDAR/RGB | {meta.annotated_2d_frames} 2D-annotated & Depth "
            f"| {meta.duration_s:.1f} s"
        )
        typer.echo(f"Bag      : {meta.bag_name}")
        typer.echo(f"Issues   : {'; '.join(meta.known_issues) if meta.known_issues else 'none'}")
        typer.echo(f"Calib    : version={calib.version}, stereo fB={calib.stereo.fB_px_m:.2f} px*m")
        return

    seqs = list_sequences()
    pkgs = list_packages()
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "sequences": [s.to_dict() for s in seqs],
                    "packages": [p.to_dict() for p in pkgs],
                    "ontology_classes": Ontology.load().num_classes,
                    "tracks": load_benchmark_tracks(),
                },
                indent=2,
            )
        )
        return

    typer.echo(f"RELLIS-3D Dataset — {len(seqs)} sequences (20-class ontology, 2026-12-24c calibration):")
    for s in seqs:
        typer.echo(
            f"  [{s.name}] {s.recording_date} ({s.site:12s}) "
            f"lidar={s.lidar_scans:4d}  2d_lbl/depth={s.annotated_2d_frames:4d}  dur={s.duration_s:5.1f}s"
        )
    typer.echo("\nDownloadable Hugging Face packages:")
    for p in pkgs:
        sz_mb = p.size_bytes / (1024**2)
        typer.echo(f"  - {p.key:26s} ({sz_mb:8.1f} MB) [{p.modality}] {p.description}")


@app.command("download")
def cmd_download(
    task: str | None = typer.Option(
        None, help=f"Task preset. Options: {', '.join(sorted(TASK_PRESETS))}"
    ),
    packages: list[str] | None = typer.Option(None, "--package", "-p", help="Specific package key(s)."),
    bag_sequences: list[str] | None = typer.Option(
        None, "--bag-seq", "-s", help="Download ROS 1 bag(s) for sequence ID(s)."
    ),
    bag_kind: BagKind = typer.Option(BagKind.merged, help="ROS bag variant: merged | synced."),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="Dataset root (defaults to $RELLIS3D_DATA_ROOT or ~/rellis3d_dataset)."
    ),
    extract: bool = typer.Option(True, "--extract/--no-extract", help="Extract downloaded ZIPs."),
    overwrite: bool = typer.Option(False, help="Re-download/re-extract existing files."),
) -> None:
    """Download RELLIS-3D packages, depth archives, calibrations, or ROS bags from Hugging Face."""
    if not task and not packages and not bag_sequences:
        raise typer.BadParameter("Specify --task, --package, or --bag-seq.")
    if task is not None:
        typer.echo(json.dumps(download_task(task, root=out, extract=extract, overwrite=overwrite), indent=2))
    if packages:
        res_p = download_packages(packages, root=out, extract=extract, overwrite=overwrite)
        typer.echo(json.dumps({k: str(v) for k, v in res_p.items()}, indent=2))
    if bag_sequences:
        res_b = download_bags(
            bag_sequences, root=out, bag_kind=bag_kind.value, extract=extract, overwrite=overwrite
        )
        typer.echo(json.dumps({k: str(v) for k, v in res_b.items()}, indent=2))


@eval_app.command("seg-2d")
def cmd_eval_seg_2d(
    pred_dir: Path = typer.Option(..., help="Directory of predicted 2D semantic PNG masks."),
    gt_dir: Path = typer.Option(..., help="Directory of RELLIS-3D GT PNG masks."),
    split_manifest: Path | None = typer.Option(None, help="Official split `.lst`/manifest for submittable eval."),
    raw_gt_ids: bool = typer.Option(True, "--raw-gt/--contiguous-gt", help="GT masks use raw RELLIS IDs."),
    raw_pred_ids: bool = typer.Option(False, "--raw-pred/--contiguous-pred", help="Pred masks use raw IDs."),
    strict: bool = typer.Option(True, "--strict/--partial", help="Enforce 100% coverage & valid IDs."),
    method: str = typer.Option("unnamed", help="Method name recorded in JSON report."),
    out: Path | None = typer.Option(None, "-o", help="Write standardized report JSON."),
) -> None:
    """Evaluate 2D semantic segmentation predictions (mIoU + traversability IoU)."""
    res = evaluate_segmentation_dirs(
        pred_dir,
        gt_dir,
        raw_gt_ids=raw_gt_ids,
        raw_pred_ids=raw_pred_ids,
        split_manifest=split_manifest,
        strict=strict,
    )
    report = build_benchmark_report(
        "semantic_segmentation_2d",
        res,
        method_name=method,
        provenance={
            "pred_dir": str(pred_dir),
            "gt_dir": str(gt_dir),
            "split_manifest": str(split_manifest) if split_manifest else None,
        },
    )
    if out is not None:
        write_report(report, out)
    typer.echo(json.dumps(report, indent=2, allow_nan=False))


@eval_app.command("seg-3d")
def cmd_eval_seg_3d(
    pred_dir: Path = typer.Option(..., help="Directory of predicted `.label` files."),
    gt_dir: Path = typer.Option(..., help="Directory of RELLIS-3D GT `.label` files."),
    points_dir: Path | None = typer.Option(
        None, help="Directory of corresponding `.bin` clouds to filter missing (0,0,0) ghost labels."
    ),
    filter_zero_returns: bool = typer.Option(
        True,
        "--filter-zero-returns/--legacy-unfiltered",
        help="Mask missing (0,0,0) returns via --points-dir (or use --legacy-unfiltered for label-only scoring).",
    ),
    split_manifest: Path | None = typer.Option(None, help="Official split `.lst`/manifest for submittable eval."),
    raw_gt_ids: bool = typer.Option(True, "--raw-gt/--contiguous-gt"),
    raw_pred_ids: bool = typer.Option(True, "--raw-pred/--contiguous-pred"),
    strict: bool = typer.Option(True, "--strict/--partial"),
    method: str = typer.Option("unnamed"),
    out: Path | None = typer.Option(None, "-o"),
) -> None:
    """Evaluate 3D LiDAR SemanticKITTI `.label` predictions (Ouster or Velodyne)."""
    res = evaluate_lidar_segmentation_dirs(
        pred_dir,
        gt_dir,
        points_dir=points_dir,
        filter_zero_returns=filter_zero_returns,
        raw_gt_ids=raw_gt_ids,
        raw_pred_ids=raw_pred_ids,
        split_manifest=split_manifest,
        strict=strict,
    )
    report = build_benchmark_report(
        "semantic_segmentation_3d",
        res,
        method_name=method,
        provenance={
            "pred_dir": str(pred_dir),
            "gt_dir": str(gt_dir),
            "points_dir": str(points_dir) if points_dir else None,
            "filter_zero_returns": bool(filter_zero_returns),
            "split_manifest": str(split_manifest) if split_manifest else None,
        },
    )
    if out is not None:
        write_report(report, out)
    typer.echo(json.dumps(report, indent=2, allow_nan=False))


@eval_app.command("depth")
def cmd_eval_depth(
    pred_dir: Path = typer.Option(..., help="Directory of predicted 16-bit mm PNG depth maps."),
    gt_dir: Path = typer.Option(..., help="Directory of GT 16-bit mm PNG depth maps."),
    split_manifest: Path | None = typer.Option(None, help="Official split manifest for submittable eval."),
    min_depth_m: float = typer.Option(1.5, help="Minimum evaluation depth (m)."),
    max_depth_m: float = typer.Option(40.0, help="Maximum evaluation depth (m)."),
    min_coverage_pct: float = typer.Option(95.0, help="Minimum pooled valid-pixel coverage (%) for submission."),
    strict: bool = typer.Option(True, "--strict/--partial"),
    method: str = typer.Option("unnamed"),
    out: Path | None = typer.Option(None, "-o"),
) -> None:
    """Evaluate dense stereo / RGB-D 16-bit mm PNG depth predictions."""
    res = evaluate_depth_dirs(
        pred_dir,
        gt_dir,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        min_coverage_pct=min_coverage_pct,
        split_manifest=split_manifest,
        strict=strict,
    )
    report = build_benchmark_report(
        "depth_estimation",
        res,
        method_name=method,
        provenance={
            "pred_dir": str(pred_dir),
            "gt_dir": str(gt_dir),
            "split_manifest": str(split_manifest) if split_manifest else None,
        },
    )
    if out is not None:
        write_report(report, out)
    typer.echo(json.dumps(report, indent=2, allow_nan=False))


@eval_app.command("odom")
def cmd_eval_odom(
    pred: Path = typer.Option(..., help="Estimated trajectory in TUM format."),
    gt: Path = typer.Option(..., help="Ground-truth trajectory in TUM or KITTI poses.txt format."),
    gt_kitti: bool = typer.Option(False, help="Parse --gt as KITTI 12-float poses.txt."),
    times: Path | None = typer.Option(None, help="Optional timestamps file when --gt-kitti is set."),
    align: str = typer.Option("se3", help="Alignment mode: se3 | sim3 | start | none."),
    strict: bool = typer.Option(True, "--strict/--partial"),
    method: str = typer.Option("unnamed"),
    out: Path | None = typer.Option(None, "-o"),
) -> None:
    """Evaluate an estimated trajectory against RELLIS-3D GT poses."""
    est_t = Trajectory.from_tum(pred, strict=strict)
    gt_t = (
        Trajectory.from_kitti(gt, times_path=times)
        if gt_kitti
        else Trajectory.from_tum(gt, strict=strict)
    )
    res = evaluate_odometry(est_t, gt_t, align=align, strict=strict)
    report = build_benchmark_report(
        "odometry", res, method_name=method, provenance={"pred": str(pred), "gt": str(gt)}
    )
    if out is not None:
        write_report(report, out)
    typer.echo(json.dumps(report, indent=2, allow_nan=False))


@eval_app.command("validate")
def cmd_eval_validate(
    report_path: Path = typer.Argument(..., help="Benchmark report JSON to validate."),
    allow_partial: bool = typer.Option(False, help="Allow submittable=False reports."),
) -> None:
    """Validate a benchmark submission JSON report."""
    ok, errs = validate_report(report_path, require_submittable=not allow_partial)
    if ok:
        typer.echo(f"VALID: {report_path}")
    else:
        for e in errs:
            typer.echo(f"ERROR: {e}", err=True)
        raise typer.Exit(code=1)


@export_app.command("tum-traj")
def cmd_export_tum(
    sequence: str = typer.Argument(..., help="Sequence ID (00000..00004)."),
    out: Path = typer.Option(..., "-o", help="Output TUM trajectory path (.txt)."),
    root: Path | None = typer.Option(None, help="Dataset root."),
    seq_dir: Path | None = typer.Option(None, help="Explicit sequence directory."),
    allow_synthetic_timestamps: bool = typer.Option(
        False, help="Allow exporting index-based 10 Hz fallback timestamps if real timestamps are unavailable."
    ),
) -> None:
    """Export RELLIS-3D `poses.txt` to TUM format."""
    seq = RellisSequence(sequence, root=root, seq_dir=seq_dir)
    if seq.trajectory is None:
        raise typer.BadParameter(f"No poses.txt found for sequence {seq.meta.name}.")
    if seq.trajectory.timestamps_synthetic and not allow_synthetic_timestamps:
        raise typer.BadParameter(
            "Real sensor timestamps (times.txt or full timestamped pylon_camera_node/) were not found. "
            "Pass --allow-synthetic-timestamps to export with index-based fallback timestamps."
        )
    seq.trajectory.to_tum(out, header=f"RELLIS-3D sequence {seq.meta.name} Ouster poses")
    typer.echo(f"Exported {len(seq.trajectory)} poses ({seq.trajectory.total_length_m():.1f} m) -> {out}")


@export_app.command("kitti")
def cmd_export_kitti(
    sequence: str = typer.Argument(..., help="Sequence ID."),
    out_dir: Path = typer.Option(..., "-o", help="Output KITTI directory."),
    root: Path | None = typer.Option(None),
    seq_dir: Path | None = typer.Option(None),
    stride: int = typer.Option(1, min=1),
    max_frames: int | None = typer.Option(None, min=0),
    images: bool = typer.Option(True, "--images/--no-images"),
    depth: bool = typer.Option(True, "--depth/--no-depth"),
    undistort: bool = typer.Option(True, "--undistort/--raw-distorted"),
    overwrite: bool = typer.Option(False),
) -> None:
    """Export sequence to KITTI directory structure (calibration of the depth release on disk with depth, 2026-12-24c with --no-depth)."""
    seq = RellisSequence(sequence, root=root, seq_dir=seq_dir)
    res = export_kitti_sequence(
        seq,
        out_dir,
        stride=stride,
        max_frames=max_frames,
        include_images=images,
        include_depth=depth,
        undistort_images=undistort,
        overwrite=overwrite,
    )
    typer.echo(json.dumps(res, indent=2))


@export_app.command("rgbd-ply")
def cmd_export_ply(
    sequence: str = typer.Argument(..., help="Sequence ID."),
    frame_id: int = typer.Argument(..., help="Integer frame ID."),
    out: Path = typer.Option(..., "-o", help="Output `.ply` file."),
    color: ColorMode = typer.Option(ColorMode.rgb, help="Point color source: rgb | semantic."),
    target_frame: str = typer.Option("os1_lidar", help="3D output frame (os1_lidar | pylon_camera)."),
    stride: int = typer.Option(2, min=1, help="Pixel subsampling stride."),
    allow_fallback: bool = typer.Option(False, help="Fallback to RGB/gray if requested color modality is missing."),
    root: Path | None = typer.Option(None),
    seq_dir: Path | None = typer.Option(None),
) -> None:
    """Export dense colored 3D `.ply` cloud from Basler RGB + 1920x1200 dense depth."""
    seq = RellisSequence(sequence, root=root, seq_dir=seq_dir)
    res = export_rgbd_ply(
        seq,
        frame_id,
        out,
        color_mode=color.value,
        target_frame=target_frame,
        stride=stride,
        allow_fallback=allow_fallback,
    )
    typer.echo(json.dumps(res, indent=2))


@export_app.command("mcap")
def cmd_export_mcap(
    sequence: str = typer.Argument(..., help="Sequence ID."),
    out: Path = typer.Option(..., "-o", help="Output `.mcap` file."),
    root: Path | None = typer.Option(None),
    seq_dir: Path | None = typer.Option(None),
    stride: int = typer.Option(1, min=1),
    max_frames: int | None = typer.Option(100, min=0),
    overwrite: bool = typer.Option(False),
) -> None:
    """Export calibrated static TF, 6-DOF poses, and frame index metadata to `.mcap`."""
    seq = RellisSequence(sequence, root=root, seq_dir=seq_dir)
    res = export_sequence_mcap(seq, out, stride=stride, max_frames=max_frames, overwrite=overwrite)
    typer.echo(json.dumps(res, indent=2))


@app.command("audit")
def cmd_audit(
    root: Path | None = typer.Option(None, "--root", help="Dataset root ($RELLIS3D_DATA_ROOT)."),
    strict: bool = typer.Option(False, help="Exit nonzero on any non-PASS status."),
    out_json: Path | None = typer.Option(None, "--out-json"),
    out_md: Path | None = typer.Option(None, "--out-md"),
) -> None:
    """Run dataset integrity, calibration, ontology, and modality parity audits."""
    report = run_dataset_audit(data_root=root)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_audit_markdown(report), encoding="utf-8")
    typer.echo(
        json.dumps(
            {"overall_status": report["overall_status"], "status_counts": report["status_counts"]},
            indent=2,
        )
    )
    st = report["overall_status"]
    if st == "FAIL" or (strict and st != "PASS"):
        raise typer.Exit(code=1)


@app.command("viz")
def cmd_viz(
    sequence: str = typer.Argument(..., help="Sequence ID (00000..00004)."),
    root: Path | None = typer.Option(None),
    seq_dir: Path | None = typer.Option(None),
    stride: int = typer.Option(2, min=1),
    max_frames: int | None = typer.Option(100, min=0),
    undistort: bool = typer.Option(True, "--undistort/--raw-distorted"),
    save_rrd: Path | None = typer.Option(None, help="Save `.rrd` recording instead of spawning GUI."),
) -> None:
    """Launch synchronized multimodal 3D visualization in Rerun."""
    seq = RellisSequence(sequence, root=root, seq_dir=seq_dir)
    res = visualize_sequence_rerun(
        seq, stride=stride, max_frames=max_frames, undistort_basler=undistort, save_rrd=save_rrd
    )
    typer.echo(json.dumps(res, indent=2))


@agent_app.command("mcp")
def cmd_agent_mcp() -> None:
    """Start the RELLIS-3D Devkit MCP server over stdio."""
    run_mcp_stdio()


@agent_app.command("mcp-config")
def cmd_agent_mcp_config() -> None:
    """Print ready-to-paste `mcp_config.json` snippet for Antigravity / Claude / Cursor."""
    typer.echo(default_mcp_config())


@agent_app.command("inspect-local")
def cmd_agent_inspect_local(root: Path | None = typer.Option(None)) -> None:
    """Scan local RELLIS-3D dataset root and emit JSON inventory."""
    typer.echo(json.dumps(inspect_local_dataset(str(root) if root else None), indent=2))


@agent_app.command("install-skills")
def cmd_agent_install_skills(
    target: str = typer.Option(
        "workspace", help="Install target: workspace | global | claude | codex."
    ),
    dest: Path | None = typer.Option(None, help="Destination project directory (defaults to CWD)."),
    include_plugin: bool = typer.Option(True, help="Also install the Antigravity plugin bundle."),
    include_agents_md: bool = typer.Option(False, help="Also copy AGENTS.md into project root."),
    overwrite: bool = typer.Option(False, help="Overwrite existing installed skills/plugin."),
) -> None:
    """Install bundled RELLIS-3D skills & Antigravity plugin for AI coding agents."""
    results = install_agent_skills(
        target=target,
        dest_root=dest,
        include_plugin=include_plugin,
        include_agents_md=include_agents_md,
        overwrite=overwrite,
    )
    for p, status in results:
        label = "Installed" if status == "installed" else "Skipped (exists)"
        typer.echo(f"{label}: {p}")


if __name__ == "__main__":
    app()
