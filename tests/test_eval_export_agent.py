"""Tests for evaluators, exporters, auditor, CLI, MCP confinement, and agent skill installer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from rellis3d_devkit import RellisSequence, Trajectory, run_dataset_audit, save_depth_png16
from rellis3d_devkit.agent.installer import install_agent_skills
from rellis3d_devkit.agent.mcp_server import (
    default_mcp_config,
    inspect_local_dataset,
    resolve_confined_path,
)
from rellis3d_devkit.cli import app
from rellis3d_devkit.eval import (
    build_benchmark_report,
    evaluate_depth_dirs,
    evaluate_lidar_segmentation_dirs,
    evaluate_odometry,
    evaluate_segmentation_dirs,
    validate_report,
    write_report,
)
from rellis3d_devkit.export import export_kitti_sequence, export_rgbd_ply
from rellis3d_devkit.geometry import make_se3


def test_evaluators_and_submission_validator(tmp_path: Path) -> None:
    # 1. 2D semantic segmentation evaluator (raw GT IDs -> contiguous preds) with official key manifest
    gt2d = tmp_path / "gt2d"
    pr2d = tmp_path / "pr2d"
    gt2d.mkdir()
    pr2d.mkdir()
    gt_mask = np.array([[0, 1, 3, 19], [1, 3, 19, 34]], dtype=np.uint8)
    pred_mask = np.array([[0, 1, 2, 14], [1, 2, 14, 19]], dtype=np.uint8)
    Image.fromarray(gt_mask).save(gt2d / "f0.png")
    Image.fromarray(pred_mask).save(pr2d / "f0.png")
    res2d = evaluate_segmentation_dirs(
        pr2d, gt2d, raw_gt_ids=True, raw_pred_ids=False, expected_keys=["f0"], strict=True
    )
    assert res2d["metrics"]["mIoU"] == 1.0
    assert res2d["caller_split_complete"] is True
    assert res2d["canonical_split_match"] is False
    assert res2d["official_split_verified"] is False
    assert res2d["submittable"] is False
    rep2d = build_benchmark_report("semantic_segmentation_2d", res2d, method_name="perfect")
    rp2d = write_report(rep2d, tmp_path / "seg2d.json")
    ok, errs = validate_report(rp2d, require_submittable=False)
    assert ok and not errs
    ok_sub, errs_sub = validate_report(rp2d, require_submittable=True)
    assert not ok_sub and any("canonical_split_match" in e for e in errs_sub)

    # Without official expected_keys/manifest, report is NOT submittable
    res2d_local = evaluate_segmentation_dirs(pr2d, gt2d, raw_gt_ids=True, raw_pred_ids=False, strict=True)
    assert res2d_local["submittable"] is False

    # 2. 3D LiDAR semantic segmentation evaluator (caller keys are complete, not canonical official split)
    gt3d = tmp_path / "gt3d"
    pr3d = tmp_path / "pr3d"
    gt3d.mkdir()
    pr3d.mkdir()
    lbl = np.array([0, 1, 3, 4, 19, 34], dtype="<u4")
    lbl.tofile(gt3d / "000000.label")
    lbl.tofile(pr3d / "000000.label")
    res3d = evaluate_lidar_segmentation_dirs(pr3d, gt3d, expected_keys=["000000"], strict=True)
    assert res3d["metrics"]["mIoU"] == 1.0
    assert res3d["caller_split_complete"] is True
    assert res3d["canonical_split_match"] is False
    assert res3d["submittable"] is False

    # 3. 16-bit mm PNG depth evaluator
    gtd = tmp_path / "gtd"
    prd = tmp_path / "prd"
    gtd.mkdir()
    prd.mkdir()
    d_gt = np.full((32, 32), 10.0, dtype=np.float32)
    d_pr = np.full((32, 32), 10.2, dtype=np.float32)
    save_depth_png16(gtd / "f0.png", d_gt)
    save_depth_png16(prd / "f0.png", d_pr)
    res_d = evaluate_depth_dirs(prd, gtd, expected_keys=["f0"], strict=True)
    assert abs(res_d["metrics"]["mae_m"] - 0.2) < 1e-3
    assert res_d["metrics"]["within_25cm_pct"] == 100.0
    assert res_d["caller_split_complete"] is True
    assert res_d["canonical_split_match"] is False
    assert res_d["official_split_verified"] is False
    assert res_d["submittable"] is False
    rep_d = write_report(build_benchmark_report("depth_estimation", res_d, method_name="m"), tmp_path / "depth.json")
    ok_d, errs_d = validate_report(rep_d, require_submittable=False)
    assert ok_d and not errs_d
    ok_d_sub, errs_d_sub = validate_report(rep_d, require_submittable=True)
    assert not ok_d_sub and any("canonical_split_match" in e for e in errs_d_sub)

    # 4. Odometry evaluator
    ts = np.arange(10, dtype=np.float64) * 0.1
    gt_poses = np.stack([make_se3(np.eye(3), [i * 1.0, 0.2 * i, 0.0]) for i in range(10)], axis=0)
    est_poses = np.stack(
        [make_se3(np.eye(3), [i * 1.0 + 5.0, 0.2 * i - 3.0, 1.0]) for i in range(10)], axis=0
    )
    res_o = evaluate_odometry(Trajectory(ts, est_poses), Trajectory(ts, gt_poses), align="se3")
    assert res_o["ate_3d"]["rmse_m"] < 1e-4
    assert res_o["rpe_rot"]["rmse_deg"] < 1e-4
    assert res_o["submittable"] is True


def test_exporters_and_auditor(tmp_path: Path) -> None:
    seq_d = tmp_path / "Rellis-3D" / "00001"
    for sub in (
        "os1_cloud_node_kitti_bin",
        "pylon_camera_node",
        "pylon_camera_node_label_id",
        "pylon_camera_node_depth",
    ):
        (seq_d / sub).mkdir(parents=True)
    stem = "frame000000-1581623790_349"
    np.ones((20, 4), dtype="<f4").tofile(seq_d / "os1_cloud_node_kitti_bin" / "000000.bin")
    Image.fromarray(np.full((60, 80, 3), 120, dtype=np.uint8)).save(seq_d / "pylon_camera_node" / f"{stem}.jpg")
    Image.fromarray(np.full((60, 80), 3, dtype=np.uint8)).save(seq_d / "pylon_camera_node_label_id" / f"{stem}.png")
    save_depth_png16(seq_d / "pylon_camera_node_depth" / f"{stem}.png", np.full((60, 80), 8.0, dtype=np.float32))

    seq = RellisSequence("00001", root=tmp_path)
    kitti_meta = export_kitti_sequence(seq, tmp_path / "kitti_out", include_images=True, include_depth=True)
    assert kitti_meta["exported_frames"] == 1
    assert (tmp_path / "kitti_out" / "calib.txt").is_file()
    assert (tmp_path / "kitti_out" / "depth_2" / "000000.png").is_file()

    ply_meta = export_rgbd_ply(seq, 0, tmp_path / "cloud.ply", color_mode="semantic", stride=2)
    assert ply_meta["num_points"] == 30 * 40
    assert ply_meta["actual_color_mode"] == "semantic"
    assert (tmp_path / "cloud.ply").read_bytes().startswith(b"ply\nformat binary_little_endian 1.0")

    # Partial 1-frame installation must report INCOMPLETE, NOT PASS!
    audit = run_dataset_audit(data_root=tmp_path)
    assert audit["overall_status"] == "INCOMPLETE"
    calib_chk = next(c for c in audit["checks"] if c["check"] == "calibration_invariants")
    assert calib_chk["status"] == "PASS"


def test_cli_agent_installer_and_mcp_confinement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    r_ver = runner.invoke(app, ["version"])
    assert r_ver.exit_code == 0 and "rellis3d-devkit" in r_ver.stdout

    r_info = runner.invoke(app, ["info", "--json"])
    assert r_info.exit_code == 0
    payload = json.loads(r_info.stdout)
    assert len(payload["sequences"]) == 5 and payload["ontology_classes"] == 20

    r_cfg = runner.invoke(app, ["agent", "mcp-config"])
    assert r_cfg.exit_code == 0 and "rellis3d-devkit" in r_cfg.stdout
    assert "RELLIS3D_MCP_ALLOWED_ROOTS" in default_mcp_config()

    # Skill/plugin installer returns explicit installed vs skipped status
    ws_first = install_agent_skills("workspace", dest_root=tmp_path / "ws", include_agents_md=True)
    assert all(status == "installed" for _, status in ws_first)
    assert any(p.name == "rellis3d-dataset-usage" for p, _ in ws_first)
    assert (tmp_path / "ws" / ".agents" / "plugins" / "rellis3d-devkit" / "plugin.json").is_file()
    assert (tmp_path / "ws" / "AGENTS.md").is_file()

    ws_second = install_agent_skills("workspace", dest_root=tmp_path / "ws", include_agents_md=True, overwrite=False)
    assert all(status == "skipped" for _, status in ws_second)

    cl_paths = install_agent_skills("claude", dest_root=tmp_path / "cl")
    assert any(".claude" in str(p) and st == "installed" for p, st in cl_paths)

    # MCP root confinement
    allowed = tmp_path / "allowed_data"
    allowed.mkdir()
    monkeypatch.setenv("RELLIS3D_MCP_ALLOWED_ROOTS", str(allowed))
    assert resolve_confined_path(str(allowed)) == allowed.resolve()
    with pytest.raises(PermissionError):
        resolve_confined_path("/etc/passwd")
    inv = inspect_local_dataset(str(allowed))
    assert inv["sequences_found"] == 0
