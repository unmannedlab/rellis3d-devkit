"""Tests for evaluators, exporters, auditor, CLI, MCP confinement, and agent skill installer."""

from __future__ import annotations

import json
import tracemalloc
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
    evaluate_depth_arrays,
    evaluate_depth_dirs,
    evaluate_lidar_segmentation_dirs,
    evaluate_odometry,
    evaluate_segmentation_dirs,
    validate_report,
    write_report,
)
from rellis3d_devkit.export import export_kitti_sequence, export_rgbd_ply
from rellis3d_devkit.geometry import make_se3
from rellis3d_devkit.io.depth import load_depth_png16


def test_depth_dirs_streaming_matches_pooled_metrics(tmp_path: Path) -> None:
    """Frame-by-frame accumulation must equal metrics computed on all pixels pooled together."""
    rng = np.random.default_rng(0)
    preds, gts = [], []
    for i in range(5):
        gt = rng.uniform(0.6, 45.0, (40, 61)).astype(np.float32)
        gt[0, 0], gt[0, 1] = 1.5, 40.0  # range endpoints
        pred = np.clip(gt * rng.normal(1.0, 0.03 * (i + 1), gt.shape), 0.6, 65.0).astype(np.float32)
        pred[1, :4] = 0.0  # invalid predictions
        for name, arr, pool in (("p", pred, preds), ("g", gt, gts)):
            path = tmp_path / name / f"{i}.png"
            save_depth_png16(path, arr)
            pool.append(load_depth_png16(path))
    for n in (5, 4):
        if n == 4:
            (tmp_path / "p" / "4.png").unlink()
        res = evaluate_depth_dirs(tmp_path / "p", tmp_path / "g", strict=False)
        ref = evaluate_depth_arrays(np.stack(preds[:n]), np.stack(gts[:n]))
        assert res["num_evaluated_frames"] == n
        assert res["total_gt_pixels"] == ref["n_gt"]
        assert res["total_valid_pixels"] == ref["n_valid"]
        # Means may differ in the last rounded digit (summation order); everything else is exact
        assert res["by_range"].keys() == ref["by_range"].keys()
        pairs = [(res["metrics"], ref["overall"])]
        pairs += [(res["by_range"][k], ref["by_range"][k]) for k in ref["by_range"]]
        for got, want in pairs:
            assert got.keys() == want.keys()
            for k in want:
                if k in ("mae_m", "rmse_m", "abs_rel"):
                    assert got[k] == pytest.approx(want[k], abs=1.01e-4)
                else:
                    assert got[k] == want[k], k


def test_depth_dirs_memory_does_not_grow_with_frames(tmp_path: Path) -> None:
    shape = (300, 400)
    gt = np.random.default_rng(0).uniform(2.0, 39.0, shape).astype(np.float32)

    def peak_bytes(n: int) -> int:
        root = tmp_path / str(n)
        for i in range(n):
            save_depth_png16(root / "g" / f"{i}.png", gt)
            save_depth_png16(root / "p" / f"{i}.png", gt)
        tracemalloc.start()
        try:
            evaluate_depth_dirs(root / "p", root / "g", strict=False)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    # Retaining pixels would add at least 10 frames x 2 float64 maps
    assert peak_bytes(12) - peak_bytes(2) < 2 * gt.size * 8


def test_depth_dirs_percentage_ties_and_empty_predictions(tmp_path: Path) -> None:
    gt = np.full((1, 160), 10.0, dtype=np.float32)
    pred = np.full((1, 160), 20.0, dtype=np.float32)
    pred[0, :23] = 10.0  # 23/160 = 14.375%, a rounding tie
    save_depth_png16(tmp_path / "g" / "a.png", gt)
    save_depth_png16(tmp_path / "p" / "a.png", pred)
    res = evaluate_depth_dirs(tmp_path / "p", tmp_path / "g", strict=False)
    assert res["metrics"] == evaluate_depth_arrays(pred, gt)["overall"]

    save_depth_png16(tmp_path / "p" / "a.png", np.zeros_like(gt))
    res = evaluate_depth_dirs(tmp_path / "p", tmp_path / "g", strict=False)
    assert (res["metrics"], res["by_range"], res["coverage_pct"]) == ({"n": 0}, {}, 0.0)


def test_cli_odometry_export_eval_validate(tmp_path: Path) -> None:
    """The documented `export tum-traj` -> `eval odom` -> `eval validate` flow is submittable."""
    seq = tmp_path / "Rellis-3D" / "00000"
    seq.mkdir(parents=True)
    poses = np.tile(np.eye(4)[:3].ravel(), (20, 1))
    poses[:, 3] = np.arange(20) * 0.1
    np.savetxt(seq / "poses.txt", poses)
    gt, rep = str(tmp_path / "gt.txt"), str(tmp_path / "odom.json")
    export = ["export", "tum-traj", "00000", "--root", str(tmp_path), "-o", gt]
    runner = CliRunner()
    assert runner.invoke(app, export).exit_code != 0  # poses.txt alone has no real timestamps
    np.savetxt(seq / "times.txt", 1581624652.75 + np.arange(20) * 0.1, fmt="%.6f")
    for cmd in (export, ["eval", "odom", "--pred", gt, "--gt", gt, "-o", rep], ["eval", "validate", rep]):
        res = runner.invoke(app, cmd)
        assert res.exit_code == 0, res.output


@pytest.mark.parametrize("errs_mm", [[250], [0, 100, 300], [0, 100, 301, 900], [5, 5, 5, 5]])
def test_depth_dirs_median_odd_and_even(tmp_path: Path, errs_mm: list[int]) -> None:
    gt = np.full((1, len(errs_mm)), 10.0, dtype=np.float32)
    save_depth_png16(tmp_path / "g" / "a.png", gt)
    save_depth_png16(tmp_path / "p" / "a.png", gt + np.array([errs_mm], dtype=np.float32) / 1000.0)
    res = evaluate_depth_dirs(tmp_path / "p", tmp_path / "g", strict=False)
    assert res["metrics"]["med_err_m"] == round(float(np.median(errs_mm)) / 1000.0, 4)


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


def test_from_kitti_missing_times_file_raises(tmp_path: Path) -> None:
    np.savetxt(tmp_path / "poses.txt", np.tile(np.eye(4)[:3].ravel(), (3, 1)))
    with pytest.raises(FileNotFoundError, match="typo.txt"):
        Trajectory.from_kitti(tmp_path / "poses.txt", times_path=tmp_path / "typo.txt")
    assert Trajectory.from_kitti(tmp_path / "poses.txt").timestamps_synthetic is True


def test_depth_eval_zero_min_depth_skips_invalid_gt(tmp_path: Path) -> None:
    """0 encodes invalid GT, so it is never evaluated even when min_depth_m is 0."""
    gt = np.array([[0.0, 0.0, 10.0, 20.0]], dtype=np.float32)
    pred = np.array([[5.0, 0.0, 10.0, 21.0]], dtype=np.float32)
    save_depth_png16(tmp_path / "g" / "a.png", gt)
    save_depth_png16(tmp_path / "p" / "a.png", pred)
    res = evaluate_depth_dirs(tmp_path / "p", tmp_path / "g", min_depth_m=0.0, strict=False)
    assert (res["total_gt_pixels"], res["total_valid_pixels"]) == (2, 2)
    assert res["metrics"]["mae_m"] == 0.5
    assert res["metrics"] == evaluate_depth_arrays(pred, gt, min_depth_m=0.0)["overall"]
    json.dumps(res, allow_nan=False)
