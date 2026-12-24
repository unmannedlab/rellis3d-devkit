"""Adversarial regression tests covering every Critical, High, Medium, and Low finding from Codex review."""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from rellis3d_devkit import (
    Calibration,
    RellisBagReader,
    RellisSequence,
    Trajectory,
    load_depth_png16,
    save_depth_png16,
)
from rellis3d_devkit.agent.mcp_server import resolve_confined_path
from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.datasets.segmentation import Rellis2DSegDataset
from rellis3d_devkit.download import _validate_file_magic, extract_zip, sync_bundled_calibrations
from rellis3d_devkit.eval import (
    evaluate_depth_dirs,
    evaluate_lidar_segmentation_dirs,
    evaluate_odometry,
    evaluate_segmentation_dirs,
    validate_report,
)
from rellis3d_devkit.export import export_kitti_sequence, export_rgbd_ply
from rellis3d_devkit.geometry import invert_se3, make_se3
from rellis3d_devkit.io.bag import decode_image, decode_pointcloud2, iter_bag_indexed


def test_basler_corner_distortion_roundtrip_and_immutability() -> None:
    cal = Calibration.for_sequence("00000")

    # Cached calibration arrays must be immutable across callers
    with pytest.raises(ValueError):
        cal.basler.K[0, 0] = 0.0

    # Corner pixel (1919, 0) round-trip error must be < 1e-3 px (was 32.605 px without undistortion!)
    depth = np.zeros((1200, 1920), dtype=np.float32)
    corners = [(0, 0), (1919, 0), (0, 1199), (1919, 1199), (960, 600)]
    for u0, v0 in corners:
        depth[v0, u0] = 10.0
    pts_os1, u_arr, v_arr = cal.backproject_basler_depth(depth, target_frame="os1_lidar", stride=1)
    uv_rt, z_rt, _ = cal.project_points_to_basler(pts_os1, source_frame="os1_lidar")
    err_px = np.hypot(uv_rt[:, 0] - u_arr, uv_rt[:, 1] - v_arr)
    assert float(np.max(err_px)) < 1e-3
    np.testing.assert_allclose(z_rt, 10.0, atol=1e-4)

    # Disparity 0.5 px -> 335 m (> 65.5 m) must become 0.0 (invalid), NOT 65.5 m
    d_out = cal.stereo.disparity_to_depth(np.array([[0.5, 500.0, 16.759]], dtype=np.float32))
    assert d_out[0, 0] == 0.0  # > 65.5 m invalidated
    assert d_out[0, 1] == 0.0  # < 0.5 m invalidated
    assert abs(float(d_out[0, 2]) - 10.0) < 0.02


def test_forged_duplicate_odometry_and_se3_rpe_rotation() -> None:
    # 100-pose moving GT trajectory (99 m)
    gt_ts = np.arange(100, dtype=np.float64) * 0.1
    gt_poses = np.stack([make_se3(np.eye(3), [float(i), 0.0, 0.0]) for i in range(100)], axis=0)
    gt = Trajectory(gt_ts, gt_poses)

    # Forged submission: 100 identical poses at t=0
    forged_ts = np.zeros(100, dtype=np.float64)
    forged_poses = np.repeat(np.eye(4)[None, :, :], 100, axis=0)
    forged = Trajectory(forged_ts, forged_poses)

    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate_odometry(forged, gt, strict=True)
    with pytest.raises(ValueError, match="unique 1:1 matched"):
        evaluate_odometry(forged, gt, strict=False)

    # Orientation-only failure: exact translations, 30-degree yaw wobble every other frame
    rot_err_poses = gt_poses.copy()
    R_wobble = Rotation.from_euler("z", 30.0, degrees=True).as_matrix()
    for i in range(1, 100, 2):
        rot_err_poses[i, :3, :3] = R_wobble
    res_rot = evaluate_odometry(Trajectory(gt_ts, rot_err_poses), gt, align="se3")
    assert res_rot["ate_3d"]["rmse_m"] < 1e-4
    assert res_rot["rpe_rot"]["rmse_deg"] > 25.0


def test_depth_abstention_and_exact_40m_bin(tmp_path: Path) -> None:
    gtd = tmp_path / "gt"
    prd = tmp_path / "pr"
    gtd.mkdir()
    prd.mkdir()
    d_gt = np.full((100, 100), 10.0, dtype=np.float32)
    d_gt[0, 0] = 40.0  # exact max_depth boundary
    d_pr_abstain = np.zeros((100, 100), dtype=np.float32)
    d_pr_abstain[0, 0] = 40.0  # 1/10000 pixel = 0.01% coverage!
    save_depth_png16(gtd / "f0.png", d_gt)
    save_depth_png16(prd / "f0.png", d_pr_abstain)

    res = evaluate_depth_dirs(prd, gtd, expected_keys=["f0"], strict=True)
    assert res["coverage_pct"] == 0.01
    assert res["submittable"] is False  # abstention rejected!
    assert "20-40m" in res["by_range"]  # exact 40.0 m included in top bin!


def test_multiseq_same_basename_and_invalid_class_999(tmp_path: Path) -> None:
    # Two sequences sharing basename `000000.label` must NOT overwrite each other
    for seq, gt_cls, pr_cls in [("00000", 1, 1), ("00001", 3, 4)]:
        (tmp_path / "gt" / seq).mkdir(parents=True)
        (tmp_path / "pr" / seq).mkdir(parents=True)
        np.full(10, gt_cls, dtype="<u4").tofile(tmp_path / "gt" / seq / "000000.label")
        np.full(10, pr_cls, dtype="<u4").tofile(tmp_path / "pr" / seq / "000000.label")

    res = evaluate_lidar_segmentation_dirs(
        tmp_path / "pr",
        tmp_path / "gt",
        expected_keys=["00000/000000", "00001/000000"],
        strict=True,
    )
    assert res["num_evaluated_scans"] == 2
    assert res["metrics"]["mIoU"] < 1.0  # 00001 mismatch was NOT overwritten!

    # Invalid contiguous class ID 999 must NEVER be clipped into class 19 (rubble)
    gt2 = tmp_path / "gt2"
    pr2 = tmp_path / "pr2"
    gt2.mkdir()
    pr2.mkdir()
    Image.fromarray(np.full((4, 4), 34, dtype=np.uint8)).save(gt2 / "a.png")  # raw 34 -> contiguous 19
    Image.fromarray(np.full((4, 4), 255, dtype=np.uint8)).save(pr2 / "a.png")  # invalid contiguous 255
    with pytest.raises(ValueError, match="out-of-range"):
        evaluate_segmentation_dirs(pr2, gt2, raw_gt_ids=True, raw_pred_ids=False, strict=True)
    res_p = evaluate_segmentation_dirs(pr2, gt2, raw_gt_ids=True, raw_pred_ids=False, strict=False)
    assert res_p["metrics"]["mIoU"] == 0.0
    assert res_p["metrics"]["invalid_prediction_pixels"] == 16

    # Multi-channel RGB mask rejected
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(pr2 / "a.png")
    with pytest.raises(ValueError, match="single-channel 2D"):
        evaluate_segmentation_dirs(pr2, gt2, raw_gt_ids=True, raw_pred_ids=False, strict=True)


def test_skeletal_report_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "skeletal.json"
    bad.write_text(
        json.dumps(
            {
                "dataset": "RELLIS-3D",
                "devkit_version": None,
                "task": "semantic_segmentation_2d",
                "method_name": None,
                "timestamp_utc": 12345,
                "submittable": True,
                "provenance": "not-a-dict",
                "results": {
                    "task": "semantic_segmentation_2d",
                    "missing_predictions": 0,
                    "metrics": {"mIoU": 0.9},
                },
            }
        ),
        encoding="utf-8",
    )
    ok, errs = validate_report(bad, require_submittable=True)
    assert not ok
    assert len(errs) >= 5


def test_mcp_implicit_root_and_symlink_escape_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    allowed = tmp_path / "safe"
    allowed.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    (allowed / "escape_link.png").symlink_to(outside)

    monkeypatch.setenv("RELLIS3D_MCP_ALLOWED_ROOTS", str(allowed))
    monkeypatch.setenv("RELLIS3D_DATA_ROOT", "/etc")

    # Implicit no-argument target (/etc via RELLIS3D_DATA_ROOT) must be blocked!
    with pytest.raises(PermissionError):
        resolve_confined_path(str(DataPaths.resolve().root), check_descendants=True)

    # Descendant symlink escaping allowed root must be blocked!
    with pytest.raises(PermissionError, match="Symlink"):
        resolve_confined_path(str(allowed), check_descendants=True)


def test_downloader_part_magic_sharded_zipbomb_and_calib_hash(tmp_path: Path) -> None:
    # .part temp file with bad ZIP magic must be rejected using logical_name="foo.zip"
    part = tmp_path / ".foo.zip.123.part"
    part.write_bytes(b"NOT A ZIP FILE")
    with pytest.raises(ValueError, match="not a valid ZIP"):
        _validate_file_magic(part, logical_name="foo.zip")

    # Sub-1 MiB sharded ZIP bomb (500 KB zeros -> ~500 B compressed, ratio ~1000x > 120x)
    bomb = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zero_shard.bin", b"\x00" * (512 * 1024))
    with pytest.raises(RuntimeError, match="compression ratio"):
        extract_zip(bomb, tmp_path / "bomb_out")

    # Duplicate normalized zip member rejected; aggregate ratio (120x) and free-space checks enforced
    dup_zip = tmp_path / "dup.zip"
    with zipfile.ZipFile(dup_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a/file.txt", b"first")
        zf.writestr("a/./file.txt", b"second")
    with pytest.raises(RuntimeError, match="Duplicate normalized"):
        extract_zip(dup_zip, tmp_path / "dup_out")

    # Member under 300x (~150x) still triggers aggregate limit (120x) when archive-wide ratio exceeds 120x
    agg_zip = tmp_path / "agg.zip"
    rng_z = np.random.default_rng(7)
    # Mix sparse zeros with small noise so member ratio lands between 130x and 280x
    payload_mid = b"\x00" * (250 * 1024) + rng_z.bytes(1024)
    with zipfile.ZipFile(agg_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mid.bin", payload_mid)
    with pytest.raises(RuntimeError, match="Aggregate compression ratio"):
        extract_zip(agg_zip, tmp_path / "agg_out")

    # Insufficient free disk space rejected before writing
    import shutil as _shutil

    ok_zip = tmp_path / "small.zip"
    with zipfile.ZipFile(ok_zip, "w") as zf:
        zf.writestr("ok.txt", b"hello world" * 100)
    orig_du = _shutil.disk_usage
    def _low_disk(_p: object) -> object:
        return _shutil._ntuple_diskusage(1000, 999, 1)

    _shutil.disk_usage = _low_disk  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="Insufficient free disk space"):
            extract_zip(ok_zip, tmp_path / "small_out")
    finally:
        _shutil.disk_usage = orig_du

    # Stale/tampered local calibration YAML is refreshed via SHA-256 comparison
    paths = DataPaths.resolve(tmp_path / "data")
    paths.calibration_dir.mkdir(parents=True)
    tampered = paths.calibration_dir / "calib_20261222.yaml"
    tampered.write_text("version: tampered\n", encoding="utf-8")
    written = sync_bundled_calibrations(paths, overwrite=False)
    assert tampered in written
    assert "2026-12-22" in tampered.read_text(encoding="utf-8")


def test_bag_hardware_sync_per_message_window_and_decoders(tmp_path: Path) -> None:
    def _pf(kv: dict) -> bytes:
        return b"".join(
            struct.pack("<I", len(k.encode() + b"=" + v)) + k.encode() + b"=" + v for k, v in kv.items()
        )

    def _rec(hkv: dict, data: bytes) -> bytes:
        hb = _pf(hkv)
        return struct.pack("<I", len(hb)) + hb + struct.pack("<I", len(data)) + data

    def _hdr_msg(sec: int, nsec: int, tag: bytes) -> bytes:
        return struct.pack("<IIII", 1, sec, nsec, len(tag)) + tag

    # Build unindexed bag with 3 topics having SAME hardware stamp (1000.000s) but +25ms/+114ms/+120ms bag delays,
    # PLUS an out-of-window message at 1005.0s inside the same chunk!
    topics = [
        (0, "/pylon_camera_node/image_raw", "sensor_msgs/Image", 0.025),
        (1, "/nerian/left/image_raw", "sensor_msgs/Image", 0.114),
        (2, "/os1_cloud_node/points", "sensor_msgs/PointCloud2", 0.120),
    ]
    buf = bytearray(b"#ROSBAG V2.0\n")
    chunk_inner = bytearray()
    for cid, tname, mtype, _ in topics:
        chunk_inner.extend(
            _rec({"op": b"\x07", "conn": struct.pack("<I", cid), "topic": tname.encode()}, _pf({"topic": tname.encode(), "type": mtype.encode()}))
        )
    # Permuted order across two hardware timestamps (1000.0 and 1005.0)
    for h_sec in (1000, 1005):
        for cid, _, _, delay in reversed(topics):
            bt = h_sec + delay
            bs = int(bt)
            bns = round((bt - bs) * 1e9)
            chunk_inner.extend(
                _rec(
                    {"op": b"\x02", "conn": struct.pack("<I", cid), "time": struct.pack("<II", bs, bns)},
                    _hdr_msg(h_sec, 0, f"c{cid}_{h_sec}".encode()),
                )
            )
    buf.extend(
        _rec({"op": b"\x05", "compression": b"none", "size": struct.pack("<I", len(chunk_inner))}, bytes(chunk_inner))
    )
    bag_p = tmp_path / "sync.bag"
    bag_p.write_bytes(bytes(buf))

    # Per-message window filtering on unindexed bag: [1004.5, 1006.0) keeps ONLY 1005.0
    win_msgs = list(iter_bag_indexed(bag_p, time_windows=[(1004.5, 1006.0)], time_domain="header"))
    assert len(win_msgs) == 3
    assert all(m.header_timestamp == 1005.0 for m in win_msgs)

    # Hardware-timestamp synchronization pairs all 3 despite 95 ms bag-write skew & permuted order!
    reader = RellisBagReader(bag_p)
    synced = list(
        reader.iter_synchronized(
            "/pylon_camera_node/image_raw",
            ["/nerian/left/image_raw", "/os1_cloud_node/points"],
            slop_s=0.01,
        )
    )
    assert len(synced) == 2
    assert synced[0]["header_timestamp"] == 1000.0
    assert all(abs(dt) < 1e-6 for dt in synced[0]["dt_from_anchor_s"].values())

    # Decode mono16 preserving uint16 & respecting row padding
    enc = b"mono16"
    row_pad = struct.pack("<2H", 1000, 45000) + b"\x00\x00"  # width=2 (4 bytes), step=6
    img_raw = (
        struct.pack("<IIII", 1, 10, 0, 0)
        + struct.pack("<II", 1, 2)
        + struct.pack("<I", len(enc))
        + enc
        + struct.pack("<BI", 0, 6)
        + struct.pack("<I", len(row_pad))
        + row_pad
    )
    dec_im = decode_image(img_raw)["image"]
    assert dec_im.dtype == np.uint16 and dec_im.tolist() == [[1000, 45000]]

    # Truncated PointCloud2 must raise ValueError, not silently return origin zeros
    pc_raw = (
        struct.pack("<IIII", 1, 10, 0, 0)
        + struct.pack("<III", 1, 2, 3)
        + b"".join(struct.pack("<I", 1) + k + struct.pack("<IBI", o, 7, 1) for k, o in [(b"x", 0), (b"y", 4), (b"z", 8)])
        + struct.pack("<BIII", 0, 12, 24, 4)
        + b"\x00\x00\x00\x00"
    )
    with pytest.raises(ValueError, match="Truncated PointCloud2"):
        decode_pointcloud2(pc_raw)


def test_kitti_cam0_poses_ply_strict_depth_int32_and_strict_split(tmp_path: Path) -> None:
    # 1. KITTI camera-0 rebased poses on rotating trajectory with non-identity os1->cam lever arm
    seq_d = tmp_path / "Rellis-3D" / "00000"
    (seq_d / "os1_cloud_node_kitti_bin").mkdir(parents=True)
    for i in range(2):
        np.ones((5, 4), dtype="<f4").tofile(seq_d / "os1_cloud_node_kitti_bin" / f"{i:06d}.bin")
    R0 = np.eye(3)
    R1 = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
    T0 = make_se3(R0, [0.0, 0.0, 0.0])
    T1 = make_se3(R1, [2.0, 0.0, 0.0])
    np.savetxt(str(seq_d / "poses.txt"), np.vstack([T0[:3, :4].ravel(), T1[:3, :4].ravel()]))

    seq = RellisSequence("00000", root=tmp_path)
    out_k = tmp_path / "kitti"
    res = export_kitti_sequence(seq, out_k, include_images=False, include_depth=False)
    assert res["pose_convention"] == "kitti_camera_0_rebased"
    p_kitti = Trajectory.from_kitti(out_k / "poses.txt").poses
    np.testing.assert_allclose(p_kitti[0], np.eye(4), atol=1e-6)
    T_os1_cam = seq.calib.get_transform("os1_lidar", "pylon_camera")
    expected_1 = invert_se3(T0 @ T_os1_cam) @ (T1 @ T_os1_cam)
    np.testing.assert_allclose(p_kitti[1], expected_1, atol=1e-5)
    # Non-empty target refused without overwrite=True
    with pytest.raises(FileExistsError):
        export_kitti_sequence(seq, out_k, overwrite=False)

    # 2. PLY strict missing-semantic refusal
    (seq_d / "pylon_camera_node_depth").mkdir()
    save_depth_png16(seq_d / "pylon_camera_node_depth" / "frame000000-1581624652_750.png", np.full((8, 8), 5.0, dtype=np.float32))
    seq2 = RellisSequence("00000", root=tmp_path)
    with pytest.raises(FileNotFoundError, match="semantic"):
        export_rgbd_ply(seq2, 0, tmp_path / "x.ply", color_mode="semantic")
    fb = export_rgbd_ply(seq2, 0, tmp_path / "x.ply", color_mode="semantic", allow_fallback=True)
    assert fb["actual_color_mode"] == "gray"

    # 3. Signed 32-bit image with negative value rejected by load_depth_png16
    bad_tif = tmp_path / "neg_i32.tif"
    Image.fromarray(np.array([[-5, 1000]], dtype=np.int32), mode="I").save(bad_tif)
    with pytest.raises(ValueError, match="out-of-uint16-range"):
        load_depth_png16(bad_tif)

    # 4. Strict split dataset rejects missing files
    split_f = tmp_path / "split.lst"
    split_f.write_text("00000/pylon_camera_node/missing.jpg 00000/pylon_camera_node_label_id/missing.png\n")
    with pytest.raises(FileNotFoundError):
        Rellis2DSegDataset(root=tmp_path, split_file=split_f, strict=True)
    ds_perm = Rellis2DSegDataset(root=tmp_path, split_file=split_f, strict=False)
    assert len(ds_perm) == 0 and len(ds_perm.skipped_entries) == 1


def test_lidar_3d_eval_ghost_zero_returns_and_canonical_split_flags(tmp_path: Path) -> None:
    from rellis3d_devkit.eval.segmentation import (
        CANONICAL_LIDAR_SPLITS,
        classify_split_source,
        compute_keyset_sha256,
    )

    ghost_keys = ["00000/000000", "00002/000000", "00002/000001", "00003/000000"]
    gt_root = tmp_path / "gt"
    pr_root = tmp_path / "pr"
    pts_root = tmp_path / "pts"

    for k in ghost_keys:
        seq, fid = k.split("/")
        for r in (gt_root, pr_root, pts_root):
            (r / seq).mkdir(parents=True, exist_ok=True)
        pts = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 1.0], [6.0, 1.0, 0.0, 1.0]], dtype="<f4")
        gt_lbl = np.array([17, 17, 3, 3], dtype="<u4")
        pr_lbl = np.array([0, 0, 3, 3], dtype="<u4")
        pts.tofile(pts_root / seq / f"{fid}.bin")
        gt_lbl.tofile(gt_root / seq / f"{fid}.label")
        pr_lbl.tofile(pr_root / seq / f"{fid}.label")

    # 1. Without points_dir -> ghost_scans_unfiltered populated & submittable=False
    res_blocked = evaluate_lidar_segmentation_dirs(pr_root, gt_root, expected_keys=ghost_keys, strict=True)
    assert res_blocked["zero_return_filtered"] is False
    assert res_blocked["ghost_scans_unfiltered"] == ghost_keys
    assert res_blocked["submittable"] is False
    assert res_blocked["split_verification_source"] == "caller_expected_keys"
    assert res_blocked["canonical_split_match"] is False

    # 2. With points_dir -> ghost (0,0,0) returns ignored -> perfect 1.0 mIoU; still not canonical official split
    res_filt = evaluate_lidar_segmentation_dirs(
        pr_root, gt_root, points_dir=pts_root, expected_keys=ghost_keys, strict=True
    )
    assert res_filt["evaluation_protocol"] == "xyz_zero_return_filtered"
    assert res_filt["zero_return_filtered"] is True
    assert res_filt["zero_return_points_ignored"] == 8
    assert res_filt["ghost_nonzero_gt_points_ignored"] == 8
    assert res_filt["metrics"]["mIoU"] == 1.0
    assert res_filt["caller_split_complete"] is True
    assert res_filt["submittable"] is False  # non-canonical 4-scan subset cannot earn official submittable!

    # 3. Legacy unfiltered mode never receives corrected official submittable=True
    res_leg = evaluate_lidar_segmentation_dirs(
        pr_root, gt_root, filter_zero_returns=False, expected_keys=ghost_keys, strict=True
    )
    assert res_leg["evaluation_protocol"] == "legacy_label_only"
    assert res_leg["metrics"]["mIoU"] < 1.0
    assert res_leg["submittable"] is False

    # 4. Prefixed Rellis-3D/ layout never collapses 00000 and 00001; Velodyne is not flagged as Ouster ghost!
    pref_root = tmp_path / "pref"
    for seq_n, has_zero in [("00000", True), ("00001", False)]:
        (pref_root / "Rellis-3D" / seq_n / "os1_cloud_node_kitti_bin").mkdir(parents=True)
        (pref_root / "Rellis-3D" / seq_n / "os1_cloud_node_semantickitti_label_id").mkdir(parents=True)
        pts_s = np.array([[0.0, 0.0, 0.0, 0.0] if has_zero else [4.0, 0.0, 0.0, 1.0], [5.0, 0.0, 0.0, 1.0]], dtype="<f4")
        lbl_s = np.array([17, 3], dtype="<u4")
        pts_s.tofile(pref_root / "Rellis-3D" / seq_n / "os1_cloud_node_kitti_bin" / "000000.bin")
        lbl_s.tofile(pref_root / "Rellis-3D" / seq_n / "os1_cloud_node_semantickitti_label_id" / "000000.label")
    res_pref = evaluate_lidar_segmentation_dirs(
        pref_root, pref_root, points_dir=pref_root, strict=True
    )
    # Exactly 1 zero return in 00000 and 0 in 00001 -> must NOT reuse 00000's cloud for 00001!
    assert res_pref["ghost_nonzero_gt_points_ignored"] == 1

    vel_root = tmp_path / "vel_only"
    (vel_root / "00000" / "vel_cloud_node_semantickitti_label_id").mkdir(parents=True)
    np.array([3, 3], dtype="<u4").tofile(vel_root / "00000" / "vel_cloud_node_semantickitti_label_id" / "000000.label")
    res_vel = evaluate_lidar_segmentation_dirs(vel_root, vel_root, strict=True)
    assert res_vel["ghost_scans_unfiltered"] == []

    # 5. Canonical SHA-256 verification rejects 1-key-swapped manifest with identical count
    fake_keys = {f"00000/os1_cloud_node_semantickitti_label_id/{i:06d}" for i in range(3343)}
    src, cname, cmatch, _sha = classify_split_source(
        split_manifest=Path("pt_test.lst"),
        expected_keys=None,
        resolved_keys=fake_keys,
        canonical_splits=CANONICAL_LIDAR_SPLITS,
    )
    assert src == "custom_manifest" and cname is None and cmatch is False
    # Exact digest match succeeds
    synthetic_canon = {"mini.lst": (2, compute_keyset_sha256(["a/0", "a/1"]))}
    src2, cname2, cmatch2, _ = classify_split_source(
        split_manifest=Path("mini.lst"),
        expected_keys=None,
        resolved_keys={"a/0", "a/1"},
        canonical_splits=synthetic_canon,
    )
    assert src2 == "canonical_official_manifest" and cname2 == "mini.lst" and cmatch2 is True
