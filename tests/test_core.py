"""Core SDK tests: registries, 2026-12-22 calibration, 20-class ontology, I/O, and ROS bag reader."""

from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rellis3d_devkit import (
    Calibration,
    Ontology,
    RellisBagReader,
    RellisSequence,
    Trajectory,
    depth_to_uint16_mm,
    deskew_os1_scan,
    get_package,
    get_sequence,
    list_packages,
    list_sequences,
    load_depth_png16,
    rear_comoving_cluster_mask,
    save_depth_png16,
)
from rellis3d_devkit.download import extract_zip
from rellis3d_devkit.geometry import invert_se3, make_se3, transform_points
from rellis3d_devkit.io.bag import iter_bag_indexed, peek_header_stamp, read_bag_index


def test_registries_complete() -> None:
    seqs = list_sequences()
    assert [s.name for s in seqs] == ["00000", "00001", "00002", "00003", "00004"]
    assert sum(s.lidar_scans for s in seqs) == 13556
    assert sum(s.annotated_2d_frames for s in seqs) == 6234
    assert get_sequence("2").name == "00002"
    assert len(list_packages()) >= 18
    assert get_package("depth_basler_rgbd").size_bytes > 3_000_000_000


def test_calibration_se3_projections_and_day_shift() -> None:
    cal0 = Calibration.for_sequence("00000")
    cal2 = Calibration.for_sequence("00002")

    # Cycle consistency and non-inverted vel2os1
    T_os1_vel = cal0.get_transform("os1_lidar", "velodyne")
    assert T_os1_vel[2, 3] < -0.1
    T_roundtrip = cal0.get_transform("pylon_camera", "os1_lidar") @ cal0.get_transform("os1_lidar", "pylon_camera")
    np.testing.assert_allclose(T_roundtrip, np.eye(4), atol=1e-12)

    # VN-300 day-1 vs day-2 yaw shift (~3.22 deg)
    T_vn_0 = cal0.get_transform("os1_lidar", "vectornav_imu")
    T_vn_2 = cal2.get_transform("os1_lidar", "vectornav_imu")
    R_diff = T_vn_2[:3, :3].T @ T_vn_0[:3, :3]
    angle_deg = float(np.degrees(np.arccos(np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0))))
    assert 2.8 < angle_deg < 3.6

    # Basler back-projection -> forward projection consistency
    depth = np.zeros((1200, 1920), dtype=np.float32)
    depth[500:700, 800:1100] = 10.0
    pts_os1, _u, _v = cal0.backproject_basler_depth(depth, target_frame="os1_lidar", stride=10)
    assert pts_os1.shape[0] > 100
    _uv, z, valid = cal0.project_points_to_basler(pts_os1, source_frame="os1_lidar")
    assert np.all(valid)
    np.testing.assert_allclose(z, 10.0, atol=1e-4)

    # Stereo disparity -> depth with static rig affine
    disp = np.array([[0.0, 10.0]], dtype=np.float32)
    d_raw = cal0.stereo.disparity_to_depth(disp, apply_static_affine=False)
    d_cal = cal0.stereo.disparity_to_depth(disp, apply_static_affine=True)
    assert d_raw[0, 0] == 0.0 and d_cal[0, 0] == 0.0
    assert d_cal[0, 1] < d_raw[0, 1]  # positive bias increases disparity -> closer depth


def test_ontology_bijection_and_colorize() -> None:
    ont = Ontology.load()
    assert ont.num_classes == 20
    raw = np.array([[0, 1, 3, 19, 31, 34]], dtype=np.int64)
    cont = ont.raw_to_contiguous(raw, strict=True)
    assert cont.tolist() == [[0, 1, 2, 14, 17, 19]]
    np.testing.assert_array_equal(ont.contiguous_to_raw(cont), raw)

    rgb = ont.colorize(raw, is_raw=True)
    assert rgb.shape == (1, 6, 3) and rgb.dtype == np.uint8
    assert tuple(rgb[0, 2]) == (0, 102, 0)  # grass

    trav = ont.to_traversability(raw, is_raw=True)
    assert trav[0, 1] == 1  # dirt -> smooth_traversable
    assert trav[0, 4] == 3  # puddle -> soft_or_wet_hazard

    with pytest.raises(ValueError):
        ont.raw_to_contiguous(np.array([999]), strict=True)


def test_depth_png16_and_trajectory_roundtrip(tmp_path: Path) -> None:
    d_in = np.array([[0.0, np.nan, 0.2, 1.234], [12.5, 65.5, 80.0, np.inf]], dtype=np.float32)
    u16 = depth_to_uint16_mm(d_in, min_depth_m=0.5, max_depth_m=65.5)
    assert u16[0, 0] == 0 and u16[0, 2] == 0 and u16[0, 3] == 1234 and u16[1, 2] == 0

    p = save_depth_png16(tmp_path / "d.png", d_in)
    d_out = load_depth_png16(p)
    np.testing.assert_allclose(d_out[0, 3], 1.234, atol=1e-4)
    np.testing.assert_allclose(d_out[1, 1], 65.5, atol=1e-4)
    assert d_out[1, 2] == 0.0

    poses = np.stack([make_se3(np.eye(3), [i * 1.5, 0.0, 0.0]) for i in range(5)], axis=0)
    traj = Trajectory(timestamps=np.arange(5, dtype=np.float64) * 0.1, poses=poses)
    assert abs(traj.total_length_m() - 6.0) < 1e-6
    tum_p = traj.to_tum(tmp_path / "traj.tum")
    traj_rt = Trajectory.from_tum(tum_p)
    np.testing.assert_allclose(traj_rt.positions, traj.positions, atol=1e-5)
    _R_mid, t_mid = traj_rt.interpolate(np.array([0.15]))
    np.testing.assert_allclose(t_mid[0], [2.25, 0.0, 0.0], atol=1e-5)


def test_sequence_loader_and_duplicate_label_dedup(tmp_path: Path) -> None:
    seq_d = tmp_path / "Rellis-3D" / "00000"
    for sub in (
        "os1_cloud_node_kitti_bin",
        "os1_cloud_node_semantickitti_label_id",
        "pylon_camera_node",
        "pylon_camera_node_label_id",
        "pylon_camera_node_depth",
    ):
        (seq_d / sub).mkdir(parents=True)

    stem = "frame001493-1581624802_049"
    pts = np.ones((10, 4), dtype=np.float32)
    pts.tofile(seq_d / "os1_cloud_node_kitti_bin" / "001493.bin")
    np.full(10, 3, dtype=np.uint32).tofile(seq_d / "os1_cloud_node_semantickitti_label_id" / "001493.label")
    Image.fromarray(np.full((16, 24, 3), 100, dtype=np.uint8)).save(seq_d / "pylon_camera_node" / f"{stem}.jpg")
    # Simulate official 00000 stray duplicate .jpg alongside .png
    Image.fromarray(np.full((16, 24), 3, dtype=np.uint8)).save(seq_d / "pylon_camera_node_label_id" / f"{stem}.png")
    Image.fromarray(np.full((16, 24), 1, dtype=np.uint8)).save(seq_d / "pylon_camera_node_label_id" / f"{stem}.jpg")
    save_depth_png16(seq_d / "pylon_camera_node_depth" / f"{stem}.png", np.full((16, 24), 5.0, dtype=np.float32))

    seq = RellisSequence("00000", root=tmp_path)
    assert seq.frame_ids(require=("rgb", "label_2d", "depth_basler", "os1_bin")) == [1493]
    fr = seq.load_frame(1493)
    assert fr.label_2d is not None and int(fr.label_2d[0, 0]) == 3  # preferred .png over stray .jpg!
    assert fr.depth_basler is not None and abs(float(fr.depth_basler[0, 0]) - 5.0) < 1e-3
    assert abs((fr.timestamp_s or 0.0) - 1581624802.049) < 1e-6


def test_zip_slip_blocked_and_indexed_bag_reader(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(RuntimeError, match="Unsafe zip member"):
        extract_zip(bad_zip, tmp_path / "out")

    # Build minimal indexed ROS 1 Bag v2.0
    def _pack_fields(kv: dict) -> bytes:
        return b"".join(
            struct.pack("<I", len(k.encode() + b"=" + v)) + k.encode() + b"=" + v
            for k, v in kv.items()
        )

    def _pack_rec(hkv: dict, data: bytes) -> bytes:
        hb = _pack_fields(hkv)
        return struct.pack("<I", len(hb)) + hb + struct.pack("<I", len(data)) + data

    buf = bytearray(b"#ROSBAG V2.0\n")
    hdr_pos = len(buf)
    ph = _pack_rec(
        {
            "op": b"\x03",
            "index_pos": struct.pack("<Q", 0),
            "conn_count": struct.pack("<I", 1),
            "chunk_count": struct.pack("<I", 2),
        },
        b" " * 64,
    )
    buf.extend(ph)
    conn_rec = _pack_rec(
        {"op": b"\x07", "conn": struct.pack("<I", 0), "topic": b"/nerian/left/image_raw"},
        _pack_fields({"topic": b"/nerian/left/image_raw", "type": b"sensor_msgs/Image"}),
    )
    cmetas = []
    for ts in (100, 200):
        cpos = len(buf)
        payload = struct.pack("<IIII", 1, ts, 500_000_000, 3) + b"cam"
        sub = _pack_rec(
            {"op": b"\x02", "conn": struct.pack("<I", 0), "time": struct.pack("<II", ts, 600_000_000)},
            payload,
        )
        cb = conn_rec + sub
        buf.extend(_pack_rec({"op": b"\x05", "compression": b"none", "size": struct.pack("<I", len(cb))}, cb))
        cmetas.append((cpos, ts))
    idx_pos = len(buf)
    buf.extend(conn_rec)
    for cpos, ts in cmetas:
        buf.extend(
            _pack_rec(
                {
                    "op": b"\x06",
                    "ver": struct.pack("<I", 1),
                    "chunk_pos": struct.pack("<Q", cpos),
                    "start_time": struct.pack("<II", ts, 600_000_000),
                    "end_time": struct.pack("<II", ts, 600_000_000),
                    "count": struct.pack("<I", 1),
                },
                struct.pack("<II", 0, 1),
            )
        )
    real_h = _pack_rec(
        {
            "op": b"\x03",
            "index_pos": struct.pack("<Q", idx_pos),
            "conn_count": struct.pack("<I", 1),
            "chunk_count": struct.pack("<I", 2),
        },
        b" " * 64,
    )
    buf[hdr_pos : hdr_pos + len(real_h)] = real_h
    bag_p = tmp_path / "test.bag"
    bag_p.write_bytes(bytes(buf))

    conns, chunks = read_bag_index(bag_p)
    assert len(conns) == 1 and len(chunks) == 2
    msgs = list(iter_bag_indexed(bag_p, topics=["/nerian/left/image_raw"], time_windows=[(199.0, 201.0)]))
    assert len(msgs) == 1
    assert abs(peek_header_stamp(msgs[0].raw) - 200.5) < 1e-6
    reader = RellisBagReader(bag_p)
    assert reader.topics == ["/nerian/left/image_raw"]


def test_rear_comoving_cluster_mask_and_registry_metadata() -> None:
    pts = np.array(
        [
            [2.8, 0.0, 0.0, 10.0],    # inside bounded rear cluster [2.25, 4.0)
            [3.2, -0.5, 0.4, 20.0],   # inside bounded rear cluster
            [6.5, 0.0, 0.0, 25.0],    # far terrain (> 4.0 m) excluded by default x_max=4.0
            [2.0, 0.0, 0.0, 30.0],    # too close (< 2.25 m)
            [-3.0, 0.0, 0.0, 40.0],   # front of robot (-X)
            [3.0, 1.5, 0.0, 50.0],    # outside |y| < 1.2
            [3.0, 0.0, 0.8, 60.0],    # outside |z| < 0.65
        ],
        dtype=np.float32,
    )
    mask = rear_comoving_cluster_mask(pts)
    assert mask.dtype == np.bool_
    assert mask.tolist() == [True, True, False, False, False, False, False]

    # Explicit unbounded mode includes far point at x=6.5
    mask_unbounded = rear_comoving_cluster_mask(pts, x_max=None)
    assert mask_unbounded.tolist() == [True, True, True, False, False, False, False]

    with pytest.raises(ValueError, match="x_max"):
        rear_comoving_cluster_mask(pts, x_min=3.0, x_max=2.5)

    # Sequence registry sanity: no placeholder round synced sizes; durations match spans; 00001 clean
    for s in list_sequences():
        assert s.synced_bag_size_bytes % 1_000_000 != 0, f"Placeholder synced bag size on {s.name}"
        assert s.duration_s > 200.0
    assert get_sequence("00001").is_clean is True
    assert get_sequence("00003").is_clean is False
    assert any("000000.label" in msg for msg in get_sequence("00003").known_issues)

    # Per-sequence timing diagnostics exposed through Calibration API, alias load(), and summary_dict()
    cal3 = Calibration.for_sequence("00003")
    cal3_alias = Calibration.load(sequence="3")
    assert cal3.sequence_timing_diagnostics_ms is not None
    assert cal3_alias.sequence == "00003"
    assert cal3_alias.sequence_timing_diagnostics_ms == cal3.sequence_timing_diagnostics_ms
    assert cal3.sequence_timing_diagnostics_ms["os1_header_minus_cam_ms"] == pytest.approx(34.24)
    assert cal3.timing_diagnostics_meta["sign_convention"].startswith("positive_means_")
    summ = cal3.summary_dict()
    assert summ["sequence_timing_diagnostics_ms"]["os1_imu_selected_ms"] == 15.0


def test_deskew_os1_scan_exact_recovery_and_zero_returns() -> None:
    from scipy.spatial.transform import Rotation

    n_poses = 6
    ts = np.arange(n_poses, dtype=np.float64) * 0.1
    poses = np.stack(
        [
            make_se3(
                Rotation.from_euler("z", 0.08 * i).as_matrix(),
                [1.2 * i, -0.3 * i, 0.05 * i],
            )
            for i in range(n_poses)
        ],
        axis=0,
    )
    traj = Trajectory(timestamps=ts, poses=poses)

    n_cols = 128
    rng = np.random.default_rng(42)
    world_static = rng.uniform(-10.0, 10.0, size=(n_cols, 64, 3))
    world_static[..., 0] += 15.0  # ensure non-zero returns
    intensities = rng.uniform(0.0, 1.0, size=(n_cols * 64, 1))

    for offset in (0.0, 0.75):
        scan_idx = 2
        t_col = np.linspace(0.0, 0.10, n_cols, endpoint=False)
        ts_mid = float(np.interp(scan_idx + offset, np.arange(n_poses, dtype=np.float64), ts))
        ts_q = ts_mid + (t_col - 0.05)
        R_c, t_c = traj.interpolate(ts_q, strict_bounds=False)
        # Synthesize skewed sensor-frame returns in col_major (n_cols, 64, 3): p_sensor = R_c^T (p_world - t_c)
        sensor_xyz = np.einsum("cji,crj->cri", R_c, world_static - t_c[:, None, :]).reshape(-1, 3)
        # Inject missing (0, 0, 0) returns
        zero_idx = np.array([0, 77, 1024])
        sensor_xyz[zero_idx] = 0.0
        cloud = np.hstack([sensor_xyz, intensities]).astype(np.float32)

        deskewed_world = deskew_os1_scan(
            cloud,
            traj,
            scan_idx,
            midpoint_row_offset=offset,
            scan_duration_s=0.10,
            output_frame="world",
        )
        assert deskewed_world.dtype == np.float32
        keep = np.ones(n_cols * 64, dtype=bool)
        keep[zero_idx] = False
        np.testing.assert_allclose(deskewed_world[keep, :3], world_static.reshape(-1, 3)[keep], atol=1e-4)
        np.testing.assert_array_equal(deskewed_world[zero_idx, :3], 0.0)
        np.testing.assert_allclose(deskewed_world[:, 3:], intensities, atol=1e-6)

        deskewed_local = deskew_os1_scan(
            cloud,
            traj,
            scan_idx,
            midpoint_row_offset=offset,
            scan_duration_s=0.10,
            output_frame="scan_pose",
        )
        expected_local = transform_points(invert_se3(poses[scan_idx]), world_static.reshape(-1, 3))
        np.testing.assert_allclose(deskewed_local[keep, :3], expected_local[keep], atol=1e-4)
        np.testing.assert_array_equal(deskewed_local[zero_idx, :3], 0.0)

        # Also test row_major (64, n_cols, 3) layout parity
        cloud_rm = cloud.reshape(n_cols, 64, 4).transpose(1, 0, 2).reshape(-1, 4)
        dw_rm = deskew_os1_scan(
            cloud_rm,
            traj,
            scan_idx,
            midpoint_row_offset=offset,
            scan_duration_s=0.10,
            output_frame="world",
            layout="row_major",
        )
        dw_rm_back = dw_rm.reshape(64, n_cols, 4).transpose(1, 0, 2).reshape(-1, 4)
        np.testing.assert_allclose(dw_rm_back, deskewed_world, atol=1e-5)

    # Non-10Hz (5 Hz, dt=0.20 s) constant-velocity trajectory: verify exact physical timestamps
    poses_lin = np.stack([make_se3(np.eye(3), [1.2 * i, 0.0, 0.0]) for i in range(n_poses)], axis=0)
    traj_5hz = Trajectory(timestamps=np.arange(n_poses, dtype=np.float64) * 0.2, poses=poses_lin)
    pts_2col = np.zeros((2 * 64, 3), dtype=np.float64)
    pts_2col[:, 0] = 1.0  # sensor x=1.0
    # At scan_index=2 (t_mid=0.40s), scan_duration=0.10s -> col 0 at t=0.35s (row 1.75 -> tx=2.10), col 1 at t=0.40s (tx=2.40)
    out_5hz_100ms = deskew_os1_scan(pts_2col, traj_5hz, 2, scan_duration_s=0.10, output_frame="world")
    np.testing.assert_allclose(out_5hz_100ms[0, 0], 1.0 + 2.10, atol=1e-6)
    np.testing.assert_allclose(out_5hz_100ms[64, 0], 1.0 + 2.40, atol=1e-6)

    # Endpoint extrapolation before per-column clamping: on 10 Hz traj ending at 0.20s, final scan +0.75
    # has ts_mid=0.275s and col 0 at 0.225s > 0.20s -> ALL columns clamp to endpoint tx=2.40 (NOT pulled back!)
    traj_short = Trajectory(timestamps=np.array([0.0, 0.1, 0.2]), poses=poses_lin[:3])
    with pytest.warns(UserWarning, match="exceeds trajectory end"):
        out_end = deskew_os1_scan(pts_2col, traj_short, 2, midpoint_row_offset=0.75, scan_duration_s=0.10, output_frame="world")
    np.testing.assert_allclose(out_end[:, 0], 1.0 + 2.40, atol=1e-6)

    # Plain Python list and integer inputs work cleanly without AttributeError or integer truncation
    out_list = deskew_os1_scan(pts_2col.tolist(), traj, 2, output_frame="world")
    assert out_list.dtype == np.float64
    out_int = deskew_os1_scan(np.ones((64, 3), dtype=np.int32), traj, 2, output_frame="world")
    assert out_int.dtype == np.float64 and abs(float(out_int[0, 0]) - round(float(out_int[0, 0]))) > 1e-3

    # Endpoint clamping emits warning, boundary_mode="raise" raises ValueError
    with pytest.warns(UserWarning, match="clamping"):
        deskew_os1_scan(pts_2col, traj, 0, midpoint_row_offset=0.0)
    with pytest.raises(ValueError, match="exceed"):
        deskew_os1_scan(pts_2col, traj, 0, midpoint_row_offset=0.0, boundary_mode="raise")

    with pytest.raises(TypeError, match="integer"):
        deskew_os1_scan(pts_2col, traj, 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-finite"):
        deskew_os1_scan(pts_2col, traj, 2, column_times_s=np.array([0.0, np.nan]))
    with pytest.raises(ValueError, match="divisible by 64"):
        deskew_os1_scan(np.ones((100, 3), dtype=np.float32), traj, 1)
    with pytest.raises(ValueError, match="output_frame"):
        deskew_os1_scan(np.ones((64, 3), dtype=np.float32), traj, 1, output_frame="invalid")
    with pytest.raises(ValueError, match="layout"):
        deskew_os1_scan(np.ones((64, 3), dtype=np.float32), traj, 1, layout="bad")
    with pytest.raises(ValueError, match="scan_duration_s"):
        deskew_os1_scan(np.ones((64, 3), dtype=np.float32), traj, 1, scan_duration_s=0.0)
