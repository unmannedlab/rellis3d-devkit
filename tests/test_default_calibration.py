"""The 2026-12-24b calibration is the default, but released depth keeps the one it was rendered with."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rellis3d_devkit.calibration import Calibration
from rellis3d_devkit.export import export_kitti_sequence, export_rgbd_ply
from rellis3d_devkit.io.depth import save_depth_png16
from rellis3d_devkit.io.sequence import RellisSequence

STEM = "frame000000-1581623790_349"


@pytest.fixture
def sequence(tmp_path: Path) -> RellisSequence:
    seq_d = tmp_path / "Rellis-3D" / "00001"
    for sub in ("os1_cloud_node_kitti_bin", "pylon_camera_node_depth"):
        (seq_d / sub).mkdir(parents=True)
    np.ones((20, 4), dtype="<f4").tofile(seq_d / "os1_cloud_node_kitti_bin" / "000000.bin")
    save_depth_png16(seq_d / "pylon_camera_node_depth" / f"{STEM}.png", np.full((60, 80), 8.0, dtype=np.float32))
    return RellisSequence("00001", root=tmp_path)


def _ply_xyz(path: Path) -> np.ndarray:
    raw = path.read_bytes().split(b"end_header\n", 1)[1]
    fields = [("xyz", "<f4", 3), ("rgb", "u1", 3)]
    return np.frombuffer(raw, dtype=np.dtype(fields))["xyz"]


def test_versions() -> None:
    assert Calibration.load().version == "2026-12-24b"
    assert Calibration.for_sequence("00003").version == "2026-12-24b"
    assert Calibration.for_released_depth().version == "2026-12-22"
    assert Calibration.for_released_depth("3").sequence == "00003"


def test_imu_rotations_are_measured_against_lidar_motion() -> None:
    """2026-12-24b: the Ouster IMU rotation is measured, not assumed axis-aligned; position unchanged."""
    cal = Calibration.load()
    nominal = np.diag([-1.0, -1.0, 1.0])  # Ouster IMU axes as the LiDAR axes turned 180 deg about z
    T = cal.get_transform("os1_lidar", "os1_imu")
    cos_off = (np.trace(T[:3, :3] @ nominal.T) - 1.0) / 2.0
    off_deg = np.degrees(np.arccos(np.clip(cos_off, -1.0, 1.0)))
    assert 0.55 < off_deg < 0.75
    np.testing.assert_allclose(T[:3, 3], [-0.006253, 0.011775, -0.028535], atol=1e-9)
    # the other two IMU rotations were re-measured the same way and must still be proper rotations
    for frame in ("vectornav_imu", "warthog_imu"):
        R = cal.get_transform("os1_lidar", frame)[:3, :3]
        assert abs(np.linalg.det(R) - 1.0) < 1e-9
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)


def test_ply_uses_the_calibration_the_depth_was_rendered_with(sequence: RellisSequence, tmp_path: Path) -> None:
    out = tmp_path / "c.ply"
    meta = export_rgbd_ply(sequence, 0, out, color_mode="rgb", stride=4, allow_fallback=True)
    assert meta["calibration_version"] == "2026-12-22"
    depth = np.full((60, 80), 8.0, dtype=np.float32)
    expected = Calibration.for_released_depth("00001").backproject_basler_depth(
        depth, target_frame="os1_lidar", stride=4
    )[0]
    np.testing.assert_allclose(_ply_xyz(out), expected, atol=1e-4)


@pytest.mark.parametrize(("include_depth", "version"), [(True, "2026-12-22"), (False, "2026-12-24b")])
def test_kitti_calib_matches_the_exported_data(
    sequence: RellisSequence, tmp_path: Path, include_depth: bool, version: str
) -> None:
    out = tmp_path / "kitti"
    meta = export_kitti_sequence(sequence, out, include_images=False, include_depth=include_depth)
    assert meta["calibration_version"] == version
    cal = Calibration.for_released_depth("00001") if include_depth else Calibration.for_sequence("00001")
    tr = next(line for line in (out / "calib.txt").read_text().splitlines() if line.startswith("Tr:"))
    written = np.array([float(v) for v in tr.split()[1:]]).reshape(3, 4)
    np.testing.assert_allclose(written, cal.get_transform("pylon_camera", "os1_lidar")[:3], atol=1e-9)


def test_registry_points_at_the_2026_12_24b_bundle_and_poses() -> None:
    from rellis3d_devkit.download import TASK_PRESETS
    from rellis3d_devkit.registry import get_package, load_benchmark_tracks

    current = {
        "calib_bundle": "Rellis_3D_multi_sensor_calibration_20261224b.zip",
        "lidar_poses": "Rellis_3D_lidar_poses_20261224b.zip",
        # The versions they replace stay downloadable: the depth maps pair with 2026-12-22,
        # older results with the 2021 poses.
        "calib_bundle_20261222": "Rellis_3D_multi_sensor_calibration_20261222.zip",
        "lidar_poses_20210614": "Rellis_3D_lidar_poses_20210614.zip",
    }
    for key, filename in current.items():
        pkg = get_package(key)
        assert pkg.filename == filename and pkg.url.endswith("/calibration/" + filename)
    # Both pose packages unpack to the same poses.txt, so no preset may fetch the superseded one.
    superseded = ("_20210614", "_20261222")
    assert not any(k.endswith(superseded) for keys in TASK_PRESETS.values() for k in keys)
    assert "2026-12-24b" in load_benchmark_tracks()["odometry"]["description"]
