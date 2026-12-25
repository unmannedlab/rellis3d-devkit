"""The 2026-12-24c calibration is the default; depth keeps the calibration it was rendered with."""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from rellis3d_devkit.calibration import (
    CURRENT_DEPTH_RELEASE,
    DEPTH_RELEASE_CALIBRATION_FILES,
    Calibration,
    detect_depth_release,
)
from rellis3d_devkit.export import export_kitti_sequence, export_rgbd_ply
from rellis3d_devkit.io.depth import save_depth_png16
from rellis3d_devkit.io.sequence import RellisSequence
from rellis3d_devkit.registry import REGISTRY_DIR

STEM = "frame000000-1581623790_349"
SEQS = ("00000", "00001", "00002", "00003", "00004")
C_FILE = REGISTRY_DIR / "calib_20261224c.yaml"


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _mark_depth_release(root: Path, release: str | None) -> None:
    """What the depth archives leave next to the sequence folders."""
    marker = root / "Rellis-3D" / "calibration_bundle.yaml"
    if release == "2026-12-22":  # the toolkit bundle of that release has no version entry
        data = yaml.safe_load((REGISTRY_DIR / "calib_20261222.yaml").read_text(encoding="utf-8"))
        marker.write_text(
            yaml.safe_dump({"anchor": "os1_lidar", "transforms_T_anchor_sensor": data["transforms_T_anchor_sensor"]}),
            encoding="utf-8",
        )
    elif release == "2026-12-24c":
        shutil.copy2(C_FILE, marker)


def _make_sequence(tmp_path: Path, release: str | None, **kwargs: str) -> RellisSequence:
    seq_d = tmp_path / "Rellis-3D" / "00001"
    for sub in ("os1_cloud_node_kitti_bin", "pylon_camera_node_depth"):
        (seq_d / sub).mkdir(parents=True)
    np.ones((20, 4), dtype="<f4").tofile(seq_d / "os1_cloud_node_kitti_bin" / "000000.bin")
    save_depth_png16(seq_d / "pylon_camera_node_depth" / f"{STEM}.png", np.full((60, 80), 8.0, dtype=np.float32))
    _mark_depth_release(tmp_path, release)
    return RellisSequence("00001", root=tmp_path, **kwargs)


def _ply_xyz(path: Path) -> np.ndarray:
    raw = path.read_bytes().split(b"end_header\n", 1)[1]
    fields = [("xyz", "<f4", 3), ("rgb", "u1", 3)]
    return np.frombuffer(raw, dtype=np.dtype(fields))["xyz"]


def test_versions() -> None:
    assert Calibration.load().version == "2026-12-24c"
    assert Calibration.for_sequence("00003").version == "2026-12-24c"
    assert CURRENT_DEPTH_RELEASE == "2026-12-24c"
    assert Calibration.for_released_depth().version == "2026-12-24c"
    assert Calibration.for_released_depth(release="2026-12-22").version == "2026-12-22"
    assert Calibration.for_released_depth("3").sequence == "00003"
    assert set(DEPTH_RELEASE_CALIBRATION_FILES) == {"2026-12-22", "2026-12-24c"}
    with pytest.raises(ValueError, match="Unknown depth release"):
        Calibration.for_released_depth(release="2026-12-24b")  # no depth maps were released with it


def test_basler_transform_is_per_sequence() -> None:
    data = yaml.safe_load(C_FILE.read_text(encoding="utf-8"))
    cals = {s: Calibration.for_sequence(s) for s in SEQS}
    T = {s: c.get_transform("os1_lidar", "pylon_camera") for s, c in cals.items()}
    for s in SEQS:
        written = np.array(data["transforms_T_anchor_sensor_by_sequence"][s]["pylon_camera"])
        np.testing.assert_array_equal(T[s], written)
        np.testing.assert_allclose(T[s][:3, 3], [-0.25244, 0.05125, -0.24100], atol=1e-5)  # one position
        assert cals[s].per_sequence_frames == ("pylon_camera",)
        assert cals[s].summary_dict()["per_sequence_frames"] == ["pylon_camera"]
        for frame in ("velodyne", "nerian_left", "nerian_right", "os1_imu", "vectornav_imu", "warthog_imu"):
            np.testing.assert_array_equal(
                cals[s].get_transform("os1_lidar", frame), cals["00000"].get_transform("os1_lidar", frame)
            )
    # the 13 February sequences share one orientation, the 15 February ones differ from it
    assert _angle_deg(T["00000"], T["00001"]) < 0.04
    assert _angle_deg(T["00000"], T["00003"]) < 0.04
    assert 0.10 < _angle_deg(T["00000"], T["00002"]) < 0.12
    assert 0.13 < _angle_deg(T["00000"], T["00004"]) < 0.145


def test_basler_mean_is_used_and_reported_without_a_sequence() -> None:
    data = yaml.safe_load(C_FILE.read_text(encoding="utf-8"))
    cal = Calibration(data)  # a fresh object: Calibration.load() caches, and the warning is given once per object
    with pytest.warns(UserWarning, match="per sequence"):
        mean = cal.get_transform("os1_lidar", "pylon_camera")
    np.testing.assert_array_equal(mean, np.array(data["transforms_T_anchor_sensor"]["pylon_camera"]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cal.get_transform("pylon_camera", "os1_lidar")  # not repeated
        cal.get_transform("os1_lidar", "velodyne")
        for s in SEQS:
            own = Calibration(data, sequence=s).get_transform("os1_lidar", "pylon_camera")
            assert np.radians(_angle_deg(mean, own)) * cal.basler.fx < 5.0  # the mean is a few pixels off
        for name in ("calib_20261224b.yaml", "calib_20261222.yaml"):  # one transform for all sequences
            old = Calibration(yaml.safe_load((REGISTRY_DIR / name).read_text(encoding="utf-8")))
            assert old.per_sequence_frames == ()
            old.get_transform("os1_lidar", "pylon_camera")


def test_camera_update_changes_the_cameras_only() -> None:
    new = Calibration.for_sequence("00000")
    old = Calibration.load(REGISTRY_DIR / "calib_20261224b.yaml", sequence="00000")
    for frame in ("os1_lidar", "velodyne", "os1_imu", "vectornav_imu", "warthog_imu"):
        np.testing.assert_array_equal(new.get_transform("os1_lidar", frame), old.get_transform("os1_lidar", frame))
    np.testing.assert_array_equal(new.gps_lever_arm_os1_m, old.gps_lever_arm_os1_m)
    assert new.imu_time_offsets_ms == old.imu_time_offsets_ms
    for name in ("M1", "D1", "M2", "D2", "R1", "R2", "P1", "P2", "R", "T"):
        np.testing.assert_array_equal(getattr(new.stereo, name), getattr(old.stereo, name))
    # both cameras sit about 4 cm higher against the Ouster (Ouster z is up)
    left_new, left_old = (c.get_transform("os1_lidar", "nerian_left") for c in (new, old))
    assert left_new[2, 3] == pytest.approx(-0.2981, abs=1e-4)
    assert left_new[2, 3] - left_old[2, 3] == pytest.approx(0.0435, abs=1e-4)
    cam_new, cam_old = (c.get_transform("os1_lidar", "pylon_camera") for c in (new, old))
    assert cam_new[2, 3] - cam_old[2, 3] == pytest.approx(0.0370, abs=1e-4)
    # the right camera still follows the left one through the stereo pair
    T_left_right = np.eye(4)
    T_left_right[:3, :3], T_left_right[:3, 3] = new.stereo.R.T, -new.stereo.R.T @ new.stereo.T
    np.testing.assert_allclose(new.get_transform("nerian_left", "nerian_right"), T_left_right, atol=2e-5)
    assert (new.basler.fx, new.basler.fy) == pytest.approx((2825.65, 2822.45), abs=0.01)
    assert (new.basler.cx, new.basler.cy) == (908.0, 633.6)
    assert (new.stereo.static_affine_scale, new.stereo.static_affine_bias_px) == (0.936685, 2.1051)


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


@pytest.mark.parametrize("release", ["2026-12-22", "2026-12-24c"])
def test_depth_release_is_read_from_the_files_on_disk(tmp_path: Path, release: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        seq = _make_sequence(tmp_path, release)
    assert detect_depth_release(tmp_path / "Rellis-3D") == release
    assert seq.depth_release == release
    assert seq.released_depth_calib.version == release
    assert seq.released_depth_calib.sequence == "00001"
    assert seq.calib.version == "2026-12-24c"


def test_depth_release_without_marker_and_forced(tmp_path: Path) -> None:
    assert detect_depth_release(tmp_path) is None
    with pytest.warns(UserWarning, match="release is unknown"):
        seq = _make_sequence(tmp_path, None)
    assert seq.depth_release == "2026-12-24c"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forced = RellisSequence("00001", root=tmp_path, depth_release="2026-12-22")
        no_depth = RellisSequence("00003", root=tmp_path)  # nothing on disk: nothing to warn about
    assert forced.released_depth_calib.version == "2026-12-22"
    assert no_depth.depth_release == "2026-12-24c"
    (tmp_path / "Rellis-3D" / "calibration_bundle.yaml").write_text("version: something-else\n", encoding="utf-8")
    assert detect_depth_release(tmp_path / "Rellis-3D") is None


@pytest.mark.parametrize("release", ["2026-12-22", "2026-12-24c"])
def test_ply_uses_the_calibration_the_depth_was_rendered_with(tmp_path: Path, release: str) -> None:
    sequence = _make_sequence(tmp_path, release)
    out = tmp_path / "c.ply"
    meta = export_rgbd_ply(sequence, 0, out, color_mode="rgb", stride=4, allow_fallback=True)
    assert meta["calibration_version"] == release
    depth = np.full((60, 80), 8.0, dtype=np.float32)
    expected = Calibration.for_released_depth("00001", release=release).backproject_basler_depth(
        depth, target_frame="os1_lidar", stride=4
    )[0]
    np.testing.assert_allclose(_ply_xyz(out), expected, atol=1e-4)


@pytest.mark.parametrize(
    ("include_depth", "release", "version"),
    [(True, "2026-12-22", "2026-12-22"), (True, "2026-12-24c", "2026-12-24c"), (False, "2026-12-22", "2026-12-24c")],
)
def test_kitti_calib_matches_the_exported_data(
    tmp_path: Path, include_depth: bool, release: str, version: str
) -> None:
    sequence = _make_sequence(tmp_path, release)
    out = tmp_path / "kitti"
    meta = export_kitti_sequence(sequence, out, include_images=False, include_depth=include_depth)
    assert meta["calibration_version"] == version
    cal = (
        Calibration.for_released_depth("00001", release=release)
        if include_depth
        else Calibration.for_sequence("00001")
    )
    tr = next(line for line in (out / "calib.txt").read_text().splitlines() if line.startswith("Tr:"))
    written = np.array([float(v) for v in tr.split()[1:]]).reshape(3, 4)
    np.testing.assert_allclose(written, cal.get_transform("pylon_camera", "os1_lidar")[:3], atol=1e-9)


def test_registry_points_at_the_current_calibration_depth_and_poses() -> None:
    from rellis3d_devkit.download import TASK_PRESETS
    from rellis3d_devkit.registry import get_package, load_benchmark_tracks

    calibration = {
        "calib_bundle": "Rellis_3D_multi_sensor_calibration_20261224c.zip",
        "lidar_poses": "Rellis_3D_lidar_poses_20261224b.zip",  # the poses do not depend on the cameras
        # The versions they replace stay downloadable: depth 2026-12-22 pairs with calibration 2026-12-22,
        # older results with the 2021 poses.
        "calib_bundle_20261224b": "Rellis_3D_multi_sensor_calibration_20261224b.zip",
        "calib_bundle_20261222": "Rellis_3D_multi_sensor_calibration_20261222.zip",
        "lidar_poses_20210614": "Rellis_3D_lidar_poses_20210614.zip",
    }
    for key, filename in calibration.items():
        pkg = get_package(key)
        assert pkg.filename == filename and pkg.url.endswith("/calibration/" + filename)
    depth = {
        "depth_basler_rgbd": "Rellis_3D_pylon_camera_node_depth",
        "depth_fused_os1_stereo": "Rellis_3D_depth_fused_os1_stereo",
        "depth_stereo_pure": "Rellis_3D_stereo_depth_pure",
    }
    for key, stem in depth.items():
        for suffix, version in (("", "20261224c"), ("_20261222", "20261222")):
            pkg = get_package(key + suffix)
            assert pkg.filename == f"{stem}_{version}.zip" and pkg.url.endswith("/depth/" + pkg.filename)
            assert pkg.size_bytes > 3_000_000_000
    assert get_package("nerian_rectified_stereo").filename == "Rellis_3D_nerian_rectified_stereo_20261222.zip"
    # Old and new archives unpack to the same paths, so no preset may fetch a superseded one.
    superseded = ("_20210614", "_20261222", "_20261224b")
    assert not any(k.endswith(superseded) for keys in TASK_PRESETS.values() for k in keys)
    # The rectified stereo archive carries the 2026-12-22 metadata file: it is unpacked before the depth archives.
    order = TASK_PRESETS["stereo-depth"]
    assert order.index("nerian_rectified_stereo") < min(order.index(k) for k in depth)
    assert "2026-12-24b" in load_benchmark_tracks()["odometry"]["description"]
