"""LiDAR sweeps must be paired by when they were measured, not by which end of the sweep was stamped."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from rellis3d_devkit.io.bag import RellisBagReader

OS1, VEL, CAM = "/os1_cloud_node/points", "/velodyne_points", "/pylon_camera_node/image_raw"


def _fields(kv: dict[str, bytes]) -> bytes:
    return b"".join(struct.pack("<I", len(k) + 1 + len(v)) + k.encode() + b"=" + v for k, v in kv.items())


def _rec(hdr: dict[str, bytes], data: bytes) -> bytes:
    h = _fields(hdr)
    return struct.pack("<I", len(h)) + h + struct.pack("<I", len(data)) + data


def _write_bag(path: Path, msgs: list[tuple[str, float]]) -> Path:
    types = {OS1: "sensor_msgs/PointCloud2", VEL: "sensor_msgs/PointCloud2", CAM: "sensor_msgs/Image"}
    ids = {t: i for i, t in enumerate(types)}
    inner = bytearray()
    for t, i in ids.items():
        inner += _rec(
            {"op": b"\x07", "conn": struct.pack("<I", i), "topic": t.encode()},
            _fields({"topic": t.encode(), "type": types[t].encode()}),
        )
    for topic, stamp in msgs:
        ns = round(stamp * 1e9)
        when = (ns // 10**9, ns % 10**9)
        inner += _rec(
            {"op": b"\x02", "conn": struct.pack("<I", ids[topic]), "time": struct.pack("<II", *when)},
            struct.pack("<IIII", 1, *when, 0),
        )
    path.write_bytes(
        b"#ROSBAG V2.0\n"
        + _rec({"op": b"\x05", "compression": b"none", "size": struct.pack("<I", len(inner))}, bytes(inner))
    )
    return path


@pytest.fixture()
def reader(tmp_path: Path) -> RellisBagReader:
    # Sweep k covers [1000 + 0.1k, 1000.1 + 0.1k] on both LiDARs. The Ouster stamps its start, the Velodyne its end.
    msgs = [(OS1, 1000.0 + 0.1 * k) for k in range(6)] + [(VEL, 1000.1 + 0.1 * k) for k in range(6)]
    msgs += [(CAM, 1000.05 + 0.1 * k) for k in range(6)]
    return RellisBagReader(_write_bag(tmp_path / "sweeps.bag", msgs))


def test_ouster_and_velodyne_pair_by_sweep_not_by_stamp(reader: RellisBagReader) -> None:
    out = list(reader.iter_synchronized(OS1, [VEL], slop_s=0.03))
    assert len(out) == 6
    for b in out:
        t_vel = b["messages"][VEL].header_timestamp
        assert t_vel - b["header_timestamp"] == pytest.approx(0.1, abs=1e-6)  # same physical sweep
        assert b["dt_from_anchor_s"][VEL] == pytest.approx(0.0, abs=1e-6)


def test_camera_pairs_with_the_sweep_that_contains_it(reader: RellisBagReader) -> None:
    out = list(reader.iter_synchronized(CAM, [OS1, VEL], slop_s=0.03))
    assert len(out) == 6
    for b in out:
        assert b["messages"][OS1].header_timestamp == pytest.approx(b["header_timestamp"] - 0.05, abs=1e-6)
        assert b["messages"][VEL].header_timestamp == pytest.approx(b["header_timestamp"] + 0.05, abs=1e-6)


def test_raw_header_pairing_is_still_available(reader: RellisBagReader) -> None:
    out = list(reader.iter_synchronized(OS1, [VEL], slop_s=0.03, stamp_to_mid_s={}))
    assert len(out) == 5  # the first Ouster stamp has no equal Velodyne stamp
    assert all(b["messages"][VEL].header_timestamp == pytest.approx(b["header_timestamp"]) for b in out)
