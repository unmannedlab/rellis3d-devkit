"""Zero-ROS pure-Python chunk-indexed ROS 1 Bag v2.0 reader & hardware-timestamp synchronizer.

Synchronizes streams strictly by ``std_msgs/Header.stamp`` (avoiding ~90 ms ROS
transport skew between Basler RGB, Nerian stereo, and Ouster OS1-64 in RELLIS-3D bags).
"""

from __future__ import annotations

import bz2
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_HEADER_BEARING_TYPES = (
    "sensor_msgs/",
    "nav_msgs/",
    "geometry_msgs/PoseStamped",
    "geometry_msgs/TransformStamped",
    "geometry_msgs/TwistStamped",
    "geometry_msgs/Vector3Stamped",
    "geometry_msgs/PointStamped",
)


# Seconds from ``Header.stamp`` to the middle of the measurement. Both LiDARs sweep for ~100 ms, but the
# Ouster driver stamps the first column while the Velodyne driver stamps the last packet, so equal stamps
# are sweeps ~100 ms apart. Topics not listed here (cameras, IMUs) are used as stamped.
LIDAR_STAMP_TO_MID_S: Mapping[str, float] = {
    "/os1_cloud_node/points": 0.05,
    "/velodyne_points": -0.05,
}


def _has_ros_header(msgtype: str) -> bool:
    return any(msgtype.startswith(p) for p in _HEADER_BEARING_TYPES)


@dataclass(frozen=True)
class BagMessage:
    topic: str
    msgtype: str
    bag_timestamp: float
    header_timestamp: float | None
    raw: bytes


@dataclass(frozen=True)
class BagChunkInfo:
    chunk_pos: int
    start_time: float
    end_time: float
    conn_counts: dict[int, int]


class _Buf:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def read_fmt(self, fmt: str) -> tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        if self.pos + sz > len(self.data):
            raise ValueError("Truncated ROS 1 message payload.")
        vals = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += sz
        return vals

    def read_u8(self) -> int:
        return int(self.read_fmt("<B")[0])

    def read_u32(self) -> int:
        return int(self.read_fmt("<I")[0])

    def read_str(self) -> str:
        n = self.read_u32()
        if self.pos + n > len(self.data):
            raise ValueError("Truncated ROS 1 string field.")
        s = self.data[self.pos : self.pos + n].decode("utf-8", errors="replace")
        self.pos += n
        return s

    def read_bytes(self) -> bytes:
        n = self.read_u32()
        if self.pos + n > len(self.data):
            raise ValueError("Truncated ROS 1 byte array field.")
        b = self.data[self.pos : self.pos + n]
        self.pos += n
        return b

    def read_header(self) -> tuple[int, float, str]:
        seq, secs, nsecs = self.read_fmt("<III")
        return int(seq), float(secs) + float(nsecs) * 1e-9, self.read_str()


def peek_header_stamp(raw: bytes) -> float:
    """Extract ``std_msgs/Header.stamp`` (seconds) in O(1) without decoding payload."""
    if len(raw) < 12:
        raise ValueError("Payload too short to contain std_msgs/Header.")
    _, secs, nsecs = struct.unpack_from("<III", raw, 0)
    return float(secs) + float(nsecs) * 1e-9


def decode_imu(raw: bytes) -> dict[str, Any]:
    buf = _Buf(raw)
    _, stamp, frame_id = buf.read_header()
    ox, oy, oz, ow = buf.read_fmt("<4d")
    buf.read_fmt("<9d")
    wx, wy, wz = buf.read_fmt("<3d")
    buf.read_fmt("<9d")
    ax, ay, az = buf.read_fmt("<3d")
    return {
        "stamp": stamp,
        "frame_id": frame_id,
        "quat_xyzw": (ox, oy, oz, ow),
        "gyro": (wx, wy, wz),
        "accel": (ax, ay, az),
    }


def decode_image(raw: bytes) -> dict[str, Any]:
    """Decode ``sensor_msgs/Image`` honoring row padding (`step`) and preserving 16-bit depth/mono."""
    buf = _Buf(raw)
    _, stamp, frame_id = buf.read_header()
    height, width = buf.read_fmt("<II")
    encoding = buf.read_str()
    is_bigendian = bool(buf.read_u8())
    step = buf.read_u32()
    data = buf.read_bytes()
    enc = encoding.lower()

    if height == 0 or width == 0:
        raise ValueError(f"Invalid empty image dimensions {width}x{height}.")
    if len(data) < height * step:
        raise ValueError(f"Truncated image buffer: {len(data)} < {height * step} bytes.")

    rows_u8 = np.frombuffer(data[: height * step], dtype=np.uint8).reshape(height, step)

    if enc == "rgb8":
        if step < width * 3:
            raise ValueError(f"Invalid step {step} for rgb8 width {width}.")
        img = rows_u8[:, : width * 3].reshape(height, width, 3).copy()
    elif enc == "bgr8":
        if step < width * 3:
            raise ValueError(f"Invalid step {step} for bgr8 width {width}.")
        img = rows_u8[:, : width * 3].reshape(height, width, 3)[:, :, ::-1].copy()
    elif enc in ("rgba8", "bgra8"):
        if step < width * 4:
            raise ValueError(f"Invalid step {step} for {enc} width {width}.")
        arr = rows_u8[:, : width * 4].reshape(height, width, 4)
        img = arr[:, :, :3].copy() if enc == "rgba8" else arr[:, :, [2, 1, 0]].copy()
    elif enc in ("mono8", "8uc1"):
        if step < width:
            raise ValueError(f"Invalid step {step} for {enc} width {width}.")
        img = rows_u8[:, :width].copy()
    elif enc in ("mono16", "16uc1"):
        if step < width * 2:
            raise ValueError(f"Invalid step {step} for {enc} width {width}.")
        dt = ">u2" if is_bigendian else "<u2"
        img = np.ascontiguousarray(rows_u8[:, : width * 2]).view(dt).reshape(height, width).astype(np.uint16)
    elif enc in ("bayer_rggb8", "bayer_bggr8", "bayer_gbrg8", "bayer_grbg8"):
        import cv2

        if step < width:
            raise ValueError(f"Invalid step {step} for {enc} width {width}.")
        bmap = {
            "bayer_rggb8": cv2.COLOR_BAYER_BG2RGB,
            "bayer_bggr8": cv2.COLOR_BAYER_RG2RGB,
            "bayer_gbrg8": cv2.COLOR_BAYER_GR2RGB,
            "bayer_grbg8": cv2.COLOR_BAYER_GB2RGB,
        }
        img = cv2.cvtColor(np.ascontiguousarray(rows_u8[:, :width]), bmap[enc])
    elif enc in ("bayer_rggb16", "bayer_bggr16", "bayer_gbrg16", "bayer_grbg16"):
        import cv2

        if step < width * 2:
            raise ValueError(f"Invalid step {step} for {enc} width {width}.")
        dt = ">u2" if is_bigendian else "<u2"
        raw16 = np.ascontiguousarray(rows_u8[:, : width * 2]).view(dt).reshape(height, width).astype(np.uint16)
        bmap16 = {
            "bayer_rggb16": cv2.COLOR_BAYER_BG2RGB,
            "bayer_bggr16": cv2.COLOR_BAYER_RG2RGB,
            "bayer_gbrg16": cv2.COLOR_BAYER_GR2RGB,
            "bayer_grbg16": cv2.COLOR_BAYER_GB2RGB,
        }
        img = cv2.cvtColor(raw16, bmap16[enc])
    else:
        raise ValueError(f"Unsupported ROS image encoding: {encoding}")

    return {"stamp": stamp, "frame_id": frame_id, "encoding": encoding, "image": img}


_PC2_DTYPE = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}


def decode_pointcloud2(raw: bytes) -> dict[str, Any]:
    """Decode ``sensor_msgs/PointCloud2`` validating XYZ fields, row_step, point_step, and payload length."""
    buf = _Buf(raw)
    _, stamp, frame_id = buf.read_header()
    height, width = buf.read_fmt("<II")
    n_fields = buf.read_u32()
    fields: dict[str, tuple[int, int, int]] = {}
    for _ in range(n_fields):
        fname = buf.read_str()
        off, dt_id, cnt = buf.read_fmt("<IBI")
        fields[fname] = (int(off), int(dt_id), int(cnt))
    is_bigendian = bool(buf.read_u8())
    point_step, row_step = buf.read_fmt("<II")
    cloud_bytes = buf.read_bytes()

    for req in ("x", "y", "z"):
        if req not in fields:
            raise ValueError(f"PointCloud2 missing required field '{req}'.")

    n_pts = int(height) * int(width)
    if n_pts == 0:
        return {"stamp": stamp, "frame_id": frame_id, "points": np.zeros((0, 4), dtype=np.float32)}

    if point_step == 0:
        raise ValueError("PointCloud2 has point_step == 0.")
    eff_row_step = row_step if row_step > 0 else width * point_step
    if eff_row_step < width * point_step:
        raise ValueError(f"PointCloud2 row_step ({eff_row_step}) < width*point_step ({width * point_step}).")
    min_bytes = height * eff_row_step
    if len(cloud_bytes) < min_bytes:
        raise ValueError(f"Truncated PointCloud2 payload: {len(cloud_bytes)} < {min_bytes} bytes.")

    # Slice respecting row padding
    rows = np.frombuffer(cloud_bytes[:min_bytes], dtype=np.uint8).reshape(height, eff_row_step)
    raw_u8 = np.ascontiguousarray(rows[:, : width * point_step]).reshape(n_pts, point_step)

    endian = ">" if is_bigendian else "<"
    pts = np.zeros((n_pts, 4), dtype=np.float32)

    def _extract_col(fname: str, col: int) -> None:
        off, dt_id, _ = fields[fname]
        if dt_id not in _PC2_DTYPE:
            raise ValueError(f"Unsupported PointCloud2 datatype {dt_id} for field '{fname}'.")
        dt = np.dtype(_PC2_DTYPE[dt_id]).newbyteorder(endian)
        if off + dt.itemsize > point_step:
            raise ValueError(f"Field '{fname}' offset+size ({off + dt.itemsize}) > point_step ({point_step}).")
        pts[:, col] = raw_u8[:, off : off + dt.itemsize].view(dt).ravel().astype(np.float32)

    _extract_col("x", 0)
    _extract_col("y", 1)
    _extract_col("z", 2)
    for iname in ("intensity", "reflectivity", "i"):
        if iname in fields:
            _extract_col(iname, 3)
            break

    finite = np.all(np.isfinite(pts[:, :3]), axis=1)
    return {"stamp": stamp, "frame_id": frame_id, "points": pts[finite]}


def _parse_fields(blob: bytes) -> dict[str, bytes]:
    fields: dict[str, bytes] = {}
    pos = 0
    n = len(blob)
    while pos + 4 <= n:
        (flen,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        entry = blob[pos : pos + flen]
        pos += flen
        eq = entry.find(b"=")
        if eq >= 0:
            fields[entry[:eq].decode("ascii", errors="ignore")] = entry[eq + 1 :]
    return fields


def _iter_records(blob: bytes) -> Iterator[tuple[dict[str, bytes], bytes]]:
    pos = 0
    n = len(blob)
    while pos + 4 <= n:
        (hlen,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        if pos + hlen + 4 > n:
            break
        hdr = _parse_fields(blob[pos : pos + hlen])
        pos += hlen
        (dlen,) = struct.unpack_from("<I", blob, pos)
        pos += 4
        data = blob[pos : pos + dlen]
        pos += dlen
        yield hdr, data


def _decompress_chunk(comp: str, raw: bytes) -> bytes:
    if comp == "none":
        return raw
    if comp == "bz2":
        return bz2.decompress(raw)
    if comp == "lz4":
        try:
            import lz4.frame
        except ImportError as exc:
            raise RuntimeError(
                "LZ4-compressed ROS bag requires `lz4`. Install with: `pip install 'rellis3d-devkit[bag]'`"
            ) from exc
        return lz4.frame.decompress(raw)
    raise RuntimeError(f"Unsupported ROS bag compression: {comp}")


def _merge_windows(windows: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    sw = sorted((float(a), float(b)) for a, b in windows)
    merged = [sw[0]]
    for a, b in sw[1:]:
        if a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _in_windows(ts: float, merged: Sequence[tuple[float, float]]) -> bool:
    """Half-open ``[start, end)`` membership check."""
    for a, b in merged:
        if a <= ts < b:
            return True
        if ts < a:
            return False
    return False


def _make_bag_message(topic: str, msgtype: str, bag_ts: float, raw: bytes) -> BagMessage:
    hdr_ts: float | None = None
    if _has_ros_header(msgtype) and len(raw) >= 12:
        hdr_ts = peek_header_stamp(raw)
    return BagMessage(
        topic=topic,
        msgtype=msgtype,
        bag_timestamp=bag_ts,
        header_timestamp=hdr_ts,
        raw=raw,
    )


def read_bag_index(bag_path: str | Path) -> tuple[dict[int, tuple[str, str]], list[BagChunkInfo]]:
    """Read connections and ChunkInfo index from the ROS 1 V2.0 bag footer."""
    conns: dict[int, tuple[str, str]] = {}
    chunks: list[BagChunkInfo] = []
    with Path(bag_path).open("rb") as f:
        magic = f.readline()
        if not magic.startswith(b"#ROSBAG V2.0"):
            raise ValueError(f"{bag_path} is not a ROS 1 V2.0 bag file.")
        hb = f.read(4)
        if len(hb) < 4:
            return conns, chunks
        (hlen,) = struct.unpack("<I", hb)
        hdr = _parse_fields(f.read(hlen))
        f.read(4)
        if hdr.get("op", b"\x00")[0] != 0x03 or "index_pos" not in hdr:
            return conns, chunks
        (index_pos,) = struct.unpack("<Q", hdr["index_pos"])
        if index_pos == 0:
            return conns, chunks

        f.seek(index_pos)
        while True:
            b = f.read(4)
            if len(b) < 4:
                break
            (hl,) = struct.unpack("<I", b)
            h = _parse_fields(f.read(hl))
            (dl,) = struct.unpack("<I", f.read(4))
            data = f.read(dl)
            op = h.get("op", b"\x00")[0]
            if op == 0x07:
                (cid,) = struct.unpack("<I", h["conn"])
                topic = h["topic"].decode("utf-8", errors="replace")
                cdata = _parse_fields(data)
                mtype = cdata.get("type", b"").decode("utf-8", errors="replace")
                conns[cid] = (topic, mtype)
            elif op == 0x06:
                (cpos,) = struct.unpack("<Q", h["chunk_pos"])
                st_s, st_ns = struct.unpack("<II", h["start_time"])
                et_s, et_ns = struct.unpack("<II", h["end_time"])
                (cnt,) = struct.unpack("<I", h["count"])
                cc: dict[int, int] = {}
                for i in range(cnt):
                    cid_i, c_i = struct.unpack_from("<II", data, i * 8)
                    cc[cid_i] = c_i
                chunks.append(
                    BagChunkInfo(
                        chunk_pos=int(cpos),
                        start_time=float(st_s) + float(st_ns) * 1e-9,
                        end_time=float(et_s) + float(et_ns) * 1e-9,
                        conn_counts=cc,
                    )
                )
    chunks.sort(key=lambda c: c.start_time)
    return conns, chunks


def iter_bag_indexed(
    bag_path: str | Path,
    topics: Sequence[str] | None = None,
    time_windows: Sequence[tuple[float, float]] | None = None,
    *,
    time_domain: str = "bag",
    header_chunk_pad_s: tuple[float, float] = (-0.25, 0.50),
) -> Iterator[BagMessage]:
    """Iterate ROS 1 bag messages with ChunkInfo pruning AND exact per-message ``[start, end)`` filtering.

    ``time_domain`` selects whether ``time_windows`` filters against ``bag_timestamp`` ("bag")
    or hardware ``header_timestamp`` ("header", padding chunk selection by ``header_chunk_pad_s``).
    """
    if time_domain not in ("bag", "header"):
        raise ValueError("time_domain must be 'bag' or 'header'.")

    merged_msg = _merge_windows(time_windows) if time_windows else None
    merged_chunk = (
        _merge_windows([(a + header_chunk_pad_s[0], b + header_chunk_pad_s[1]) for a, b in merged_msg])
        if (merged_msg is not None and time_domain == "header")
        else merged_msg
    )

    def _keep(msg: BagMessage) -> bool:
        if merged_msg is None:
            return True
        ts = msg.header_timestamp if (time_domain == "header" and msg.header_timestamp is not None) else msg.bag_timestamp
        return _in_windows(ts, merged_msg)

    conns, chunks = read_bag_index(bag_path)
    topic_set = set(topics) if topics is not None else None
    if not chunks or not conns:
        with Path(bag_path).open("rb") as f:
            magic = f.readline()
            if not magic.startswith(b"#ROSBAG V2.0"):
                raise ValueError(f"{bag_path} is not a ROS 1 V2.0 bag file.")
            conns_s: dict[int, tuple[str, str]] = {}
            while True:
                hb = f.read(4)
                if len(hb) < 4:
                    break
                (hl,) = struct.unpack("<I", hb)
                h = _parse_fields(f.read(hl))
                (dl,) = struct.unpack("<I", f.read(4))
                op = h.get("op", b"\x00")[0]
                if op == 0x07:
                    (cid,) = struct.unpack("<I", h["conn"])
                    t = h["topic"].decode("utf-8", errors="replace")
                    cd = _parse_fields(f.read(dl))
                    conns_s[cid] = (t, cd.get("type", b"").decode("utf-8", errors="replace"))
                elif op == 0x05:
                    comp = h.get("compression", b"none").decode("ascii", errors="ignore")
                    chunk_bytes = _decompress_chunk(comp, f.read(dl))
                    for sh, sd in _iter_records(chunk_bytes):
                        sop = sh.get("op", b"\x00")[0]
                        if sop == 0x07:
                            (cid,) = struct.unpack("<I", sh["conn"])
                            t = sh["topic"].decode("utf-8", errors="replace")
                            cd = _parse_fields(sd)
                            conns_s[cid] = (t, cd.get("type", b"").decode("utf-8", errors="replace"))
                        elif sop == 0x02:
                            (cid,) = struct.unpack("<I", sh["conn"])
                            if cid in conns_s:
                                t, mt = conns_s[cid]
                                if topic_set is None or t in topic_set:
                                    s, ns = struct.unpack("<II", sh["time"])
                                    msg = _make_bag_message(t, mt, float(s) + float(ns) * 1e-9, sd)
                                    if _keep(msg):
                                        yield msg
                elif op == 0x02:
                    (cid,) = struct.unpack("<I", h["conn"])
                    data = f.read(dl)
                    if cid in conns_s:
                        t, mt = conns_s[cid]
                        if topic_set is None or t in topic_set:
                            s, ns = struct.unpack("<II", h["time"])
                            msg = _make_bag_message(t, mt, float(s) + float(ns) * 1e-9, data)
                            if _keep(msg):
                                yield msg
                else:
                    f.seek(dl, 1)
        return

    wanted = {cid for cid, (t, _) in conns.items() if topic_set is None or t in topic_set}
    if not wanted:
        return

    selected: list[BagChunkInfo] = []
    w_idx = 0
    for ch in chunks:
        if not any(cid in ch.conn_counts for cid in wanted):
            continue
        if merged_chunk is not None:
            while w_idx < len(merged_chunk) and merged_chunk[w_idx][1] <= ch.start_time:
                w_idx += 1
            if w_idx >= len(merged_chunk):
                break
            if ch.end_time < merged_chunk[w_idx][0]:
                continue
        selected.append(ch)

    with Path(bag_path).open("rb") as f:
        for ch in selected:
            f.seek(ch.chunk_pos)
            hb = f.read(4)
            if len(hb) < 4:
                continue
            (hl,) = struct.unpack("<I", hb)
            h = _parse_fields(f.read(hl))
            (dl,) = struct.unpack("<I", f.read(4))
            if h.get("op", b"\x00")[0] != 0x05:
                continue
            comp = h.get("compression", b"none").decode("ascii", errors="ignore")
            chunk_bytes = _decompress_chunk(comp, f.read(dl))
            for sh, sd in _iter_records(chunk_bytes):
                if sh.get("op", b"\x00")[0] != 0x02:
                    continue
                (cid,) = struct.unpack("<I", sh["conn"])
                if cid not in wanted:
                    continue
                t, mt = conns[cid]
                s, ns = struct.unpack("<II", sh["time"])
                msg = _make_bag_message(t, mt, float(s) + float(ns) * 1e-9, sd)
                if _keep(msg):
                    yield msg


class RellisBagReader:
    """High-level wrapper for inspecting topics and streaming hardware-synced frames from a `.bag`."""

    def __init__(self, bag_path: str | Path) -> None:
        self.bag_path = Path(bag_path)
        if not self.bag_path.is_file():
            raise FileNotFoundError(f"ROS 1 bag not found: {self.bag_path}")
        self.connections, self.chunks = read_bag_index(self.bag_path)

    @property
    def topics(self) -> list[str]:
        return sorted({t for t, _ in self.connections.values()})

    @property
    def time_range(self) -> tuple[float, float]:
        if not self.chunks:
            return (0.0, 0.0)
        return (self.chunks[0].start_time, self.chunks[-1].end_time)

    def iter_messages(
        self,
        topics: Sequence[str] | None = None,
        *,
        start_offset_s: float = 0.0,
        duration_s: float | None = None,
        time_domain: str = "bag",
    ) -> Iterator[BagMessage]:
        windows = None
        if start_offset_s > 0.0 or duration_s is not None:
            if self.chunks:
                base_t = self.chunks[0].start_time
            else:
                first = next(iter_bag_indexed(self.bag_path, topics=topics), None)
                if first is None:
                    return
                base_t = (
                    first.header_timestamp
                    if (time_domain == "header" and first.header_timestamp is not None)
                    else first.bag_timestamp
                )
            t0 = base_t + float(start_offset_s)
            t1 = t0 + float(duration_s) if duration_s is not None else float("inf")
            windows = [(t0, t1)]
        yield from iter_bag_indexed(
            self.bag_path, topics=topics, time_windows=windows, time_domain=time_domain
        )

    def iter_synchronized(
        self,
        anchor_topic: str,
        topics: Sequence[str],
        *,
        slop_s: float = 0.05,
        drop_policy: str = "drop",
        start_offset_s: float = 0.0,
        duration_s: float | None = None,
        horizon_s: float = 0.75,
        stamp_to_mid_s: Mapping[str, float] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield hardware-timestamp (`Header.stamp`) synchronized bundles anchored on ``anchor_topic``.

        LiDAR sweeps are matched by their middle, ``Header.stamp + stamp_to_mid_s[topic]`` (default
        ``LIDAR_STAMP_TO_MID_S``), because the two LiDARs stamp opposite ends of the sweep.
        ``dt_from_anchor_s`` is the difference between those times; ``header_timestamp`` stays the raw
        anchor stamp. Pass ``stamp_to_mid_s={}`` to match raw header stamps instead.

        Handles permuted record order and sensor-specific ROS write delays (e.g. Basler +25 ms,
        Nerian +114 ms, Ouster +120 ms) strictly via ``header_timestamp`` rather than bag time.
        ``drop_policy``: ``"drop"`` (only yield complete bundles) or ``"partial"`` (allow None).
        """
        if drop_policy not in ("drop", "partial"):
            raise ValueError("drop_policy must be 'drop' or 'partial'.")
        other_topics = [t for t in topics if t != anchor_topic]
        all_topics = [anchor_topic, *other_topics]
        offsets = LIDAR_STAMP_TO_MID_S if stamp_to_mid_s is None else stamp_to_mid_s
        shift = {t: float(offsets.get(t, 0.0)) for t in all_topics}

        anchors: list[BagMessage] = []
        buffers: dict[str, list[BagMessage]] = {t: [] for t in other_topics}
        max_hdr_seen = -float("inf")

        def _flush(cutoff_ready: float, force: bool = False) -> Iterator[dict[str, Any]]:
            anchors.sort(key=lambda m: float(m.header_timestamp or m.bag_timestamp))
            keep_anchors: list[BagMessage] = []
            for am in anchors:
                t_a = am.header_timestamp
                if t_a is None:
                    raise ValueError(f"Anchor topic '{anchor_topic}' message lacks std_msgs/Header.")
                if not force and t_a > cutoff_ready:
                    keep_anchors.append(am)
                    continue
                bundle: dict[str, BagMessage | None] = {anchor_topic: am}
                deltas: dict[str, float | None] = {anchor_topic: 0.0}
                complete = True
                t_a_mid = t_a + shift[anchor_topic]
                for ot in other_topics:
                    cands = buffers[ot]
                    best: BagMessage | None = None
                    best_dt = float(slop_s) + 1e-9
                    for cm in cands:
                        t_c = cm.header_timestamp
                        if t_c is None:
                            continue
                        dt = abs(t_c + shift[ot] - t_a_mid)
                        if dt < best_dt:
                            best_dt = dt
                            best = cm
                    if best is None:
                        complete = False
                        bundle[ot] = None
                        deltas[ot] = None
                    else:
                        bundle[ot] = best
                        deltas[ot] = float(best.header_timestamp) + shift[ot] - t_a_mid  # type: ignore[arg-type]
                if complete or drop_policy == "partial":
                    yield {
                        "header_timestamp": t_a,
                        "messages": bundle,
                        "dt_from_anchor_s": deltas,
                    }
            anchors[:] = keep_anchors
            if anchors:
                prune_before = min(float(m.header_timestamp or m.bag_timestamp) for m in anchors) - float(slop_s) - 0.5
            else:
                prune_before = max_hdr_seen - float(horizon_s) - float(slop_s) - 0.5
            for ot in other_topics:
                buffers[ot] = [
                    m for m in buffers[ot] if (m.header_timestamp or m.bag_timestamp) >= prune_before
                ]

        for msg in self.iter_messages(
            topics=all_topics,
            start_offset_s=start_offset_s,
            duration_s=duration_s,
            time_domain="header",
        ):
            ts_h = msg.header_timestamp
            if ts_h is None:
                continue
            if msg.topic == anchor_topic:
                anchors.append(msg)
            elif msg.topic in buffers:
                buffers[msg.topic].append(msg)
            if ts_h > max_hdr_seen:
                max_hdr_seen = ts_h
                yield from _flush(max_hdr_seen - float(horizon_s), force=False)

        yield from _flush(float("inf"), force=True)
