"""Unified multimodal sequence loader for extracted RELLIS-3D sequences."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rellis3d_devkit.calibration import CURRENT_DEPTH_RELEASE, Calibration, detect_depth_release
from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.io.depth import load_depth_png16
from rellis3d_devkit.io.trajectory import Trajectory
from rellis3d_devkit.ontology import Ontology
from rellis3d_devkit.registry import SequenceMeta, get_sequence

_FRAME_NUM_RE = re.compile(r"frame(\d+)|(\d+)")
_FRAME_TS_RE = re.compile(r"-(\d{10})_(\d{3})(?:\.[^.]+)?$")


def parse_frame_id(name: str) -> int | None:
    m = _FRAME_NUM_RE.search(name)
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def parse_timestamp_from_name(name: str) -> float | None:
    m = _FRAME_TS_RE.search(name)
    if not m:
        return None
    return float(m.group(1)) + float(m.group(2)) * 1e-3


def load_kitti_bin(path: str | Path, *, min_range: float = 0.0) -> np.ndarray:
    """Load SemanticKITTI little-endian `.bin` cloud -> `(N, 4)` float32 `[x, y, z, intensity]`."""
    raw = np.fromfile(str(path), dtype="<f4")
    if raw.size % 4 != 0:
        raise ValueError(f"Corrupted KITTI .bin file {path}: float count {raw.size} not divisible by 4.")
    pts = raw.reshape(-1, 4).astype(np.float32, copy=False)
    if min_range > 0.0:
        r2 = np.sum(pts[:, :3] ** 2, axis=1)
        pts = pts[r2 >= min_range * min_range]
    return pts


def load_semantickitti_label(path: str | Path) -> np.ndarray:
    """Load SemanticKITTI little-endian `.label` file -> `(N,)` uint32 raw RELLIS-3D semantic IDs."""
    return (np.fromfile(str(path), dtype="<u4") & 0xFFFF).astype(np.uint32, copy=False)


@dataclass
class RellisFrame:
    """One synchronized multimodal observation from RELLIS-3D."""

    sequence: str
    frame_id: int
    stem: str
    timestamp_s: float | None = None
    os1_points: np.ndarray | None = None  # (N, 4) float32
    os1_labels: np.ndarray | None = None  # (N,) uint32 raw IDs
    vel_points: np.ndarray | None = None  # (M, 4) float32
    vel_labels: np.ndarray | None = None  # (M,) uint32 raw IDs
    rgb_image: np.ndarray | None = None  # (1200, 1920, 3) uint8 RGB
    label_2d: np.ndarray | None = None  # (1200, 1920) uint8/int64 raw IDs
    depth_basler: np.ndarray | None = None  # (1200, 1920) float32 meters
    depth_fused: np.ndarray | None = None  # (592, 800) float32 meters
    depth_pure: np.ndarray | None = None  # (592, 800) float32 meters
    nerian_left: np.ndarray | None = None  # (592, 800, 3) uint8 RGB
    nerian_right: np.ndarray | None = None  # (592, 800, 3) uint8 RGB
    pose: np.ndarray | None = None  # (4, 4) float64 T_world_os1


def _index_dir(
    directory: Path, exts: tuple[str, ...], *, prefer_ext: str | None = None
) -> dict[int, Path]:
    """Index files by integer frame number, deterministically deduplicating stray duplicate stems."""
    if not directory.is_dir():
        return {}
    out: dict[int, Path] = {}
    for p in sorted(directory.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        fid = parse_frame_id(p.stem)
        if fid is None:
            continue
        if fid not in out or (prefer_ext is not None and p.suffix.lower() == prefer_ext):
            out[fid] = p
    return out


class RellisSequence:
    """Unified interface to one RELLIS-3D sequence (`00000`..`00004`)."""

    def __init__(
        self,
        sequence: str,
        *,
        root: str | Path | None = None,
        seq_dir: str | Path | None = None,
        bag_path: str | Path | None = None,
        depth_release: str | None = None,
    ) -> None:
        self.meta: SequenceMeta = get_sequence(sequence)
        self.paths = DataPaths.resolve(root)
        self.calib = Calibration.for_sequence(self.meta.name)
        self.ontology = Ontology.load()

        self.seq_dir: Path | None = (
            Path(seq_dir).expanduser().resolve()
            if seq_dir is not None
            else self.paths.find_sequence_dir(self.meta.name)
        )
        # Depth maps are read with the calibration they were rendered with: the release named by the caller,
        # else the one the depth archives left next to the sequence folders, else the current release.
        self.depth_release: str = depth_release or self._depth_release_on_disk()
        self.released_depth_calib = Calibration.for_released_depth(self.meta.name, release=self.depth_release)
        self.bag_path: Path | None = (
            Path(bag_path).expanduser().resolve()
            if bag_path is not None
            else self.paths.find_bag(self.meta.name, self.meta.bag_name)
        )

        self._index: dict[str, dict[int, Path]] = {}
        self._trajectory: Trajectory | None = None
        if self.seq_dir is not None:
            self._build_index(self.seq_dir)

    def _depth_release_on_disk(self) -> str:
        roots = ([self.seq_dir.parent] if self.seq_dir is not None else []) + [self.paths.rellis_root]
        for r in roots:
            found = detect_depth_release(r)
            if found is not None:
                return found
        has_depth = self.seq_dir is not None and any(
            (self.seq_dir / d).is_dir() for d in ("pylon_camera_node_depth", "depth_fused_os1_stereo")
        )
        if has_depth:
            warnings.warn(
                f"Depth maps of sequence {self.meta.name} have no calibration_bundle.yaml next to the sequence "
                f"folders, so their release is unknown; assuming {CURRENT_DEPTH_RELEASE}. Maps of 2026-12-22 need "
                "RellisSequence(..., depth_release='2026-12-22').",
                UserWarning,
                stacklevel=3,
            )
        return CURRENT_DEPTH_RELEASE

    def _build_index(self, d: Path) -> None:
        self._index = {
            "os1_bin": _index_dir(d / "os1_cloud_node_kitti_bin", (".bin",)),
            "os1_label": _index_dir(d / "os1_cloud_node_semantickitti_label_id", (".label",)),
            "vel_bin": _index_dir(d / "vel_cloud_node_kitti_bin", (".bin",)),
            "vel_label": _index_dir(d / "vel_cloud_node_semantickitti_label_id", (".label",)),
            "rgb": _index_dir(d / "pylon_camera_node", (".jpg", ".jpeg", ".png")),
            "label_2d": _index_dir(
                d / "pylon_camera_node_label_id", (".png", ".jpg"), prefer_ext=".png"
            ),
            "depth_basler": _index_dir(d / "pylon_camera_node_depth", (".png",)),
            "depth_fused": _index_dir(d / "depth_fused_os1_stereo", (".png",)),
            "depth_pure": _index_dir(d / "stereo_depth_pure", (".png",)),
            "nerian_left": _index_dir(d / "nerian_left", (".png", ".jpg")),
            "nerian_right": _index_dir(d / "nerian_right", (".png", ".jpg")),
        }
        poses_path = d / "poses.txt"
        if poses_path.is_file():
            times_path = d / "times.txt"
            # If RGB filenames carry Unix timestamps for every pose, use those real timestamps!
            rgb_map = self._index.get("rgb", {})
            n_poses = sum(1 for ln in poses_path.read_text(encoding="utf-8").splitlines() if ln.strip())
            if times_path.is_file():
                self._trajectory = Trajectory.from_kitti(poses_path, times_path=times_path)
            elif len(rgb_map) == n_poses and all(
                parse_timestamp_from_name(rgb_map[i].stem) is not None for i in range(n_poses) if i in rgb_map
            ) and len(set(range(n_poses)) - set(rgb_map.keys())) == 0:
                ts_arr = np.array(
                    [parse_timestamp_from_name(rgb_map[i].stem) for i in range(n_poses)], dtype=np.float64
                )
                self._trajectory = Trajectory.from_kitti(poses_path, timestamps=ts_arr)
            else:
                self._trajectory = Trajectory.from_kitti(poses_path)

    @property
    def trajectory(self) -> Trajectory | None:
        return self._trajectory

    def available_modalities(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._index.items() if len(v) > 0}

    def frame_ids(self, *, require: tuple[str, ...] = ()) -> list[int]:
        if not self._index:
            return []
        if require:
            sets = [set(self._index.get(k, {}).keys()) for k in require]
            return sorted(set.intersection(*sets)) if sets else []
        all_ids: set[int] = set()
        for m in self._index.values():
            all_ids.update(m.keys())
        return sorted(all_ids)

    def load_frame(
        self,
        frame_id: int,
        *,
        modalities: tuple[str, ...] = (
            "os1_bin",
            "os1_label",
            "rgb",
            "label_2d",
            "depth_basler",
            "depth_fused",
            "depth_pure",
            "nerian_left",
            "nerian_right",
        ),
    ) -> RellisFrame:
        mod_set = set(modalities)
        # Choose canonical stem (prefer Basler RGB/label/depth filename which embeds Unix timestamp)
        stem = f"{frame_id:06d}"
        ts: float | None = None
        for key in ("rgb", "label_2d", "depth_basler", "depth_fused", "nerian_left"):
            p = self._index.get(key, {}).get(frame_id)
            if p is not None:
                stem = p.stem
                ts = parse_timestamp_from_name(p.stem)
                break

        def _load_rgb(key: str) -> np.ndarray | None:
            if key not in mod_set:
                return None
            p = self._index.get(key, {}).get(frame_id)
            if p is None:
                return None
            with Image.open(p) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)

        def _load_mask(key: str) -> np.ndarray | None:
            if key not in mod_set:
                return None
            p = self._index.get(key, {}).get(frame_id)
            if p is None:
                return None
            with Image.open(p) as im:
                return np.asarray(im)

        def _load_depth(key: str) -> np.ndarray | None:
            if key not in mod_set:
                return None
            p = self._index.get(key, {}).get(frame_id)
            return load_depth_png16(p) if p is not None else None

        os1_p = self._index.get("os1_bin", {}).get(frame_id) if "os1_bin" in mod_set else None
        os1_l = self._index.get("os1_label", {}).get(frame_id) if "os1_label" in mod_set else None
        vel_p = self._index.get("vel_bin", {}).get(frame_id) if "vel_bin" in mod_set else None
        vel_l = self._index.get("vel_label", {}).get(frame_id) if "vel_label" in mod_set else None

        pose = (
            self._trajectory.poses[frame_id]
            if (self._trajectory is not None and 0 <= frame_id < len(self._trajectory))
            else None
        )

        return RellisFrame(
            sequence=self.meta.name,
            frame_id=int(frame_id),
            stem=stem,
            timestamp_s=ts,
            os1_points=load_kitti_bin(os1_p) if os1_p is not None else None,
            os1_labels=load_semantickitti_label(os1_l) if os1_l is not None else None,
            vel_points=load_kitti_bin(vel_p) if vel_p is not None else None,
            vel_labels=load_semantickitti_label(vel_l) if vel_l is not None else None,
            rgb_image=_load_rgb("rgb"),
            label_2d=_load_mask("label_2d"),
            depth_basler=_load_depth("depth_basler"),
            depth_fused=_load_depth("depth_fused"),
            depth_pure=_load_depth("depth_pure"),
            nerian_left=_load_rgb("nerian_left"),
            nerian_right=_load_rgb("nerian_right"),
            pose=pose,
        )

    def iter_frames(
        self,
        *,
        require: tuple[str, ...] = (),
        modalities: tuple[str, ...] = (
            "os1_bin",
            "os1_label",
            "rgb",
            "label_2d",
            "depth_basler",
        ),
        stride: int = 1,
        max_frames: int | None = None,
    ) -> Iterator[RellisFrame]:
        if int(stride) < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if max_frames is not None and int(max_frames) < 0:
            raise ValueError(f"max_frames must be >= 0, got {max_frames}")
        fids = self.frame_ids(require=require)[:: int(stride)]
        if max_frames is not None:
            fids = fids[: int(max_frames)]
        for fid in fids:
            yield self.load_frame(fid, modalities=modalities)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.meta.name,
            "seq_dir": str(self.seq_dir) if self.seq_dir else None,
            "bag_path": str(self.bag_path) if self.bag_path else None,
            "available_modalities": self.available_modalities(),
            "has_poses": self._trajectory is not None,
            "pose_count": len(self._trajectory) if self._trajectory is not None else 0,
        }
