"""Bundled RELLIS-3D metadata registries (sequences, Hugging Face packages, ontology, calibration)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REGISTRY_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SequenceMeta:
    name: str
    recording_date: str
    site: str
    bag_name: str
    merged_bag_url: str
    merged_bag_size_bytes: int
    synced_bag_url: str
    synced_bag_size_bytes: int
    lidar_scans: int
    rgb_images: int
    annotated_2d_frames: int
    depth_frames: int
    duration_s: float
    imu_day_group: str
    known_issues: tuple[str, ...]

    @property
    def is_clean(self) -> bool:
        return len(self.known_issues) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "recording_date": self.recording_date,
            "site": self.site,
            "bag_name": self.bag_name,
            "merged_bag_url": self.merged_bag_url,
            "merged_bag_size_bytes": self.merged_bag_size_bytes,
            "synced_bag_url": self.synced_bag_url,
            "synced_bag_size_bytes": self.synced_bag_size_bytes,
            "lidar_scans": self.lidar_scans,
            "rgb_images": self.rgb_images,
            "annotated_2d_frames": self.annotated_2d_frames,
            "depth_frames": self.depth_frames,
            "duration_s": self.duration_s,
            "imu_day_group": self.imu_day_group,
            "known_issues": list(self.known_issues),
        }


@dataclass(frozen=True)
class PackageMeta:
    key: str
    modality: str
    task: str
    filename: str
    url: str
    size_bytes: int
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "modality": self.modality,
            "task": self.task,
            "filename": self.filename,
            "url": self.url,
            "size_bytes": self.size_bytes,
            "description": self.description,
        }


@lru_cache(maxsize=1)
def _load_sequences_raw() -> dict[str, Any]:
    return yaml.safe_load((REGISTRY_DIR / "sequences.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_packages_raw() -> dict[str, Any]:
    return yaml.safe_load((REGISTRY_DIR / "packages.yaml").read_text(encoding="utf-8"))


def list_sequences(*, recording_date: str | None = None) -> list[SequenceMeta]:
    raw = _load_sequences_raw()["sequences"]
    out = [
        SequenceMeta(
            name=str(s["name"]),
            recording_date=str(s["recording_date"]),
            site=str(s["site"]),
            bag_name=str(s["bag_name"]),
            merged_bag_url=str(s["merged_bag_url"]),
            merged_bag_size_bytes=int(s["merged_bag_size_bytes"]),
            synced_bag_url=str(s["synced_bag_url"]),
            synced_bag_size_bytes=int(s["synced_bag_size_bytes"]),
            lidar_scans=int(s["lidar_scans"]),
            rgb_images=int(s["rgb_images"]),
            annotated_2d_frames=int(s["annotated_2d_frames"]),
            depth_frames=int(s["depth_frames"]),
            duration_s=float(s["duration_s"]),
            imu_day_group=str(s["imu_day_group"]),
            known_issues=tuple(str(x) for x in s.get("known_issues", [])),
        )
        for s in raw
    ]
    if recording_date is not None:
        out = [s for s in out if s.recording_date == recording_date]
    return out


def get_sequence(name: str) -> SequenceMeta:
    norm = str(name).strip().zfill(5) if str(name).strip().isdigit() else str(name).strip()
    for s in list_sequences():
        if s.name == norm:
            return s
    raise KeyError(f"Unknown RELLIS-3D sequence '{name}'. Available: {[s.name for s in list_sequences()]}")


def list_packages(*, modality: str | None = None, task: str | None = None) -> list[PackageMeta]:
    raw = _load_packages_raw()["packages"]
    out = [
        PackageMeta(
            key=str(p["key"]),
            modality=str(p["modality"]),
            task=str(p["task"]),
            filename=str(p["filename"]),
            url=str(p["url"]),
            size_bytes=int(p["size_bytes"]),
            description=str(p["description"]),
        )
        for p in raw
    ]
    if modality is not None:
        out = [p for p in out if p.modality == modality]
    if task is not None:
        out = [p for p in out if p.task == task]
    return out


def get_package(key: str) -> PackageMeta:
    for p in list_packages():
        if p.key == key:
            return p
    raise KeyError(f"Unknown RELLIS-3D package '{key}'. Available: {[p.key for p in list_packages()]}")


def load_benchmark_tracks() -> dict[str, Any]:
    return {
        "image_2d_seg": {
            "description": "2D semantic segmentation on Basler RGB (6,234 unique annotated frames; 5,957 in official split).",
            "sequences": ["00000", "00001", "00002", "00003", "00004"],
            "metric": "mIoU (19 non-void classes) + traversability IoU",
        },
        "rgbd_2d_seg": {
            "description": "Dense RGB-D semantic segmentation using Basler RGB + 1920x1200 pylon_camera_node_depth (2026-12-24c).",
            "sequences": ["00000", "00001", "00002", "00003", "00004"],
            "metric": "mIoU + traversability IoU",
        },
        "lidar_3d_os1_seg": {
            "description": "3D point cloud semantic segmentation on Ouster OS1-64 (13,556 scans).",
            "sequences": ["00000", "00001", "00002", "00003", "00004"],
            "metric": "mIoU (19 non-void classes)",
        },
        "lidar_3d_vel_seg": {
            "description": "3D point cloud semantic segmentation on Velodyne VLP-32C.",
            "sequences": ["00000", "00001", "00002", "00003", "00004"],
            "metric": "mIoU (19 non-void classes)",
        },
        "stereo_depth": {
            "description": "Pure stereo and LiDAR-stereo depth estimation on rectified Nerian Karmin2 (800x592) and Basler RGB-D (1920x1200).",
            "sequences": ["00000", "00001", "00002", "00003", "00004"],
            "metric": "MAE, Median Err, RMSE, AbsRel, delta<1.05/1.10/1.25, <25cm/<50cm",
        },
        "odometry": {
            "description": "LiDAR/Visual/Inertial odometry against the RELLIS-3D scan poses (release 2026-12-24b).",
            "sequences": ["00000", "00001", "00002", "00003", "00004"],
            "metric": "ATE RMSE (3D & 2D), RPE translation/rotation",
        },
    }
