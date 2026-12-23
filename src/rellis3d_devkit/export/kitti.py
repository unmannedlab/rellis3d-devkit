"""Export a RELLIS-3D sequence to standard KITTI Odometry/Perception directory layout."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rellis3d_devkit.io.depth import save_depth_png16
from rellis3d_devkit.io.sequence import RellisSequence


def _write_kitti_calib(seq: RellisSequence, path: Path) -> None:
    K = seq.calib.basler.K
    P = np.zeros((3, 4), dtype=np.float64)
    P[:3, :3] = K
    Tr = seq.calib.get_transform("pylon_camera", "os1_lidar")[:3, :4]
    p_str = " ".join(f"{v:.12e}" for v in P.ravel())
    tr_str = " ".join(f"{v:.12e}" for v in Tr.ravel())
    lines = [f"P{i}: {p_str}" for i in range(4)] + [f"Tr: {tr_str}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_kitti_sequence(
    seq: RellisSequence,
    out_dir: str | Path,
    *,
    stride: int = 1,
    max_frames: int | None = None,
    include_images: bool = True,
    include_depth: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export Ouster point clouds, Basler RGB/depth, confirmed calib.txt, and poses.txt in KITTI layout."""
    out = Path(out_dir)
    if out.exists() and overwrite:
        for sub in ("velodyne", "image_2", "depth_2", "labels"):
            if (out / sub).exists():
                shutil.rmtree(out / sub)
    out.mkdir(parents=True, exist_ok=True)
    (out / "velodyne").mkdir(exist_ok=True)
    if include_images:
        (out / "image_2").mkdir(exist_ok=True)
    if include_depth:
        (out / "depth_2").mkdir(exist_ok=True)

    _write_kitti_calib(seq, out / "calib.txt")

    exported = 0
    pose_rows: list[np.ndarray] = []
    for idx, fr in enumerate(
        seq.iter_frames(
            require=("os1_bin",),
            modalities=("os1_bin", "rgb", "depth_basler"),
            stride=stride,
            max_frames=max_frames,
        )
    ):
        fid = f"{idx:06d}"
        if fr.os1_points is not None:
            fr.os1_points.astype(np.float32).tofile(out / "velodyne" / f"{fid}.bin")
        if include_images and fr.rgb_image is not None:
            Image.fromarray(fr.rgb_image).save(out / "image_2" / f"{fid}.png")
        if include_depth and fr.depth_basler is not None:
            save_depth_png16(out / "depth_2" / f"{fid}.png", fr.depth_basler)
        if fr.pose is not None:
            pose_rows.append(fr.pose[:3, :4].ravel())
        exported += 1

    if pose_rows:
        np.savetxt(str(out / "poses.txt"), np.vstack(pose_rows), fmt="%.8f")

    return {
        "sequence": seq.meta.name,
        "out_dir": str(out),
        "exported_frames": exported,
        "has_poses": bool(pose_rows),
        "calibration_version": seq.calib.version,
    }
