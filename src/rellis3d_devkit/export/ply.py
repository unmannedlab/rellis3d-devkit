"""Export dense RGB-D or semantic-colored 3D point clouds (`.ply`) from Basler RGB + Depth."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rellis3d_devkit.io.sequence import RellisSequence


def write_binary_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray) -> Path:
    """Write a fast binary little-endian XYZRGB `.ply` file readable by Open3D & CloudCompare."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    n = pts.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
    )
    arr = np.empty(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr["r"], arr["g"], arr["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    with out.open("wb") as fh:
        fh.write(header)
        arr.tofile(fh)
    return out


def export_rgbd_ply(
    seq: RellisSequence,
    frame_id: int,
    out_path: str | Path,
    *,
    color_mode: str = "rgb",
    target_frame: str = "os1_lidar",
    min_depth_m: float = 0.5,
    max_depth_m: float = 50.0,
    stride: int = 2,
    allow_fallback: bool = False,
) -> dict[str, Any]:
    """Back-project Basler dense RGB-D (`1920x1200`) into a colored 3D `.ply` point cloud."""
    if color_mode not in ("rgb", "semantic"):
        raise ValueError("color_mode must be 'rgb' or 'semantic'.")
    if int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    fr = seq.load_frame(frame_id, modalities=("rgb", "label_2d", "depth_basler"))
    if fr.depth_basler is None:
        raise FileNotFoundError(f"Frame {frame_id} in sequence {seq.meta.name} has no Basler depth PNG.")

    pts, u, v = seq.released_depth_calib.backproject_basler_depth(
        fr.depth_basler,
        target_frame=target_frame,
        min_depth=min_depth_m,
        max_depth=max_depth_m,
        stride=stride,
        undistort=True,
    )

    actual_mode = color_mode
    if color_mode == "semantic":
        if fr.label_2d is not None:
            sem_rgb = seq.ontology.colorize(fr.label_2d, is_raw=True)
            cols = sem_rgb[v, u]
        elif allow_fallback and fr.rgb_image is not None:
            actual_mode = "rgb"
            cols = fr.rgb_image[v, u]
        elif allow_fallback:
            actual_mode = "gray"
            cols = np.full((pts.shape[0], 3), 200, dtype=np.uint8)
        else:
            raise FileNotFoundError(
                f"Frame {frame_id} in sequence {seq.meta.name} has no 2D semantic label for color_mode='semantic'."
            )
    else:
        if fr.rgb_image is not None:
            cols = fr.rgb_image[v, u]
        elif allow_fallback:
            actual_mode = "gray"
            cols = np.full((pts.shape[0], 3), 200, dtype=np.uint8)
        else:
            raise FileNotFoundError(
                f"Frame {frame_id} in sequence {seq.meta.name} has no Basler RGB image for color_mode='rgb'."
            )

    saved = write_binary_ply(out_path, pts, cols)
    return {
        "sequence": seq.meta.name,
        "frame_id": frame_id,
        "stem": fr.stem,
        "target_frame": target_frame,
        "requested_color_mode": color_mode,
        "actual_color_mode": actual_mode,
        "num_points": int(pts.shape[0]),
        "calibration_version": seq.released_depth_calib.version,
        "out_path": str(saved),
    }
