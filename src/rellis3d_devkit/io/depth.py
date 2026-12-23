"""Lossless 16-bit millimeter PNG depth I/O (pure Pillow + NumPy, zero OpenCV required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def depth_to_uint16_mm(
    depth_m: np.ndarray,
    *,
    min_depth_m: float = 0.5,
    max_depth_m: float = 65.5,
    clip_far_to_zero: bool = True,
) -> np.ndarray:
    """Encode metric depth (meters, float32) to standard 16-bit millimeter uint16 array.

    Convention: ``uint16 = round(depth_m * 1000.0)``, ``0 = invalid / out-of-range``.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    out = np.zeros(d.shape, dtype=np.uint16)
    valid = np.isfinite(d) & (d >= float(min_depth_m))
    if clip_far_to_zero:
        valid &= d <= float(max_depth_m)
        if np.any(valid):
            out[valid] = np.clip(np.rint(d[valid] * 1000.0), 1.0, 65535.0).astype(np.uint16)
    else:
        if np.any(valid):
            mm = np.rint(np.minimum(d[valid], float(max_depth_m)) * 1000.0)
            out[valid] = np.clip(mm, 1.0, 65535.0).astype(np.uint16)
    return out


def uint16_mm_to_depth(depth_u16: np.ndarray) -> np.ndarray:
    """Decode 16-bit millimeter depth array into float32 meters (0 -> 0.0)."""
    return np.asarray(depth_u16, dtype=np.float32) * 0.001


def save_depth_png16(
    path: str | Path,
    depth_m: np.ndarray,
    *,
    min_depth_m: float = 0.5,
    max_depth_m: float = 65.5,
    clip_far_to_zero: bool = True,
) -> Path:
    """Save metric depth map (meters) as a lossless 16-bit millimeter PNG."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    u16 = depth_to_uint16_mm(
        depth_m,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        clip_far_to_zero=clip_far_to_zero,
    )
    Image.fromarray(u16).save(str(out), format="PNG")
    return out


def load_depth_png16(path: str | Path) -> np.ndarray:
    """Load a lossless 16-bit millimeter PNG depth map as float32 meters (0.0 = invalid).

    Validates that the PNG is single-channel 16-bit integer (or Pillow ``I`` mode containing
    strictly ``0..65535`` unsigned 16-bit values), rejecting negative or >65535 signed values.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Depth PNG not found: {p}")
    with Image.open(p) as im:
        mode = im.mode
        if mode not in ("I;16", "I;16B", "I;16L", "I;16N", "I"):
            raise ValueError(f"Expected 16-bit integer PNG mode at {p}, got mode={mode!r}")
        arr = np.asarray(im)
    if arr.ndim != 2:
        raise ValueError(f"Expected single-channel 2D depth PNG at {p}, got shape={arr.shape}")
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) * 0.001
    if arr.dtype == np.int32:
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) > 65535):
            raise ValueError(
                f"Depth PNG {p} has out-of-uint16-range values [{int(arr.min())}, {int(arr.max())}]"
            )
        return arr.astype(np.float32) * 0.001
    raise ValueError(f"Expected 16-bit depth PNG at {p}, got dtype={arr.dtype}")
