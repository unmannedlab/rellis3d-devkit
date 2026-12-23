"""Interactive synchronized multimodal 3D viewer powered by Rerun (`rerun-sdk`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rellis3d_devkit.io.sequence import RellisSequence


def _set_rerun_time(rr: Any, timeline: str, timestamp_s: float) -> None:
    if hasattr(rr, "set_time"):
        rr.set_time(timeline, timestamp=float(timestamp_s))
    else:
        rr.set_time_seconds(timeline, float(timestamp_s))


def visualize_sequence_rerun(
    seq: RellisSequence,
    *,
    stride: int = 2,
    max_frames: int | None = 100,
    save_rrd: str | Path | None = None,
    spawn: bool = True,
) -> dict[str, Any]:
    """Stream Ouster/Velodyne clouds, Basler RGB/2D labels/dense depth, Nerian stereo, and poses to Rerun.

    Requires ``pip install 'rellis3d-devkit[viz]'``.
    """
    try:
        import rerun as rr
    except ImportError as exc:
        raise ImportError(
            "Interactive 3D visualization requires `rerun-sdk`. "
            "Install with: `pip install 'rellis3d-devkit[viz]'`"
        ) from exc

    rr.init(f"RELLIS-3D / {seq.meta.name}", spawn=(spawn and save_rrd is None))
    if save_rrd is not None:
        out_p = Path(save_rrd)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rr.save(str(out_p))

    if seq.trajectory is not None and len(seq.trajectory) > 1:
        rr.log(
            "world/trajectory",
            rr.LineStrips3D([seq.trajectory.positions.astype(np.float32)]),
            static=True,
        )

    # Static Basler & Nerian camera extrinsics + Pinhole models in os1_lidar ego frame
    for cam_name, frame_key, K, res in [
        ("basler", "pylon_camera", seq.calib.basler.K, [seq.calib.basler.width, seq.calib.basler.height]),
        (
            "nerian_left_rect",
            "nerian_left_rect",
            seq.calib.stereo.rect_left_intrinsics.K,
            [seq.calib.stereo.width, seq.calib.stereo.height],
        ),
    ]:
        T_ego_cam = seq.calib.get_transform("os1_lidar", frame_key)
        q_xyzw = Rotation.from_matrix(T_ego_cam[:3, :3]).as_quat()
        rr.log(
            f"world/ego/cameras/{cam_name}",
            rr.Transform3D(
                translation=T_ego_cam[:3, 3].astype(np.float32),
                rotation=rr.Quaternion(xyzw=q_xyzw.astype(np.float32)),
            ),
            static=True,
        )
        rr.log(
            f"world/ego/cameras/{cam_name}",
            rr.Pinhole(image_from_camera=K.astype(np.float32), resolution=res),
            static=True,
        )

    logged = 0
    for idx, fr in enumerate(
        seq.iter_frames(
            modalities=(
                "os1_bin",
                "os1_label",
                "rgb",
                "label_2d",
                "depth_basler",
                "depth_fused",
                "nerian_left",
            ),
            stride=stride,
            max_frames=max_frames,
        )
    ):
        ts = fr.timestamp_s if fr.timestamp_s is not None else float(idx) * 0.1
        _set_rerun_time(rr, "sensor_time", ts)

        if fr.pose is not None:
            q_w = Rotation.from_matrix(fr.pose[:3, :3]).as_quat()
            rr.log(
                "world/ego",
                rr.Transform3D(
                    translation=fr.pose[:3, 3].astype(np.float32),
                    rotation=rr.Quaternion(xyzw=q_w.astype(np.float32)),
                ),
            )

        if fr.os1_points is not None and fr.os1_points.size > 0:
            xyz = fr.os1_points[:, :3].astype(np.float32)
            if fr.os1_labels is not None and fr.os1_labels.shape[0] == xyz.shape[0]:
                cols = seq.ontology.colorize(fr.os1_labels, is_raw=True)
            else:
                z_norm = np.clip((xyz[:, 2] + 2.0) / 6.0, 0.0, 1.0)
                cols = np.stack(
                    [(z_norm * 255).astype(np.uint8), np.full_like(z_norm, 180, dtype=np.uint8), ((1 - z_norm) * 255).astype(np.uint8)],
                    axis=1,
                )
            rr.log("world/ego/os1_lidar", rr.Points3D(xyz, colors=cols))

        if fr.rgb_image is not None:
            rr.log("world/ego/cameras/basler/rgb", rr.Image(fr.rgb_image))
        if fr.label_2d is not None:
            rr.log("world/ego/cameras/basler/semantic", rr.Image(seq.ontology.colorize(fr.label_2d, is_raw=True)))
        if fr.depth_basler is not None:
            rr.log("world/ego/cameras/basler/depth", rr.DepthImage(fr.depth_basler, meter=1.0))
        if fr.nerian_left is not None:
            rr.log("world/ego/cameras/nerian_left_rect/rgb", rr.Image(fr.nerian_left))
        if fr.depth_fused is not None:
            rr.log("world/ego/cameras/nerian_left_rect/depth_fused", rr.DepthImage(fr.depth_fused, meter=1.0))

        logged += 1

    return {
        "sequence": seq.meta.name,
        "logged_frames": logged,
        "save_rrd": str(save_rrd) if save_rrd else None,
    }
