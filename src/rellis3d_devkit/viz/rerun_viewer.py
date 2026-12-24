"""Interactive synchronized multimodal 3D viewer powered by Rerun (`rerun-sdk`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rellis3d_devkit.calibration import Calibration
from rellis3d_devkit.io.sequence import RellisSequence


def _set_rerun_time(rr: Any, timeline: str, timestamp_s: float) -> None:
    if hasattr(rr, "set_time"):
        rr.set_time(timeline, timestamp=float(timestamp_s))
    else:
        rr.set_time_seconds(timeline, float(timestamp_s))


def _undistort_basler_maps(calib: Calibration) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    try:
        import cv2
    except ImportError:
        return None
    w, h = calib.basler.width, calib.basler.height
    K = calib.basler.K.copy()
    dist = calib.basler.dist.copy()
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=0.0, newImgSize=(w, h))
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, np.eye(3), new_K, (w, h), cv2.CV_32FC1)
    return new_K, m1, m2


def visualize_sequence_rerun(
    seq: RellisSequence,
    *,
    stride: int = 2,
    max_frames: int | None = 100,
    undistort_basler: bool = True,
    save_rrd: str | Path | None = None,
    spawn: bool = True,
) -> dict[str, Any]:
    """Stream Ouster, Velodyne, Basler RGB/labels/depth, Nerian stereo/depth, and poses to Rerun.

    Properly flushes and disconnects Rerun recording sinks in a ``finally`` block so saved
    ``.rrd`` files are immediately readable upon return.
    Requires ``pip install 'rellis3d-devkit[viz]'``.
    """
    try:
        import rerun as rr
    except ImportError as exc:
        raise ImportError(
            "Interactive 3D visualization requires `rerun-sdk`. "
            "Install with: `pip install 'rellis3d-devkit[viz]'`"
        ) from exc

    if int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if max_frames is not None and int(max_frames) < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")

    maps = _undistort_basler_maps(seq.calib) if undistort_basler else None
    K_basler_viz = maps[0] if maps is not None else seq.calib.basler.K
    # Released depth that contains LiDAR data keeps the calibration it was rendered with.
    dcal = seq.released_depth_calib
    depth_maps = _undistort_basler_maps(dcal) if undistort_basler else None
    K_depth_viz = depth_maps[0] if depth_maps is not None else dcal.basler.K

    rr.init(f"RELLIS-3D / {seq.meta.name}", spawn=(spawn and save_rrd is None))
    if save_rrd is not None:
        out_p = Path(save_rrd)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rr.save(str(out_p))

    logged = 0
    try:
        if seq.trajectory is not None and len(seq.trajectory) > 1:
            rr.log(
                "world/trajectory",
                rr.LineStrips3D([seq.trajectory.positions.astype(np.float32)]),
                static=True,
            )

        # Static camera & Velodyne extrinsics in os1_lidar ego frame
        basler_res = [seq.calib.basler.width, seq.calib.basler.height]
        nerian_res = [seq.calib.stereo.width, seq.calib.stereo.height]
        for cam_name, cal, frame_key, K, res in [
            ("basler", seq.calib, "pylon_camera", K_basler_viz, basler_res),
            ("nerian_left_rect", seq.calib, "nerian_left_rect", seq.calib.stereo.rect_left_intrinsics.K, nerian_res),
            ("basler_depth", dcal, "pylon_camera", K_depth_viz, basler_res),
            ("nerian_left_rect_depth", dcal, "nerian_left_rect", dcal.stereo.rect_left_intrinsics.K, nerian_res),
        ]:
            T_ego_cam = cal.get_transform("os1_lidar", frame_key)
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

        T_ego_vel = seq.calib.get_transform("os1_lidar", "velodyne")
        q_vel = Rotation.from_matrix(T_ego_vel[:3, :3]).as_quat()
        rr.log(
            "world/ego/velodyne",
            rr.Transform3D(
                translation=T_ego_vel[:3, 3].astype(np.float32),
                rotation=rr.Quaternion(xyzw=q_vel.astype(np.float32)),
            ),
            static=True,
        )

        for fr in seq.iter_frames(
            modalities=(
                "os1_bin",
                "os1_label",
                "vel_bin",
                "vel_label",
                "rgb",
                "label_2d",
                "depth_basler",
                "depth_fused",
                "depth_pure",
                "nerian_left",
                "nerian_right",
            ),
            stride=stride,
            max_frames=max_frames,
        ):
            ts = fr.timestamp_s if fr.timestamp_s is not None else float(fr.frame_id) * 0.1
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

            for cloud_name, pts, lbls in [
                ("world/ego/os1_lidar", fr.os1_points, fr.os1_labels),
                ("world/ego/velodyne/points", fr.vel_points, fr.vel_labels),
            ]:
                if pts is not None and pts.size > 0:
                    xyz = pts[:, :3].astype(np.float32)
                    if lbls is not None and lbls.shape[0] == xyz.shape[0]:
                        cols = seq.ontology.colorize(lbls, is_raw=True)
                    else:
                        z_norm = np.clip((xyz[:, 2] + 2.0) / 6.0, 0.0, 1.0)
                        cols = np.stack(
                            [
                                (z_norm * 255).astype(np.uint8),
                                np.full_like(z_norm, 180, dtype=np.uint8),
                                ((1 - z_norm) * 255).astype(np.uint8),
                            ],
                            axis=1,
                        )
                    rr.log(cloud_name, rr.Points3D(xyz, colors=cols))

            if fr.rgb_image is not None:
                rgb_v = fr.rgb_image
                if maps is not None and rgb_v.shape[:2] == (seq.calib.basler.height, seq.calib.basler.width):
                    import cv2

                    rgb_v = cv2.remap(rgb_v, maps[1], maps[2], cv2.INTER_LINEAR)
                rr.log("world/ego/cameras/basler/rgb", rr.Image(rgb_v))
            if fr.label_2d is not None:
                lbl_v = fr.label_2d
                if maps is not None and lbl_v.shape[:2] == (seq.calib.basler.height, seq.calib.basler.width):
                    import cv2

                    lbl_v = cv2.remap(lbl_v.astype(np.uint8), maps[1], maps[2], cv2.INTER_NEAREST)
                rr.log("world/ego/cameras/basler/semantic", rr.Image(seq.ontology.colorize(lbl_v, is_raw=True)))
            if fr.depth_basler is not None:
                dep_v = fr.depth_basler
                if depth_maps is not None and dep_v.shape[:2] == (seq.calib.basler.height, seq.calib.basler.width):
                    import cv2

                    dep_v = cv2.remap(dep_v, depth_maps[1], depth_maps[2], cv2.INTER_NEAREST)
                rr.log("world/ego/cameras/basler_depth/depth", rr.DepthImage(dep_v, meter=1.0))

            if fr.nerian_left is not None:
                rr.log("world/ego/cameras/nerian_left_rect/rgb", rr.Image(fr.nerian_left))
            if fr.nerian_right is not None:
                rr.log("world/ego/cameras/nerian_right_rect/rgb", rr.Image(fr.nerian_right))
            if fr.depth_fused is not None:
                rr.log("world/ego/cameras/nerian_left_rect_depth/depth_fused", rr.DepthImage(fr.depth_fused, meter=1.0))
            if fr.depth_pure is not None:
                rr.log("world/ego/cameras/nerian_left_rect/depth_pure", rr.DepthImage(fr.depth_pure, meter=1.0))

            logged += 1
    finally:
        if save_rrd is not None and hasattr(rr, "disconnect"):
            rr.disconnect()

    return {
        "sequence": seq.meta.name,
        "logged_frames": logged,
        "basler_undistorted": maps is not None,
        "save_rrd": str(save_rrd) if save_rrd else None,
    }
