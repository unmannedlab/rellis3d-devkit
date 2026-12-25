"""Export a RELLIS-3D sequence to standard KITTI Odometry/Perception directory layout."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rellis3d_devkit.calibration import Calibration
from rellis3d_devkit.geometry import invert_se3
from rellis3d_devkit.io.depth import save_depth_png16
from rellis3d_devkit.io.sequence import RellisSequence


def _undistort_basler_maps(calib: Calibration) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build OpenCV undistortion maps for Basler RGB/depth if `cv2` is available."""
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


def _write_kitti_calib(K_use: np.ndarray, Tr_cam_os1: np.ndarray, path: Path) -> None:
    P = np.zeros((3, 4), dtype=np.float64)
    P[:3, :3] = K_use
    p_str = " ".join(f"{v:.12e}" for v in P.ravel())
    tr_str = " ".join(f"{v:.12e}" for v in Tr_cam_os1[:3, :4].ravel())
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
    undistort_images: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export Ouster clouds, undistorted Basler RGB/depth, KITTI camera-0 `poses.txt`, and `calib.txt`.

    Follows KITTI Odometry pose convention: ``poses.txt`` stores camera-0 poses rebased to
    frame 0 (``inv(T_world_cam0) @ T_world_os1 @ T_os1_cam``). Stages outputs atomically and
    refuses non-empty targets unless ``overwrite=True``.

    When Basler depth is exported, everything uses the calibration the depth was rendered with
    (``seq.released_depth_calib``). Pass ``include_depth=False`` to export with the default calibration.
    """
    if int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if max_frames is not None and int(max_frames) < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory '{out}' is not empty (pass overwrite=True to replace)."
        )
    out.parent.mkdir(parents=True, exist_ok=True)

    # One calib.txt describes images and depth, so exported depth decides which calibration is used.
    exports_depth = include_depth and "depth_basler" in seq.available_modalities()
    calib = seq.released_depth_calib if exports_depth else seq.calib
    maps = _undistort_basler_maps(calib) if undistort_images else None
    K_export = maps[0] if maps is not None else calib.basler.K
    rectified_applied = maps is not None

    T_cam_os1 = calib.get_transform("pylon_camera", "os1_lidar")
    T_os1_cam = calib.get_transform("os1_lidar", "pylon_camera")

    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}_stage_") as stage:
        stage_dir = Path(stage) / out.name
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "velodyne").mkdir()
        if include_images:
            (stage_dir / "image_2").mkdir()
        if include_depth:
            (stage_dir / "depth_2").mkdir()

        _write_kitti_calib(K_export, T_cam_os1, stage_dir / "calib.txt")

        exported = 0
        cam_poses: list[np.ndarray] = []
        missing_pose_ids: list[int] = []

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
                fr.os1_points.astype("<f4").tofile(stage_dir / "velodyne" / f"{fid}.bin")
            if include_images and fr.rgb_image is not None:
                rgb_out = fr.rgb_image
                if maps is not None and rgb_out.shape[:2] == (calib.basler.height, calib.basler.width):
                    import cv2

                    rgb_out = cv2.remap(rgb_out, maps[1], maps[2], cv2.INTER_LINEAR)
                Image.fromarray(rgb_out).save(stage_dir / "image_2" / f"{fid}.png")
            if include_depth and fr.depth_basler is not None:
                dep_out = fr.depth_basler
                if maps is not None and dep_out.shape[:2] == (calib.basler.height, calib.basler.width):
                    import cv2

                    dep_out = cv2.remap(dep_out, maps[1], maps[2], cv2.INTER_NEAREST)
                save_depth_png16(stage_dir / "depth_2" / f"{fid}.png", dep_out)

            if fr.pose is not None:
                cam_poses.append(fr.pose @ T_os1_cam)
            else:
                missing_pose_ids.append(fr.frame_id)
            exported += 1

        # Emit poses.txt ONLY when every exported frame has a pose (no silent row-shifting!)
        wrote_poses = False
        if cam_poses and not missing_pose_ids:
            T_origin_inv = invert_se3(cam_poses[0])
            rebased = np.stack([(T_origin_inv @ T)[:3, :4].ravel() for T in cam_poses], axis=0)
            np.savetxt(str(stage_dir / "poses.txt"), rebased, fmt="%.8f")
            wrote_poses = True

        backup: Path | None = None
        if out.exists():
            backup = Path(stage) / f"{out.name}.bak"
            out.rename(backup)
        try:
            stage_dir.rename(out)
        except Exception:
            if backup is not None and backup.exists() and not out.exists():
                backup.rename(out)
            raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup)

    return {
        "sequence": seq.meta.name,
        "out_dir": str(out),
        "exported_frames": exported,
        "has_poses": wrote_poses,
        "pose_convention": "kitti_camera_0_rebased" if wrote_poses else None,
        "missing_pose_frame_ids": missing_pose_ids,
        "images_undistorted": rectified_applied,
        "calibration_version": calib.version,
    }
