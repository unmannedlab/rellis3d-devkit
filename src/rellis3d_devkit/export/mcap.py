"""Export a RELLIS-3D sequence (frames, poses, calibration) to Foxglove-compatible MCAP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rellis3d_devkit.geometry import quat_t_from_se3
from rellis3d_devkit.io.sequence import RellisSequence


def export_sequence_mcap(
    seq: RellisSequence,
    out_path: str | Path,
    *,
    stride: int = 1,
    max_frames: int | None = 100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write calibrated TF, pose, and frame metadata messages to an `.mcap` file.

    Requires ``pip install 'rellis3d-devkit[mcap]'``.
    """
    try:
        from mcap.writer import Writer as McapWriter
    except ImportError as exc:
        raise ImportError(
            "MCAP export requires `mcap`. Install with: `pip install 'rellis3d-devkit[mcap]'`"
        ) from exc

    out = Path(out_path)
    if out.exists() and not overwrite:
        raise FileExistsError(f"Output MCAP already exists: {out} (pass overwrite=True).")
    out.parent.mkdir(parents=True, exist_ok=True)

    frames_written = 0
    with out.open("wb") as fh:
        writer = McapWriter(fh)
        writer.start(profile="rellis3d", library="rellis3d-devkit")
        schema_id = writer.register_schema(name="rellis3d.json", encoding="jsonschema", data=b"{}")
        ch_calib = writer.register_channel(
            topic="/rellis3d/calibration", message_encoding="json", schema_id=schema_id
        )
        ch_pose = writer.register_channel(
            topic="/rellis3d/pose", message_encoding="json", schema_id=schema_id
        )
        ch_frame = writer.register_channel(
            topic="/rellis3d/frame_meta", message_encoding="json", schema_id=schema_id
        )

        writer.add_message(
            channel_id=ch_calib,
            log_time=0,
            publish_time=0,
            data=json.dumps(seq.calib.summary_dict()).encode("utf-8"),
        )

        for idx, fr in enumerate(
            seq.iter_frames(
                modalities=("os1_bin", "rgb", "depth_basler"),
                stride=stride,
                max_frames=max_frames,
            )
        ):
            ts_ns = int((fr.timestamp_s if fr.timestamp_s is not None else idx * 0.1) * 1e9)
            meta_payload = {
                "sequence": fr.sequence,
                "frame_id": fr.frame_id,
                "stem": fr.stem,
                "has_os1": fr.os1_points is not None,
                "os1_points": int(fr.os1_points.shape[0]) if fr.os1_points is not None else 0,
                "has_rgb": fr.rgb_image is not None,
                "has_depth_basler": fr.depth_basler is not None,
            }
            writer.add_message(
                channel_id=ch_frame,
                log_time=ts_ns,
                publish_time=ts_ns,
                data=json.dumps(meta_payload).encode("utf-8"),
            )
            if fr.pose is not None:
                q, t = quat_t_from_se3(fr.pose)
                writer.add_message(
                    channel_id=ch_pose,
                    log_time=ts_ns,
                    publish_time=ts_ns,
                    data=json.dumps({"t_xyz_m": t.tolist(), "quat_xyzw": q.tolist()}).encode("utf-8"),
                )
            frames_written += 1

        writer.finish()

    return {
        "sequence": seq.meta.name,
        "out_path": str(out),
        "frames_written": frames_written,
    }
