"""Export RELLIS-3D calibrated TF transforms, poses, and frame metadata to MCAP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rellis3d_devkit.geometry import quat_t_from_se3
from rellis3d_devkit.io.sequence import RellisSequence, parse_timestamp_from_name


def export_sequence_mcap(
    seq: RellisSequence,
    out_path: str | Path,
    *,
    stride: int = 1,
    max_frames: int | None = 100,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write calibrated static TF transforms, 6-DOF poses, and frame index metadata to `.mcap`.

    Uses coherent timestamps (calibration logged at first frame timestamp, never epoch 0)
    and avoids loading heavy binary point-cloud/image payloads during metadata export.
    Requires ``pip install 'rellis3d-devkit[mcap]'``.
    """
    try:
        from mcap.writer import Writer as McapWriter
    except ImportError as exc:
        raise ImportError(
            "MCAP export requires `mcap`. Install with: `pip install 'rellis3d-devkit[mcap]'`"
        ) from exc

    if int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if max_frames is not None and int(max_frames) < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")

    out = Path(out_path)
    if out.exists() and not overwrite:
        raise FileExistsError(f"Output MCAP already exists: {out} (pass overwrite=True).")
    out.parent.mkdir(parents=True, exist_ok=True)

    fids = seq.frame_ids()[:: int(stride)]
    if max_frames is not None:
        fids = fids[: int(max_frames)]

    # Build full calibrated static TF bundle
    tf_payload = {
        "anchor_frame": seq.calib.anchor,
        "calibration_version": seq.calib.version,
        "transforms_T_anchor_sensor": {
            f: seq.calib.get_transform(seq.calib.anchor, f).round(8).tolist()
            for f in seq.calib.frames
        },
        "summary": seq.calib.summary_dict(),
    }

    # Resolve coherent timestamps for every selected frame
    frame_records: list[tuple[int, int, str]] = []
    for fid in fids:
        stem = f"{fid:06d}"
        ts_s: float | None = None
        for key in ("rgb", "label_2d", "depth_basler", "depth_fused", "nerian_left"):
            p = seq._index.get(key, {}).get(fid)
            if p is not None:
                stem = p.stem
                ts_s = parse_timestamp_from_name(p.stem)
                break
        if ts_s is None and seq.trajectory is not None and 0 <= fid < len(seq.trajectory):
            ts_s = float(seq.trajectory.timestamps[fid])
        if ts_s is None:
            ts_s = float(fid) * 0.1
        frame_records.append((fid, round(ts_s * 1e9), stem))

    first_ts_ns = frame_records[0][1] if frame_records else 0

    with out.open("wb") as fh:
        writer = McapWriter(fh)
        writer.start(profile="rellis3d-metadata", library="rellis3d-devkit")
        schema_id = writer.register_schema(name="rellis3d.json", encoding="jsonschema", data=b"{}")
        ch_tf = writer.register_channel(
            topic="/rellis3d/tf_static", message_encoding="json", schema_id=schema_id
        )
        ch_pose = writer.register_channel(
            topic="/rellis3d/pose", message_encoding="json", schema_id=schema_id
        )
        ch_frame = writer.register_channel(
            topic="/rellis3d/frame_index", message_encoding="json", schema_id=schema_id
        )

        # Log static calibration at first_ts_ns so MCAP duration reflects actual sequence duration
        writer.add_message(
            channel_id=ch_tf,
            log_time=first_ts_ns,
            publish_time=first_ts_ns,
            data=json.dumps(tf_payload).encode("utf-8"),
        )

        for fid, ts_ns, stem in frame_records:
            meta_payload = {
                "sequence": seq.meta.name,
                "frame_id": fid,
                "stem": stem,
                "modalities_present": [k for k, m in seq._index.items() if fid in m],
            }
            writer.add_message(
                channel_id=ch_frame,
                log_time=ts_ns,
                publish_time=ts_ns,
                data=json.dumps(meta_payload).encode("utf-8"),
            )
            if seq.trajectory is not None and 0 <= fid < len(seq.trajectory):
                q, t = quat_t_from_se3(seq.trajectory.poses[fid])
                writer.add_message(
                    channel_id=ch_pose,
                    log_time=ts_ns,
                    publish_time=ts_ns,
                    data=json.dumps(
                        {
                            "parent_frame": "world",
                            "child_frame": "os1_lidar",
                            "frame_id": fid,
                            "t_xyz_m": t.tolist(),
                            "quat_xyzw": q.tolist(),
                        }
                    ).encode("utf-8"),
                )

        writer.finish()

    return {
        "sequence": seq.meta.name,
        "out_path": str(out),
        "content": "calibrated_tf_poses_and_frame_index",
        "frames_written": len(frame_records),
    }
