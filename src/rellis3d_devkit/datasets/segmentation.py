"""PyTorch Dataset adapters for RELLIS-3D 2D RGB, Dense RGB-D, and 3D LiDAR semantic segmentation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.io.depth import load_depth_png16
from rellis3d_devkit.io.sequence import RellisSequence, load_kitti_bin, load_semantickitti_label
from rellis3d_devkit.ontology import Ontology
from rellis3d_devkit.registry import list_sequences


def _require_torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch dataset adapters require `torch`. Install with: `pip install 'rellis3d-devkit[torch]'`"
        ) from exc


class Rellis2DSegDataset:
    """PyTorch-compatible 2D RGB (and optional Basler RGB-D) semantic segmentation dataset."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        sequences: tuple[str, ...] | None = None,
        split_file: str | Path | None = None,
        include_depth: bool = False,
        remap_to_contiguous: bool = True,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.paths = DataPaths.resolve(root)
        self.ontology = Ontology.load()
        self.include_depth = bool(include_depth)
        self.remap_to_contiguous = bool(remap_to_contiguous)
        self.transform = transform
        self.samples: list[dict[str, Any]] = []

        if split_file is not None:
            base = self.paths.rellis_root
            for line in Path(split_file).read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                img_p = base / parts[0]
                lbl_p = base / parts[1]
                seq_name = Path(parts[0]).parts[0]
                dep_p = base / seq_name / "pylon_camera_node_depth" / f"{img_p.stem}.png"
                if img_p.is_file() and lbl_p.is_file():
                    if self.include_depth and not dep_p.is_file():
                        continue
                    self.samples.append(
                        {
                            "sequence": seq_name,
                            "stem": img_p.stem,
                            "image": img_p,
                            "label": lbl_p,
                            "depth": dep_p if dep_p.is_file() else None,
                        }
                    )
        else:
            seq_names = list(sequences) if sequences else [s.name for s in list_sequences()]
            req = ("rgb", "label_2d", "depth_basler") if self.include_depth else ("rgb", "label_2d")
            for sn in seq_names:
                seq = RellisSequence(sn, root=self.paths.root)
                for fid in seq.frame_ids(require=req):
                    self.samples.append(
                        {
                            "sequence": sn,
                            "stem": seq._index["rgb"][fid].stem,
                            "image": seq._index["rgb"][fid],
                            "label": seq._index["label_2d"][fid],
                            "depth": seq._index.get("depth_basler", {}).get(fid),
                        }
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        torch = _require_torch()
        s = self.samples[idx]
        with Image.open(s["image"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(s["label"]) as lm:
            lbl = np.asarray(lm, dtype=np.int64)
        if self.remap_to_contiguous:
            lbl = self.ontology.raw_to_contiguous(lbl)

        sample: dict[str, Any] = {
            "sequence": s["sequence"],
            "stem": s["stem"],
            "image": torch.from_numpy(rgb.transpose(2, 0, 1)),
            "label": torch.from_numpy(lbl),
        }
        if self.include_depth and s["depth"] is not None:
            dep = load_depth_png16(s["depth"])
            sample["depth"] = torch.from_numpy(dep[None, :, :])
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


class Rellis3DLidarSegDataset:
    """PyTorch-compatible 3D LiDAR semantic segmentation dataset (Ouster OS1-64 or Velodyne)."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        sensor: str = "os1",
        sequences: tuple[str, ...] | None = None,
        remap_to_contiguous: bool = True,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        if sensor not in ("os1", "vel"):
            raise ValueError("sensor must be 'os1' or 'vel'.")
        self.paths = DataPaths.resolve(root)
        self.ontology = Ontology.load()
        self.sensor = sensor
        self.remap_to_contiguous = bool(remap_to_contiguous)
        self.transform = transform
        self.samples: list[dict[str, Any]] = []

        bkey, lkey = (f"{sensor}_bin", f"{sensor}_label")
        seq_names = list(sequences) if sequences else [s.name for s in list_sequences()]
        for sn in seq_names:
            seq = RellisSequence(sn, root=self.paths.root)
            for fid in seq.frame_ids(require=(bkey, lkey)):
                self.samples.append(
                    {
                        "sequence": sn,
                        "frame_id": fid,
                        "bin": seq._index[bkey][fid],
                        "label": seq._index[lkey][fid],
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        torch = _require_torch()
        s = self.samples[idx]
        pts = load_kitti_bin(s["bin"])
        lbl = load_semantickitti_label(s["label"]).astype(np.int64)
        if self.remap_to_contiguous:
            lbl = self.ontology.raw_to_contiguous(lbl)
        sample: dict[str, Any] = {
            "sequence": s["sequence"],
            "frame_id": s["frame_id"],
            "points": torch.from_numpy(pts),
            "labels": torch.from_numpy(lbl),
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
