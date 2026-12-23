"""PyTorch Dataset adapter for RELLIS-3D Rectified Stereo & Dense Metric Depth."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.io.depth import load_depth_png16
from rellis3d_devkit.io.sequence import RellisSequence
from rellis3d_devkit.registry import list_sequences


def _require_torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch dataset adapters require `torch`. Install with: `pip install 'rellis3d-devkit[torch]'`"
        ) from exc


class RellisStereoDepthDataset:
    """PyTorch dataset yielding rectified Nerian stereo pairs + fused/pure metric depth maps."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        sequences: tuple[str, ...] | None = None,
        depth_target: str = "depth_fused",
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        if depth_target not in ("depth_fused", "depth_pure"):
            raise ValueError("depth_target must be 'depth_fused' or 'depth_pure'.")
        self.paths = DataPaths.resolve(root)
        self.depth_target = depth_target
        self.transform = transform
        self.samples: list[dict[str, Any]] = []

        seq_names = list(sequences) if sequences else [s.name for s in list_sequences()]
        for sn in seq_names:
            seq = RellisSequence(sn, root=self.paths.root)
            for fid in seq.frame_ids(require=("nerian_left", "nerian_right", depth_target)):
                self.samples.append(
                    {
                        "sequence": sn,
                        "stem": seq._index["nerian_left"][fid].stem,
                        "left": seq._index["nerian_left"][fid],
                        "right": seq._index["nerian_right"][fid],
                        "depth": seq._index[depth_target][fid],
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        torch = _require_torch()
        s = self.samples[idx]
        with Image.open(s["left"]) as il:
            left = np.asarray(il.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(s["right"]) as ir:
            right = np.asarray(ir.convert("RGB"), dtype=np.float32) / 255.0
        dep = load_depth_png16(s["depth"])
        sample: dict[str, Any] = {
            "sequence": s["sequence"],
            "stem": s["stem"],
            "left": torch.from_numpy(left.transpose(2, 0, 1)),
            "right": torch.from_numpy(right.transpose(2, 0, 1)),
            "depth": torch.from_numpy(dep[None, :, :]),
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
