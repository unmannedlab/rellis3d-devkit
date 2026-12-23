"""Filesystem path resolution for RELLIS-3D local dataset installations."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataPaths:
    """Resolved root and standard subdirectories for a local RELLIS-3D dataset."""

    root: Path
    downloads_dir: Path
    calibration_dir: Path
    bags_dir: Path
    splits_dir: Path

    @classmethod
    def resolve(cls, root: str | Path | None = None) -> DataPaths:
        raw = root if root is not None else os.environ.get("RELLIS3D_DATA_ROOT", "~/rellis3d_dataset")
        base = Path(raw).expanduser().resolve()
        return cls(
            root=base,
            downloads_dir=base / "downloads",
            calibration_dir=base / "calibration",
            bags_dir=base / "bags",
            splits_dir=base / "splits",
        )

    @property
    def rellis_root(self) -> Path:
        """Return `<root>/Rellis-3D` if present, otherwise `<root>`."""
        cand = self.root / "Rellis-3D"
        return cand if cand.is_dir() else self.root

    def find_sequence_dir(self, seq: str) -> Path | None:
        norm = str(seq).strip().zfill(5) if str(seq).strip().isdigit() else str(seq).strip()
        for base in (self.root / "Rellis-3D", self.root):
            cand = base / norm
            if cand.is_dir():
                return cand
        return None

    def find_bag(self, seq: str, bag_name: str) -> Path | None:
        norm = str(seq).strip().zfill(5) if str(seq).strip().isdigit() else str(seq).strip()
        candidates = [
            self.bags_dir / norm / bag_name,
            self.bags_dir / bag_name,
            self.root / bag_name,
            self.root / norm / bag_name,
        ]
        for c in candidates:
            if c.is_file():
                return c
        return None

    def find_split_file(self, filename: str) -> Path | None:
        candidates = [
            self.splits_dir / filename,
            self.rellis_root / filename,
            self.root / filename,
        ]
        for c in candidates:
            if c.is_file():
                return c
        return None
