"""Official 20-class RELLIS-3D semantic ontology, sparse-to-contiguous remapping, and RGB palettes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rellis3d_devkit.registry import REGISTRY_DIR


@dataclass(frozen=True)
class SemanticClass:
    id: int
    raw_id: int
    name: str
    color: tuple[int, int, int]
    traversability: int


class Ontology:
    """20-class RELLIS-3D ontology with sparse raw ID remapping and visualization helpers."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.name: str = str(data.get("ontology_name", "rellis3d_20"))
        self.ignore_index: int = int(data.get("ignore_index", 0))
        self.traversability_groups: dict[int, str] = {
            int(k): str(v) for k, v in data.get("traversability_groups", {}).items()
        }
        self.classes: tuple[SemanticClass, ...] = tuple(
            SemanticClass(
                id=int(c["id"]),
                raw_id=int(c["raw_id"]),
                name=str(c["name"]),
                color=(int(c["color"][0]), int(c["color"][1]), int(c["color"][2])),
                traversability=int(c["traversability"]),
            )
            for c in data["classes"]
        )
        self._by_id = {c.id: c for c in self.classes}
        self._by_raw_id = {c.raw_id: c for c in self.classes}
        self._by_name = {c.name.lower(): c for c in self.classes}

        max_id = max(c.id for c in self.classes)
        max_raw = max(c.raw_id for c in self.classes)
        self._palette = np.zeros((max_id + 1, 3), dtype=np.uint8)
        self._trav_lut = np.full(max_id + 1, self.ignore_index, dtype=np.int64)
        self._raw_to_id_lut = np.full(max_raw + 1, self.ignore_index, dtype=np.int64)
        self._id_to_raw_lut = np.zeros(max_id + 1, dtype=np.int64)

        for c in self.classes:
            self._palette[c.id] = c.color
            self._trav_lut[c.id] = c.traversability
            self._raw_to_id_lut[c.raw_id] = c.id
            self._id_to_raw_lut[c.id] = c.raw_id

    @classmethod
    @lru_cache(maxsize=4)
    def load(cls, path: str | Path | None = None) -> Ontology:
        p = Path(path) if path is not None else (REGISTRY_DIR / "ontology.yaml")
        return cls(yaml.safe_load(p.read_text(encoding="utf-8")))

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def class_names(self) -> list[str]:
        return [c.name for c in self.classes]

    def get(self, key: int | str, *, by_raw_id: bool = False) -> SemanticClass:
        if isinstance(key, int):
            return self._by_raw_id[key] if by_raw_id else self._by_id[key]
        return self._by_name[key.lower()]

    def raw_to_contiguous(self, mask: np.ndarray, *, strict: bool = False) -> np.ndarray:
        """Map sparse RELLIS-3D raw IDs {0,1,3,...,34} into contiguous [0..19] train IDs."""
        arr = np.asarray(mask, dtype=np.int64)
        if strict:
            known_raw = set(self._by_raw_id.keys())
            unknown = sorted(set(np.unique(arr).tolist()) - known_raw)
            if unknown:
                raise ValueError(
                    f"Mask contains unknown raw RELLIS-3D class IDs {unknown} not in '{self.name}'."
                )
        out = np.full_like(arr, self.ignore_index)
        valid = (arr >= 0) & (arr < self._raw_to_id_lut.size)
        out[valid] = self._raw_to_id_lut[arr[valid]]
        return out

    def contiguous_to_raw(self, mask: np.ndarray) -> np.ndarray:
        """Map contiguous train IDs [0..19] back to sparse RELLIS-3D raw IDs {0,1,3,...,34}."""
        arr = np.asarray(mask, dtype=np.int64)
        out = np.zeros_like(arr)
        valid = (arr >= 0) & (arr < self._id_to_raw_lut.size)
        out[valid] = self._id_to_raw_lut[arr[valid]]
        return out

    def to_traversability(self, mask: np.ndarray, *, is_raw: bool = False) -> np.ndarray:
        """Collapse 20-class semantic mask into 5 traversability super-classes."""
        arr = self.raw_to_contiguous(mask) if is_raw else np.asarray(mask, dtype=np.int64)
        out = np.full_like(arr, self.ignore_index)
        valid = (arr >= 0) & (arr < self._trav_lut.size)
        out[valid] = self._trav_lut[arr[valid]]
        return out

    def colorize(self, mask: np.ndarray, *, is_raw: bool = False) -> np.ndarray:
        """Convert an integer label array (any shape) into a uint8 RGB array with shape ``(*shape, 3)``."""
        arr = self.raw_to_contiguous(mask) if is_raw else np.asarray(mask, dtype=np.int64)
        clipped = np.where((arr >= 0) & (arr < self._palette.shape[0]), arr, 0)
        return self._palette[clipped]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ontology_name": self.name,
            "num_classes": self.num_classes,
            "ignore_index": self.ignore_index,
            "traversability_groups": self.traversability_groups,
            "classes": [
                {
                    "id": c.id,
                    "raw_id": c.raw_id,
                    "name": c.name,
                    "color": list(c.color),
                    "traversability": c.traversability,
                }
                for c in self.classes
            ],
        }
