"""RELLIS-3D Devkit (`rellis3d-devkit`): SDK, benchmarks, exporters, Rerun viz, and AI agent tools."""

from rellis3d_devkit.audit import render_audit_markdown, run_dataset_audit
from rellis3d_devkit.calibration import Calibration, CameraIntrinsics, StereoCalibration
from rellis3d_devkit.config import DataPaths
from rellis3d_devkit.download import (
    TASK_PRESETS,
    download_bags,
    download_packages,
    download_task,
)
from rellis3d_devkit.geometry import deskew_os1_scan, rear_comoving_cluster_mask
from rellis3d_devkit.io import (
    RellisBagReader,
    RellisFrame,
    RellisSequence,
    Trajectory,
    depth_to_uint16_mm,
    load_depth_png16,
    load_kitti_bin,
    load_semantickitti_label,
    save_depth_png16,
    uint16_mm_to_depth,
)
from rellis3d_devkit.ontology import Ontology, SemanticClass
from rellis3d_devkit.registry import (
    PackageMeta,
    SequenceMeta,
    get_package,
    get_sequence,
    list_packages,
    list_sequences,
    load_benchmark_tracks,
)

__version__ = "0.1.0"

__all__ = [
    "TASK_PRESETS",
    "Calibration",
    "CameraIntrinsics",
    "DataPaths",
    "Ontology",
    "PackageMeta",
    "RellisBagReader",
    "RellisFrame",
    "RellisSequence",
    "SemanticClass",
    "SequenceMeta",
    "StereoCalibration",
    "Trajectory",
    "__version__",
    "depth_to_uint16_mm",
    "deskew_os1_scan",
    "download_bags",
    "download_packages",
    "download_task",
    "get_package",
    "get_sequence",
    "list_packages",
    "list_sequences",
    "load_benchmark_tracks",
    "load_depth_png16",
    "load_kitti_bin",
    "load_semantickitti_label",
    "rear_comoving_cluster_mask",
    "render_audit_markdown",
    "run_dataset_audit",
    "save_depth_png16",
    "uint16_mm_to_depth",
]
