"""Official RELLIS-3D benchmark evaluation suite."""

from rellis3d_devkit.eval.depth import evaluate_depth_arrays, evaluate_depth_dirs
from rellis3d_devkit.eval.lidar_seg import evaluate_lidar_segmentation_dirs
from rellis3d_devkit.eval.odometry import evaluate_odometry
from rellis3d_devkit.eval.segmentation import ConfusionMatrix, evaluate_segmentation_dirs
from rellis3d_devkit.eval.submission import build_benchmark_report, validate_report, write_report

__all__ = [
    "ConfusionMatrix",
    "build_benchmark_report",
    "evaluate_depth_arrays",
    "evaluate_depth_dirs",
    "evaluate_lidar_segmentation_dirs",
    "evaluate_odometry",
    "evaluate_segmentation_dirs",
    "validate_report",
    "write_report",
]
