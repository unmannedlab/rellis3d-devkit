---
name: rellis3d-benchmark-eval
description: Run and validate official RELLIS-3D benchmark evaluations (2D semantic segmentation, 3D LiDAR segmentation, dense depth, and odometry) with `rellis3d-devkit eval`.
---

# RELLIS-3D Benchmark Evaluation Skill

Always run official evaluations through `rellis3d-devkit eval` so sparse raw ID remapping, strict coverage checks, range-binned depth metrics, and JSON report schemas are enforced uniformly.

## Commands
- **2D semantic segmentation**: `rellis3d-devkit eval seg-2d --pred-dir ./preds --gt-dir ./gt --raw-gt --contiguous-pred -o seg2d_report.json`
- **3D LiDAR semantic segmentation**: `rellis3d-devkit eval seg-3d --pred-dir ./preds --gt-dir ./gt -o seg3d_report.json`
- **Stereo / RGB-D depth estimation**: `rellis3d-devkit eval depth --pred-dir ./preds --gt-dir ./gt -o depth_report.json`
- **Odometry / SLAM**: `rellis3d-devkit eval odom --pred est_tum.txt --gt poses.txt --gt-kitti --align se3 -o odom_report.json`
- **Validate report**: `rellis3d-devkit eval validate seg2d_report.json`
