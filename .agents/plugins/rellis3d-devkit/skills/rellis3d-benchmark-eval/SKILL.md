---
name: rellis3d-benchmark-eval
description: Run and validate official RELLIS-3D benchmark evaluations (2D semantic segmentation, 3D LiDAR segmentation, dense depth, and odometry) with `rellis3d-devkit eval`.
---

# RELLIS-3D Benchmark Evaluation Skill

Always run official evaluations through `rellis3d-devkit eval`, with `--split-manifest` for segmentation and depth (and `--points-dir` for 3D LiDAR segmentation), so sparse raw ID remapping, missing-return ghost-label masking, strict coverage checks, range-binned depth metrics, and JSON report schemas are enforced uniformly.

## Commands
- **2D semantic segmentation**: `rellis3d-devkit eval seg-2d --pred-dir ./preds --gt-dir ./gt --split-manifest ./test.lst --raw-gt --contiguous-pred -o seg2d_report.json`
- **3D LiDAR semantic segmentation (zero-return filtered)**: `rellis3d-devkit eval seg-3d --pred-dir ./preds --gt-dir ./gt --points-dir ./Rellis-3D --split-manifest ./pt_test.lst -o seg3d_report.json`
- **3D LiDAR semantic segmentation (legacy label-only comparison)**: `rellis3d-devkit eval seg-3d --pred-dir ./preds --gt-dir ./gt --split-manifest ./pt_test.lst --legacy-unfiltered -o seg3d_legacy_report.json` (comparison only, not submittable; validate with `--allow-partial`)
- **Basler RGB-D depth estimation (`pylon_camera_node_depth/`)**: `rellis3d-devkit eval depth --pred-dir ./preds --gt-dir ./gt --split-manifest ./test.lst -o depth_report.json`
- **Odometry / SLAM**: `rellis3d-devkit export tum-traj 00000 -o 00000_gt.txt`, then `rellis3d-devkit eval odom --pred est_tum.txt --gt 00000_gt.txt --align se3 -o odom_report.json` (the export needs `poses.txt` plus real timestamps from the full `images_full` RGB package or a `times.txt`, and `--root` if the dataset is not in the default location; the `odometry` download preset alone has no timestamps)
- **Validate report**: `rellis3d-devkit eval validate seg2d_report.json`
