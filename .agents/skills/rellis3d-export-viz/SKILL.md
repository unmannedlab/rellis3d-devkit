---
name: rellis3d-export-viz
description: Export RELLIS-3D sequences to KITTI, TUM trajectories, colored RGB-D `.ply` point clouds, Foxglove `.mcap`, or launch synchronized Rerun 3D visualization.
---

# RELLIS-3D Export & Visualization Skill

## Export Commands
- **TUM trajectory from `poses.txt`**: `rellis3d-devkit export tum-traj 00000 -o 00000_gt.txt`
- **KITTI layout (`calib.txt` is the calibration of the depth release on disk with `--depth`, 2026-12-24c with `--no-depth`)**: `rellis3d-devkit export kitti 00000 -o ./kitti_00000 --images --depth`
- **Dense colored RGB-D / Semantic 3D `.ply`**: `rellis3d-devkit export rgbd-ply 00000 364 --color semantic -o frame364.ply`
- **Foxglove MCAP**: `rellis3d-devkit export mcap 00000 -o 00000.mcap`

## Interactive 3D Viewer (Rerun)
- Live viewer: `rellis3d-devkit viz 00000 --stride 2 --max-frames 100`
- Headless `.rrd` recording: `rellis3d-devkit viz 00000 --save-rrd 00000.rrd`
