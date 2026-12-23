---
name: rellis3d-dataset-usage
description: Guide for downloading, loading, calibrating, and avoiding common pitfalls in the RELLIS-3D Multimodal Off-Road Dataset using `rellis3d-devkit`.
---

# RELLIS-3D Dataset Usage Skill

Use `rellis3d_devkit` (`rellis3d-devkit` CLI) whenever loading RELLIS-3D point clouds, Basler RGB images, 2D/3D semantic labels, 16-bit millimeter depth maps, rectified Nerian stereo pairs, or ROS 1 bags.

## Core Commands
- Inspect sequences, calibration, and Hugging Face packages: `rellis3d-devkit info` / `rellis3d-devkit info 00000 --json`
- Download task presets: `rellis3d-devkit download --task <example|rgb-seg|rgbd-seg|lidar-seg|vel-seg|stereo-depth|odometry|calibrations>`
- Audit local installation: `rellis3d-devkit audit --root ~/rellis3d_dataset`

## Non-Negotiable Pitfalls to Avoid
1. **Use the confirmed `2026-12-22` calibration**: `Calibration.for_sequence(seq)` bundles all recovered SE(3) transforms, full Basler `plumb_bob` distortion, Nerian stereo matrices, static stereo affine (`a=0.931326, b=+2.5584 px`), and the day-1 vs day-2 VN-300 3.2° yaw shift. Never invert `vel2os1.yaml` (it already stores `T_os1_vel`).
2. **Remap sparse raw IDs**: Official 2D PNG labels and 3D `.label` files use sparse raw IDs `{0, 1, 3, ..., 34}`. Always call `Ontology.load().raw_to_contiguous(mask)`.
3. **16-bit millimeter depth PNGs**: Load via `load_depth_png16(path)` (`depth_m = uint16 / 1000.0`, `0 = invalid`).
4. **ROS 1 bag synchronization**: Always synchronize using `std_msgs/Header.stamp` (`RellisBagReader` / `peek_header_stamp`), never bag record write timestamps (~90 ms skew between Basler, Nerian, and Ouster).
5. **Duplicate stem in `00000` labels**: `RellisSequence` automatically deduplicates `frame001493-1581624802_049` (`.png` + stray `.jpg`), giving 6,234 unique 2D-annotated frames.
6. **Ouster scan motion vs camera poses (`00003` audit)**: Published `poses.txt` aligns best with Basler camera headers, while Ouster column-0 headers sit ~33 ms later over a ~100 ms sweep (~84 ms to forward points). Retain original camera pose indices; use `deskew_os1_scan()` to evaluate LiDAR motion compensation separately.
7. **Rear co-moving cluster**: Ouster `+X` points rearward; preserve all returns in clearance scoring and use `rear_comoving_cluster_mask()` (`x > 2.25 m, |y| < 1.2 m, |z| < 0.65 m`) to report sensor-relative clusters and ambiguous `void`/`person` returns separately.
