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
1. **Use the bundled `2026-12-24c` calibration**: `Calibration.for_sequence(seq)` bundles all recovered SE(3) transforms, full Basler `plumb_bob` distortion, Nerian stereo matrices, and static stereo affine (`a=0.936685, b=+2.1051 px`). Always pass the sequence: the Basler transform differs between sequences, and `Calibration.load()` alone falls back to their mean (2.5–4.8 px off). The VN-300 mounting is the same on both recording days. Back-project depth maps with `RellisSequence(seq).released_depth_calib`, the calibration the maps on disk were rendered with (`2026-12-24c`, or `2026-12-22` for the earlier depth release). Never invert `vel2os1.yaml` (it already stores `T_os1_vel`).
2. **Remap sparse raw IDs & filter zero returns**: Official 2D PNG labels and 3D `.label` files use sparse raw IDs `{0, 1, 3, ..., 34}` (call `Ontology.load().raw_to_contiguous(mask)`). Also filter `(0, 0, 0)` missing Ouster returns (`--points-dir` in `eval seg-3d`, enabled by default in `Rellis3DLidarSegDataset`) so the 4 startup scans (`00000/000000`, `00002/000000–000001`, `00003/000000`) do not inject 202,491 ghost nonzero labels (`112,667` `person`).
3. **16-bit millimeter depth PNGs**: Load via `load_depth_png16(path)` (`depth_m = uint16 / 1000.0`, `0 = invalid`).
4. **ROS 1 bag synchronization**: Always synchronize using `std_msgs/Header.stamp` (`RellisBagReader` / `peek_header_stamp`), never bag record write timestamps (`~35 ms` Basler, `~121–123 ms` Nerian, `~123–127 ms` Ouster skew).
5. **Duplicate stem in `00000` labels**: `RellisSequence` automatically deduplicates `frame001493-1581624802_049` (`.png` + stray `.jpg`), giving 6,234 unique 2D-annotated frames.
6. **Dataset-wide Ouster scan motion & `(2048, 64)` `col_major` layout**: On a 0.25-row grid, Basler epipolar error minimizes at `0.0` to `-0.25` row, while LiDAR scan-to-scan alignment optimizes around `+0.50–0.75` row (`4/5` select `+0.75`, `00001` selects `+0.50`; forward points lag Ouster IMU pose time by ~`65–73 ms`). Retain original camera pose indices; use `deskew_os1_scan(..., midpoint_row_offset=0.75, layout="col_major")` for LiDAR-to-LiDAR alignment (note: projecting deskewed clouds to camera drops 2D–3D semantic agreement by `1.29` pp in `00001`, and common-support pixel-shift sweeps improve in-sample agreement by `0.53–1.61` pp but fail holdout in `00004`, so never adopt a uniform pixel shift).
7. **Dataset-wide near-field rear cluster**: Ouster `+X` points rearward; across all 5 sequences, preserve all returns in clearance scoring and use `rear_comoving_cluster_mask()` (default bounded `2.25 < x < 4.0 m, |y| < 1.2 m, |z| < 0.65 m`) to report the `void`/`person` rear cluster separately.
