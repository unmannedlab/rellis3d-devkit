# RELLIS-3D Dataset — Agent Guide (`AGENTS.md`)

Use `rellis3d_devkit` / `rellis3d-devkit` instead of writing ad-hoc SemanticKITTI, ROS 1 bag, calibration, or 16-bit depth parsers.

## Non-Negotiable Dataset Invariants
1. **Use the confirmed `2026-12-22` calibration bundle**: Always resolve extrinsics and intrinsics via `Calibration.load()` (bundled from the verified `2026-12-22` multi-sensor recovery).
   - **Never invert `vel2os1.yaml`**: `vel2os1.yaml` already stores `T_os1_vel` (`t_z = -0.223 m` in confirmed bundle / `-0.092 m` in legacy file). Older code in `utils/lidar2img.ipynb` mistakenly inverted it.
   - **Basler distortion**: `camera_info.txt` omits distortion; always use full `pylon_camera_info.yaml` (`plumb_bob` 5-param distortion) bundled in `Calibration.load().basler`.
   - **VN-300 IMU mounting is the same on both days**: earlier versions applied a ~3.2° yaw shift to the `2020-02-13` sequences (`00000`, `00001`, `00003`). Per-sequence gyro alignment shows no such shift (agreement within 0.15°), so it is no longer applied; `vn300_day_yaw_shift_deg` remains in `calib_20261222.yaml` only because that file's SHA-256 is pinned.
2. **Hardware timestamp synchronization (`header.stamp` vs bag write time)**:
   - In RELLIS-3D merged ROS 1 bags, ROS transport latency adds `~35 ms` (Basler), `~121–123 ms` (Nerian), and `~123–127 ms` (Ouster) to bag record write timestamps. Always synchronize using `std_msgs/Header.stamp` (handled automatically by `RellisBagReader`).
   - **The two LiDARs stamp opposite ends of the ~100 ms sweep**: Ouster `header.stamp` is the first column, Velodyne `header.stamp` is the last packet. Equal stamps are sweeps ~100 ms apart (~13 cm at driving speed). `RellisBagReader.iter_synchronized` matches LiDARs by mid-sweep (`LIDAR_STAMP_TO_MID_S`); pass `stamp_to_mid_s={}` for raw stamps.
3. **20-class sparse raw IDs vs contiguous train IDs**:
   - Raw 2D PNG masks (`pylon_camera_node_label_id`) and 3D `.label` files (`uint32 & 0xFFFF`) use **sparse raw IDs** `{0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 17, 18, 19, 23, 27, 31, 33, 34}`. Always remap via `Ontology.load().raw_to_contiguous()` (contiguous `0..19`, ignore `0 = void`).
4. **Stereo Depth & Dense RGB-D (`2026-12-22` release)**:
   - All depth PNGs (`pylon_camera_node_depth/`, `depth_fused_os1_stereo/`, `stereo_depth_pure/`) are **lossless 16-bit unsigned millimeter PNGs** (`depth_m = uint16 / 1000.0`, `0 = invalid`, valid range `0.5 m`–`65.5 m`).
   - `stereo_depth_pure/` applies static rig-level affine disparity calibration (`d' = 0.931326 * d + 2.5584 px`, **zero per-frame LiDAR leakage**).
5. **Verified all-sequence (`00000`–`00004`) data audit quirks & diagnostics**:
   - **Duplicate label stem in `00000`**: Official `Rellis_3D_pylon_camera_node_label_id.zip` contains 6,235 files because `00000` includes both `frame001493-1581624802_049.png` and a stray `.jpg` with the same stem. There are **6,234 unique 2D-annotated frames** (and 5,957 frames in the official `train/val/test.lst` split).
   - **4 startup Ouster scans with ghost `(0, 0, 0)` nonzero 3D labels**: Exactly 4 startup frames (`00000/000000` in `pt_test.lst`; `00002/000000`, `00002/000001`, `00003/000000` in `pt_train.lst`) assign nonzero labels (`112,667` `person`, `60,052` `grass`, `29,772` `bush`; **202,491** points total) to missing `(0, 0, 0)` returns; all other 13,552 Ouster scans have `0` conflicts. Pass `--points-dir` to `rellis3d-devkit eval seg-3d` (and keep `filter_zero_return_labels=True` in `Rellis3DLidarSegDataset`) to mask missing returns to `void`.
   - **Dataset-wide LiDAR timing & `(2048, 64)` `col_major` layout**: SemanticKITTI `.bin` Ouster OS1-64 clouds store 131,072 points in **azimuth-major `(2048, 64)`** order (`col 0` near `+X` rear, `col 1024` near `-X` forward; `99.94–99.95 ms` sweep). On a 0.25-row grid, Basler camera epipolar geometry minimizes at `0.00` to `-0.25` row, while LiDAR scan-to-scan alignment optimizes around `+0.50–0.75` row (`4/5` select `+0.75`, `00001` selects `+0.50`; holdout `+0.75` `col_major` deskewing improves `224/250` pairs vs rigid `0.00` and `180/250` vs rigid `+0.75`; inferred `forward_LiDAR − Ouster_IMU_lag` spans `65.1–72.9 ms` across `00000`–`00004`). Keep camera pose indices fixed; use `deskew_os1_scan(..., midpoint_row_offset=0.75, layout="col_major")` for LiDAR-to-LiDAR mapping/alignment experiments (note: deskewing into camera frame lowers 2D–3D semantic agreement by `1.29` pp in `00001`).
   - **Dataset-wide near-field rear cluster**: On the Warthog rig, Ouster `+X` points rearward. Across all 5 sequences (`00000`–`00004`), returns in `2.25 < x < 4.0 m, |y| < 1.2 m, |z| < 0.65 m` transition sharply at `3.00 m` from `100% void` (`2.25–3.00 m`) to `93.2%–99.8% person` (`3.00–3.50 m`). Preserve all measured returns in clearance scoring and use `rear_comoving_cluster_mask()` (bounded default `x_max=4.0`) to report rear near-field clusters separately.
   - **2D/3D label projection**: Across all 5 sequences, sampling slightly lower (`dv = +8` to `+24 px`) increases common-support mean per-image 2D–3D agreement by `0.53–1.61` percentage points in-sample (though first-half selection degrades holdout in `00004`), and front-projected 3D `person` labels match 2D RGB masks only `0–30%`. Do not adopt ad-hoc image pixel shifts in calibration without independent rigid-edge verification.

## Key CLI Commands
- Inspect sequences, packages & caveats: `rellis3d-devkit info --json`
- Scan local data root: `rellis3d-devkit agent inspect-local`
- Download task data: `rellis3d-devkit download --task <rgb-seg|rgbd-seg|lidar-seg|vel-seg|stereo-depth|calibrations|example>`
- Evaluate: `rellis3d-devkit eval {seg-2d|seg-3d|depth|odom|validate}` (pass `--split-manifest` for official evaluation and `--points-dir` for `seg-3d`)
- Export / visualize / audit: `rellis3d-devkit export {tum-traj|kitti|rgbd-ply|mcap}` | `rellis3d-devkit viz <seq>` | `rellis3d-devkit audit`
- MCP server: `rellis3d-devkit agent mcp`
