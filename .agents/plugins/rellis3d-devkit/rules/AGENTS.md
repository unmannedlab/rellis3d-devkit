# RELLIS-3D Dataset — Agent Guide (`AGENTS.md`)

Use `rellis3d_devkit` / `rellis3d-devkit` instead of writing ad-hoc SemanticKITTI, ROS 1 bag, calibration, or 16-bit depth parsers.

## Non-Negotiable Dataset Invariants
1. **Use the confirmed `2026-12-22` calibration bundle**: Always resolve extrinsics and intrinsics via `Calibration.load()` (bundled from the verified `2026-12-22` multi-sensor recovery).
   - **Never invert `vel2os1.yaml`**: `vel2os1.yaml` already stores `T_os1_vel` (`t_z = -0.223 m` in confirmed bundle / `-0.092 m` in legacy file). Older code in `utils/lidar2img.ipynb` mistakenly inverted it.
   - **Basler distortion**: `camera_info.txt` omits distortion; always use full `pylon_camera_info.yaml` (`plumb_bob` 5-param distortion) bundled in `Calibration.load().basler`.
   - **VN-300 IMU yaw shift**: VectorNav VN-300 yaw shifted by ~3.2° between recording day 1 (`2020-02-13`: `00000`, `00001`, `00003`) and day 2 (`2020-02-15`: `00002`, `00004`). Use `Calibration.for_sequence(seq)` when accessing IMU extrinsics.
2. **Hardware timestamp synchronization (`header.stamp` vs bag write time)**:
   - In RELLIS-3D merged ROS 1 bags, ROS transport latency adds `+25 ms` (Basler), `+114 ms` (Nerian), and `+120 ms` (Ouster) to bag record write timestamps. Always synchronize using `std_msgs/Header.stamp` (handled automatically by `RellisBagReader`).
3. **20-class sparse raw IDs vs contiguous train IDs**:
   - Raw 2D PNG masks (`pylon_camera_node_label_id`) and 3D `.label` files (`uint32 & 0xFFFF`) use **sparse raw IDs** `{0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 17, 18, 19, 23, 27, 31, 33, 34}`. Always remap via `Ontology.load().raw_to_contiguous()` (contiguous `0..19`, ignore `0 = void`).
4. **Stereo Depth & Dense RGB-D (`2026-12-22` release)**:
   - All depth PNGs (`pylon_camera_node_depth/`, `depth_fused_os1_stereo/`, `stereo_depth_pure/`) are **lossless 16-bit unsigned millimeter PNGs** (`depth_m = uint16 / 1000.0`, `0 = invalid`, valid range `0.5 m`–`65.5 m`).
   - `stereo_depth_pure/` applies static rig-level affine disparity calibration (`d' = 0.931326 * d + 2.5584 px`, **zero per-frame LiDAR leakage**).
5. **Known dataset quirks & audit diagnostics**:
   - **Duplicate label stem in `00000`**: Official `Rellis_3D_pylon_camera_node_label_id.zip` contains 6,235 files because `00000` includes both `frame001493-1581624802_049.png` and a stray `.jpg` with the same stem. There are **6,234 unique 2D-annotated frames** (and 5,957 frames in the official `train/val/test.lst` split).
   - **LiDAR scan timing vs camera/pose timing (`00003` audit)**: Each Ouster OS1-64 scan spans ~100 ms with its header at column 0 (~33 ms after the paired Basler camera header; forward-facing points occur ~84 ms after the camera header). Published `poses.txt` rows align best with camera headers (`0` row offset), whereas LiDAR mapping/scan-to-scan checks can test separate scan motion compensation via `deskew_os1_scan(..., midpoint_row_offset=0.75)` while keeping camera pose indices fixed.
   - **Rear co-moving sensor-relative cluster**: On the Warthog rig, Ouster `+X` points rearward. In `00003`, returns in `x > 2.25 m, |y| < 1.2 m, |z| < 0.65 m` contain a co-moving cluster labeled `void` (<3 m) and `person`/`void` (3–3.5 m). Preserve all measured returns in clearance scoring and use `rear_comoving_cluster_mask()` to report sensor-relative clusters separately rather than inferring pedestrian error rates.
   - **2D/3D label projection**: Do not adopt ad-hoc image pixel shifts in calibration from semantic projection shifts without independent rigid-edge verification.

## Key CLI Commands
- Inspect sequences, packages & caveats: `rellis3d-devkit info --json`
- Scan local data root: `rellis3d-devkit agent inspect-local`
- Download task data: `rellis3d-devkit download --task <rgb-seg|rgbd-seg|lidar-seg|vel-seg|stereo-depth|calibrations|example>`
- Evaluate: `rellis3d-devkit eval {seg-2d|seg-3d|depth|odom|validate}`
- Export / visualize / audit: `rellis3d-devkit export {tum-traj|kitti|rgbd-ply|mcap}` | `rellis3d-devkit viz <seq>` | `rellis3d-devkit audit`
- MCP server: `rellis3d-devkit agent mcp`
