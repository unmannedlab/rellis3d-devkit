# RELLIS-3D Devkit (`rellis3d-devkit`)

Pure-Python SDK, official benchmark evaluation suite (2D, 3D LiDAR, Stereo/RGB-D Depth, Odometry), format exporters, Rerun 3D visualizer, dataset auditor, and AI agent tools (Skills + Antigravity Plugin + MCP Server) for the **RELLIS-3D Multimodal Off-Road Dataset**.

- **Website**: https://unmannedlab.org/research/RELLIS-3D
- **Dataset Repository**: https://github.com/unmannedlab/RELLIS-3D
- **Paper**: *RELLIS-3D Dataset: Data, Benchmarks and Analysis*, 2021 IEEE ICRA ([arXiv:2011.12954](https://arxiv.org/abs/2011.12954))
- **Hugging Face Bucket**: `hf://buckets/maskjp/RELLIS3D`

## Installation

```bash
# Core SDK (HF downloader, 2026-12-24c calibration, 20-class ontology, 16-bit depth I/O, eval & audit CLI)
pip install git+https://github.com/unmannedlab/rellis3d-devkit.git

# Recommended extras
pip install "rellis3d-devkit[bag] @ git+https://github.com/unmannedlab/rellis3d-devkit.git"   # LZ4 ROS 1 bag reading (no ROS needed)
pip install "rellis3d-devkit[torch] @ git+https://github.com/unmannedlab/rellis3d-devkit.git" # PyTorch 2D/RGB-D/3D/Stereo Dataset adapters
pip install "rellis3d-devkit[viz] @ git+https://github.com/unmannedlab/rellis3d-devkit.git"   # Rerun 3D multimodal viewer
pip install "rellis3d-devkit[mcap] @ git+https://github.com/unmannedlab/rellis3d-devkit.git"  # Foxglove MCAP export
pip install "rellis3d-devkit[mcp] @ git+https://github.com/unmannedlab/rellis3d-devkit.git"   # Model Context Protocol (MCP) server
pip install "rellis3d-devkit[all] @ git+https://github.com/unmannedlab/rellis3d-devkit.git"   # Everything
```

## Quickstart CLI

```bash
# 1. Inspect sequences (00000-00004), 2026-12-24c calibration, and Hugging Face packages
rellis3d-devkit info
rellis3d-devkit info 00000

# 2. Download task presets (examples, RGB/RGB-D seg, Ouster/Velodyne 3D seg, Stereo Depth)
rellis3d-devkit download --task example --out ~/rellis3d_dataset
rellis3d-devkit download --task rgbd-seg --out ~/rellis3d_dataset
rellis3d-devkit download --task lidar-seg --out ~/rellis3d_dataset   # also provides the 2026-12-24b scan poses
rellis3d-devkit download --task stereo-depth --out ~/rellis3d_dataset
rellis3d-devkit download --bag-seq 00000 --bag-kind merged --out ~/rellis3d_dataset

# 3. Export TUM trajectories, KITTI layout, dense RGB-D/semantic PLY clouds, or MCAP
#    tum-traj needs poses.txt and times.txt; both come with lidar-seg, vel-seg and odometry (poses 2026-12-24b)
rellis3d-devkit export tum-traj 00000 -o 00000_gt.txt
rellis3d-devkit export kitti 00000 -o ./kitti_00000 --images --no-depth   # with --depth: the calibration of the depth release on disk
rellis3d-devkit export rgbd-ply 00000 364 --color semantic -o frame364_sem.ply
rellis3d-devkit export mcap 00000 -o 00000.mcap

# 4. Run official benchmarks & validate submission reports
#    Predictions mirror the ground-truth layout for exactly the frames in the split, e.g.
#    preds_2d/00000/pylon_camera_node_label_id/<frame>.png. `eval validate` only accepts reports made
#    with an official --split-manifest. To score a subset without one, add --partial.
DATA=~/rellis3d_dataset
rellis3d-devkit eval seg-2d --pred-dir ./preds_2d --gt-dir $DATA/Rellis-3D --split-manifest $DATA/test.lst -o seg2d_report.json
rellis3d-devkit eval seg-3d --pred-dir ./preds_3d --gt-dir $DATA/Rellis-3D --points-dir $DATA/Rellis-3D --split-manifest $DATA/pt_test.lst -o seg3d_report.json
rellis3d-devkit eval depth --pred-dir ./preds_depth --gt-dir $DATA/Rellis-3D --split-manifest $DATA/test.lst -o depth_report.json
#    Odometry: use the timestamped TUM ground truth exported in step 3
rellis3d-devkit eval odom --pred est_tum.txt --gt 00000_gt.txt --align se3 -o odom_report.json
rellis3d-devkit eval validate seg2d_report.json

# 5. Audit local installation or launch interactive 3D Rerun viewer
rellis3d-devkit audit --root ~/rellis3d_dataset
rellis3d-devkit viz 00000 --stride 2 --max-frames 100
```

## Python SDK

```python
from rellis3d_devkit import Calibration, Ontology, RellisSequence

calib = Calibration.for_sequence("00000")  # 2026-12-24c; the Basler transform differs between sequences
T_pylon_os1 = calib.get_transform("pylon_camera", "os1_lidar")
ont = Ontology.load()

seq = RellisSequence("00000", root="~/rellis3d_dataset")
depth_calib = seq.released_depth_calib  # the calibration the depth maps on disk were rendered with
for frame in seq.iter_frames(require=("rgb", "label_2d", "depth_basler"), stride=5):
    train_mask = ont.raw_to_contiguous(frame.label_2d)  # sparse {0,1,3..34} -> [0..19]
    pts_os1, u, v = depth_calib.backproject_basler_depth(frame.depth_basler, target_frame="os1_lidar")
```

## AI Agent, Skill & MCP Support

`rellis3d-devkit` ships native support for AI coding agents (Antigravity, Claude Code, Codex, Cursor, Gemini CLI):

1. **Install bundled skills & Antigravity plugin into any workspace**:
   ```bash
   rellis3d-devkit agent install-skills --target workspace  # installs .agents/skills/* + .agents/plugins/rellis3d-devkit
   rellis3d-devkit agent install-skills --target claude     # installs .claude/skills/*
   rellis3d-devkit agent install-skills --target codex      # installs .codex/skills/*
   rellis3d-devkit agent install-skills --target global     # installs into ~/.gemini/config/
   ```
2. **Connect the MCP server** (`pip install "rellis3d-devkit[mcp]"`):
   ```bash
   rellis3d-devkit agent mcp-config  # prints mcp_config.json block
   rellis3d-devkit agent mcp         # runs stdio MCP server
   ```
   Exposed MCP tools: `rellis3d_list_sequences`, `rellis3d_get_sequence_info`, `rellis3d_get_calibration`, `rellis3d_get_ontology`, `rellis3d_list_packages`, `rellis3d_list_benchmark_tracks`, `rellis3d_inspect_local_dataset`, `rellis3d_evaluate_seg_2d`, `rellis3d_evaluate_seg_3d`, `rellis3d_evaluate_depth`, `rellis3d_evaluate_odometry`, and `rellis3d_validate_report`.

## License

- **Devkit code (`rellis3d-devkit`)**: [Apache License 2.0](LICENSE).
- **RELLIS-3D Dataset files**: [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode) (see [NOTICE](NOTICE)).

## Citation

```bibtex
@inproceedings{jiang2021rellis3d,
  title={RELLIS-3D Dataset: Data, Benchmarks and Analysis},
  author={Jiang, Peng and Osteen, Philip and Wigness, Maggie and Saripalli, Srikanth},
  booktitle={2021 IEEE International Conference on Robotics and Automation (ICRA)},
  pages={1110--1116},
  year={2021},
  doi={10.1109/ICRA48506.2021.9561251}
}
```
