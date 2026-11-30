# HB Forest Inventory

Autonomous forest inventory with a simulated quadruped, built on MAB Robotics' open
[Honey Badger models](https://github.com/mabrobotics/robot_models). The pipeline follows the
Oxford/ETH legged forest-inventory system ([arXiv 2404.14157](https://arxiv.org/abs/2404.14157),
[arXiv 2506.20315](https://arxiv.org/abs/2506.20315)):

procedural forest with exact ground truth → simulated LiDAR + IMU → LiDAR-inertial odometry →
map → stem detection → DBH at 1.3 m → error against ground truth.

## Status

| Milestone | State |
| --- | --- |
| M0 Isaac Sim + HB50 + LiDAR/IMU over ROS 2 | done (see M0 numbers below) |
| M1 Procedural forest generator (`forestgen`) | ground truth done; first Isaac scene builder done (cylinder stems); taper/buttress, roots, foliage todo |
| M2 Kinematic carrier + KISS-ICP / FAST-LIO2 | todo |
| M3 Inventory library (`forest_inventory`) + evaluation | done on the scan proxy |
| M4 Validation on real scans (DigiForests, FOR-instance, own D435 plot) | todo |
| M5 RL locomotion (Isaac Lab) + MuJoCo sim2sim | todo |
| M6 Coverage planning, polish | todo |

## Quick start

```bash
pip install -e '.[dev]'
make test        # unit + end-to-end tests
make synthetic   # 3 seeds x 2 densities on the geometric scan proxy
make world SEED=1 DENSITY=500   # one world: trees.csv, scene.json, cloud.npy
```

## Layout

- `forestgen/`: seeded forest plots: terrain, stems (DBH, lean, ellipticity, taper, buttress), logs, shrubs.
  Writes `trees.csv` (ground truth) and `scene.json`. `synthetic_scan.py` is a geometric scan proxy
  for developing the inventory before the simulator is running. It is **not** a LiDAR model.
- `forest_inventory/`: ROS-free inventory. Grid-minimum DTM → 1.2–1.4 m slice → DBSCAN → RANSAC +
  geometric circle fit with quality gates (RMSE, inlier ratio, arc coverage). Runs the same way on
  simulated maps and real datasets.
- `hb_sim/`: Isaac Sim / Isaac Lab side (runs in the Isaac conda env). `build_hb50_usd.sh` converts
  MAB's HB50 URDF to USD; `hb50_cfg.py` is the articulation config ported to Isaac Lab 2.3 with a
  kinematically solved stand pose; `forest_scene.py` builds a forestgen plot into the stage;
  `scripts/stand_test.py` checks that the robot stands; `scripts/sensors_ros.py` runs HB50 with a
  Hesai XT32 RTX LiDAR and an IMU and publishes them to ROS 2.
- `eval/`: scoring against ground truth. Hungarian matching with a 0.5 m / ½·DBH gate; precision,
  recall, F1, DBH RMSE / bias, position RMSE, recall by DBH class.

## Simulation with ROS 2

Isaac runs in its own Python 3.11 env and ships its own ROS 2 Humble libraries, so it uses two terminals:

```bash
# Isaac terminal (ROS 2 NOT sourced)
isaac                                   # activates env_isaaclab and strips ROS variables
cd ~/personal_projects/honey_badger_project
make hb50-usd                           # once: HB50 URDF -> USD
make sensors DENSITY=200                # HB50 in a 50x50 m plot, viewer open, publishing

# ROS terminal (system Humble sourced as usual)
make rviz                               # point cloud, TF and ground-truth pose, on sim time
```

Topics: `/points` (PointCloud2, 10 Hz, fields x y z intensity time ring), `/imu` (100 Hz),
`/ground_truth/odom`, `/tf` (world -> body), `/tf_static` (body -> lidar), `/clock`.

## M0 numbers (RTX 3060 12 GB, Isaac Sim 5.1, physics/render step 10 ms)

| plot | stems | real-time factor (ROS on) | LiDAR rate (sim) | points / scan |
| --- | --- | --- | --- | --- |
| 200 /ha | 50 | 0.76 | 10.0 Hz | 22.6 k |
| 500 /ha | 125 | 0.76 | 10.0 Hz | 26.1 k |
| 800 /ha | 200 | 0.76 | 10.0 Hz | 29.4 k |

Without ROS publishing the 50-stem plot runs at 0.86x; with a 5 ms step at 0.44x. Speed is bound by
rendering the LiDAR every step, not by stem count. Two Isaac Sim 5.1 issues are worked around in
`sensors_ros.py`: the LiDAR scan buffer returns timestamps for only half of the points (per-point time
is reconstructed from azimuth, < 30 us error), and the RTX LiDAR clock advances only on rendered frames
(so the sensor is rendered on every physics step).

## Ground-truth conventions

- DBH is measured 1.3 m above the stem base. For elliptical stems, DBH = a + b (mean diameter).
- Stems are scored at their breast-height centre (`x_bh`, `y_bh`), which differs from the base for leaning stems.

## Early numbers: scan proxy, world frame (no odometry)

These are upper bounds that check the code is correct. They are not performance claims.

| point noise | density /ha | P | R | DBH RMSE | DBH bias |
| --- | --- | --- | --- | --- | --- |
| 1 cm | 300 | 1.000 | 1.000 | 0.38 cm | +0.17 cm |
| 1 cm | 600 | 0.998 | 1.000 | 0.44 cm | +0.18 cm |
| 3 cm | 600 | 0.991 | 0.709 | 2.13 cm | +1.08 cm |

Clean geometry and perfect poses make the first two rows look excellent. The numbers that count
come from M2 (real LIO drift) and M4 (real scans).
