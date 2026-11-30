# HB Forest Inventory

Autonomous forest inventory with a simulated quadruped, built on MAB Robotics' open
[Honey Badger models](https://github.com/mabrobotics/robot_models). The pipeline follows the
Oxford/ETH legged forest-inventory system ([arXiv 2404.14157](https://arxiv.org/abs/2404.14157),
[arXiv 2506.20315](https://arxiv.org/abs/2506.20315)):

procedural forest with exact ground truth → simulated LiDAR + IMU → LiDAR-inertial odometry →
map → stem detection → DBH at 1.3 m → error against ground truth.

## Status

| Milestone | State |
|---|---|
| M0 Isaac Sim + HB40 + LiDAR/IMU over ROS 2 | todo |
| M1 Procedural forest generator (`forestgen`) | ground truth done; USD export todo |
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
- `eval/`: scoring against ground truth. Hungarian matching with a 0.5 m / ½·DBH gate; precision,
  recall, F1, DBH RMSE / bias, position RMSE, recall by DBH class.

## Ground-truth conventions

- DBH is measured 1.3 m above the stem base. For elliptical stems, DBH = a + b (mean diameter).
- Stems are scored at their breast-height centre (`x_bh`, `y_bh`), which differs from the base for leaning stems.

## Early numbers: scan proxy, world frame (no odometry)

These are upper bounds that check the code is correct. They are not performance claims.

| point noise | density /ha | P | R | DBH RMSE | DBH bias |
|---|---|---|---|---|---|
| 1 cm | 300 | 1.000 | 1.000 | 0.38 cm | +0.17 cm |
| 1 cm | 600 | 0.998 | 1.000 | 0.44 cm | +0.18 cm |
| 3 cm | 600 | 0.991 | 0.709 | 2.13 cm | +1.08 cm |

Clean geometry and perfect poses make the first two rows look excellent. The numbers that count
come from M2 (real LIO drift) and M4 (real scans).
