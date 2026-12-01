# HB Forest Inventory

Forest inventory (stem positions and diameter at breast height, DBH) from a simulated legged robot: MAB
Robotics' [Honey Badger HB50](https://github.com/mabrobotics/robot_models) with a Hesai XT32 LiDAR in
Isaac Sim, inside procedurally generated forest plots whose every stem is known exactly. The pipeline
follows the Oxford/ETH legged forest-inventory system
([arXiv 2404.14157](https://arxiv.org/abs/2404.14157), [arXiv 2506.20315](https://arxiv.org/abs/2506.20315)):

procedural forest with exact ground truth → RTX LiDAR + IMU on a moving HB50 → LiDAR(-inertial) odometry
→ map → stem detection → DBH at 1.3 m → error against ground truth.

## Key findings

<!-- RESULTS:HEADLINE -->
- **The binding requirement for DBH from a walking robot is heading consistency, not trajectory error.**
  Adding controlled errors to perfect poses (same recorded scans, 73 stems): smooth position error up to
  5 cm RMS keeps recall at 0.93, but heading error of 0.1° RMS halves recall. Over a plot, a heading error
  moves points in proportion to their distance, differently for every lane.
- **FAST-LIO2 meets that budget on this data; KISS-ICP does not.** Over about 270 m lawnmower paths,
  FAST-LIO2 ends within 0.01–0.06° heading and a few cm (ATE 3–4 cm), and its maps give 0.95–0.97 stem
  recall at about 1.7 cm DBH RMSE. KISS-ICP (LiDAR only) reaches 0.3–0.6 m ATE, and its maps give no usable
  stems. With its default constant-velocity deskew it diverges on the gaited carrier.
- **On SLAM maps, stems seen from two passes appear as two slightly offset arcs.** The circle-fit inlier
  gate had to drop from 0.5 to 0.4 (tuned on seed 1 only, held out on the others) for recall to go from
  0.55 to 0.95 on FAST-LIO2 maps, with ground-truth maps unaffected.
- **10 ms of LiDAR-IMU timing error is enough to wreck a map in turns** (0.6 rad/s × 10 ms = 0.34°, which
  is 6 cm at 10 m).

![How accurate must odometry be for DBH?](docs/figures/pose_sensitivity.png)

## Status

| Milestone | State |
| --- | --- |
| M0 Isaac Sim + HB50 + LiDAR/IMU over ROS 2 | done |
| M1 Procedural forest generator (`forestgen`) + Isaac scene builder | done (no canopy, see limitations) |
| M2 Kinematic gaited carrier + FAST-LIO2 / KISS-ICP + evo | done: 3 seeds × 2 densities, plus a gait ablation |
| M3 Inventory on accumulated maps + pose-sensitivity study | done |
| M4 Validation on real scans (LAUT, CC BY 4.0) | dataset chosen, download pending (see `datasets/README.md`) |
| M5 RL locomotion (Isaac Lab) + MuJoCo sim2sim | flat policy trained and transferred to MuJoCo; forest-terrain policy in training |
| M6 Coverage planning, polish | todo |

## Results

<!-- RESULTS:TABLES -->
Full per-run tables: [`experiments/results/m2/summary.md`](experiments/results/m2/summary.md)
(regenerate with `make m2-summary`).

### Odometry (M2)

The body follows a lawnmower path planned around stems and logs (10 m lanes, about 270–300 m per plot,
0.6 m/s, turn rate ≤ 0.6 rad/s) with trot-like oscillation (±1.5° roll, ±1° pitch, 1.2 cm bounce at
1.8 Hz). The IMU (400 Hz, BMI088-class noise and bias drift) is derived from the same trajectory. Each run
is recorded once, and every method processes the same bag.

### Inventory on maps (M3)

All maps are built from the same recorded scans with the same per-point motion compensation; only the poses
differ (ground truth, FAST-LIO2, KISS-ICP). Estimated trajectories are tied to the world frame by the start
pose only. The DTM comes from the map itself. Stems within 8 m of the path are scored.

### Locomotion (M5)

- **Flat HB50 policy:** Isaac Lab, rsl_rl PPO, 300 iterations, about 10 min on an RTX 3060; episode length
  981/1000, falls in 5.5 % of episodes.
- **MuJoCo sim2sim** on MAB's MJCF, which models joint friction that the Isaac config lacks: no falls;
  forward, backward and diagonal velocity tracked within about 2 %; turning while walking tracked.
- **Turning in place fails**, in Isaac too. Isaac Lab's feet-air-time reward ignores pure yaw commands; the
  fix is in `hb_locomotion/rewards.py`.

## Quick start

```bash
make venv          # project venv: KISS-ICP, evo, rosbags (+ the packages here)
make test          # unit + end-to-end tests (30)
make synthetic     # inventory on the geometric scan proxy (no simulator)
```

Simulation and mapping (Isaac Sim 5.1 + Isaac Lab 2.3 in the `env_isaaclab` conda env, ROS 2 Humble):

```bash
make hb50-usd                     # once, in the Isaac env: HB50 URDF -> USD
make fast-lio                     # once: build FAST-LIO2 (pinned) in ~/hb_ws
make m2-run SEED=1 DENSITY=300    # carrier run -> bag -> FAST-LIO2 + KISS-ICP -> metrics -> maps (~35 min)
make m2-batch                     # 3 seeds x 2 densities + gait ablation
make m2-summary                   # tables in experiments/results/m2/summary.md
```

Interactive (two terminals: Isaac without ROS sourced, and a normal ROS terminal):

```bash
make sensors DENSITY=200          # Isaac terminal: HB50 in a forest, viewer open, publishing to ROS 2
make rviz                         # ROS terminal: point cloud, TF, ground-truth pose
```

## Simulator performance (RTX 3060 12 GB, Isaac Sim 5.1, 10 ms physics/render step)

| plot | stems | roots | triangles | real-time factor (ROS on) | points / scan |
| --- | --- | --- | --- | --- | --- |
| 300 /ha | 75 | 380 | 0.40 M | 0.70 | 21.5 k |
| 800 /ha | 200 | 1020 | 0.86 M | 0.69 | 29.1 k |

Two Isaac Sim 5.1 LiDAR issues are worked around in `hb_sim/scripts/sensors_ros.py`:

- The scan buffer returns timestamps for only half of the points. Per-point time is reconstructed from
  azimuth, with < 30 us error.
- The RTX LiDAR clock advances only on rendered frames, so the sensor is rendered on every physics step.

## Layout

- `forestgen/`: seeded forest plots: terrain with micro-relief; stems (DBH, lean, ellipticity, taper,
  buttress, bark noise); surface roots; logs; porous shrubs. Writes `trees.csv` (ground truth) and
  `scene.json`. `meshes.py` builds the geometry; the stem mesh is tested to reproduce `trees.csv` at 1.3 m
  within 1 mm.
- `forest_inventory/`: ROS-free inventory: grid-minimum DTM → 1.2–1.4 m slice → DBSCAN → RANSAC +
  geometric circle fit → quality gates → stem verification (points at 2–3 m height) → stems.
- `hb_sim/`: Isaac side: HB50 USD and Isaac Lab config (kinematically solved stand pose), forest scene
  builder, sensor simulation with ROS 2 publishing, and the kinematic gaited carrier with its IMU model
  (`carrier.py`, unit-tested by integrating the IMU back to the trajectory).
- `mapping/`: FAST-LIO2 setup and config, KISS-ICP runner, map builder, odometry scoring, M2 pipeline.
- `eval/`: inventory scoring on maps, pose-sensitivity study, summaries, figures.
- `hb_locomotion/`: HB50 Isaac Lab tasks (flat, forest terrain), train/play wrappers, MuJoCo sim2sim.
- `datasets/`: real-data notes and loaders. `docs/`: limitations, progress notes, figures.

## Ground-truth conventions

- DBH is measured 1.3 m above the stem base. For elliptical stems, DBH = a + b (mean diameter).
- Stems are scored at their breast-height centre (`x_bh`, `y_bh`).

## Limitations

Simulation results here are upper bounds under stated assumptions; see
[`docs/limitations.md`](docs/limitations.md). In particular: no canopy, clean single-return LiDAR,
idealised sensor timing and extrinsics, a kinematic carrier instead of a walking controller for M2, and
Isaac rendering each 10 ms LiDAR slice from a single pose.
