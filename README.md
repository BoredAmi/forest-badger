# HB Forest Inventory

[![tests](https://github.com/BoredAmi/forest-badger/actions/workflows/tests.yml/badge.svg)](https://github.com/BoredAmi/forest-badger/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)
![Isaac Sim 5.1](https://img.shields.io/badge/Isaac%20Sim-5.1-76b900.svg)
![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-22314e.svg)

**Forest inventory from a walking robot, end to end in simulation and checked against real forest scans.**
A MAB Robotics [Honey Badger HB50](https://github.com/mabrobotics/robot_models) quadruped, driven by an RL policy
trained in Isaac Lab, walks a coverage path through procedurally generated forest plots with a Hesai XT32 LiDAR.
FAST-LIO2 builds the map. A ROS-free Python pipeline finds the stems and measures their diameter at breast height
(DBH). Every stem in the simulated plots is known exactly, so every step can be scored.

![HB50 walking through a cluttered simulated plot, the FAST-LIO2 map building up, and the stems found at breast height](docs/media/demo.gif)

*64 s demo video: [`docs/media/demo.mp4`](docs/media/demo.mp4). Trotting RL policy on a plot with 800 stems/ha,
regrowth, shrubs and dead branches; map from FAST-LIO2 poses; green = matched stem, red = false positive, dashed
grey = missed.*

The approach follows the Oxford/ETH legged forest-inventory system
([arXiv 2404.14157](https://arxiv.org/abs/2404.14157), [arXiv 2506.20315](https://arxiv.org/abs/2506.20315)).
This repo rebuilds it on open tools around a different robot, and asks what each stage costs in accuracy.

## Results at a glance

Recall = share of ground-truth stems found. Simulation: six 50 × 50 m plots (3 seeds × 300 and 800 stems/ha),
about 270 m of lawnmower path each.

| setting | odometry | stems found | DBH RMSE |
| --- | --- | --- | --- |
| Simulation, map from ground-truth poses | – | 0.96–1.00 | 0.4–1.0 cm |
| Simulation, smooth kinematic carrier | FAST-LIO2, ATE 3–4 cm (5 of 6 plots) | 0.93–0.97 | 1.4–1.9 cm |
| Simulation, first RL policy (walked on three legs) | FAST-LIO2, ATE 3.4–4.1 cm | 0.83–0.89 | 1.8–2.7 cm |
| **Simulation, trotting RL policy (final)** | **FAST-LIO2, ATE 3.4 cm** | **0.88–0.97 (mean 0.936)** | **1.4–2.3 cm** |
| Simulation, cluttered plot, real-data detection settings | FAST-LIO2, ATE 2.7 cm | 0.815 (precision 0.916) | 1.4 cm |
| Real scans: LAUT, 17 static-scanner plots, 2,237 trees | – | 62 % (paper: 68 %); DBH ≥ 20 cm: 94 % (paper: 92 %) | 5.0 cm |
| Real scans: LAUT, 20 handheld-SLAM plots, 2,466 trees | – | 45 % (paper: 93 %) | 7.2 cm |

The real-scan rows use the dataset's own scoring; "paper" is the method published with the dataset
([details](docs/results.md#real-scans-m4-laut)).

## Key findings

- **For DBH from a walking robot, heading consistency matters more than trajectory error.** On the same
  recorded scans, 5 cm RMS of smooth position error keeps recall at 0.93, but 0.1° RMS of heading error halves
  it. A heading error moves points in proportion to their distance, so each pass puts a stem in a slightly
  different place. In every carrier run, maps with recall above 0.9 came from runs that ended within 0.06°
  of the true heading.
- **How the robot walks shows up in the map.** The first RL policy completed every route, but the demo video
  showed it walking on three legs, one foot never down and another never lifted. Velocity-tracking metrics,
  in Isaac and in a MuJoCo cross-check, had not caught it. FAST-LIO2's ATE stayed at about 4 cm, yet its maps
  lost about 11 points of recall against a smooth carrier. Retrained with a trot reward, the robot steps on all
  four feet, and recall comes back to 0.936.
- **Start LiDAR-inertial odometry only once the robot stands still.** FAST-LIO2 initialised while the
  robot was settling after spawn, and the whole map stayed tilted by up to 1.7°. Starting it at t = 1 s cut the
  tilt to about 0.1° and halved stem position error (17.6 → 9.4 cm).
- **Simulation flatters, and the real-scan results show by how much.** On 37 real plots from the open LAUT
  dataset the pipeline finds 80–94 % of stems of DBH ≥ 20 cm, but only 20–46 % of smaller ones (the dataset
  paper: 57–90 %). Out of the box, with the simulation settings, it found a third of the stems with 40 % false
  positives, because real breast-height slices are full of regrowth, branches and shrubs.
- **Making the simulation messier made it useful for tuning.** With regrowth and low branches added to the
  generator, the simulated plots fail the same way the real ones do. Detection gates chosen in that cluttered
  simulation, with no tuning on real data, beat the gates tuned on four real plots on all real scans:
  accuracy 38.8 → 41.4 % (handheld) and 50.7 → 58.2 % (static scanner).
- **LiDAR-only odometry is not enough here.** KISS-ICP with its constant-velocity deskew diverged on all six
  carrier runs. With the trotting robot it holds 4–7 cm ATE on 4 of 6 plots, but its heading error of up to 0.3°
  leaves its maps with 8–28 % of stems.
- **10 ms of LiDAR-IMU timing error is enough to wreck a map in turns** (0.6 rad/s × 10 ms = 0.34°, which is
  6 cm at 10 m).

![How accurate must odometry be for DBH?](docs/figures/pose_sensitivity.png)

![Kinematic carrier, first policy and trotting policy on the same plots](docs/figures/carrier_vs_policy.png)

All results, with setups and per-plot tables: **[docs/results.md](docs/results.md)**.

## How it works

```mermaid
flowchart LR
  subgraph gen["forestgen (pure Python, seeded)"]
    FG["plot config + seed"] --> TR["trees.csv<br/>ground truth"]
    FG --> MESH["meshes: stems, roots, logs,<br/>shrubs, saplings, branches"]
  end
  subgraph loco["hb_locomotion (Isaac Lab, rsl_rl)"]
    TRAIN["PPO on forest terrain<br/>+ trot gait reward"] --> POL["walking policy"]
    POL -.-> MJ["MuJoCo sim2sim check"]
  end
  subgraph sim["hb_sim (Isaac Sim 5.1)"]
    SCENE["forest scene"] --> ROBOT["HB50: walking policy<br/>or kinematic carrier"]
    ROBOT --> SENS["Hesai XT32 RTX LiDAR<br/>+ IMU (datasheet noise)"]
  end
  MESH --> SCENE
  POL --> ROBOT
  SENS -->|"ROS 2 bag:<br/>/points, /imu, GT pose"| ODO
  subgraph mapping["mapping"]
    ODO["FAST-LIO2 / KISS-ICP"] --> MAP["deskewed map<br/>(est. poses or GT poses)"]
  end
  subgraph inv["forest_inventory (ROS-free)"]
    DTM["DTM, 1.2-1.4 m slice"] --> CL["DBSCAN"] --> FIT["RANSAC circle fit + gates<br/>(verification, consistency,<br/>band from cloud, resolution floor)"] --> STEMS["stems: x, y, DBH"]
  end
  MAP --> DTM
  LAUT["LAUT real scans<br/>PLS + TLS, field DBH"] --> DTM
  STEMS --> EVAL["eval: matching, recall/precision,<br/>DBH RMSE, ATE/drift"]
  TR --> EVAL
  ODO --> EVAL
```

1. **`forestgen`** generates a plot from a seed: terrain with micro-relief; stems with lean, ellipticity, taper,
   buttresses and bark noise; surface roots, logs and porous shrubs; optionally regrowth and dead branches. It
   writes the ground truth (`trees.csv`) and the meshes.
2. **`hb_sim`** builds the Isaac Sim scene and moves the HB50 through it, either with the trained policy and a
   path follower or with a kinematic carrier. The carrier follows the path exactly with gait-like oscillation, which
   separates odometry error from locomotion. It records LiDAR (with per-point times), IMU and ground-truth pose
   to a ROS 2 bag.
3. **`mapping`** replays the bag through FAST-LIO2 and KISS-ICP, scores the trajectories, and builds maps
   from each set of poses, including ground truth.
4. **`forest_inventory`** finds stems in any point cloud with no ROS dependency, so the same code runs on the
   simulated maps and on the real LAUT scans.
5. **`eval`** matches detected stems to ground truth and writes the tables and figures.

## Quick start

The inventory library, generator and tests need only Python 3.10 with numpy, scipy and scikit-learn:

```bash
git clone https://github.com/BoredAmi/forest-badger.git && cd forest-badger
make venv          # .venv with this package + KISS-ICP, evo, rosbags
make test          # 51 unit and end-to-end tests
make synthetic     # inventory on a geometric scan proxy of generated plots (no simulator)
```

The full pipeline needs an NVIDIA GPU, Isaac Sim 5.1 + Isaac Lab 2.3 (conda env `env_isaaclab`) and ROS 2 Humble:

```bash
make hb50-usd                     # once, in the Isaac env: HB50 URDF -> USD
make fast-lio                     # once: build FAST-LIO2 (pinned commit) in ~/hb_ws
make m2-run SEED=1 DENSITY=300    # carrier run -> bag -> FAST-LIO2 + KISS-ICP -> metrics -> maps (~35 min)
make m2-batch                     # 3 seeds x 2 densities + gait ablation
make m2-policy-init               # the six plots with the walking policy (~8 h)
make m2-summary                   # tables in experiments/results/m2/summary.md
make demo-video                   # map animation for the demo video
```

Real scans (LAUT, about 15 GB, downloaded by hand: see [`datasets/README.md`](datasets/README.md)):

```bash
make m4-laut                      # handheld + static scans with each detection configuration (~6 h)
make m4-clutter                   # clutter study on the scan proxy + gate grid
```

Interactive, in two terminals (Isaac without ROS sourced, and a normal ROS terminal):

```bash
make sensors DENSITY=200          # Isaac terminal: HB50 in a forest, viewer open, publishing to ROS 2
make rviz                         # ROS terminal: point cloud, TF, ground-truth pose
```

Training the walking policy: `hb_locomotion/` registers the Isaac Lab tasks (`HB-Velocity-ForestGait-HB50-v0` is
the final one) with train, play and MuJoCo sim2sim scripts.

## Repository layout

| folder | contents |
| --- | --- |
| [`forestgen/`](forestgen) | seeded forest plots, meshes, ground truth; geometric scan proxy |
| [`forest_inventory/`](forest_inventory) | ROS-free stem detection and DBH: DTM, slicing, DBSCAN, RANSAC circle fit, quality gates; optional real-data gates |
| [`hb_sim/`](hb_sim) | Isaac Sim scene builder, sensor simulation with ROS 2 output, kinematic carrier with IMU model, path planner and follower |
| [`hb_locomotion/`](hb_locomotion) | HB50 Isaac Lab tasks (flat, forest, turn in place, trot gait), training wrappers, MuJoCo sim2sim |
| [`mapping/`](mapping) | FAST-LIO2 setup and config, KISS-ICP runner, map builder, odometry scoring, batch scripts |
| [`eval/`](eval) | inventory scoring, LAUT evaluation, pose-sensitivity, clutter and coverage studies, figures, demo video |
| [`datasets/`](datasets) | how to get the real data |
| [`docs/`](docs) | [results](docs/results.md), [limitations](docs/limitations.md), [working log](docs/progress_notes.md), figures, media |
| [`tests/`](tests) | unit and end-to-end tests |

## Limitations

The simulation numbers are upper bounds under stated assumptions; the LAUT results show how far real scans fall
short, mostly on stems below 20 cm. The main gaps: no canopy; clean single-return LiDAR; idealised sensor timing
and extrinsics; Isaac renders each 10 ms LiDAR slice from a single pose; and the walking policy only trots at
cruise speed, so the path planner works around slow steps and turns in place. Full list with effects and
fixes: [`docs/limitations.md`](docs/limitations.md).

## Third-party software and data

Nothing below is redistributed here except the Livox message definitions.

- [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) (HKU MARS, GPL-2.0): cloned at a pinned commit and built
  by `mapping/setup_fast_lio.sh`, which patches two build files locally. This repo talks to it only over ROS 2
  and through its output files.
- [livox_ros_driver2](https://github.com/Livox-SDK/livox_ros_driver2) (Livox, MIT): the two message definitions in
  `mapping/livox_ros_driver2/`, so FAST-LIO2 builds without the Livox driver.
- [MAB Robotics robot models](https://github.com/mabrobotics/robot_models) (Apache-2.0): the HB50 URDF and MJCF,
  converted locally by `hb_sim/build_hb50_usd.sh`.
- [LAUT dataset](https://zenodo.org/records/3698956) (Gollob et al. 2020,
  [data paper](https://www.mdpi.com/2306-5729/5/4/103)), CC BY 4.0. Downloaded by hand, not redistributed; the
  dataset paper's results are the reference.
- [Isaac Sim](https://developer.nvidia.com/isaac/sim) and [Isaac Lab](https://github.com/isaac-sim/IsaacLab)
  (BSD-3), [rsl_rl](https://github.com/leggedrobotics/rsl_rl) (BSD-3), [KISS-ICP](https://github.com/PRBonn/kiss-icp)
  (MIT), [evo](https://github.com/MichaelGrupp/evo) (GPL-3.0, used as an installed tool),
  [MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0).

## License

[MIT](LICENSE) for the code in this repository. Third-party components keep their own licences (above).
