# HB Forest Inventory

![HB50 walking through a cluttered simulated plot, the FAST-LIO2 map building up, and the stems found at breast height](docs/media/demo.gif)

*64 s demo video: [`docs/media/demo.mp4`](docs/media/demo.mp4) (trotting RL policy on plot s1, 800 stems/ha with
regrowth, shrubs and dead branches; map from FAST-LIO2 poses, real-data detection settings; green = matched stem,
red = false positive, dashed grey = missed).*

Forest inventory (stem positions and diameter at breast height, DBH) from a simulated legged robot: MAB
Robotics' [Honey Badger HB50](https://github.com/mabrobotics/robot_models) with a Hesai XT32 LiDAR in
Isaac Sim, inside procedurally generated forest plots whose every stem is known exactly. The pipeline
follows the Oxford/ETH legged forest-inventory system
([arXiv 2404.14157](https://arxiv.org/abs/2404.14157), [arXiv 2506.20315](https://arxiv.org/abs/2506.20315)):

procedural forest with exact ground truth → RTX LiDAR + IMU on a moving HB50 → LiDAR(-inertial) odometry
→ map → stem detection → DBH at 1.3 m → error against ground truth.

```mermaid
flowchart LR
  subgraph gen["forestgen (pure Python, seeded)"]
    FG["plot config + seed"] --> TR["trees.csv<br/>ground truth"]
    FG --> MESH["meshes: stems, roots, logs,<br/>shrubs, saplings, branches"]
  end
  subgraph loco["hb_locomotion (Isaac Lab, rsl_rl)"]
    TRAIN["PPO on forest terrain<br/>+ turn in place"] --> POL["walking policy"]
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

## Key findings

- **The binding requirement for DBH from a walking robot is heading consistency, not trajectory error.**
  Adding controlled errors to perfect poses (same recorded scans, 73 stems): smooth position error up to
  5 cm RMS keeps recall at 0.93, but heading error of 0.1° RMS halves recall. Over a plot, a heading error
  moves points in proportion to their distance, differently for every lane.
- **The real odometry runs confirm it.** Across 8 runs × 3 odometry variants, every map with recall above
  0.9 came from a run that ended within 0.06° heading; the next best (0.49) ended at 0.21°. Four KISS-ICP
  runs with 20–70 cm ATE and 0.1–0.3° heading error gave recall below 0.03.
- **FAST-LIO2 meets the budget in 5 of 6 plots.** Over 270–310 m lawnmower paths: ATE 3–4 cm, end heading
  error ≤ 0.06°, map recall 0.95–0.97 at 1.4–1.9 cm DBH RMSE (ground-truth poses: 0.96–0.99 at about 1 cm).
  In one dense plot (seed 2, 800 stems/ha) it degraded to 42 cm ATE and 0.63° heading, and its map gave no
  stems at all.
- **KISS-ICP (LiDAR only) does not meet it, and its constant-velocity deskew fails on the gait.** With deskew
  it diverged in all 6 gaited runs (50–150° heading error). With the gait switched off and nothing else
  changed, the same deskew gives 5.9 cm ATE and 0.21° heading. Without deskew, 4 of 6 runs stay at 0.2–0.6 m
  ATE; the others diverge.
- **On SLAM maps, stems seen from two passes appear as two slightly offset arcs.** The circle-fit inlier
  gate had to drop from 0.5 to 0.4 (tuned on seed 1 only, held out on the others) for recall to go from
  0.55 to 0.95 on FAST-LIO2 maps, with ground-truth maps unaffected.
- **How the robot walks matters to the map, not only whether it gets there.** The first RL policy completed
  every route but walked on three legs. Its FAST-LIO2 maps lost about 11 points of recall (0.81–0.88, against
  0.93–0.97 with the kinematic carrier) while ATE stayed at 3.6–4.1 cm. Removing the best rigid fit barely helped
  (0.86 → 0.88): the loss was inconsistency between passes, not global misplacement. A policy retrained with a
  trot reward walks on all four feet. It brings recall back to 0.88–0.97 (mean 0.936) at 3.4 cm ATE and 6 cm
  stem position error.
- **Starting LiDAR-inertial odometry before the robot stands still tilts the whole map.** FAST-LIO2
  initialised during the walking robot's landing after spawn and kept a 0.5–1.7° roll/pitch offset (0.5 m
  height error). Starting it once the robot stands (t = 1 s) brings the tilt to 0.1–0.2° on all six plots and
  halves stem position error (17.6 → 9.4 cm); recall only rises 0.842 → 0.867.
- **On real forest scans the same pipeline finds the large stems but not the small ones, which sizes the
  simulation-to-reality gap.** On the 37 LAUT plots (2,466 field-measured trees, handheld SLAM and static
  scans) it detects 80–92 % of stems of DBH >= 20 cm, but only 20–34 % below 20 cm, against 99 % and 57–90 %
  for the dataset authors' method. In simulation the same code finds 95–100 %. Out of the box, with the
  simulation settings, it found a third of the stems with 40 % false positives: real breast-height clusters
  hold branches, regrowth and shrubs that the simulated forests lack, and handheld-SLAM stems carry 3 cm noise.
- **With regrowth and low branches added to forestgen, the simulation reproduces that failure and becomes a
  useful place to tune.** Simulation settings on cluttered Isaac plots lose precision (FAST-LIO2 map: 0.99 ->
  0.51), as on LAUT. Detection gates chosen in the cluttered simulation, with no tuning on real data, beat the
  ones tuned on four LAUT plots on all real scans: accuracy 38.8 -> 41.4 % (PLS) and 50.7 -> 58.2 % (TLS).
- **10 ms of LiDAR-IMU timing error is enough to wreck a map in turns** (0.6 rad/s × 10 ms = 0.34°, which
  is 6 cm at 10 m).

![How accurate must odometry be for DBH?](docs/figures/pose_sensitivity.png)

![End heading error against stem recall, every kinematic-carrier run](docs/figures/heading_vs_recall.png)

## Status

| Milestone | State |
| --- | --- |
| M0 Isaac Sim + HB50 + LiDAR/IMU over ROS 2 | done |
| M1 Procedural forest generator (`forestgen`) + Isaac scene builder | done (no canopy, see limitations) |
| M2 Kinematic gaited carrier + FAST-LIO2 / KISS-ICP + evo | done: 3 seeds × 2 densities, plus a gait ablation |
| M3 Inventory on accumulated maps + pose-sensitivity study | done |
| M4 Validation on real scans (LAUT, CC BY 4.0) | done: 20 handheld-SLAM + 17 static-scanner plots, against field DBH and the dataset paper; regrowth and branch clutter added to the simulation, gates chosen there transfer to the real scans |
| M5 RL locomotion (Isaac Lab) + MuJoCo sim2sim | done: gait-shaped forest policy (trots on all four feet), checked in MuJoCo, completed the M2 route on 6 of 6 plots plus the cluttered plot |
| M6 Coverage planning, polish | done: coverage metric, lane-spacing study (12.5 m lanes checked in Isaac), demo video, architecture diagram |

## Results

All tables are regenerated by `make m2-summary`, which writes the full per-run tables (RPE, bias, position
error, all-plot recall) to `experiments/results/m2/summary.md`. That folder is not committed.

### Odometry (M2)

The body follows a lawnmower path planned around stems and logs (10 m lanes, about 270–310 m per plot,
0.6 m/s, turn rate ≤ 0.6 rad/s) with trot-like oscillation (±1.5° roll, ±1° pitch, 1.2 cm bounce at
1.8 Hz). The IMU (400 Hz, BMI088-class noise and bias drift) is derived from the same trajectory. Each run
is recorded once, and every method processes the same bag. Plots are seeds 1–3 at 300 and 800 stems/ha;
`s1_d300_gait0` is seed 1 with the gait oscillation switched off.

ATE RMSE (cm) / end heading error (deg). "Diverged" means a heading error above 10°.

| run | path | FAST-LIO2 | KISS-ICP, no deskew | KISS-ICP, deskew |
| --- | --- | --- | --- | --- |
| s1_d300 | 272 m | 3.6 / −0.01 | 64 / −0.12 | diverged (+52°) |
| s2_d300 | 268 m | 3.1 / −0.06 | 31 / +1.60 | diverged (+146°) |
| s3_d300 | 279 m | 3.6 / +0.01 | diverged (−73°) | diverged (−106°) |
| s1_d800 | 308 m | 3.8 / −0.00 | diverged (−142°) | diverged (−62°) |
| s2_d800 | 289 m | **42 / −0.63** | 23 / +0.21 | diverged (−104°) |
| s3_d800 | 295 m | 3.6 / −0.03 | 22 / −0.23 | diverged (−86°) |
| s1_d300_gait0 | 263 m | 3.7 / −0.01 | 67 / −0.29 | **5.9 / −0.21** |

FAST-LIO2 end drift is 0.01–0.05 % of the path in the five good runs (1.05 % in s2_d800). Not yet
investigated: why FAST-LIO2 degraded on s2_d800, and whether KISS-ICP with a smaller voxel size is
competitive (on s1_d300, 0.25 m voxels instead of 0.5 m bring the no-deskew variant from 64 to 12 cm ATE).

![Odometry per run](docs/figures/m2_odometry.png)

### Inventory on maps (M3)

All maps are built from the same recorded scans with the same per-point motion compensation; only the poses
differ (ground truth, FAST-LIO2, KISS-ICP). Estimated trajectories are tied to the world frame by the start
pose only. The DTM comes from the map itself. Stems within 8 m of the path are scored. The detection
parameters were tuned on s1_d300 only.

| run | stems | ground-truth poses: recall / DBH RMSE | FAST-LIO2: recall / precision / DBH RMSE | best KISS-ICP recall |
| --- | --- | --- | --- | --- |
| s1_d300 (tuning) | 73 | 0.959 / 0.96 cm | 0.945 / 0.958 / 1.66 cm | 0.00 |
| s2_d300 | 75 | 0.987 / 1.03 cm | 0.973 / 1.000 / 1.68 cm | 0.00 |
| s3_d300 | 70 | 0.986 / 1.13 cm | 0.957 / 1.000 / 1.39 cm | 0.00 |
| s1_d800 | 187 | 0.989 / 0.95 cm | 0.968 / 1.000 / 1.92 cm | 0.01 |
| s2_d800 | 198 | 0.965 / 0.95 cm | **0.000** (odometry degraded) | 0.04 |
| s3_d800 | 198 | 0.980 / 0.95 cm | 0.970 / 0.990 / 1.73 cm | 0.03 |
| s1_d300_gait0 | 73 | 0.945 / 0.56 cm | 0.959 / 1.000 / 1.94 cm | 0.49 (deskew) |

- **DBH bias.** Ground-truth-pose maps overestimate DBH by +0.64 to +0.76 cm on the gaited runs but only
  +0.34 cm without the gait. That points to the render-time artefact in
  [`docs/limitations.md`](docs/limitations.md) (each 10 ms LiDAR slice is rendered from one pose), which
  smears stems slightly when the body rocks. Not yet confirmed.
- **Position.** FAST-LIO2 maps place stems with 5.7–7.0 cm RMSE, against about 1 cm for ground-truth poses.
  This is consistent with their 3–4 cm ATE plus the start-pose-only alignment.

![Inventory per map source](docs/figures/m3_inventory.png)

### Locomotion (M5)

Isaac Lab velocity-tracking tasks for the HB50 with the Go2 reward recipe, rsl_rl PPO on an RTX 3060. Each
policy is checked in MuJoCo on MAB's own MJCF model, which adds joint friction that the Isaac config lacks
(`hb_locomotion/sim2sim_mujoco.py`; flat ground, height scan synthesised for terrain policies).

| policy | Isaac | MuJoCo sim2sim |
| --- | --- | --- |
| Flat, 300 iterations | falls in 5.5 % of episodes | no falls; forward, backward and diagonal tracked within about 2 %; does not turn in place |
| Forest terrain (rough ground, boxes up to 12 cm, slopes up to ~22°), 1,500 iterations | terrain level 6.0, falls in 10 % | walks at 0.6–1.0 m/s; **stands for commands ≤ 0.4 m/s and falls at 0.5 m/s** |
| Flat + turn in place, 1,000 iterations | falls in 4.4 % | left turns 0.3–1.0 rad/s tracked within 4 %; right turns weaker (−1.0 → −0.84, −0.3 → none); walking with turns tracked |
| Forest + turn in place, stepping reward 0.1, 1,500 iterations | terrain level 6.0, falls in 10 % | no falls in any test; walks at 0.3–1.0 m/s (0.2 m/s under-tracked at 0.09, 0.1 m/s stands); turns in place both ways but under-tracks (±0.5 rad/s → +0.28 / −0.31, ±1.0 → +0.71 / −0.88); walking at 0.6 m/s with ±0.3–0.5 rad/s tracked |
| **Forest + gait shaping** (trot reward, air-time balance, joint deviation), 1,500 iterations | terrain level 6.1, falls in 7.6 % | no falls; 0.5 / 1.0 m/s → 0.58 / 1.11, 0.5 m/s with 0.3 rad/s → 0.59 / 0.23, lane-end turns (0.3 m/s, ±0.8 rad/s) → 0.37 / +0.74 and 0.32 / −0.88; **all four feet step** (6–7 touchdowns/s, 50–75 % contact); stands for pure turns in place |

- **Turning in place needs the right command distribution, not just the right reward.** Isaac Lab's
  feet-air-time reward ignores pure yaw commands; ungating it alone changed nothing, because with uniform
  ±1 m/s sampling only about 0.8 % of commands are near-zero linear speed. `hb_locomotion/commands.py` makes
  15 % of commands pure turns.
- **The first forest policy inherited Go2's rough-terrain stepping reward** (0.01, against 0.25 on flat), so it
  met slow commands by standing and fell at 0.5 m/s. Raising it to 0.1 and adding turn commands fixed the fall
  and the 0.3–0.5 m/s range at the same terrain level. This forest + turn policy is the one to drive the
  M2/M3 pipeline with real gait motion. Remaining gaps: slow-speed and turn-rate under-tracking, and about
  0.06 m/s of sideways drift.
- **That forest + turn policy walked on three legs** (seen in the demo video, then measured with
  `sensors_ros.py --log-gait` and `eval/gait_stats.py`, and in MuJoCo): over 2 min in the cluttered plot the
  rear-left foot never touched the ground (24 cm up, hip splayed), the front-left never lifted, and the
  front-right did nearly all the stepping. The stock rewards track velocity and never ask all four feet to
  step, and the sim2sim check measured tracking, not gait. **The gait-shaped policy** adds Isaac Lab's Spot
  trot reward (diagonal pairs in sync), an air-time balance penalty and a joint-deviation penalty
  (`HB-Velocity-ForestGait-HB50-v0`). In the same plot every foot now steps 5.7–6.0 times a second and is down
  71–80 % of the time, joints stay within 0.2 rad of the standing pose. Its steps are low (foot p95 about 5 cm,
  about 3 cm clearance); the sim2sim script now also reports per-foot contact. With it, FAST-LIO2 map recall
  in the M2 runs rose from 0.867 to 0.936 (next section).

### M2 with the walking policy instead of the carrier

`make m2-policy SEED=1 DENSITY=300 POLICY=<model.pt>` drives the HB50 with the forest + turn policy, commanded
by a pure-pursuit path follower (`hb_sim/follower.py`), with the same LiDAR, IMU noise, odometry and inventory.
**The robot completed all six plots** (304–345 m each, about 11–13 min simulated, no fall or stall). Two earlier
attempts on the first plot did not finish, and each led to a fix: in-place U-turns stalled on a slope, so lane
ends now use tight walking turns; and a fall on a 14 cm root next to a stem led the planner to keep 0.9 m from
stems in policy runs (`docs/progress_notes.md`).

| plot | FAST-LIO2 ATE: carrier / policy | end heading: carrier / policy | FAST-LIO2 map recall: carrier / policy | GT-pose map recall: carrier / policy |
| --- | --- | --- | --- | --- |
| s1, 300/ha | 3.6 / 3.6 cm | −0.01° / −0.25° | 0.93 / 0.84 | 0.96 / 0.95 |
| s2, 300/ha | 3.1 / 3.6 cm | −0.06° / −0.50° | 0.97 / 0.88 | 0.99 / 0.99 |
| s3, 300/ha | 3.6 / 4.0 cm | +0.01° / −0.07° | 0.96 / 0.81 | 0.97 / 1.00 |
| s1, 800/ha | 3.8 / 4.1 cm | −0.00° / −0.03° | 0.97 / 0.86 | 0.99 / 0.99 |
| s2, 800/ha | 42 / 4.0 cm | −0.63° / −0.23° | 0.00 / 0.81 | 0.97 / 0.98 |
| s3, 800/ha | 3.6 / 4.0 cm | −0.03° / −0.07° | 0.97 / 0.85 | 0.98 / 0.98 |

All stems in the plot; full per-run table in `experiments/results/m2/summary.md`.

![Kinematic carrier vs walking policy](docs/figures/carrier_vs_policy.png)

- **Real gait costs map consistency, not trajectory accuracy.** FAST-LIO2's ATE barely moves, but recall on
  its maps drops by 9–15 points on each of the five plots where the carrier run worked, mostly among large
  stems. Along the route its heading error is 0.17–0.41° RMS against 0.06–0.08° on the carrier (working runs),
  and it carries a nearly constant 0.6–1.7° roll/pitch
  offset that builds up in the first ~10 s (cause found, next bullets).
- **The offset is not what costs the stems.** Rebuilding the s1/800 map from the same scans
  (`eval/error_decomposition.py`): FAST-LIO2 poses give recall 0.86; after the best rigid fit to ground truth
  (trajectory error 76 → 4 cm RMS) still only 0.88; ground-truth poses 0.99. The loss is small inconsistency
  between passes over the same stem, as in the pose-sensitivity study.
- **The tilt came from initialising FAST-LIO2 during the spawn drop.** The policy robot is spawned slightly
  above the ground and pitches from 0 to −9° as it lands (first 0.5 s), then stands still until t = 2 s.
  FAST-LIO2 takes gravity and gyro bias from its first IMU samples, which fell inside the drop. Starting it at
  t = 1 s (`FASTLIO_START_SIM=1.0 mapping/run_m2.sh ...`; `mapping/run_policy_init_batch.sh`) removes the
  offset, as starting SLAM only once the robot stands would on hardware (`eval/compare_fastlio_init.py`):

| plot | FAST-LIO2 start | tilt | height RMS | recall | precision | DBH RMSE | position RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s1_d300 | t = 0 | 0.79° | 0.39 m | 0.840 | 1.000 | 1.99 cm | 16.2 cm |
|  | t = 1 s | 0.12° | 0.07 m | 0.867 | 1.000 | 2.32 cm | 7.8 cm |
| s2_d300 | t = 0 | 0.54° | 0.32 m | 0.880 | 0.971 | 1.92 cm | 24.2 cm |
|  | t = 1 s | 0.17° | 0.07 m | 0.893 | 0.957 | 1.88 cm | 9.4 cm |
| s3_d300 | t = 0 | 1.66° | 0.80 m | 0.811 | 0.984 | 1.94 cm | 19.1 cm |
|  | t = 1 s | 0.14° | 0.08 m | 0.878 | 1.000 | 1.79 cm | 10.1 cm |
| s1_d800 | t = 0 | 1.42° | 0.75 m | 0.860 | 0.994 | 1.88 cm | 12.8 cm |
|  | t = 1 s | 0.13° | 0.07 m | 0.880 | 1.000 | 2.21 cm | 10.1 cm |
| s2_d800 | t = 0 | 1.34° | 0.39 m | 0.814 | 1.000 | 1.82 cm | 13.2 cm |
|  | t = 1 s | 0.19° | 0.07 m | 0.829 | 0.994 | 2.39 cm | 9.7 cm |
| s3_d800 | t = 0 | 1.21° | 0.37 m | 0.849 | 0.988 | 1.81 cm | 20.2 cm |
|  | t = 1 s | 0.12° | 0.05 m | 0.854 | 0.988 | 2.68 cm | 9.3 cm |
| mean, t = 0 (6 plots) | | 1.16° | 0.50 m | 0.842 | 0.989 | 1.89 cm | 17.6 cm |
| mean, t = 1 s (6 plots) | | 0.14° | 0.07 m | 0.867 | 0.990 | 2.21 cm | 9.4 cm |

- Tilt falls from 0.5–1.7° to 0.1–0.2° (carrier level) on all six plots and stem position error halves
  (17.6 → 9.4 cm). As the decomposition predicted, the tilt mostly cost position, not stems: recall gains
  2.5 points (0.842 → 0.867), and the remaining gap to the carrier (0.93–0.97) is pass-to-pass inconsistency
  under real gait. DBH does not improve (RMSE 1.89 → 2.21 cm): unchanged on the 300/ha plots, worse on the
  800/ha ones (bias +1.1 → +1.7 cm). These are new simulations, so the walk differs from the original runs;
  the fix straightens the map but does not sharpen the stem surfaces, which carry the DBH error. The cluttered
  run below was repeated with the fix (`s1_d800_policy_clutter_init1s`): height error 0.64 -> 0.06 m, stem
  position 16.4 -> 10.0 cm, inventory unchanged (FAST-LIO2 map with floor 0.815 / 0.872).
- **End heading alone is a weak predictor here:** s1/800 ended within 0.03° and still lost 11 points. The
  carrier runs' "≤ 0.06° end heading" rule is necessary, not sufficient, once the motion is real.
- **FAST-LIO2 worked on s2/800 under the walking robot** (4 cm, recall 0.81), the plot where it failed on the
  carrier; with one failure in six on each side, that failure looks circumstantial rather than plot-specific.
- **KISS-ICP fails on the real gait on every plot** (0.9–20 m ATE, maps recall ≤ 0.03), with or without deskew.
- **The ground-truth-pose DBH bias drops from +0.63–0.76 cm to +0.35–0.56 cm.** Policy runs render the LiDAR
  every 5 ms instead of 10 ms, which supports the render-artefact explanation for the bias.

#### With the trotting policy

The policy above turned out to walk on three legs (M5 section). The six plots were run again with the
gait-shaped policy (`*_policy_gait_shrub`), FAST-LIO2 started at t = 1 s, and follower and planner settings that
suit a policy which only trots at cruise speed (`experiments/results/m2/gait_follower_args.txt`):
- lane-end turns at 0.5 m/s and 0.7 rad/s instead of 0.3 m/s and 0.8 rad/s;
- roots over 12 cm treated as obstacles;
- out-and-back path tips cut back to a point with 2 m of room, then 4 m line-of-sight smoothing;
- shrubs and regrowth avoided, since they have no colliders and the robot would otherwise walk through them.

Details are in `docs/progress_notes.md`. **All six routes completed** (248–297 m), with no fall or stall. Maximum
body tilt was 10–17°, and no run spent more than 0.3 s above 15° (`eval/stumble_stats.py`).

| plot | FAST-LIO2 ATE | end heading | recall: first policy / trotting | DBH RMSE | position RMSE | GT-pose map recall |
| --- | --- | --- | --- | --- | --- | --- |
| s1, 300/ha | 3.5 cm | +0.04° | 0.867 / **0.880** | 1.84 cm | 6.1 cm | 0.960 |
| s2, 300/ha | 3.4 cm | +0.04° | 0.893 / **0.973** | 1.36 cm | 5.7 cm | 1.000 |
| s3, 300/ha | 3.7 cm | +0.03° | 0.878 / **0.973** | 1.60 cm | 7.4 cm | 1.000 |
| s1, 800/ha | 3.4 cm | −0.03° | 0.880 / **0.945** | 2.14 cm | 6.8 cm | 0.995 |
| s2, 800/ha | 3.0 cm | −0.00° | 0.829 / **0.899** | 2.26 cm | 6.2 cm | 0.990 |
| s3, 800/ha | 3.2 cm | −0.03° | 0.854 / **0.945** | 1.98 cm | 4.9 cm | 0.985 |
| mean | 3.4 cm | 0.03° | 0.867 / **0.936** | 1.86 cm | 6.2 cm | 0.988 |

The first-policy column is the t = 1 s run above. Precision is 0.986–1.000. A batch with the same settings but
walking through shrubs (`*_policy_gait`) gave a mean of 0.944 (0.893–0.973). The plot-to-plot differences
between the two batches (up to ±0.03) are the run-to-run spread.

- **The three-legged gait cost most of the recall gap to the carrier.** With all four feet stepping, FAST-LIO2
  map recall is 0.88–0.97 (mean 0.936), against 0.83–0.89 for the first policy and 0.93–0.97 for the kinematic
  carrier. End heading error is 0.00–0.04° (carrier 0.00–0.06°), and stem position error falls again
  (9.4 → 6.2 cm). The likely cause: a gait that drags one leg and hops on another jolts the LiDAR in ways
  FAST-LIO2 tracks less well, and the error shows up as pass-to-pass inconsistency. This was not isolated
  further.
- **DBH bias on ground-truth-pose maps falls to +0.14–0.27 cm** (first policy +0.35–0.56 cm, carrier
  +0.64–0.76 cm). That fits the render-time explanation: smoother sensor motion within each scan, smaller
  bias.
- **KISS-ICP with deskew now holds on 4 of 6 plots** (4–7 cm ATE; 1–2 of 6 with the first policy). Its end
  heading error of 0.01–0.28° still costs the map: those maps found 8–28 % of stems (7–43 % in the batch
  without shrub avoidance). That is the heading budget again.
- **Limit:** the policy only trots at about 0.5 m/s and up. At slower commands and in turns in place it
  shuffles or stands, so the route avoids them. Paths are longer around obstacles, and the robot can still
  cut a corner: its closest pass to a sapling stem was 0.15 m against the planned 0.4 m
  (`docs/limitations.md`).

### Real scans (M4, LAUT)

`eval/eval_laut.py` runs the inventory on the LAUT plots (Gollob et al. 2020, CC BY 4.0; 20 m radius, Austrian
beech/spruce forest on 10–51 % slopes; field DBH; notes in `datasets/README.md`) and scores it exactly as the
dataset paper does: trees with DBH >= 5 cm; detection rate dr = TP / trees, commission c = FP / (TP + FP),
accuracy acc = (TP − FP) / trees. The paper's own per-tree results are scored by the same code and reproduce its
published totals exactly (PLS 93.3 / 0.7 / 92.6, TLS 68.4 / 1.6 / 67.2), which checks the scoring.

| scans | method | dr % | c % | acc % | dr, DBH >= 20 cm | dr, DBH < 20 cm | DBH median abs err | DBH RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PLS, 20 plots, 2,466 trees | dataset paper | 93.3 | 0.7 | 92.6 | 99.4 % | 90.2 % | 1.49 cm | 3.01 cm |
| | this pipeline, real-data options | 40.3 | 3.6 | 38.8 | 79.8 % | 20.1 % | 1.22 cm | 7.20 cm |
| | this pipeline, simulation settings | 33.0 | 40.2 | 10.8 | 46.7 % | 26.0 % | 1.40 cm | 4.91 cm |
| | this pipeline, gates chosen in cluttered simulation | 45.2 | 7.7 | 41.4 | 82.9 % | 25.9 % | 1.25 cm | 7.17 cm |
| TLS, 17 plots, 2,237 trees | dataset paper | 68.4 | 1.6 | 67.2 | 92.3 % | 56.9 % | 0.92 cm | 3.04 cm |
| | this pipeline, real-data options | 52.6 | 3.4 | 50.7 | 91.6 % | 33.9 % | 1.45 cm | 5.06 cm |
| | this pipeline, gates chosen in cluttered simulation | 61.8 | 5.5 | 58.2 | 94.3 % | 46.2 % | 1.44 cm | 5.04 cm |

![LAUT: detection rate by DBH class](docs/figures/laut_detection_by_dbh.png)

- **The simulation settings fail on real clouds,** and not because of DBH: a stem's breast-height cluster also
  holds branches, regrowth and shrub (the cluster is 1–2 m wide), so only 15–40 % of its points lie on the stem
  circle, RANSAC sampling the whole cluster rarely draws three stem points, and the circles it accepts are often
  strung through clutter (PLS commission 40 %).
- **Real-data options** (`forest_inventory.InventoryConfig`, all off by default so the simulation results are
  unchanged): RANSAC triples sampled locally; inlier ratio measured around the circle rather than over the whole
  cluster; the circle must recur in 3 of 5 height bands between 0.8 and 2.0 m; inlier band set to the scanner's
  measured stem-surface noise (PLS 3.0 cm, matching the ZEB Horizon's ±3 cm spec; TLS 0.9 cm, close to the
  simulated XT32). A verticality filter and smaller DBSCAN radii were tried and made things worse. All of this was
  chosen on PLS plots 1–4 only.
- **It does not generalise well.** PLS dr falls from 59.6 % on the four tuning plots to 38.0 % on the 16 held-out
  ones, which include the dense plots of small stems (plots 5, 6, 9: 280–420 trees, dr 12–37 %).
- **Large stems are found; small stems are the gap.** With 3 cm noise a 5–10 cm PLS stem is a blob, not a ring;
  this pipeline detects 9 % of them (the paper 84 %). On TLS (0.9 cm noise) it matches the paper above 20 cm.
- **Where a stem is detected, DBH is as good as the paper's** (median abs error 1.22 cm PLS, against 1.49 cm).
  The RMSE is inflated by 45 gross errors on the dense plots: circles through a small stem and the clutter next
  to it that survive every gate.
- **On TLS, DBH is biased by about +1.2 cm** (median), constant across arc seen, range (0–20 m) and DBH class;
  the paper's TLS bias is −0.5 cm, so it is this pipeline. Cause not found.

### Clutter in simulation (M4 follow-up)

forestgen can now add the clutter that broke the pipeline on LAUT: regrowth saplings (stems 1–4 cm with leafy
crowns, in clumps, half of them within 1.5 m of a tree; `--saplings-per-ha`) and dead low branches (0.8–3 m up,
1–4 cm thick; `--branches-per-tree`). Both are off by default, visual-only in Isaac (no colliders), and cost
about a quarter of the real-time factor (s1_d800: 0.69 -> 0.51 in the smoke test).

`eval/clutter_study.py` runs the six M2 plot configurations through the geometric scan proxy with and without
clutter (2,000 saplings/ha, 4 branches per tree), at 1 and 3 cm noise. With the LAUT DBH distribution and 3 cm
noise, recall / precision:

| clutter | simulation settings | real-data settings |
| --- | --- | --- |
| none | 0.992 / 1.000 | 0.821 / 1.000 |
| saplings + branches | 0.806 / 0.806 | 0.713 / 0.975 |

The simulation now fails the way LAUT does (clutter costs the simulation settings their precision, small stems
go first), though milder: 0.71 recall against LAUT PLS 0.40. `--gate-grid` re-chooses the two consistency gates
there (ranked by the paper's accuracy, (TP − FP) / trees): a circle must recur in 2 of 5 bands, not 3, with
±50 % radius, not ±30 %. Run once on all LAUT plots (`eval_laut.py --config simtuned`), these beat the gates
tuned on LAUT plots 1–4 on both scanners (table above): the cluttered simulation is now realistic enough to tune in.

Full Isaac run with clutter (s1_d800, walking policy, `--saplings-per-ha 2000 --branches-per-tree 4`; route
completed, FAST-LIO2 ATE 3.1 cm, KISS-ICP 7.3 cm, unchanged by the clutter). Inventory on the maps, recall /
precision / DBH RMSE (`mapping/run_clutter_inventory.sh`):

| map | settings | no clutter | clutter |
| --- | --- | --- | --- |
| ground-truth poses | simulation | 0.990 / 0.995 / 0.70 cm | 0.895 / 0.691 / 1.09 cm |
| | real-data, band from map | 0.995 / 1.000 / 0.69 cm | 0.970 / 0.975 / 0.65 cm |
| FAST-LIO2 | simulation | 0.860 / 0.994 / 1.88 cm | 0.725 / 0.511 / 5.03 cm |
| | real-data, band from map | 0.835 / 1.000 / 1.45 cm | 0.820 / 0.719 / 1.26 cm |
| | + resolution floor | 0.830 / 1.000 / 1.44 cm | 0.820 / 0.868 / 1.26 cm |

The same comparison with the trotting policy (`s1_d800_policy_gait` and `s1_d800_policy_gait_clutter`, FAST-LIO2
started at t = 1 s; route completed, ATE 3.4 / 2.8 cm, max tilt 14°; shrubs not yet avoided, see below):

| map | settings | no clutter | clutter |
| --- | --- | --- | --- |
| ground-truth poses | simulation | 0.995 / 1.000 / 0.41 cm | 0.925 / 0.654 / 1.00 cm |
| | real-data, band from map | 0.990 / 1.000 / 0.41 cm | 0.960 / 0.975 / 0.44 cm |
| FAST-LIO2 | simulation | 0.965 / 1.000 / 1.75 cm | 0.705 / 0.528 / 1.98 cm |
| | real-data, band from map | 0.910 / 1.000 / 1.73 cm | 0.835 / 0.803 / 1.61 cm |
| | + resolution floor | 0.910 / 1.000 / 1.73 cm | 0.835 / 0.913 / 1.61 cm |

With the better gait, the real-data settings with the floor get 0.835 / 0.913 on the cluttered FAST-LIO2 map
(three-legged policy: 0.820 / 0.868). With the final planner, which also keeps clear of shrubs
(`s1_d800_policy_gait_shrub_clutter`, the demo video): 0.815 / 0.916 / 1.41 cm, ground-truth-pose map 0.965 /
0.970 / 0.43 cm, ATE 2.7 cm, max tilt 9.6°. On the clean map they now cost 5 points of recall against the simulation
settings: the stricter gates drop some stems that the cleaner map would let through.

- The real-data options are needed on cluttered simulated maps as well. On clean maps they cost 0–5 points of
  recall.
- **The inlier band must come from the map, not the sensor spec.** A stem in the FAST-LIO2 map has 3 cm of
  surface noise (two passes give two slightly offset arcs), against 1.6 cm with ground-truth poses: about LAUT
  PLS against TLS. With the band set from the sensor (2 cm), the 0.7 local inlier gate rejected almost every stem
  (recall 0.08 on the clean FAST-LIO2 map). `InventoryConfig.band_from_cloud` measures it on the cloud itself
  (robust sigma of residuals around stems >= 20 cm).
- **The FAST-LIO2 false positives are regrowth saplings, and most are a resolution limit.** Of the 64 false
  positives, 63 are in sapling clumps. 42 of them are single 1–4 cm saplings that 3 cm of map noise blurs into a
  6–9 cm disk: they fit as full rings (arc > 300°, inlier ratio ~1) because a blob of noise sigma fits a circle
  of radius ~1.25 sigma. The other 22 are circles through clumps. A resolution floor
  (`InventoryConfig.min_radius_noise_k`: r >= 1.5 x the measured band, here DBH >= 9 cm) removes the first kind
  at no recall cost on these plots, which have almost no real stems that thin. In a stand with many 5–9 cm stems
  the same floor also removes real stems: on the scan proxy with the LAUT DBH distribution it lowers accuracy
  (0.772 -> 0.747 at the chosen gates). On LAUT itself it is neutral (`--config simfloor`: PLS acc 41.4 -> 41.4,
  commission 7.7 -> 6.7 %; TLS 58.2 -> 58.1, 5.5 -> 5.0 %): the real-scan false positives are mostly not
  sub-resolution blobs. Requiring 4 agreeing bands would remove the clump circles too, but the
  cluttered simulation rejects it (small-stem recall 0.70 -> 0.30), so it is not used.

### Coverage and lane spacing (M6)

On every ground-truth-pose map all stems are seen all round at breast height (`eval/coverage.py`), so the 10 m
lanes over-cover. Scanning the six plots with the geometric proxy (stem occlusion, no canopy, no odometry
error; `eval/lane_spacing_study.py`):

| lane spacing | path | stems covered (>= 180° arc) | recall | DBH RMSE |
| --- | --- | --- | --- | --- |
| 8 m | 308 m | 1.00 | 1.000 | 0.42 cm |
| 10 m (M2 runs) | 262 m | 1.00 | 1.000 | 0.44 cm |
| 12.5 m | 215 m | 0.98 | 1.000 | 0.49 cm |
| 16 m | 167 m | 0.90 | 0.96 | 0.73 cm |
| 24 m | 112 m | 0.71 | 0.81 | 0.94 cm |

12.5 m lanes would save 18 % of the path at no cost here; from 16 m the far sides of stems go unseen. The proxy
has no canopy or shrub occlusion, so one plot was checked in Isaac with the walking policy (s1, 300/ha): 12.5 m
lanes gave a 265 m path instead of 312 m (−15 %), completed without a fall, with every stem still covered all round
and the same ground-truth-pose recall (0.947); the FAST-LIO2 map gave 0.80 against 0.84, within the run-to-run
spread of the policy runs (0.81–0.88).

## Quick start

```bash
make venv          # project venv: KISS-ICP, evo, rosbags (+ the packages here)
make test          # unit + end-to-end tests (51)
make synthetic     # inventory on the geometric scan proxy (no simulator)
```

Simulation and mapping (Isaac Sim 5.1 + Isaac Lab 2.3 in the `env_isaaclab` conda env, ROS 2 Humble):

```bash
make hb50-usd                     # once, in the Isaac env: HB50 URDF -> USD
make fast-lio                     # once: build FAST-LIO2 (pinned) in ~/hb_ws
make m2-run SEED=1 DENSITY=300    # carrier run -> bag -> FAST-LIO2 + KISS-ICP -> metrics -> maps (~35 min)
make m2-batch                     # 3 seeds x 2 densities + gait ablation
make m2-summary                   # tables in experiments/results/m2/summary.md
make m2-policy-init               # six policy plots with FAST-LIO2 started after the robot settles, ~8 h
make demo-video                   # map animation of the cluttered s1_d800 run -> docs/media/demo_map.mp4
```

Real scans (LAUT, about 15 GB, downloaded by hand: see `datasets/README.md`):

```bash
make m4-laut                      # PLS + TLS: real-data, sim-chosen, sim-chosen + floor gates; PLS with simulation settings, ~6 h
make m4-clutter                   # clutter study on the scan proxy + gate grid -> experiments/results/m4/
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
  buttress, bark noise); surface roots; logs; porous shrubs; optional regrowth saplings and dead low branches. Writes `trees.csv` (ground truth) and
  `scene.json`. `meshes.py` builds the geometry; the stem mesh is tested to reproduce `trees.csv` at 1.3 m
  within 1 mm.
- `forest_inventory/`: ROS-free inventory: grid-minimum DTM → 1.2–1.4 m slice → DBSCAN → RANSAC +
  geometric circle fit → quality gates → stem verification (points at 2–3 m height) → stems. Optional
  real-data checks (local RANSAC sampling, local inlier ratio, multi-slice consistency, inlier band measured
  on the cloud, verticality filter).
- `hb_sim/`: Isaac side: HB50 USD and Isaac Lab config (kinematically solved stand pose), forest scene
  builder, sensor simulation with ROS 2 publishing, and the kinematic gaited carrier with its IMU model
  (`carrier.py`, unit-tested by integrating the IMU back to the trajectory).
- `mapping/`: FAST-LIO2 setup and config, KISS-ICP runner, map builder, odometry scoring, M2 pipeline.
- `eval/`: inventory scoring on maps, LAUT real-scan evaluation, clutter study, pose-sensitivity study,
  summaries, figures, demo map animation (`make_demo_video.py`).
- `hb_locomotion/`: HB50 Isaac Lab tasks (flat, forest terrain), train/play wrappers, MuJoCo sim2sim.
- `datasets/`: real-data notes and loaders. `docs/`: limitations, progress notes, figures.

## Ground-truth conventions

- DBH is measured 1.3 m above the stem base. For elliptical stems, DBH = a + b (mean diameter).
- Stems are scored at their breast-height centre (`x_bh`, `y_bh`).

## Limitations

Simulation results here are upper bounds under stated assumptions; the LAUT results (M4) show how far: on real
scans the pipeline loses most stems below 20 cm. See
[`docs/limitations.md`](docs/limitations.md). In particular: no canopy, clean single-return LiDAR,
idealised sensor timing and extrinsics, the kinematic carrier's idealised motion in the main M2 batch (the walking-policy runs remove it), and
Isaac rendering each 10 ms LiDAR slice from a single pose.
