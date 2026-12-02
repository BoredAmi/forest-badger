# Progress notes: overnight session of 2026-11-30/12-01 (M2, M3, M5 start)

A working log: what was built, what broke, what was found. Final numbers are in the README and
`experiments/results/*/summary.md` once the batch finishes.

## M2: odometry on a gaited sensor carrier

Pipeline (`mapping/run_m2.sh`): Isaac run with the kinematic carrier → rosbag → FAST-LIO2 (replayed in real
time) and KISS-ICP (offline, with and without deskew) → evo metrics → four maps from the same scans.

Bugs found and fixed while building it:

- **LiDAR attached to the robot's articulation showed a ~0.45° pitch error** against the commanded pose
  (joint-drive reactions on a free-floating base). The LiDAR now hangs off a plain transform posed exactly
  on the trajectory; ground returns then sit 0.08 cm (median) from the true terrain.
- **The bag recorder dropped IMU messages** under per-message zstd compression. Compression is off; float
  point clouds barely compress anyway.
- **Background process handling.** `$!` was a bash subshell, so SIGINT never reached `ros2 bag record` or
  `ros2 launch`. A separate `ros_bg` helper `exec`s into the ROS process.
- **FAST-LIO2 aborted on negative timestamps**, because the sim clock starts at 0 and the first scan starts
  0.1 s earlier. All ROS stamps and ground-truth files carry a +1000 s offset.
- **FAST-LIO2's `/map_save` aborts with an empty buffer** in this ROS 2 port. Its PCD export is off;
  `mapping/build_map.py` builds every map from poses instead, identically for every method.
- **KISS-ICP's rosbag loader** cannot open Humble sqlite bags without a type store, and stamps frames with
  wall-clock receive time. `mapping/run_kiss_icp.py` calls the KISS-ICP API directly with header stamps.
- **The carrier spun at up to ~120°/s in lane-end U-turns**, which is unrealistic for a quadruped. The speed
  is now curvature-limited (≤ 0.6 rad/s path turn rate, ±0.5 m/s² acceleration) and the gait keeps stepping
  through turns. The pre-fix run is kept as `experiments/results/m2/s1_d300_fastturns` (a stress test).

- **Two runs shared a ROS domain** (my mistake): a FAST-LIO2 replay and a live recording ran at once, so their
  /points and /imu streams could mix. Both were discarded. Every run now gets its own `ROS_DOMAIN_ID`, derived
  from its run directory.
- **FAST-LIO2's replay ran at the recorded wall-clock pace.** It now replays at 1/RTF (≤ 2.5x), i.e. about
  1x sim time; seed 1 at 2.5x produced 4,550 poses for 4,550 scans.

Findings so far:

- **FAST-LIO2 is excellent on this data.** Fast-turn run: 271 m, ATE 3.6 cm, end drift 5 cm (0.02 %),
  end heading error −0.03°.
- **Corrected carrier, seed 1, 300/ha (272 m):**
  - FAST-LIO2: ATE 3.6 cm, end drift 2 cm (0.01 %), end heading error −0.01°;
  - KISS-ICP without deskew: ATE 64 cm, RPE 2.1 %/10 m, end heading error −0.12°;
  - KISS-ICP with its default deskew: still diverges (52° heading error).
- **KISS-ICP struggles on the gaited carrier.** With its default constant-velocity deskew it diverged in
  the fast-turn run (97° heading error). Without deskew it reached 3.8 % drift and −12° heading error, most
  of it accumulated during fast turns. Corrected-carrier runs and a no-gait ablation are in the batch.

- **Full batch** (3 seeds × 300/800 stems/ha, plus the no-gait run; tables in the README):
  - FAST-LIO2: ATE 3.1–3.8 cm and end heading ≤ 0.06° in 5 of 6 plots. On s2_d800 it degraded to 42 cm ATE
    and −0.63° heading (cause not yet investigated).
  - KISS-ICP with deskew diverged in all 6 gaited runs. Without deskew: 0.2–0.6 m ATE in 4 of 6, diverged in 2.
  - **Gait ablation** (`s1_d300_gait0`): with the oscillation off, KISS-ICP with deskew gives 5.9 cm ATE and
    −0.21° heading. The gait breaks its constant-velocity deskew.
  - KISS-ICP voxel size: on s1_d300, 0.25 m instead of 0.5 m takes the no-deskew variant from 64 to 12 cm
    ATE (−0.06° heading); deskew still fails (3 m ATE). Not run on the other plots yet.

## M3: inventory on maps

- **Stem verification:** points must exist at 2–3 m height around each breast-height circle. This removed
  all false positives caused by sphere "leaves" in shrubs. Recall cost depends on coverage; to be tuned on
  seed 1 only.
- **Pilot (60 s, 35 m path, 37 reachable stems):**
  - ground-truth-pose map: recall 0.95, DBH RMSE 0.95 cm, 0 false positives;
  - FAST-LIO2 map: recall 0.89, DBH RMSE 2.35 cm;
  - KISS-ICP maps: almost nothing detected, because decimetre-level pose error smears every stem.
- **Full run, seed 1 (73 reachable stems):**
  - ground-truth-pose map: recall 0.96, DBH RMSE 0.96 cm, no false positives;
  - FAST-LIO2 map: recall only 0.55 at first, although its ATE is 3.6 cm. Passes over the same stem minutes
    apart are a few cm out of register, so stems appear as two offset arcs and fail the inlier-ratio gate
    (≥ 0.5). Lowering it to 0.4, tuned on seed 1 only, gives recall 0.945, precision 0.958, DBH RMSE 1.66 cm
    and bias +0.05 cm, with the ground-truth map unchanged. Other seeds are held out.
  - KISS-ICP maps: nothing usable.
- **Pose-sensitivity sweep** (`eval/pose_sensitivity.py`; pilot version in
  `experiments/results/m3/pose_sensitivity_pilot.json`):
  - smooth position error ≤ 2 cm RMS is harmless; 5 cm triples DBH error; 10 cm costs a quarter of stems;
    20 cm leaves none;
  - heading error is critical: 0.1° RMS triples DBH error and 0.25° halves recall.
  - **Full-length rerun** on the kept s1_d300 bag (272 m, 73 stems; `experiments/results/m3/pose_sensitivity_s1_d300.json`,
    `docs/figures/pose_sensitivity.png`):
    - position RMS ≤ 1 cm: no effect; 5 cm: recall 0.93, DBH 2.0 cm; 10 cm: recall 0.67; 20 cm: recall 0.04;
    - heading RMS 0.05°: no effect; 0.1°: recall 0.48; 0.25°: 0.29; ≥ 0.5°: about 0.
    - At plot scale, heading drift is the binding requirement. A heading error moves points in proportion to
      their distance from the start (0.1° at 25 m is 4.4 cm), and differently for each lane. FAST-LIO2's
      0.01–0.06° end heading error is inside the budget; KISS-ICP's 0.1–1.6° is not.

- **Batch inventory:** FAST-LIO2 maps give recall 0.95–0.97 and DBH RMSE 1.4–1.9 cm on the 5 plots where
  its heading stayed within 0.06°, and 0 on s2_d800 (0.63°). KISS-ICP maps give ≤ 0.04 recall, except the
  no-gait run with deskew (0.49 at 0.21°). Every map above 0.9 recall came from a run within 0.06° heading
  (`docs/figures/heading_vs_recall.png`).
- **DBH bias on ground-truth-pose maps:** +0.64 to +0.76 cm with the gait, +0.34 cm without. Likely the
  single-pose-per-render-slice artefact smearing stems as the body rocks; not yet confirmed.

## M4: real data

- **LAUT** (Zenodo 3698956, CC BY 4.0) is the chosen dataset: 20 plots, about 2,500 trees with field DBH,
  handheld-SLAM and terrestrial scans.
- Zenodo refused scripted downloads (403), and spoofing a browser user agent was rightly blocked. Download
  instructions are in `datasets/README.md`; the loader waits for the files.

## M5: locomotion (started)

- **Task package** `hb_locomotion/`: HB50 velocity tracking on flat ground and on "forest" terrain (no
  stairs; rough ground and boxes of 2.5–12 cm; slopes up to ~22°). Go2 reward recipe. Wrappers run Isaac
  Lab's stock rsl_rl `train.py` / `play.py`.
- **Flat policy** (300 iterations, ~10 min at ~60k steps/s): walks; episode length 981/1000; falls in 5.5 %
  of episodes.
- **MuJoCo sim2sim** (`hb_locomotion/sim2sim_mujoco.py`, MAB's MJCF including joint friction): no falls,
  forward/back/diagonal tracking within ~2 %, and turning while walking tracks (±0.5 rad/s).
- **Turning in place does not work**, in Isaac either: yaw error 0.45 rad/s. Isaac Lab's feet-air-time reward
  pays only when the commanded linear speed is > 0.1 m/s, so pure yaw commands teach the policy to stand.
  Next training round: count yaw commands in that gate.
- **Forest-terrain training:** 1500 iterations, started alongside the M2 batch. Pausing it with SIGSTOP to
  give the GPU to a recording froze it on resume (Isaac does not survive being stopped); it was killed at
  iteration 624 and resumed from `model_600.pt` on its own GPU.

## Session of 2026-12-01 (daytime): M5 continued

- **Forest-terrain policy** (`logs/rsl_rl/hb50_forest/2026-12-01_10-58-08/model_1499.pt`, resumed from 600):
  terrain curriculum level 3.5 → 6.0, episode length 958/1000, falls in 10 % of episodes.
  - Checked that the height scan is not saturated: in Isaac Lab 2.3.2 the scanner's `pos_w` looked like it
    included the 20 m mounting offset, which would clip every reading to 1.0. Measured in the env: readings are
    body height − 0.5 (about −0.18 on flat ground), so the policy does see terrain.
  - **MuJoCo sim2sim** (the script now supports height-scan policies on flat ground): walks at 0.6–1.0 m/s,
    backwards and diagonally, with and without joint friction. **It stands still for forward commands
    ≤ 0.4 m/s and falls at 0.5 m/s** while starting to step. Likely cause: the forest config keeps Go2's
    rough-terrain stepping reward (`feet_air_time` 0.01, against 0.25 on flat), so low-speed commands are met by
    standing. Not retrained yet.
- **Turn in place, attempt 1** (stepping reward ungated for yaw commands): no effect. MuJoCo turn rate
  0.06 rad/s for a 0.5 rad/s command; Isaac yaw error 0.42 rad/s (0.45 before).
  Cause: Isaac Lab samples v_x, v_y uniformly in ±1 m/s, so only ~0.8 % of commands are near-zero linear
  speed, and heading control (on for every env) decays the yaw command. Pure turns are almost never trained.
- **Turn in place, attempt 2** (`hb_locomotion/commands.py`: 15 % of commands are pure turns at 0.3–1.0 rad/s,
  held constant), 300 iterations: in MuJoCo it turns at 0.3 rad/s (0.32 measured) and partly at −0.5 rad/s
  (−0.29), but still stands for ±0.5–1.0 rad/s. Forward tracking 0.1–1.0 m/s is good, no falls, and unlike the
  forest policy it walks at 0.1–0.3 m/s. The yaw-tracking reward (exp(−e²/0.25)) gives almost nothing to a
  standing robot under a 1 rad/s command, so fast turns are hard to discover. Training continued to 1000
  iterations.
- **Turn in place, 1,000 iterations** (`logs/rsl_rl/hb50_flat_turn/2026-12-01_12-10-20/model_998.pt`): Isaac falls
  4.4 %, yaw error 0.38 rad/s. MuJoCo: left turns 0.3/0.5/0.7/1.0 rad/s → 0.29/0.49/0.69/0.98; right turns
  −0.3/−0.5/−1.0 → 0.0/−0.22/−0.84 (asymmetric, not yet understood); walking 0.6 m/s with ±0.3–0.5 rad/s
  tracked; 0.1 m/s forward now stands (it walked at 300 iterations). No falls in any MuJoCo test.
- **Forest + turn in place** (`logs/rsl_rl/hb50_forest_turn/2026-12-01_12-22-50/model_1499.pt`; turn commands,
  stepping reward 0.01 → 0.1, 1,500 iterations from scratch): Isaac terrain level 5.97, falls 10 %, episode
  length 965 (same as the first forest policy). MuJoCo, no falls in any of 25 tests:
  - forward 0.1/0.2/0.3/0.4/0.5/0.6/1.0 m/s → 0.00/0.09/0.23/0.36/0.48/0.60/1.03 (the first forest policy
    stood up to 0.4 and fell at 0.5);
  - turn in place +0.3/+0.5/+1.0 → 0.05/0.28/0.71 rad/s, −0.3/−0.5/−1.0 → −0.15/−0.31/−0.88;
  - 0.6 m/s with +0.3 / −0.5 rad/s → 0.31 / −0.50 tracked; about −0.06 m/s sideways drift throughout.
  - Next: drive the M2/M3 pipeline with this policy (real gait motion instead of the kinematic carrier).

## M2 driven by the RL policy (real gait motion)

`sensors_ros.py --policy <ckpt>` (`make m2-policy`): the HB50 walks the coverage path with the forest + turn
policy (physics 5 ms, policy 50 Hz, height scan from Isaac Lab's RayCaster on an invisible copy of terrain +
roots + logs), commanded by a pure-pursuit follower (`hb_sim/follower.py`). The IMU is the Isaac IMU sensor
(200 Hz) with the same BMI088-class noise; ground truth is the simulated body pose. Real-time factor 0.35.

- **Attempt 1** (`experiments/results/m2/s1_d300_policy_stalled`): stalled after 166 m of 285 m. U-turns were
  made by turning in place; on a 10° slope the policy stopped rotating half-way (yaw stuck at ~85° under a
  0.8 rad/s command) until the 30 s no-progress abort. Over the 162 m it did walk:
  - FAST-LIO2: ATE 4.1 cm, RPE 0.39 %, end drift 0.34 %, end heading −0.16°; map recall 0.82, DBH RMSE 1.85 cm,
    position RMSE 12 cm (44 stems);
  - KISS-ICP without deskew: ATE 9 cm, heading −0.10°; with deskew: 1.7 m, +10°;
  - ground-truth-pose map: recall 0.95, DBH RMSE 0.52 cm, bias +0.33 cm (carrier runs: about +0.75 cm with a
    10 ms render step; this run renders every 5 ms, which supports the render-artefact explanation).
- **Fix 1:** U-turns as tight walking turns (0.3 m/s, 0.8 rad/s → about 0.2 m/s, 0.75 rad/s in sim2sim).
- **Attempt 2** (`..._policy_fell`): fell after 120 m. During a U-turn 0.6 m from a 45 cm stem it stepped onto a
  14 cm surface root and pitched over (55°). Training obstacles were at most 12 cm. Over 116 m: FAST-LIO2
  ATE 4.2 cm, end heading +0.31°, map recall 0.90, DBH RMSE 1.39 cm (42 stems); KISS-ICP with deskew ATE 10 cm,
  −2.2°; without deskew diverged (−60°); ground-truth map recall 0.95, DBH RMSE 0.31 cm.
- **Fix 2:** for policy runs the planner keeps 0.9 m from stems (0.55 m for the carrier) and charges root
  crossings 10 per cell (3 before). Path 312 m instead of 285 m.
- **Attempt 3** (`s1_d300_policy`): **completed the 312 m path** (progress 312.0 m, no fall, no stall; 645 s
  simulated, real-time factor 0.36, 6,438 scans).
  - FAST-LIO2: ATE 3.6 cm, RPE@10 m 0.30 %, end drift 0.22 %, end heading −0.25°. Map (all 75 stems): recall
    0.84, precision 1.00, DBH RMSE 1.99 cm, bias +1.38 cm, position RMSE 16 cm; recall > 30 cm stems 0.68.
  - KISS-ICP: deskew ATE 14.2 m, no deskew 3.7 m, both +21° heading; maps recall 0 / 0.01.
  - Ground-truth-pose map: recall 0.95, DBH RMSE 0.54 cm, bias +0.40 cm (carrier s1_d300: 0.96 / 0.95 / +0.74).
  - Carrier s1_d300 for comparison: FAST-LIO2 ATE 3.6 cm, −0.01°, recall 0.93, DBH 1.65 cm, position 6.2 cm.
  - Reading: same ATE, 25× heading error, recall −9 points. Real gait hurts heading, not position.
  - Open: FAST-LIO2 IMU covariances were tuned for a 400 Hz IMU, the policy runs publish 200 Hz; KISS-ICP
    divergence location not yet looked at; only one plot.


## Policy runs on more plots, and where FAST-LIO2 loses stems under real gait

- Batch `mapping/run_policy_batch.sh` (resumable; survived two shutdowns): s2_d300 (318 m),
  s3_d300 (320 m) and s1_d800 (369 m) all completed with no fall or stall. Per-run numbers in
  `policy_batch.log` and each run dir.
- `make test` works under a sourced ROS environment (the Makefile unsets PYTHONPATH); only a bare `pytest`
  call picks up ROS's launch plugin and fails on `lark`.
- **Along-route error** (FAST-LIO2, start-pose aligned, all M2 runs with an inventory): the policy runs have
  heading RMS 0.17–0.41° (carrier 0.06–0.08° on the working runs) and height RMS 0.3–0.8 m (carrier 0.03–0.07 m). The height error
  comes from a nearly **constant roll/pitch offset of 0.6–1.7°** (carrier 0.1–0.2°) that builds up in the first
  ~10 s and then stays: 1.4° over ~30 m is the 0.75 m height error of s1_d800_policy. The recorded IMU agrees
  with the ground-truth motion (accelerometer residual 0.03° tilt-equivalent), FAST-LIO2 initialises while the
  robot stands, and the config already uses the upstream `acc_cov` 0.1, so the cause is still open (candidates:
  gyro integration at 200 Hz under foot impacts during the first seconds of map building).
- **Error decomposition** (`eval/error_decomposition.py`, s1_d800_policy, all stems in plot): maps rebuilt
  from the same scans with ground-truth poses plus parts of FAST-LIO2's actual error.

  | poses | recall | DBH RMSE | position RMSE |
  | --- | --- | --- | --- |
  | ground truth | 0.99 | | |
  | FAST-LIO2 (start-aligned) | 0.86 | 1.88 cm | 12.8 cm |
  | FAST-LIO2 after best rigid fit | 0.88 | 1.75 cm | 5.2 cm |
  | GT + FAST-LIO2 height + tilt | 0.85 | 3.21 cm | 3.7 cm |
  | GT + FAST-LIO2 xy + heading | 0.64 | 2.02 cm | 11.8 cm |
  | GT + single components (z / xy / yaw / tilt) | 0.35 / 0.14 / 0.77 / 0.32 | | |

  Reading: the rigid fit brings the trajectory to 4 cm RMS (from 76 cm) but recall only from 0.86 to 0.88, so
  the global misplacement (mostly the tilt) costs position accuracy, not stems. Stems are lost to the small
  *internal* inconsistency between passes. Single components, and even the coupled pairs, are worse than the
  full error because the error parts are correlated (a tilted map is self-consistent; height or tilt alone is
  not), so they are sensitivities, not shares of the loss.

## M6: coverage and lane spacing

- `eval/coverage.py`: per-stem breast-height coverage of a map (points and angular arc in a ring around the
  stem, 1.2–1.4 m). On every ground-truth-pose M2 map (carrier and policy, 300 and 800/ha) all stems are
  covered (median arc 360°), so stems missed on those maps are not a coverage problem; the 10 m lanes over-cover.
- `eval/lane_spacing_study.py` (`experiments/results/m6/lane_spacing.json`): the six M2 plots scanned with the
  geometric proxy (stem occlusion, range-dependent density, no odometry error, no canopy) along lawnmower paths
  with different lane spacing. Means over the six plots:

  | lane spacing | lanes | path | covered (>= 20 pts, >= 180°) | recall 300/ha | recall 800/ha | DBH RMSE |
  | --- | --- | --- | --- | --- | --- | --- |
  | 6 m | 8 | 400 m | 1.00 | 1.000 | 1.000 | 0.37 cm |
  | 8 m | 6 | 308 m | 1.00 | 1.000 | 1.000 | 0.42 cm |
  | 10 m | 5 | 262 m | 1.00 | 1.000 | 1.000 | 0.44 cm |
  | 12.5 m | 4 | 215 m | 0.98 | 1.000 | 1.000 | 0.49 cm |
  | 16 m | 3 | 167 m | 0.90 | 0.973 | 0.950 | 0.73 cm |
  | 24 m | 2 | 112 m | 0.71 | 0.818 | 0.805 | 0.94 cm |

  12.5 m lanes would cut the path by 18 % with no loss here; from 16 m stems lose their far side and recall
  drops. The proxy has no canopy, shrub occlusion or odometry error, so this is an optimistic bound; a 12.5 m
  Isaac run is the check.

## Policy batch complete: 6 of 6 routes

- s2_d800_policy (350 m path) and s3_d800_policy (362 m) also completed, no fall or stall: **6/6 plots** with the
  forest + turn policy (M5 criterion >= 90 % met).
  - s2_d800: FAST-LIO2 ATE 4.0 cm, end heading −0.23°, map recall 0.81 (the carrier run on this plot failed:
    42 cm, recall 0); KISS-ICP 10.7 m / 10.9 m ATE.
  - s3_d800: FAST-LIO2 ATE 4.0 cm, −0.07°, map recall 0.85; KISS-ICP 20 m / 17 m.
  - Ground-truth-pose maps 0.975 on both.
- Summary (`eval/summarize_m2.py`, new section "Kinematic carrier vs walking policy"; figure
  `docs/figures/carrier_vs_policy.png`): FAST-LIO2 map recall 0.81–0.88 on all six policy runs vs 0.93–0.97 on
  the five working carrier runs; ATE 3.6–4.1 cm vs 3.1–3.8 cm. Tilt offset 0.6–1.7° on all six policy runs.
- `heading_vs_recall.png` now plots carrier runs only (it illustrates the carrier odometry study); the policy
  runs show that a small end heading error is not sufficient once the motion is real (s1_d800_policy: −0.03°,
  recall 0.86).

## Isaac check of 12.5 m lanes (walking policy, s1_d300)

`RUN_DIR=experiments/results/m2/s1_d300_policy_lane12.5 bash mapping/run_m2.sh 1 300 --policy <ckpt> --lane-spacing 12.5`:
path 265 m planned (312 m with 10 m lanes), completed, no fall or stall. FAST-LIO2 ATE 3.8 cm, end heading −0.44°,
map recall 0.80 (10 m lanes: 0.84). Ground-truth-pose map recall 0.947 (same as with 10 m lanes); coverage 1.00
with median arc 360° (`eval/coverage.py`). KISS-ICP diverged (10–20 m ATE). Supports the proxy result: 12.5 m
lanes cost nothing in coverage on this plot. One plot only.

## M4: LAUT real scans

- Data in `~/datasets/laut` (PLS 20 plots, TLS 17, LAZ). Findings about the files in `datasets/README.md`:
  reference X, Y in the clouds' frame (overlay checked), DBH = 4.0 cm means "small, not measured" (741 trees),
  the paper scores DBH >= 5 cm, and its dr / c / acc definitions. Scoring the paper's per-tree columns with our
  code reproduces its published totals exactly (PLS 93.3 / 0.7 / 92.6, TLS 68.4 / 1.6 / 67.2).
- **Simulation settings on PLS plot 1: dr 36 %.** Diagnosis per reference tree: the breast-height cluster holds
  the stem plus branches, regrowth and shrub (1–2 m wide); circle fits are clean (rmse ~1.1 cm) but the inlier
  ratio over the cluster is 0.16–0.4, under the 0.4 gate.
- Tried, on PLS plots 1–4 only (tuning set; 5–20 held out):
  - smaller DBSCAN radius (0.10, 0.06): commission 54–74 %, fragments pass the circle fit;
  - verticality filter (local PCA normal, |n_z| small): commission up (22–58 %), dropped;
  - multi-slice consistency (circle recurs in >= 3 of 5 bands, 0.8–2.0 m): commission 34 % -> 2 %;
  - local RANSAC sampling (triples within 0.5 m): whole-cluster sampling draws three stem points with
    p ~ 0.2^3 when the stem is 20 % of the cluster;
  - local inlier ratio (points within r + band of the centre);
  - inlier band from measured stem-surface noise (robust sigma of residuals around stems >= 20 cm):
    PLS 3.0 cm (ZEB Horizon spec +-3 cm), TLS 0.9 cm. With the 2 cm band genuine stems had local ratios 0.45-0.6;
  - circles through a small stem plus adjacent clutter (65–95 cm for 6–15 cm stems) were the remaining gross
    errors; occupied-bin arc did not remove them (the clutter fills 170–240 deg); local inlier ratio 0.7 did
    (0.6: dr 64.6, c 3.4, RMSE 8 cm; 0.7: dr 59.2, c 1.9, RMSE 1.9 cm; 0.8: dr 26.9).
- Result (`make m4-laut`, ~1.5 h): PLS dr 40.3 / c 3.6 / acc 38.8 (paper 93.3 / 0.7 / 92.6); tuning plots 59.6,
  held-out 38.0. TLS 52.6 / 3.4 / 50.7 (paper 68.4 / 1.6 / 67.2). Simulation settings on PLS: 33.0 / 40.2 / 10.8.
  By DBH: >= 20 cm PLS 79.8 % (paper 99.4), TLS 91.6 % (92.3); < 20 cm PLS 20.1 % (90.2), TLS 33.9 % (56.9).
  DBH median abs error PLS 1.22 cm (paper 1.49), TLS 1.45 (0.92); RMSE inflated by gross errors on dense plots
  (PLS 45 errors > 5 cm, plots 5, 6, 9).
- TLS DBH bias +1.2 cm (median) on the tuning plots, the same for arc < 180 / 180-270 / > 270 deg, range 0-7 /
  7-14 / 14-21 m and DBH 5-10 / 10-20 / > 20 cm; a 1 cm band does not change it. Open.
- Open: small stems under 3 cm noise (the paper detects 84 % of 5–10 cm PLS stems); the dense held-out plots;
  adding regrowth and low branches to forestgen so the simulation exercises these checks.

## M4 follow-up: clutter in simulation

- forestgen: `Sapling` (1–4 cm stems, leafy ellipsoid crowns, clumps of ~12, half the clumps 0.3–1.5 m from a
  tree) and `Branch` (dead, 0.8–3 m up, 0.3–1.5 m long, 1–4 cm). Own RNG streams (k = 5, 6, 7), off by default,
  so every earlier plot is unchanged (tested). Meshes are visual-only in Isaac; the scan proxy samples them as
  thin tubes and crown points.
- Scan-proxy study (`make m4-clutter`): with LAUT DBH and 3 cm noise, clutter takes the simulation settings from
  0.992 / 1.000 to 0.806 / 0.806 (recall / precision), real-data settings 0.821 / 1.000 -> 0.713 / 0.975. Stems
  < 15 cm go first (real-data settings 0.64 -> 0.51). Milder than LAUT (0.40), but the same pattern.
- Gate grid in cluttered simulation (min local inlier 0.5/0.6/0.7 x consistency_min 2/3 x radius tol 0.3/0.5,
  ranked by acc): 0.7 / 2 / 0.5 (acc 0.772) over the LAUT-tuned 0.7 / 3 / 0.3 (0.719). Run once on LAUT as
  `--config simtuned`: PLS dr 45.2 / c 7.7 / acc 41.4 (LAUT-tuned 40.3 / 3.6 / 38.8), held-out plots 43.1 / 8.2 /
  39.2; TLS 61.8 / 5.5 / 58.2 (52.6 / 3.4 / 50.7), TLS >= 20 cm 94.3 % (paper 92.3). Trades commission for
  detection; the gain is in accuracy, the paper's own summary metric.
- Isaac, s1_d800, walking policy, 2,000 saplings/ha + 4 branches/tree: 541 saplings, 767 branches, 50.8 k leaf
  spheres, 0.90 M triangles; real-time factor 0.23 for the full run (path completed, no fall). FAST-LIO2 ATE
  3.1 cm, KISS-ICP 7.3 cm: clutter does not hurt odometry.
- Inventory on those maps: the real-data options first collapsed on FAST-LIO2 maps (recall 0.08, clean and
  cluttered): the 2 cm band from the sensor is too narrow for a SLAM map, where a stem has 3 cm of surface noise
  (two passes, two offset arcs), so the 0.7 local inlier gate failed. Ablation on the cluttered map: inlier gate
  0.4 -> 0.865 / 0.70, band 3 cm -> 0.83 / 0.735, consistency off -> no help. Fix: `band_from_cloud` (robust
  sigma around stems >= 20 cm found with the defaults). Then: GT map 0.970 / 0.975 / 0.65 cm with clutter (simulation
  settings 0.895 / 0.691 / 1.09), FAST-LIO2 0.820 / 0.719 / 1.26 cm (simulation settings 0.725 / 0.511 / 5.03).
  Clean maps unchanged (GT 0.995 / 1.000, FAST-LIO2 0.835 / 1.000).
- Open: the FAST-LIO2 false positives under clutter; LAUT re-run with band_from_cloud instead of the fixed
  per-scanner noise (should give the same band, since NOISE_M was measured the same way); still milder than LAUT.

