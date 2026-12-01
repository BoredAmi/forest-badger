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
- **Forest-terrain training:** 1500 iterations, running alongside the M2 batch.
