# Limitations and sim-to-real gaps

The simulation numbers in this repo are upper bounds under the assumptions below. Each entry says what is
simplified, which way it biases the results, and what would close the gap.

## Sensor model (Isaac Sim 5.1 RTX LiDAR, Hesai XT32 profile)

| Simplification | Effect on results | Closing the gap |
| --- | --- | --- |
| No motion within a render frame. Each 10 ms slice of the sweep is rendered from the pose at the end of the step (Isaac warns that MotionBVH, in-frame motion, is off), while the published per-point times are continuous. So a point's geometry corresponds to a pose 0–10 ms (mean 5 ms) after its timestamp. | Small in translation (≤ 6 mm at 0.6 m/s) but not in turns: 0.6 rad/s × 10 ms = 0.34°, which is 6 cm at 10 m. Seed-1 check, ground-truth map with the trajectory shifted: −10 ms gives 69/73 stems and DBH 0.89 cm (closer to the render pose), 0 gives 70/73 and 0.96 cm, +10 ms gives 5/73. Every method and map sees the same data, so comparisons stay fair, but LIO in turns is slightly penalised. | Snap per-point times to their render step, enable MotionBVH, or render at 5 ms. |
| LiDAR-IMU timing (from the experiment above). | A 10 ms timing error is enough to wreck the map in turns. | Time-sync the real sensors to well under 5 ms (PTP or hardware sync), or estimate the offset (e.g. LI-Init). |
| Per-point timestamps are reconstructed from azimuth. Isaac 5.1's scan buffer returns timestamps for only half of the points (a buffer-size bug). | Validated against the real half: < 30 us error. Negligible. | Use the real timestamps once the bug is fixed (the code switches automatically). |
| Perfect LiDAR-IMU time sync and known extrinsics. | Optimistic for FAST-LIO2, which also has a known extrinsic here. | Add a timing offset and an extrinsic error, then measure sensitivity. |
| Clean returns: no multi-echo, no mixed pixels at stem edges, no intensity-dependent dropouts. | DBH likely optimistic. Mixed pixels bias real DBH upward by mm to cm. On LAUT TLS this pipeline overestimates DBH by about +1.2 cm (median), constant over range and arc seen; not the DTM, band or fit (see progress notes); on the same stems our TLS DBH exceeds our PLS DBH by 1.95 cm, while the paper's differ by 0.2 cm, outlier removal and finer voxels do not change it; cause open. In simulation, pass-to-pass blur on FAST-LIO2 maps adds about +0.7 cm. | Edge-noise ablation. |
| Stem-surface noise. The simulated XT32 maps are about as clean as a static scanner (LAUT TLS: 0.9 cm robust sigma around stems); a handheld SLAM map (LAUT PLS, ZEB Horizon) has 3.0 cm. | Confirmed in simulation: the Isaac FAST-LIO2 maps have 2.9–3.2 cm against 1.6 cm with ground-truth poses, so a band set from the sensor spec rejects most stems; `band_from_cloud` measures it on the map. At 3 cm a 5–10 cm stem is a blob, not a ring: this pipeline detects 9 % of them on PLS. | Noise ablation on the simulated maps at 1–3 cm; a better small-stem detector. |
| IMU noise from a BMI088-class datasheet, white noise plus bias random walk. No temperature effects, vibration rectification or scale errors. | Optimistic IMU, mainly helping FAST-LIO2. | Larger biases and scale factor; a vibration spectrum from a real HB50. |

## Scene (forestgen)

| Simplification | Effect | Closing the gap |
| --- | --- | --- |
| No canopy or branches. Crowns are omitted because solid crown shapes would block far more LiDAR than real foliage. | No upward clutter, and no occlusion from low branches. The XT32's ±16° field of view sees few crowns near the robot. | Porous crown models (leaf instancers), dead lower branches. |
| Shrubs are clusters of 4–12 cm spheres. | Too regular. Single "leaves" look like thin stems in the breast-height slice (handled by stem verification, see below). | Leaf and branch geometry from a plant generator. |
| No regrowth, low branches or dense understorey at breast height. | The largest gap found on real scans (M4): on LAUT a stem's breast-height cluster is 1–2 m wide with branches and regrowth, only 15–40 % of its points are on the stem; with the simulation settings the pipeline found a third of the stems with 40 % false positives. | Done in part: forestgen has optional regrowth saplings (leafy crowns) and dead low branches. With them the simulation reproduces the failure (simulation settings, Isaac FAST-LIO2 map: precision 0.99 -> 0.51) though milder than LAUT, and gates chosen there beat the LAUT-tuned ones on real scans. Still missing: shrubs with real leaf geometry, live branches, ivy. |
| Stems are smooth meshes with ±3 mm bark noise, taper, root flare and lean, but no forks, wounds, moss or ivy. | DBH optimistic for irregular stems. | Forked stems; per-species bark profiles. |
| Rigid, dry, static world: no wind, no wet surfaces, no soft ground. | Static scene favours SLAM. | Wind sway on crowns and stems; terrain compliance (M5). |

## Platform

| Simplification | Effect | Closing the gap |
| --- | --- | --- |
| Kinematic carrier (M2): the body follows a planned path with gait-like oscillation (±1.5° roll, ±1° pitch, 1.2 cm bounce at 1.8 Hz); no slips, foot impacts or stumbles. | Separates odometry error from locomotion error. Real gait impacts are sharper (IMU spikes). | M5: done on all six plots (`make m2-policy`, 6/6 routes completed). The first policy walked on three legs: FAST-LIO2 ATE unchanged (3.6–4.1 cm) but map recall 0.81–0.88 against 0.93–0.97. The trotting policy brings it to 0.88–0.97 (mean 0.936); see [results](results.md#with-the-trotting-policy). |
| The walking policy only trots at cruise speed (about 0.5 m/s and up). At slower commands and in turns in place it shuffles with low steps (about 3 cm foot clearance) or stands. | The route is shaped around it: wide lane-end turns, thick roots (> 12 cm), saplings and shrubs treated as obstacles, out-and-back tips trimmed. Paths are longer near obstacles, and the robot can cut sharp V-turns by about 1 m (cross-track p99 about 1.7 m in the kinematic follower model); the closest pass to a sapling stem in the final runs was 0.15 m, planned 0.4 m. An earlier planner let it stumble onto a 21 cm log (28.9° tilt), which cost that FAST-LIO2 map a quarter of its stems. A real robot would need slow stepping for tight spots. | Retrain with a foot-clearance reward and more low-speed and turn-in-place commands, then drop the planner workarounds. |
| The robot body does not occlude the LiDAR. The sensor sits 0.15 m above the body and the XT32's lowest beam is at −16°. | None for this mount. | Check against a real mount (some mounts tilt the sensor to see the canopy). |

## Odometry evaluation

- **KISS-ICP default deskew.** KISS-ICP's constant-velocity deskew performed worse than no deskew on the
  gaited carrier (pilot: 5.5 % vs 1.75 % end drift). The gait ablation run (`s1_d300_gait0`) tests whether
  the gait oscillation is the cause. Both variants are reported, and neither is tuned further.
- **KISS-ICP pose time.** KISS-ICP does not document which instant within a scan its pose refers to. The
  evaluation tries scan start, middle and end and reports the best, so a timing convention is not counted
  as drift.
- **Map frame.** Estimates are placed in the world frame using the ground-truth start pose only, as if the
  robot started from a surveyed plot marker. Nothing after the start is corrected.

## Inventory

- **Stem verification.** Points must exist at 2–3 m height around each breast-height circle. This rejects
  the sphere-shrub false positives but costs recall where few points reach 2–3 m (short paths, occluded
  stems).
- **DTM.** Lowest point per 1 m cell. It is fine on these gentle slopes (5° plus micro-relief); steep or
  cluttered real plots need CSF or similar. LAUT (10–51 % slope) was run with it unchanged.
- **Real-data options were chosen on four plots.** On LAUT PLS, dr 59.6 % on the tuning plots 1–4 but 38.0 % on
  the 16 held-out plots, which include dense plots of small stems the tuning plots under-represent.
- **Small stems.** On real scans this pipeline detects 20–34 % of stems below 20 cm DBH (the dataset paper
  57–90 %); above 20 cm 80–92 % (paper 92–99 %). Inventory numbers from simulation (95–100 %) do not transfer.
- **Scoring region.** "Reachable" stems are those within 8 m of the driven path. All-plot recall is
  reported alongside.
