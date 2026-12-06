# PUSHPAK · Evidence

Every number PUSHPAK quotes, how it was measured, and where the data lives. If a number is not in this file, it is not a PUSHPAK claim.

**Rule.** Simulation results are measured; hardware is designed and priced, not yet built. Blue in our figures means measured in simulation; dashed or orange means designed or planned.

## Test setup

- ArduPilot SITL Copter 4.4.4 (`865cffa5`), Gazebo Harmonic, ROS 2 Humble, MAVROS 2.14.0, robot_localization 15-state EKF, running in one Docker image (`Dockerfile`, pins in README §1).
- Hosts: an RTX 3050 laptop GPU (6 GB) for the September runs (E1–E19); HELIOS, an RTX 4070 laptop GPU, for the simulation runs from 28 Nov (E22–E25, E29, E31), with Gazebo's sensor rendering on that GPU.
- Real-time factor is stated per run and measured from the bag with `tools/eval_bag_sessions.py`: simulated time over wall time, from `/clock` where it was recorded, otherwise from the odometry header stamps. "Median" means the median over 10-second windows; the start-up seconds are always slower.
- The drone never sees simulator truth. Truth (`/sim/ground_truth/odom`) feeds only the radar emulator and offline scoring (invariant I-8).
- The simulated radar is truth body velocity plus white noise (σ 0.15 m/s) and an optional injected bias. It is an emulator, not a radar model.
- About a dozen named, logged runs between 26 and 29 Sep 2026, and more on HELIOS from 28 Nov 2026, each named in its row. Bags, CSVs and recordings are kept on the team drive and on HELIOS, not in git.
- From 6 Dec, flights run through `tools/fly.sh`: gateway, simulation and recorder start and stop in a fixed order, a setting changed for one flight is restored afterwards, and the settings and outcome are kept in `bags/NAME_flight.txt`.
- Speed is scored with `tools/eval_speed_tracking.py`: true speed from differentiated true positions; the delay of each velocity signal is the shift (10 ms steps) that best lines up its speed curve with the true one; the surge period is the strongest oscillation between 0.15 and 1 Hz once a 5-s average is removed.
- Detections are scored against the world file with `tools/eval_detections.py`: each detection is matched to the nearest true victim within 2 m; the drone's true track and the perception crops (matched by image stamp) show whether a victim was flown over, seen, and published.
- Four results are not simulation and are marked so: E10 (two real laptops), E20 (an offline dataset test on an RTX 4070 laptop GPU), E21 (a bench check with a real camera) and E26 (the detector profiled on a hosted Qualcomm board).

## Results

| # | Date | Result | Value | Source |
|---|---|---|---|---|
| E1 | 28 Sep | Position error with no GPS, lawnmower search, radar bias 0 | **mean 0.58 m, max 0.80 m, final 0.76 m** (absolute error, 72 s window); 10/10 waypoints in 62.3 s (kinematic model 60.3 s) | bag `phase4_lawnmower_2026-09-28`, track CSV; real-time factor 1.00 in every 10-s window (checked 29 Nov) |
| E2 | 28 Sep | Same run, drift within the window | mean 0.30 m, max 0.51 m, final 0.47 m | same CSV, column `d_m` |
| E3 | 28 Sep | Same run, speed actually flown | commanded ≤ 0.70 m/s; 1-second speed up to 1.30 m/s, surging with a ≈ 4 s period | same CSV (truth) |
| E4 | 27 Sep | Hover gate, 60 s, radar bias 0 / 0.05 / 0.10 m/s | drift 0.280 / 3.196 / 6.193 m vs predicted 0 / 3 / 6 m; slopes 0.31 / 3.33 / 6.33 m/min; yaw offset ≤ 0.02°; ToF height 1.41–1.69 m. Velocity uncertainty Tr(Σv) median **0.0203**, max 0.0232 m²/s² in all three runs: identical with and without the bias, so the filter's covariance cannot see a constant bias | `gate_b0xx_drift.csv`, `gate_results.txt` (output of `tools/eval_hover_gate.py`), README §17 |
| E5 | 27 Sep | Hover gate with the shared noise removed (each bias run minus the bias-0 run; same seed) | bias-driven movement 2.999 m and 6.054 m vs 3.000 and 6.000 m; fitted rates 0.0500 and 0.1001 m/s; the drone's own estimate differed between runs by only 0.009 m and 0.074 m | same CSVs, `docs/ODOMETRY_ANALYSIS.md` |
| E6 | 27–28 Sep | Radar fault → velocity uncertainty Tr(Σv) | healthy median 0.020, max 0.023; 0.094 at 0.5 s, 0.185 at 1 s, 0.42 at 2 s, 2.2 at 5 s, 8.4 at 10 s; back to 0.023 within 2 s of the radar returning | radar-fault runs, README §17 |
| E7 | 27 Sep | FS-4: brain process killed after a 53 s hover | LAND commanded **1.05 s** later; disarmed 5.1 s after that | bag `fs4_land_2_2026-09-27` |
| E8 | 28 Sep | FS-2 isolation, phases A–E | true movement 0.03 / 3.73 / 0.13 / 4.84 / 0.23 m; isolation about 2.0 s after the liveness publisher stopped; resumed at waypoint 3 | FS-2 run, README §18 |
| E9 | 29 Sep | Telemetry live, three peers (drone, gateway, Rust peer) | gateway killed: the drone kept searching (5.9 m in 8 s); last peer killed: FS-2 decided 0.05 s after the peer list emptied and held within 0.10 m for 6 s; one survivor sent three times showed once | live run 29 Sep 00:35 |
| E10 | 26 Sep | T-1: two real laptops (Ubuntu + Mac), laptop-hosted hotspot, no router or broker (**hardware**) | peer loss detected in **1.78 s**; phone hotspots and campus Wi-Fi block device-to-device traffic | `docs/ZENOH_TWO_LAPTOP_TEST.md` |
| E11 | 28 Sep | Gateway + dashboard against the Rust peer | link ONLINE at 0.5 s; one oversize and one id-mismatch message rejected; 26 heartbeats from the Rust peer | README §18 |
| E12 | 29 Sep | Detection flight 1 (real-time factor **0.74**, median 0.74) | **Corrected 29 Nov.** In the recorded part of the flight, **2 of 3** found: victim_01 (first-fix error 1.12 m) and victim_02 (0.44 m). victim_03 was never in view: the recorded track came no closer than 1.80 m to it. 5 detections published. Of the 26 crops, 20 were saved during takeoff, before the recording started, and cannot be placed; of the other 6, 5 were published and 1 was dropped for stale odometry. The earlier "3/3, first-fix error 0.14–0.44 m" is not supported by the bag | bag `phase5_detect` (reindexed), crops folder, `tools/eval_detections.py --crops --track` |
| E13 | 29 Sep | Bare-ground run (false alarms), real-time factor 0.95 (median 1.00) | **0** detections in 93 s. The drone flew over all three figure spots (closest 0.01–0.13 m) with perception running (YOLO loaded 7 s before the recording; 2,849 perception log lines during it), so the figures were absent from the scene in this run; how they were removed is not recorded | bag `phase5_bare` (`/detections/survivor` recorded, empty), launch log `phase5_bare_2026-09-29_sitl_run.log` |
| E14 | 29 Sep | Run R1 | **Corrected 29 Nov.** The bag holds three flights (gaps of 609 s and 56 s). Flight 1: **3/3**, 34 detections, first-fix error 0.41–0.82 m, latest-fix 0.22–1.57 m, real-time factor 0.79 (median 0.71). Flight 2: guidance ran for 7.5 s, 1/3. Flight 3: **3/3**, 34 detections, first-fix 0.46–0.82 m, latest-fix 0.19–0.86 m, real-time factor 0.93 (median 1.00). "84 detections" was 34 + 16 + 34. The dashboard in the video (41 / 84 / 67 %, latest-fix 0.37–1.61 m) matches none of the three: the video comes from a later flight that was not recorded | bag `phase5_R1_2026-09-29`, `tools/eval_detections.py --track`; recording `pushpak_R1_2337.mp4` (dashboard values only) |
| E15 | 29 Sep | Offline rotation sweep, 24 rotations (clean images, 3 decals × 96 body angles) | plain YOLOv8n **164/288** above 0.40; 24 rotations (15° steps) **288/288**, lowest 0.82 (victim_02 at 67.5°) | `tta_sweep.csv`, `tools/eval_tta_sweep.py` (Raunak) |
| E16 | 29 Sep | Detection time, 12 rotations, RTX 3050 laptop GPU | **75–77 ms** per frame (Gazebo GUI and recording running) | perception_node log |
| E17 | 2 Oct | Automated tests on `arch/v2` 3329075 | 91 pass: pushpak_brain 32, perception 46, gateway 6, Rust 5 + 2 | LOQ container run |
| E18 | Sep | Docker image rebuilt on a second machine | stack rebuilt and ran; the image also builds on an RTX 4070 laptop (2 Oct) | `Dockerfile` |
| E19 | 2 Oct | Offline 12 vs 24 rotations, same images, one process, RTX 3050 laptop GPU | **12 rotations (flight setting): 288/288**, lowest 0.69 (victim_02 at 22.5°), 26 of 288 below 0.80; 24 rotations: 288/288, lowest 0.82, reproducing E15 within 0.001; model call median **35.2 ms vs 71.0 ms** | `tools/eval_tta_12v24.py`, `tta_sweep_12v24.csv` |
| E20 | 4 Oct | Fire and smoke detector, D-Fire test split (**offline, not simulation**) | YOLOv8n from COCO weights, fine-tuned on the D-Fire training split. 4,302 test images, 5,186 boxes: **smoke mAP50 0.809** (P 0.784, R 0.762, mAP50-95 0.492; 2,311 boxes in 2,077 images), **fire mAP50 0.697** (P 0.691, R 0.633, mAP50-95 0.364; 2,875 boxes in 1,113 images); both classes mAP50 0.753, mAP50-95 0.428 | `tools/hazard_dfire.yaml`, run `runs/hazard/dfire_y8n` and `dfire_y8n_test` (weights and curves on the team drive) |
| E21 | 4 Oct | Bench check: real camera, real person (**hardware**) | Laptop webcam, one person lying on the floor in dim light, YOLOv8n person class on a laptop, overlay rate 8–11 fps; the flight controller (HAKRC F405 V2, Betaflight 4.5.1) supplied roll, pitch and heading live over USB. A box was on screen in **about 55 %** of the 625 recorded frames (20.9 s); longest gap about 0.7 s; one person sometimes drew two boxes | screen recording on the team drive (Kanishk's bench script) |
| E22 | 28 Nov | Baseline on HELIOS: one scout, `swarm.sdf`, headless (no Gazebo GUI), single launch | real-time factor **1.00** (median; 0.93 over the whole run including start-up); every node once, one `cmd_vel` publisher (I-3); **3/3** found, 3 survivor IDs, 34 detections, all 34 crops published (none dropped); first-fix error 0.45 / 1.63 / 0.83 m, latest-fix 1.00 / 0.56 / 0.19 m (victim_01 / 02 / 03); true track covered the box (52 m) | bag `p04_helios_baseline_2026-11-28`, crops, launch log; `tools/eval_bag_sessions.py`, `tools/eval_detections.py --crops --track` |
| E23 | 28 Nov | FS-2 long hold, earthquake world (the gateway was not started: an operator error, kept as a measurement) | FS-2 isolated 0.06 s after takeoff and held zero velocity for the whole run; with no position fix the drone wandered within a **0.85 × 0.66 m** box over 167 s of simulated time (true track). Real-time factor 0.83 (median); the Gazebo GUI may have been open | bag `h1_collapse_flight1`, launch log |
| E24 | 29 Nov | Earthquake world `collapse.sdf`: rubble, three figures (victim_02 partly covered by debris), fire, water and a downed wire; one scout, headless; the search only (92.5 s of simulated time) | real-time factor **1.00** (median over the whole recording); 10/10 waypoints; **3/3** found, **including the partly covered figure**; 24 detections, all published, **0 false**; first-fix error 0.78 / 0.84 / 0.94 m (victim_03 / 02 / 01), latest-fix 0.31–0.67 m; true track covered the box (49 m); no crash during the search | bag `h1_collapse_flight2` with `--window 1795895300 1795895396`, crops, launch log; world checked by `tools/check_world.py` |
| E25 | 29 Nov | Same run, the 20 minutes after the search (the recording was left running) | After the last waypoint the scout held zero velocity on dead reckoning and drifted about 3.5 m into the rubble. While hovering beside it, the detector reported **7 false people** at 40–54 % confidence (one false survivor pin). **19.6 min** after the search it struck the rubble and ArduPilot disarmed it (`Crash: Disarming: AngErr=62>30`); FS-5 stopped the setpoints | same bag outside the window, launch log `h1_collapse_flight2_sitl_run.log` |
| E26 | 30 Nov | The flight detector on the sponsor's chip: YOLOv8n, 416 × 416, on a hosted Qualcomm Dragonwing RB3 Gen 2 (QCS6490) through Qualcomm AI Hub (**hosted hardware, not simulation**) | INT8, every layer on the NPU, boxes and scores as separate outputs: **4.1 ms** per image and **57.9 ms** for the 12-rotation flight batch (median of 100 runs, 2 Dec). Float runs on the GPU: 54.9 ms and 191.0 ms. Model time only. The first INT8 build (30 Nov, 5.5 / 59.4 ms) detected nobody (E30) | `bags/aihub/` on HELIOS (profiles, run log, summary CSV); `tools/aihub_profile.py`, `tools/aihub_summary.py`; job IDs in the section below |
| E27 | 30 Nov – 6 Dec | Automated tests, HELIOS container | **194 pass** (6 Dec, measurement 9 branch): pushpak_brain 32, perception 46, tools 109 (gateway 6, world checker 10, bag tools 10, AI Hub tools 8, site world 19, INT8 accuracy 15, AI Hub profile 5, speed tracking 14, flight script 9, real images 13), Rust 5 + 2; 3 ONNX tests skip in the container (no `onnx` there) and pass in the AI Hub venv. Earlier: 181 (6 Dec, measurement 11b), 175 (6 Dec, measurement 2), 152 (2 Dec, measurement 11), 138 (2 Dec, site world), 119 on 5319d69 (1 Dec); the 111 tests on 3d6c97e passed before and after the container repair noted under E26 (30 Nov) | container runs, 30 Nov to 6 Dec |
| E28 | 1 Dec | Command-post planner on a test snapshot: 8 survivors, 5 hazard zones, 12 structures, 2 rescue teams. The snapshot is built offline from the site world's layout, so the detections are perfect; this tests the planner, not the drones | Scores 72, 66, 55, 53, 51, 50, 43, 42, each with written reasons; s5, s6 and s7 inside collapse zones; every survivor reachable, routes 4.1–15.0 m against straight lines of 3.8–12.7 m; two-team plan proven optimal by CP-SAT (objective 394,852, equal to an exhaustive check of all 256 team assignments); whole plan 0.46 s on a MacBook Air. 22 tests pass | `python3 -m command_post.planner.cli plan command_post/planner/tests/fixtures/site_snapshot.json`; `python3 -m pytest -q command_post` |
| E29 | 1 Dec | Large earthquake site `site.sdf`, first search: 8 victims, 3 damaged buildings (N1 roofless, S1 collapsed into a mound, E1 standing with a cracked wall), 5 hazard types (fire, smoke, water, downed wire, gas leak), 2 decoys (a person-shaped dark slab, a warm object). The scout took off from the command-post pad and searched the open part: a 7 × 8 m box where nothing is taller than 0.30 m, with 4 victims inside | Real-time factor 0.97 from /clock (10-s windows median 1.00, min 0.68); 14/14 waypoints, 100 s after takeoff; **4/4 found, including the partly covered victim_02**; first-fix error 0.31–0.87 m, latest 0.33–0.96 m; 19 detections, every one on a victim: **0 false alarms, the shadow decoy was flown over and not reported**; 19 crops, all published, none dropped. victim_05 to 08 lie outside the box by design (closest approach 2.5–3.9 m) and were not seen | bag `site_flight1` (+ `_crops`, `_sitl_run.log`); `tools/eval_bag_sessions.py`, `tools/eval_detections.py --track` and `--crops`; layout checked by `tools/build_site_world.py --check` |
| E30 | 1–2 Dec | Measurement 11: INT8 against float on the QCS6490, on the same input. 16 frames from `site_flight1` (12 where the flight reported a person, 4 with nobody), each as the 12 flight rotations, run on the hosted board through AI Hub inference jobs and decoded like `perception_node` (person best class, score ≥ 0.40, NMS, rotations merged). **Hosted hardware, not simulation** | Float on the chip matches the flight's own detections: 12/12, centres within 0.4 px. First INT8 build: **0/12**, every class score rounded to 0. Rebuilt with separate box and score outputs (E26): **12/12 found, 0 missed, 0 false on the empty frames**, centres within a median 8 px (about 4 cm on the ground). But **every INT8 score is exactly 0.50** (float 0.61–0.91; 417 float scores above 0.50, none in INT8): calibration capped the score range at 0.50. INT8 finds the people but cannot rank them, and it works only because 0.50 is above the 0.40 threshold | `bags/aihub/m11` and `m11b` on HELIOS (outputs, per-frame CSV, summary JSON); `tools/aihub_accuracy_frames.py`, `tools/aihub_accuracy.py`; inference jobs `j5w0ke0zp` (float), `jg97rl7q5` (first INT8), `j571mxvv5` (rebuilt INT8) |
| E31 | 6 Dec | Measurement 2: why the scout flies faster than commanded. Site world, the open-ground search (14 waypoints), commanded ≤ 0.70 m/s; five flights, each changing one ArduPilot setting for that flight only | Two identical baseline flights: 1-second speed up to **1.16 and 1.23 m/s**, above 0.75 m/s for 34 % and 35 % of the search, surging with a 4.0 s period (as E3). ArduPilot's own estimate also peaked at 0.95–0.96 m/s, so it was not misled into the excess. **Main cause: ArduPilot's position correction in GUIDED velocity mode.** With it off (`GUID_OPTIONS` 16, "do not stabilize position XY"): up to **0.90 m/s**, above 0.75 m/s for **11 %**; with the delay below also set: 0.85 m/s, 11 %. True path for the same 14 waypoints: 70 m in both baselines, 63 m with the correction off. **Smaller factor: the velocity estimate is about 0.2 s late.** Delay behind true speed, stage by stage: Gazebo's velocity 10 ms, emulated radar 0–30 ms, `robot_localization` output 180–200 ms, what ArduPilot receives 180–210 ms. The filter takes attitude and turn rates from the IMU but no acceleration (`ekf_15state.yaml`), so its velocity is the radar's, smoothed. Telling ArduPilot the delay alone (`VISO_DELAY_MS` 180): 1.10 m/s, 31 %, a change about as large as the gap between the two identical baselines (0.07 m/s), so one flight cannot separate it from run-to-run spread. Every flight found victim_01–04 (4/4); in 2 of the 5, one 50 % detection on the command-post pad during take-off. Not tested here: holding position with the correction off (FS-2 hold, end of search) | bags `m2_baseline`, `m2_baseline_r2`, `m2_viso180`, `m2_guid16`, `m2_guid16_viso180` on HELIOS, each with `_flight.txt` (settings, outcome), `_report.txt`, crops and launch log; `tools/fly.sh`, `tools/eval_speed_tracking.py`. A partial run, `m2_hold_fs2` (gateway not started, FS-2 at waypoint 1), is kept and not scored |
| E32 | 6 Dec | Measurement 11b: INT8 weights with 16-bit activations (w8a16) against INT8 on the QCS6490, both through the QNN runtime, since AI Hub compiles TFLite with int8 activations only. Same split model, rotated calibration set, 16 frames and float outputs as E30 | **16-bit activations keep the scores:** all 12 people matched against float and against the flight, 0 missed, 0 extra, nobody on the 4 empty frames; confidence 0.60–0.91 (float 0.61–0.91), median change −0.009, boxes a median 0.3 px from float. **INT8 through QNN caps exactly like INT8 through TFLite:** every score 0.50, median change −0.37, boxes a median 8.3 px from float; against the flight 11 matched, 1 missed, 1 extra. So the cap comes from 8-bit activations, not from the runtime. **Time** for the 12-rotation batch (median of 100 runs): INT8 57.2 ms (TFLite: 57.9 ms, E26), w8a16 **109.6 ms**, float on the GPU 191.0 ms (E26); all 255 layers on the NPU in both, peak memory 71 MB. Model time only, random input for the timing, hosted board | Qualcomm AI Hub jobs, INT8 through QNN: quantize `jgdkvv9e5`, compile `jpylddw75`, profile `jp0wrrq65`, inference `jpxq17o35`; w8a16: quantize `jp3dmm3lg`, compile `jpv8wwojg`, profile `jpeqvv11p`, inference `jp8n77vkp`. `bags/aihub/m11c` on HELIOS (profiles, logs, summaries); `tools/aihub_profile.py --runtime qnn`, `tools/aihub_accuracy.py --quant-name` |
| E33 | 6 Dec | Measurement 9, aerial set: the flight detector on real search-and-rescue images. SARD test split (Roboflow export, CC BY 4.0): 198 drone frames, 1920 × 1080, no preprocessing, 618 annotated people in six posture classes, on grass, roads, quarries and forest edges. Each person cut into a 320 × 240 window at native resolution (the scout camera's frame), at a seeded random position; 2 people scaled down to fit. Each window through the flight pipeline (12 rotations, 0.40, merge) and through one plain pass | **Found: 39 % with rotations, 29 % plain** (244 and 179 of 618). By size, the longer side in the window: under 24 px 0 % (plain 6 %), 24–48 px 21 % (19 %), 48–96 px 44 % (31 %), 96 px and over **84 % (56 %)**. By posture: lying down **31 % (15 %)**, standing 57 % (48 %), walking 57 % (46 %), seated 16 % (14 %), SARD's "not defined" 11 % (3 %). False alarms: 13 in the 618 person windows with rotations against 1 plain; 1 in 198 background windows (plain 0). Missed windows include people lying among quarry rocks in grey clothing and a person inside a car. No building rubble in this set | `bags/m9_sard` on HELIOS (`m9_people_*.csv`, one row per person; `m9_background_*.csv`; `m9_summary_*.json`; 60 missed windows in `missed/`); dataset in `bags/datasets/sard/search-and-rescue-2`; `tools/eval_real_images.py` |

## Two error metrics, never mixed

The lawnmower track (E1, E2) can be scored two ways.

- **Absolute error** is the distance between the drone's own position estimate and simulator truth at the same instant: mean 0.583 m, max 0.798 m, final 0.760 m. This is how far a survivor pin can be off, and it is the number we quote.
- **Drift within the window** removes the offset the estimate already had when the 72 s recording began (0.30 m) and measures only the growth during the search: mean 0.297 m, max 0.513 m, final 0.468 m.

Both are correct; they answer different questions. A figure that labels the second as "error" is wrong.

![Two metrics](figures/odom_02_lawnmower_error.png)

## Fail-safes and link loss (E7–E10)

Each bar is one logged event, in simulation except the two-laptop test (E10). The isolation test (E8) shows the drone searching while any peer is alive and holding when none is.

![Reaction times](figures/data_05_reaction_times.png)

![FS-2 isolation, phases A–E](figures/data_06_isolation.png)

## Survivor mapping, run R1 video

World names are the truth; dashboard IDs follow detection order. These values come from the dashboard in the recording, from a flight that was not bagged (E14); the three bagged R1 flights are scored in E14.

| World name | True position (m) | Dashboard ID | Reported (m) | Latest-fix error | Confidence |
|---|---|---|---|---|---|
| victim_01 | (0.35, 0.15) | v_001 | (1.77, 0.90) | 1.61 m | 41 % |
| victim_02 | (−1.50, 1.80) | v_003 | (−0.88, 1.24) | 0.84 m | 67 % |
| victim_03 | (2.20, −1.60) | v_002 | (2.54, −1.74) | 0.37 m | 84 % |

The dashboard keeps only the latest fix of each survivor, and the camera pose is taken at publish time; that is why victim_01 ends 1.6 m off while first fixes in the bagged R1 flights were 0.41–0.82 m. Merging repeated fixes with an error circle is planned (`docs/MISSION_DESIGN.md`).

![Survivor map](figures/data_01_search_map.png)

## Rotation sweep: 12 vs 24 rotations

Plain YOLOv8n finds a lying figure in 164 of the 288 poses; with the image rotated before detection, it finds all 288 (E15, 24 rotations).

![Rotation sweep](figures/data_02_rotation_sweep.png)

The flight setting (12 rotations, 30° apart) finds every test pose that 24 rotations find, with less margin (lowest 0.69 against 0.82), at half the model time.

![12 vs 24 rotations](figures/data_10_rotation_12v24.png)

![Detection time](figures/data_07_latency.png)

## Fire and smoke detector (E20)

How it was run, 4 Oct, in the project container on an RTX 4070 laptop GPU (Ultralytics, image size 640, batch 32):

```
yolo detect train model=/workspace/yolov8n.pt data=tools/hazard_dfire.yaml epochs=30 imgsz=640 batch=32 workers=4 device=0 patience=8 project=runs/hazard name=dfire_y8n exist_ok=True
yolo detect val model=runs/hazard/dfire_y8n/weights/best.pt data=tools/hazard_dfire.yaml split=test imgsz=640 batch=32 device=0 project=runs/hazard name=dfire_y8n_test exist_ok=True
```

- Dataset: D-Fire, pre-split (Venâncio et al., Neural Computing and Applications, 2022; [github.com/gaiasd/DFireDataset](https://github.com/gaiasd/DFireDataset)). Classes: 0 smoke, 1 fire. Images with neither are kept as negatives.
- The best checkpoint was chosen on the validation split. The test split was scored once, after training. Ultralytics skipped the few test images whose labels fall outside the image; 4,302 were scored.
- The dataset and the weights are not in git (README §14).

![Precision-recall, D-Fire test split](figures/hazard_01_dfire_pr.png)

![Confusion matrix, D-Fire test split](figures/hazard_02_dfire_confusion.png)

![Sample predictions, D-Fire test split](figures/hazard_03_dfire_pred.jpg)

## Detector on the sponsor's chip (E26)

The flight detector, unchanged: YOLOv8n with COCO weights (`yolov8n.pt`), 416 × 416, exported to ONNX (opset 18) with Ultralytics 8.4.155, then quantized, compiled and profiled by Qualcomm AI Hub (client `qai-hub` 0.59.0) on a hosted **Dragonwing RB3 Gen 2 Vision Kit** (QCS6490, Qualcomm Linux 1.6), LiteRT runtime (`--target_runtime tflite`). Batch 12 is the flight setting: `perception_node` sends its 12 rotations in one call.

| Configuration | Median of 100 runs (min–max) | Per image | Ran on (layers) | AI Hub estimated peak memory | Jobs: quantize / compile / profile |
|---|---|---|---|---|---|
| float, batch 1 | 54.9 ms (45.4–59.9) | 54.9 ms | GPU 224, CPU 15, NPU 13 | 33 MB | – / `jp2qdwd4p` / `jgo7wrwx5` |
| float, batch 12 | 191.0 ms (189.1–214.2) | 15.9 ms | GPU 243, CPU 9 | 91 MB | – / `j569m7j65` / `jpyk2x0lg` |
| **INT8, batch 1** (2 Dec) | **4.13 ms** (2.55–4.57) | 4.13 ms | **NPU 277** | 17 MB | `jp08w2725` / `j569xzlv5` / `jgo7xnq45` |
| **INT8, batch 12** (2 Dec) | **57.85 ms** (46.96–58.98) | 4.82 ms | **NPU 277** | 36 MB | `jgdyko1lg` / `jpx8qyk95` / `j5m173nq5` |

The first INT8 build (30 Nov: 5.5 ms and 59.4 ms, jobs `j5m1k0wy5` and `jp2qdr8rp`) kept YOLOv8's single output, which packs box coordinates (0–416 px) and class scores (0–1) into one tensor. INT8 gave both one scale of 1.66, so every class score rounded to 0 and the model found nobody (E30). The 2 Dec build splits that output into boxes and scores, each with its own scale; on a random input the split model gives exactly the same numbers as the original.

How it was run:

```
# 1. Export, in a throwaway container from the image. Ultralytics installs missing packages on its own;
#    run inside the flight container on 30 Nov, that upgraded NumPy and broke cv_bridge until the
#    container's packages were restored to match the image (E27 ran before and after).
docker run --rm -v ~/sih_drone_root:/workspace --entrypoint bash sih_drone_root-swarm_brain:latest -c \
  'cd /workspace && mkdir -p bags/aihub && for b in 1 12; do yolo export model=yolov8n.pt format=onnx imgsz=416 batch=$b && mv yolov8n.onnx bags/aihub/yolov8n_416_b$b.onnx; done'
sudo chown -R $USER:$USER bags/aihub
# 2. Calibration frames: 12 frames of our simulated camera, spread over a flight (flight container; reads the bag only)
python3 tools/aihub_calib_frames.py bags/phase5_detect_2026-09-29 bags/aihub/calib_frames.npz --count 12
# 3. Quantize, compile and profile (HELIOS host, a venv with qai-hub, numpy and onnx)
~/.venvs/aihub/bin/python tools/aihub_profile.py --b1 bags/aihub/yolov8n_416_b1.onnx --b12 bags/aihub/yolov8n_416_b12.onnx --calib bags/aihub/calib_frames.npz --out bags/aihub
# 4. The table above, from the saved profiles
python3 tools/aihub_summary.py bags/aihub --jobs bags/aihub/e26_summary_2026-11-30_2336.csv
# 5. 2 Dec, the INT8 rows: calibration on the flight's 12 rotations (flight container), then split outputs (HELIOS host)
python3 tools/aihub_accuracy_frames.py bags/phase5_detect_2026-09-29 bags/aihub/calib_rot_frames.npz --det-frames 6 --empty-frames 6
~/.venvs/aihub/bin/python tools/aihub_profile.py --split-outputs --only int8_b1 int8_b12 --b1 bags/aihub/yolov8n_416_b1.onnx --b12 bags/aihub/yolov8n_416_b12.onnx --calib-batches bags/aihub/calib_rot_frames.npz --out bags/aihub/e26b
```

- Before upload, `aihub_profile.py` removes `output0` from the ONNX `value_info` list. The export lists it there as well as among the outputs, which the ONNX format forbids and AI Hub rejects. Nothing else in the model changes.
- INT8 means weights and activations in INT8. The 2 Dec rows are calibrated on 11 frames of the September bag, each as the 12 flight rotations (132 images). Accuracy is E30.
- AI Hub runs each profile 100 times on random input data. Its "estimated inference time" is the fastest run; we quote the median, which is up to 41 % higher.
- The QCS6490's NPU runs only quantized models, so the float model ran on the GPU. INT8 is 13× faster than float for one image and 3.3× faster for the 12-image batch, because the GPU gains more from batching.
- The job IDs open on AI Hub Workbench for the account that ran them. The saved profiles and the run log are in `bags/aihub/` on HELIOS.

## Design parameters (set, not measured)

| Parameter | Value | Where |
|---|---|---|
| Survivor report size | ≤ 48 B worst case (8 varint fields); anything over 50 B is rejected | `proto/pushpak.proto`, README §8 |
| Peer timeout | 1.75 s silent → dropped; FS-2 after 2.0 s with no peer | `pushpak_params.yaml` |
| Detection | 2 Hz cap, confidence ≥ 0.40, image size 416, 12 rotations × 30° in flight | `pushpak_params.yaml` |
| Search | 6 × 6 m box, 1.5 m lanes, 10 waypoints, ≤ 0.70 m/s commanded, kp 0.8, guidance 20 Hz | `pushpak_params.yaml` |
| FS-3 threshold | Tr(Σv) > 0.2 m²/s² (about 9× the healthy maximum) | README §17 |
| Radar emulator | σ 0.15 m/s white noise; bias sweep 0 / 0.05 / 0.10 m/s | README §15, §17 |

## How not to read these numbers

- **62.3 s is a navigation flight, not a search time.** The 6 × 6 m pattern (36 m²) was flown in 62.3 s, about 35 m² a minute, at a commanded speed of 0.70 m/s or less with 1.5 m lanes (E1). Detection was not running in that flight; the detection flights are E12 and E14. No comparison with the time a rescue team takes has been made.
- **0.58 m is an emulator result.** The radar in simulation is truth plus white noise. A real radar adds bias, scale-factor and mounting errors; with a constant bias b the error grows as b × t (E4, E5). See `docs/GPS_INDEPENDENCE.md`.
- **35, 71 and 77 ms are laptop-GPU numbers, not the drone computer.** The Orin Nano has not been timed; the sponsor's chip has been (E26). 35 vs 71 ms is the controlled comparison (model call only, offline); 77 ms is the full in-flight frame with the simulator running. An earlier 24-rotation reading (561 ms) came from a different session and is not comparable.
- **4.1 and 58 ms are model times on a hosted Qualcomm board (E26), not a drone.** They leave out the rotation warps, box decoding, overlap merging and the camera; the board sat in Qualcomm's lab; the profiles ran on random input data. INT8 finds the same people as float but every INT8 score is 0.50 (E30); with 16-bit activations the scores match float and the batch takes about twice as long (E32). They show the detector fits the sponsor's chip at the flight setting, with room to spare against the 2 Hz detection rate.
- **288/288 comes from three clean rendered images**, at both 12 and 24 rotations. Three images are not a recall measurement; partly buried, dusty people are untested. Real aerial images are scored in E33.
- **39 % is SARD, not the scout's view.** At SARD's own resolution most of its people are small in a 320 × 240 window, and a few annotations are barely visible (a person inside a car). The scout flies low, but how large people appear in its frame is not measured yet, so the rows by size say more than the total (E33).
- **3/3 is four flights over three rendered survivors:** R1 flights 1 and 3 and the HELIOS baseline on clear ground (E14, E22), and one search in the rubble world where one figure was partly covered (E24). It shows the pipeline works end to end, not field recall. Detection flight 1 found 2 of 3 because its path missed victim_03 (E12).
- **Below real time, detections are lost.** At a real-time factor of 0.74, one detection was dropped because odometry was stale (E12); at 1.00 none were (E22, E24).
- **The rubble false alarms (E25) came from minutes of hovering beside rubble**, not from the search, which had none. They still show that the 0.40 threshold lets rubble through at 40–54 %, and that a scout which only holds zero velocity drifts into obstacles after its search.
- **1.78 s is the only network result on real hardware** (two laptops). Everything else ran in simulation, except the offline dataset test (E20) and the bench check (E21).
- **0.81 and 0.70 are dataset scores, not flight results.** D-Fire images are ground-level and surveillance views, not a drone looking down from 30–50 m. The model is not in `perception_node`, has not run in simulation and has not been timed on a drone computer. There are no water or damage classes.
- **The bench check is one person, one room, 21 s.** It shows the detector working on a real camera with intermittent boxes; it is not a recall measurement. The clip does not record the rotation setting or the compute device, and nothing was flying.
- **The cost (₹3.87–4.50 lakh) is a prototype parts estimate**, not a unit price, and predates the Drone A additions (`docs/HARDWARE_AND_THERMAL.md`).

## Figures quoted from published work

These appear in the deck and are not PUSHPAK results.

| Figure | Source | Where we use it |
|---|---|---|
| Survival of trapped people by day of rescue after an earthquake: 74 % within 24 hours, 22 % on the third day, 6 % on the fifth | Quoted in Chiu, Y.-Y., Omura, H., Chen, H.-E. & Chen, S.-C. (2020), Indicators for Post-Disaster Search and Rescue Efficiency Developed Using Progressive Death Tolls, *Sustainability* 12(19), 8262, who cite Comfort (1995) and Gao (2006) | Slide 5 of the 5 Oct deck, to show why the first 72 hours matter |

PUSHPAK claims no time saving. "The first 72 hours" on that slide is an aim, not a result.

## Pending measurements

| Measurement | Replaces |
|---|---|
| YOLOv8n with TensorRT on the Orin Nano under sustained load, with temperatures | "Orin not timed" |
| ArduPilot behaviour when the companion computer loses power | "FC fail-safe: to measure" |
| Hover endurance of the 5-inch test quad, then Drone B | the single-digit-minutes estimate |
| A real IWR6843 on the bench with a Doppler ego-velocity estimator | the emulated radar |
| Detection of people lying among debris and partly covered (own photos) | rendered figures only (E24); no building rubble in SARD (E33) |
| The full perception step on the QCS6490 (rotation warps, decoding, merging) | "model time only" (E26) |
