# BeamNG AV Model

A vision-based, route-conditioned driving model for BeamNG.tech (West Coast USA, Belasco city).
The goal is a model that drives from one waypoint to another in the held-out test area from a
single forward camera and a route plan. Work so far:

1. **Mapping**: an AI-driven ring around the city grid with synchronized multi-camera, depth
   and LiDAR recording, reconstructed offline with ORB-SLAM3 (1.0 m ATE over 2.3 km).
   **[Interactive 3D SLAM map](https://claude.ai/artifact/YGYJvDygCzZMFU8wP5ECUP)**: the ring and
   street episodes with the 40-route coverage layer (`tools/build_map_viewer`).
2. **Stage 1 data**: 40 coverage routes with junction commands and recovery swerves; about 132k
   labelled frames.
3. **Stage 2 policy**: a ResNet-18 imitation model with command branches and a depth head,
   evaluated by driving the test routes in closed loop. The best model so far (`g1_b`) completes
   8 of the 9 test routes without a U-turn, in both of its two test runs. The other 3 of the 12
   routes start with a U-turn, which no model has been trained on.

The longer-term collection plan is in [beamng_data_collection.md](beamng_data_collection.md).

## Layout

| Path | What |
|---|---|
| `avmap/` | Level reader (roads, zones, minimap from the level `.zip`), road graph, route loading and progress tracking |
| `areas/belasco_city.json` | Geofence for the city grid + ring definitions (via points) |
| `routes/` | Planned routes (dense centerline), written by `plan_ring` |
| `configs/mapping_rig.yaml` | Default sensor rig: forward stereo pair (left eye + depth), 64-beam LiDAR |
| `configs/mapping_rig_surround.yaml` | Same plus 5 surround cameras (~2x storage and render time) |
| `avtrain/` | Policy training: frame cache, datasets and sampling, `DrivingNet` (control or path head + depth), path targets and pure pursuit, closed-loop monitor, inference `Policy` |
| `slam/orbslam3/` | Dockerfile for headless ORB-SLAM3 v1.0 |
| `tools/` | Command-line scripts (below) |
| `tests/` | Offline unit tests |

## Usage

Requires BeamNG.tech 0.40 + `beamngpy` 1.37 (protocol v1.27; 0.38/1.35 can't connect to 0.40), and
[beamng-sensor-harness](https://github.com/Pranubot/BeamNG-Experimentation)
installed (`pip install -e`). Paths are set in `avmap/config.py` (or the `BNG_HOME` env var).
`pip install -r requirements.txt` installs everything, including both of those; the offline tests
need no simulator.

```bash
# Offline (no simulator): inspect the area, plan the ring
python -m tools.plot_area --all-zones
python -m tools.plan_ring --area belasco_city --ring perimeter

# In the simulator: AI drives the ring while every sensor is recorded
python -m tools.record_ring --route belasco_city_perimeter --max-frames 100   # short pilot
python -m tools.record_ring --route belasco_city_perimeter                     # full lap + 150 m overlap

python -m tools.check_session          # verify the newest session (files, timing, depth vs LiDAR, stereo sync)

# Stage 1 training data (routes with junction commands, clean expert driving)
python -m tools.plan_routes                                   # offline: routes/stage1/*.json + outputs/stage1_routes.png
python -m tools.collect --routes train_01 val_01 test_01      # in the simulator: one episode per route
python -m tools.check_episodes                                # shards vs telemetry, timing, validity, commands

# Offline SLAM (Docker Desktop running)
python -m tools.export_slam                       # -> data/slam/<session>: KITTI stereo, TUM RGB-D, GT, settings
docker build -t avmap/orbslam3 slam/orbslam3      # once, ~20-40 min
python -m tools.run_orbslam --mode stereo         # or --mode rgbd; ~5 min for the full ring
python -m tools.eval_slam --mode stereo           # ATE, drift, elevation, loop closures -> eval.json/png

# Stage 2: train a policy and drive it on the test routes
python -m tools.build_train_cache data/stage1/cov1 data/stage1/cov2_s30 --name v2   # data/train_cache/v2
python -m tools.relabel_commands cache v2 --approach-m 15 --exit-m 15   # command windows + junction distance
python -m tools.build_path_targets v2                         # future-path / speed labels
python -m tools.train --cache v2 --run-name p1 --target path --no-speed-input --include-start \
    --command-power 0.5 --weight-decay 0.01 --epochs 6        # -> outputs/train/p1
python -m tools.drive --model p1 --routes test --save-frames 10 --run-name p1_test   # in the simulator
#   live minimap window (route, junction commands, car + trail) by default; --no-map to hide it.
#   --view adds a driver's view: camera, the model's planned path, nearby solid surfaces (red = close).
#   --route-line also draws the route on the road in the sim: demo only, the policy's camera sees it
#   --rules ai judges against the game AI's own line (needs tools.add_ai_line) instead of the lane line
python -m tools.maneuvers p1_test                             # per-maneuver scores (turns completed, lane error)
python -m tools.compare p1_s0,p1_s1 p3_s0,p3_s1                # settings across seeds: real or noise?

# Fine-tune an existing model, then test it junction by junction and on the full routes
python -m tools.build_train_cache data/stage1/dag2a --name v10 --extend v4s   # add runs without copying the old
                                                              # frames; then relabel and build targets as above
python -m tools.train --cache v4s --run-name g1 --target path --no-speed-input --include-start \
    --command-power 0.5 --weight-decay 0.01 --recovery-fraction 0.4 --lateral-weight 4 --synth-fraction 0.3 \
    --init outputs/train/p3s_v3a/best.pt --epochs 1 --lr 3e-5
python -m tools.drive --model outputs/train/g1/last.pt --route-set junction_test --routes test --run-name g1_junctions
python -m tools.drive --model outputs/train/g1/last.pt --routes test --rules ai --run-name g1_ai
python -m tools.score_drives g1_ai --reference data/stage1/cov1 --per-turn   # finished, clean, corner cuts, drift

# Route input (like a navigation unit: distance to the junction and the route's bend) and practice on the
# models' own mid-turn frames
python -m tools.build_path_targets v4t --own-turns 2 20       # also label own turn frames up to 2 m / 20 deg off
python -m tools.build_route_shapes v4t                        # the route's shape at every frame
python -m tools.train --cache v4t --run-name ot --target path --no-speed-input --include-start \
    --command-power 0.5 --weight-decay 0.01 --recovery-fraction 0.4 --lateral-weight 4 --synth-fraction 0.3 \
    --epochs 6 --route-input --route-shape
python -m tools.drive --model outputs/train/ot/last.pt --with-models outputs/train/gt/last.pt --routes val \
    --rules ai --run-name pair_val                            # average plan of two models (gt = g1's command on v4t)

python -m pytest tests
```

Routes with a `"skip"` reason in their `manifest.json` (the U-turns) only run when asked for by id.

Plots go to `outputs/`, recordings to `data/sessions/<name>/`, SLAM exports and results to
`data/slam/<session>/` (all gitignored). Sessions use the harness layout, so its replay works
on them; its COLMAP export uses the configured mounts, which are ~1.2 m off (see Status).

## Status

- [x] Area + perimeter ring planned offline (2.2 km, clockwise)
- [x] Ring recorder written (deterministic stepping, measured sim time, raw float depth)
- [x] Pilot run in the simulator (0.40.6, 100 frames, all sensors): spawn and AI pickup OK,
      0.25x realtime (full lap ~22 min wall). Found and fixed a camera shared-memory race
- [x] Re-run pilot after the race fix: all files present, dt exactly 0.1 s, pose/speed consistent
      (`python -m tools.check_session`). Found LiDAR visualization dots in every camera; fixed
- [x] Depth encoding calibrated against LiDAR: meters = value × far (planar z-depth), ~4% at rest
- [x] ~~Depth reads ~0.6 m closer than LiDAR at speed~~: was the camera pose, see below
- [x] Full lap attempt 1 (waypoint driver): aborted off_route at 126 m. Waypoints are snapped to
      the nearest navgraph node; one near a junction made the AI turn around. Recorder now
      drives a lane-offset script path by default. Also fixed via 4, which snapped onto a
      side-road stub (route doubled back; `plan_ring` now warns on this). Ring is now 2214 m
- [x] Path-driver pilot (600 frames, 460 m, stereo + LiDAR rig): holds 3.1 m right of center
      (target 2.75) on straights, through the junction that broke the waypoint driver, and
      1.5–4.7 m through the NW right turn at ~13 km/h; 0.47x realtime, 5.5 MB/frame
- [x] Full lap `belasco_city_perimeter_20261123_151408`: completed, 2925 frames, 2364 m, 15.9 GB,
      597 s wall; all streams complete, dt 0.1 s. Always right of center (median 3.1 m), 30 km/h,
      85 m of climb; passes 0.2 m from its start pose (0.1 deg) for loop closure. Swings wide for
      0.4 s at the east corner (-296, 537) where the road widens 7.5 -> 15 m
- [x] Depth/LiDAR "bias" traced to camera position: configured mounts are not offsets from the
      ego state pos (~1.2 m apart). Recorder now measures sensor positions (`extrinsics.json`)
- [x] Extrinsics measured (`..._153355`): every sensor = configured mount + (0.33 left, 0.23 back,
      -0.23 up) from the ego state pos, rigid to <1 mm. Full lap re-checked with them: depth vs
      LiDAR median ~1%, scale 199.4 m/unit. Residual outliers: 3–5% while yawing/pitching
      (LiDAR sweep), one straight-road frame at 5.5% (scene content, unverified)
- [x] Export for ORB-SLAM3 (KITTI stereo, TUM RGB-D, GT from measured extrinsics); Docker build
      needed three upstream v1.0 fixes for rectified stereo (see `slam/orbslam3/Dockerfile`)
- [x] **ORB-SLAM3 RGB-D on the full lap: ATE RMSE 2.0 m over 2344 m (0.086%), scale 0.994,
      drift 0.69%/100 m, elevation 85.9 m vs 84.8 m GT (max error 0.87 m), 100% tracked, loop
      closed.** Error steps up slightly at each corner (rotation)
- [x] ORB-SLAM3 stereo on the same lap (resolved by synchronized capture, see below): shape and loop closure right, but uniformly scaled 0.73
      (ATE 86 m; first map only 98 points vs 2537 for RGB-D). **Cause: the stereo cameras are
      not captured at the same instant.** SIFT matches vs rendered depth show the forward-motion
      signature (disparity error +2..+7 px on the left third of the image, -4..-9 px on the
      right), ~0 at standstill and growing with speed: the right image is ~35-65 ms ahead of the
      left. The left camera is in sync with the pose (shifting RGB-D timestamps barely changes
      ATE), so RGB-D is unaffected. Settings and bf are correct (bf = 336.7)
- [x] Recorder now renders all cameras on request at the same paused sim state
      (`--camera-capture adhoc`, default); `check_session` measures stereo timing (old lap: +46 ms,
      FAILED)
- [x] Ad-hoc capture pilot (`..._174012`, 300 frames): stereo offset +0.2 ms median (all within
      ±1.2 ms; was +46 ms); depth vs LiDAR 0.1% / 0.01 m bias on every frame (was ~1% with
      3–5% outliers, so the left camera was slightly off the pose too). 0.31x realtime (was 0.49x)
- [x] Full lap with ad-hoc capture `..._175210`: completed, 2925 frames, 15.9 GB, 937 s wall
      (0.31x); stereo offset +0.3 ms, depth vs LiDAR 0.1% on all 30 checked frames. Timer reads
      one physics step early on 3 frames (108, 135, 2623; pose motion confirms 0.1 s spacing)
- [x] **ORB-SLAM3 on the synchronized lap `..._175210` (2344 m, 85 m of climb, both 100% tracked,
      loop closed):**

      | | ATE RMSE | Sim(3) scale | drift /100 m | elevation (GT 84.79 m) | max z error |
      |---|---|---|---|---|---|
      | stereo | **1.00 m** (0.043%) | 1.003 | 0.38% | 84.74 m | 0.67 m |
      | RGB-D | 1.93 m (0.082%) | 0.994 | 0.59% | 85.42 m | 0.53 m |

      Stereo went from 86 m / scale 1.37 (unsynchronized lap) to 1.0 m. RGB-D is unchanged from
      the old lap (2.0 m) and carries a 0.6% scale error not explained by the depth calibration
      (199.9 vs 200 m/unit); not investigated
- [x] Evaluate trajectory/elevation/map against ground truth (`tools/eval_slam`, `tools/fuse_map`)

### Stage 1: route-conditioned training data ([plan](beamng_data_collection.md))

- [x] Pilot 1 (`data/stage1/pilot1`): train_01/val_01 drove end to end (~90% valid, 30 km/h, every
      planned junction commanded on train_01) but the planner had admitted non-public roads: a
      construction dirt track (train), narrow lanes (val), and the steel factory's internal roads (test
      stalled against a wall after 32 m). Routes now use public streets only (drivability >= 0.9, width
      >= 6 m); nearby public networks outside the metro grid are too small (~1.4 km, fragmented)
- [x] Routes (`routes/stage1`, seed 1), metro-only corridor holdout: train v >= 1000 (6 routes,
      520-684 m, left and right turns each); the SE avenue band split into val (1 route, 336 m) and
      test (2 routes, 316-452 m). Coverage counts road directions (reverse = separate). No road shared
      across splits; holdout is thin (~1.4 km of 4.7 km)
- [x] Pilot 2 (`data/stage1/pilot2`, all 9 routes): every episode arrived, all hard checks passed,
      every planned junction commanded, 85-98% valid, 30 km/h, 0.44x realtime, ~0.7 MB/frame. But
      every car spawned mirrored (yaw = 180 deg - intended; up to facing backwards) and spent its
      first 3-9 s turning around, which showed up as off_route / episode_start frames. BeamNG's
      rot_quat is the inverse of the usual rotation (forward = q^-1 * (0,-1,0), exact on 6103
      frames); the mapping ring hid it by starting due north. Spawn fixed; routes may no longer start
      within 40 m of a junction or end within 20 m of one (train_06, test_02 replaced)
- [x] Collector (`tools/collect`): 640×480 centre camera + depth rendered synchronously, AI on the
      lane-offset path, per-frame telemetry (Parquet) with commands, signed lane offset, exclusion
      reasons/`label_valid`/`keep`, WebDataset shards (png, uint16 depth png, json), meta.json with
      versions, measured extrinsics and encodings. `tools/check_episodes` verifies a run
- [x] Pilot 3 (`data/stage1/pilot3`, all 9 routes): routes validated. Every episode arrived, all hard
      checks passed, every planned junction commanded, 96-100% valid, no off-route frames, start-up
      0-2.9 s, lane error p95 0.9-1.8 m, 30 km/h. One pass = 6065 frames (~10 min of driving), 4.2 GB,
      ~23 min wall at 0.44x realtime (~0.7 MB/frame)
- [x] ORB-SLAM3 RGB-D on all 9 pilot-3 episodes (`tools/export_episode_slam`): 100% tracked, ATE
      0.77-1.45 m, drift 0.65-1.05%/100 m; scale 0.990-0.994 on every run (same ~0.8% RGB-D bias as
      the ring). Combined metro map (ring + streets) via `tools/build_map_viewer`:
      [interactive viewer](https://claude.ai/artifact/YGYJvDygCzZMFU8wP5ECUP)
- [x] Coverage route set `routes/stage1_cov` (`plan_routes --coverage 0.95`): 40 routes, 23.5 km, driving
      every public metro street both ways (one-way streets in their legal direction): train 95.4%,
      val 89.9%, test 83.7% of directed street length; no road shared across splits
- [x] Recovery data (`collect --perturb`, plan 4a): the AI stays engaged and a vehicle-Lua hook
      replaces its steering for 0.3-1.0 s (re-sending the AI path would teleport the car back).
      Phases clean -> perturbation (keep 1) -> handover (keep 2) -> recovery (valid unless the AI
      fails to recover within 8 s) -> clean; the hook reports the applied override and the AI's
      own request per frame. Untested in the simulator
- [x] Pilot 4 (`data/stage1/pilot4`): an override (then 0.05-0.25 for up to 1.0 s) put the car into a
      kerbside lamp post about a minute in; the run was stopped before the episode wrote telemetry.
      Now: 0.03-0.10 for 0.3-0.6 s, overrides end early once the car is 1.0 m off its lane target,
      episodes end on a collision (damage jump), and telemetry is appended per frame
      (telemetry.jsonl) so a hard stop keeps it
- [x] Pilot 5 (`data/stage1/pilot5`, 5 coverage routes): the hook works (override applied on exactly
      the labelled frames, 100%), 24 of 26 perturbations recovered (2 ran into the route end), 490
      valid recovery frames, every route arrived. But several overrides started while the car was
      still ~1.8 m off target after a corner, and four events left only 0.6-1.0 m between the car's
      centre and the road edge. Now: start only when settled (within 0.6 m for 1 s); kerb side cut on
      the room to the edge (1.8 m) and start only with 2.4 m of room; kerb-ward (positive) steering
      scaled to 60%; centre side cut at 1.2 m. Checker compares every frame's command with the plan
      (two adjacent same-command junctions with overlapping windows had failed the segment count);
      damage below 1 unit per frame is no longer a collision
- [x] Pilot 6 (`data/stage1/pilot6`, same 5 routes): safe. Every route arrived, no damage, all hard
      checks passed, 18/18 perturbations recovered (all started settled, within 0.51 m), override
      applied on exactly the labelled frames, closest approach to the road edge 1.7 m (centre),
      telemetry.jsonl complete. Pushes are small: |push| 0.05-0.71 m (median ~0.2 m), steer
      0.019-0.097; 218 valid recovery frames (pilot 5: 490)
- [x] Full coverage collection `cov1` (40 routes, swerve 0.05-0.15; train_09 via `--start-m 50` in
      `cov1_retry2`): 29,145 frames, 127 swerves, ~1,600 recovery frames, no collisions
- [x] Overnight passes `cov2_s35` / `cov2_s25` / `cov2_s30` (speed variation): 88,457 frames, 3 × 39 routes
      arrived (train_09 stalls at its start); at 35 km/h the AI itself weaves after one swerve and
      clipped a corner once, so use weaker swerves at that speed
- [ ] Clean baseline collection with per-episode variation (plan section 12)

### Stage 2: policy training and closed-loop tests

- [x] Pipeline (`avtrain`, `tools/build_train_cache`, `tools/train`): ResNet-18 + speed + one control
      branch per command, inverse-depth head at 1/4 resolution; cache `v2` = all runs, 132k frames
- [x] Closed-loop test (`tools/drive`): the policy drives the test routes in BeamNG, no AI driver
- [x] Fixes from closed-loop tests: turn commands at sharp bends without a graph branch (`bend_maneuvers`,
      15 routes), pull-away frames in training, command windows 15 m before / 15 m after (`v6`),
      launch assist and a steering-only speed controller in `tools/drive`
- [x] Best so far `v6` steering-only (`outputs/drive/v6_test_sc`): 2/12 test routes arrived, 36% mean
      completion. Lane keeping on straight roads works at 8.3 m/s; every right turn runs wide (peak
      steering ~0.4 vs the AI's ~0.9): per-frame steering regression flattens the turn
- [x] Path prediction (`--target path`, `avtrain/pathing.py`, `tools/build_path_targets`):
  - **Head:** the model predicts the AI's next 20 m (10 points, vehicle frame) and its speed 1 s ahead,
    with no speed input. This removes the ~2 m/s inertia.
  - **Driving:** pure pursuit (8 m look-ahead, steering calibrated at curvature = -0.209 × steer, r = 0.996)
    plus a PI speed controller.
  - **Look-ahead:** fitted on 100k true AI paths; 8 m matches the AI's steering best, and shorter
    look-aheads are worse in turns.
- [x] **`p1` (`outputs/drive/p1_test`): 5/12 test routes arrived, 61% mean completion, 3.0 km driven,
      4.6 lane departures/km** (`v6`: 2/12, 36%, 9.1/km). It slows to ~4.5 m/s for turns by itself.
      Failures:
  - **Right turns (test_01/04/09):** cut ~5 m inside. It turns ~6 m earlier than the AI and from
    1.5 m further right.
  - **test_08:** misses a gentle left bend in the freeway's shadow.
  - **test_03/05:** at route starts with bad width data, where the monitor is likely too strict.
- [x] Junction-distance input (`--route-input`; `to_junction_m` from `relabel_commands`, 30/15 m windows):
      `p2` steers ~25% less before junctions offline, but scored 2/12 and 35% in closed loop. It
      drifted 4.5 m left on straights with steering ~-0.01.
- [x] Diagnosis (`p1` and `p2`): path models reproduce only 26-37% of the AI's lateral correction on
      recovery frames (predicted vs. labelled offset at 8 m). A 0.1 m bias at 8 m becomes a constant
      ~0.015 steer and metres of drift. `p1` sat 0.7 m right of the lane target and `p2` 0.9 m left,
      so the bias is run-to-run noise rather than an effect of the input. Contributing causes:
  - only 5% of frames are recovery;
  - swerves are mild (~0.2 m correction at 8 m);
  - the path L1 is dominated by the easy forward coordinate.
- [ ] Next (`p3`, no new data):
  - weight lateral path error more in the loss;
  - recovery share 40%;
  - 15/15 windows.

  Gate on the offline correction ratio (target ≥ 0.7) before driving. Training now reports it every epoch
  (`val_correction_ratio` in `metrics.csv`, "correction" in the log), and `--lateral-weight` sets the loss
  weight:

  ```bash
  python -m tools.relabel_commands cache v2 --approach-m 15 --exit-m 15
  python -m tools.train --cache v2 --run-name p3 --target path --no-speed-input --include-start \
      --command-power 0.5 --weight-decay 0.01 --epochs 6 --recovery-fraction 0.4 --lateral-weight 4
  ```
- [ ] Synthetic recovery views (`avtrain/synth.py`, offline, no new data): re-render a cached frame from
      its depth as if the car were shifted up to ±`--synth-shift-m` (1.0) sideways and yawed up to
      ±`--synth-yaw-deg` (5), and move the path label so it rejoins the expert's line over 12 m.
      `--synth-fraction 0.3` re-renders 30% of training frames (validation never). Tested on a synthetic
      ground plane only: look at real frames first with `python -m tools.preview_synth v2` (original vs
      shifted/yawed views with their path labels, hole-filled areas hatched). Untested in closed loop
- [x] DAgger round 1 (`tools/dagger_collect`, `avtrain/dagger`): the policy drives the train routes, and
      every frame is labelled with a path back to the AI's own recorded line (not the lane centre: the AI
      is up to ~2.7 m off it in turns). ~38k frames; 2 seeds, each tested twice on the 12 test routes:
  - labels in turns included: 3/12 every time. They tell a car inside the corner to straighten out.
  - no labels under a turn command (`stored_path_targets`): 6-7/12, 62% mean completion; the same recipe
    without DAgger got 4-7/12 and ~61%. These use the newer drive-monitor rules (right road edge).
- [ ] Larger and more frequent swerves
- [ ] A-to-B trips inside the test area: shortest road-graph route between two points; success rate
- [x] Route width data: some route starts taper to ~4 m on wide roads (test_03/05/08). Route files now
      carry the real right road edge (`python -m tools.add_road_edges stage1_cov`), and the drive monitor
      no longer ends a run for being right of the lane line while still on the road.
      **Scores from before this change are stricter and not directly comparable.**
- [ ] test_03/05/08 all fail at the same junction because it is a **U-turn** (the road turns ~177 deg),
      commanded as a plain left. No training route has one, so no model was ever shown one. (An earlier
      version of this list blamed the command starting only 15 m before the junction.) The three routes are
      skipped by default until there is a U-turn command and recordings of U-turns on training streets
- [x] Earlier turn commands (60 m and 30 m before the junction instead of 15 m): worse. At 30 m the two
      models passed 9 and 10 of the 18 junction clips and no left turn at all; at 15 m the best passed 15
- [x] Junction test (`tools/plan_junction_tests`, `routes/junction_test`): one short clip per distinct junction
      approach of the test routes (18, of which one is the U-turn), so an early failure no longer hides the
      junctions behind it
- [x] New drive rules (`tools.drive --rules ai`): the old rule ends a drive 4 m left of the lane line, but the game
      AI itself cuts 3-4 m inside that line on some left turns, and centimetres decided results. The new rules
      compare with the AI's own line (`ai_lateral_m` in the route files, from `tools/add_ai_line`): a drive ends
      8 m from it, or after 5 s more than 3 m left of it. A cut corner is measured, not failed, so read
      "finished" together with "clean" from `tools/score_drives` (no corner cut by more than 3 m).
      **Not comparable with scores under the old rules**
- [x] **Fine-tuning gently from `p3s_v3a` (`--init`) on the data with DAgger round 1 (`v4s`, 158k frames):**
      new rules, 9 test routes without a U-turn, two seeds (a/b); junctions use the old rules, 17 clips

      | model | fine-tuning | routes finished, run 1 / run 2 | junctions |
      |---|---|---|---|
      | `p3s_v3a` | none (starting point) | 6 / - | 15 |
      | `ft_a`, `ft_b` | 3 epochs at 3e-5 | 7 / 5, 5 / - | 15, 16 |
      | `g1_a`, **`g1_b`** | 1 epoch at 3e-5 | 6 / -, **8 / 8** | 14, 15 |
      | `g3_a`, `g3_b` | 3 epochs at 1e-5 | 7 / 8, 8 / 8 | 16, 16 |

      `g1_b` was picked on the validation routes and ties with `g3_b` on the test routes. Both finish 5 of the
      8 cleanly. The seed alone moves a result by up to 2 routes
- [x] Tried without a gain:
  - a second DAgger round (39.5k more frames, `v10`): less drift on straights, but wider left turns (5-7 of 9);
  - more turn frames per batch (`--command-power 0.75`): 5 and 7 of 9 (one run each), though the second passed all 17 junction clips;
  - extra left-turn recordings with swerves on the approach (`routes/junction_train`, `routes/junction_late`): 13 and 14 of 18 junctions;
  - keeping the image layout in front of the driving head (`--spatial`): 13 and 15 of 18 junctions.
- [x] **Why the corners are cut:** once the car points into a turn too far, the models turn in even more, and the
      training data had no examples of being off the line in a turn. `v4t` adds 2,402 of the models' own turn frames,
      labelled with the way back to the AI's line (`--own-turns`). Validation: 4 streets, one run each (`g1_b`: 3).
      Test: 9 routes, one run each unless noted. Cuts are the mean metres inside the AI's line on validation

      | model | what is new | val | left / right cut | test | junctions (of 17) |
      |---|---|---|---|---|---|
      | `g1_b` | (best before) | 3 | 2.9 / 1.5 | **8, 8** | 15 |
      | `ot_a`, `ot_b` | own turn frames + route shape, from scratch | 2*, 4 | - / 1.1, 4.6 / 1.3 | 7, 7 | 16, 15 |
      | `nt_a` | `ot` + turns on streets of other maps | 4 | 4.7 / 1.5 | 7 | - |
      | `hd_a` | `ot` + the car's direction against the route | 3 | 4.9 / 1.5 | - | - |
      | `gt_a`, `gt_b` | own turn frames, 1 gentle epoch like `g1` | 1, 1 | 1.5, 1.3 / 1.5, 1.6 | - | - |
      | `gr_a`, `gr_b` | `gt` + route shape, 2 epochs | 2, 2 | 1.7, 1.6 / 1.6, 1.7 | - | - |
      | `ot_a`+`gt_a`, `ot_b`+`gt_b` | average plan of two models | 4, 4 | 2.4, 2.5 / 1.3, 1.3 | -, 5 | - |

      \* both failures came from a wrong road edge in the route file (below), so this count is too low.
      No model beats `g1_b` on the test routes. `ot` makes every turn it reaches there, including the left 403 m
      into test_10 that `g1_b` always misses, but cuts lefts more, up to 3 m onto the oncoming side.
      The gentle models have tidy lefts but turn too little. The pair looked best on validation and did not hold up
- [x] Fixed a test error: the map's road edge at the start of val_01 and val_03 was 4 m too narrow, so good drives were
      ended as "left_road" (`with_measured_kerbs` in `tools/add_road_edges`). The test routes were not affected
- [ ] Still failing: test_02 and test_09, where `ot` and the pair follow a hospital driveway that forks off right after
      the tram tracks, and lefts, which are either cut or not turned enough
- [ ] Corner cutting: the models cut ~1.6 m (right) to ~2.4 m (left) further inside than the AI on average, up to 4.8 m.
      The training recordings don't do this (median 0.1 m), so it isn't copied from the data. To test: the fixed
      8 m look-ahead of the pure pursuit in closed loop. It fitted the AI's own paths best offline
