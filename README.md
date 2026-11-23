# BeamNG AV Model

Data collection for a vision-based driving model in BeamNG.tech (West Coast USA).
The current stage is **mapping**: drive a ring around the Belasco city grid,
record synchronized multi-camera data, and run SLAM offline to check how well it
reconstructs the area, including its ~85 m of elevation change. 

The longer-term collection plan is in [beamng_data_collection.md](beamng_data_collection.md).

## Layout

| Path | What |
|---|---|
| `avmap/` | Level reader (roads, zones, minimap from the level `.zip`), road graph, route loading and progress tracking |
| `areas/belasco_city.json` | Geofence for the city grid + ring definitions (via points) |
| `routes/` | Planned routes (dense centerline), written by `plan_ring` |
| `configs/mapping_rig.yaml` | Default sensor rig: forward stereo pair (left eye + depth), 64-beam LiDAR |
| `configs/mapping_rig_surround.yaml` | Same plus 5 surround cameras (~2x storage and render time) |
| `slam/orbslam3/` | Dockerfile for headless ORB-SLAM3 v1.0 |
| `tools/` | Command-line scripts (below) |
| `tests/` | Offline unit tests |

## Usage

Requires BeamNG.tech 0.40 + `beamngpy` 1.37 (protocol v1.27; 0.38/1.35 can't connect to 0.40), and
[beamng-sensor-harness](https://github.com/Pranubot/BeamNG-Experimentation)
installed (`pip install -e`). Paths are set in `avmap/config.py` (or the `BNG_HOME` env var).

```bash
# Offline (no simulator): inspect the area, plan the ring
python -m tools.plot_area --all-zones
python -m tools.plan_ring --area belasco_city --ring perimeter

# In the simulator: AI drives the ring while every sensor is recorded
python -m tools.record_ring --route belasco_city_perimeter --max-frames 100   # short pilot
python -m tools.record_ring --route belasco_city_perimeter                     # full lap + 150 m overlap

python -m tools.check_session          # verify the newest session (files, timing, depth vs LiDAR)

# Offline SLAM (Docker Desktop running)
python -m tools.export_slam                       # -> data/slam/<session>: KITTI stereo, TUM RGB-D, GT, settings
docker build -t avmap/orbslam3 slam/orbslam3      # once, ~20-40 min
python -m tools.run_orbslam --mode stereo         # or --mode rgbd; ~5 min for the full ring
python -m tools.eval_slam --mode stereo           # ATE, drift, elevation, loop closures -> eval.json/png

python -m pytest tests
```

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
- [ ] Export to SLAM formats (TUM/EuRoC) using measured extrinsics, run SLAM offline
- [ ] Evaluate trajectory/elevation/map against ground truth
