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
| `configs/mapping_rig.yaml` | Sensor rig: forward stereo pair (+ depth), 5 surround cameras, 64-beam LiDAR |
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

python -m pytest tests
```

Plots go to `outputs/`, recordings to `data/sessions/<name>/` (both gitignored).
Sessions use the harness layout, so its replay and COLMAP export work on them.

## Status

- [x] Area + perimeter ring planned offline (2.2 km, clockwise)
- [x] Ring recorder written (deterministic stepping, measured sim time, raw float depth)
- [x] Pilot run in the simulator (0.40.6, 100 frames, all sensors): spawn and AI pickup OK,
      0.25x realtime (full lap ~22 min wall). Found and fixed a camera shared-memory race
- [ ] Re-run pilot after the race fix; verify image/pose sync, then full lap
- [ ] Depth encoding calibrated against LiDAR
- [ ] Export to SLAM formats (TUM/EuRoC), run SLAM offline
- [ ] Evaluate trajectory/elevation/map against ground truth
