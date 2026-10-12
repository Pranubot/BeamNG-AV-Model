# BeamNG Data Collection Plan
### Vision-based AV model Stage 1: multiple routes, West Coast USA

---

## 0. Prerequisite

Everything below assumes BeamNG.tech + BeamNGpy.

---

## 1. Scope for this stage

| | |
|---|---|
| **Map** | West Coast USA, curated network of public-road routes |
| **Traffic** | None (Plan for a later stage) |
| **Task** | Route-conditioned lane following and selected intersection maneuvers |
| **Command** | `follow_lane`, `left`, `right`, `straight`, derived from the intended route before a junction |
| **Input** | Center-camera RGB + navigation command; ego speed if learning throttle/brake |
| **Aux targets** | Depth (primary), semantic annotation (secondary) |

Keep one small loop only as a smoke test. For actual collection, start with approximately 6–10 validated directed routes between named anchors (A→B, B→C, D→A, etc.). These are initial planning targets, not measured optimal counts. Include curves, straight roads, grades, and left/right/straight junction movements. Treat the reverse direction as a separate route and use it only where legal and drivable.

### Route selection and episodes

- Store a versioned route manifest: `route_id`, ordered waypoint IDs, intended road segments, start pose, destination, direction, maneuver sequence, speed profile, and split assignment.
- Randomly select among validated routes using a logged seed, with weights favoring underrepresented road segments and maneuvers. Uniform route sampling can still repeatedly cover the same roads. Report retained distance/time by segment, direction, maneuver, and speed bin.
- Define arrival using destination tolerance AND progress through required segments, not proximity alone. End or reset on arrival, timeout, prolonged stall, wrong-route travel, collision, or unrecoverable departure; record the termination reason. Set tolerances during the pilot.
- Sample safe intermediate starts as additional episodes, preserving the remaining route and command schedule. Exclude starts inside junctions until verified.
- Set navigation commands from the planned maneuver with a documented approach distance and exit rule. Never infer a training command from what the expert happened to do afterward. At a branching junction, RGB alone cannot specify which destination the driver wants.

**Stage boundary:** This tests navigation and lane control without traffic. It does not demonstrate full autonomous driving, traffic interaction, or generalization to other maps. If strict RGB-only input is required, initially restrict routes to unambiguous lane-following sections; commanded branching requires a navigation input.

---

## 2. Use BeamNG's built in AI driver

Use BeamNG's AI as a candidate expert, following each selected route. Validate every route without perturbations before long collection sessions.

```
# Illustrative API shape; verify against the installed BeamNGpy version.
vehicle.ai.drive_using_waypoints(
    wp_target_list=route_waypoint_ids,
    no_of_laps=1,
    drive_in_lane=True,
    aggression=0.3,
)
```

`span` explores the road network; it does not enforce a designated loop or route. The waypoint-list API uses shortest paths between successive targets, so add intermediate waypoints and check actual segment coverage to constrain the intended path. Confirm API availability in the installed version before implementation. [Official AI API source](https://github.com/BeamNG/BeamNGpy/blob/master/src/beamngpy/api/vehicle/ai.py)

AI control is not automatically a correct label. Inspect corner cutting, lane choice, junction behavior, speed, and recovery quality. Reject recurring failures or remove the route until fixed. Record AI settings and target speed; start conservatively rather than randomizing aggression indiscriminately.

---

## 3. The labels

**The car may be in a bad state. The recorded label must always be the correct action from that state.**

This is the single most important rule in the whole pipeline after doing research on data collection.

You want the dataset to contain off-center, badly-angled, drifting-toward-the-shoulder states; those are exactly what the policy hits at test time through covariate shift, and it has no idea what to do unless it has seen them.

You do not want to record the actions that produced those states. Logging your own drift as the label teaches the model to drift. 

Exclude invalid expert actions and injected perturbation actions, rather than automatically excluding every frame in a poor position. Correct expert recovery actions from those states are useful training targets.


---

## 4. Generating recovery data

Collect a clean baseline first. As an initial experiment, aim for approximately **80% clean / 20% validated recovery samples** in training batches, then compare with a clean-only baseline. There is no established optimal recovery fraction for this project; tune it using held-out closed-loop results. Store all phases so sampling ratios can change without recollecting.

### 4a. Disengage–perturb–recover (primary method)

At randomized eligible times on validated road sections (initially away from junctions, barriers, and high-speed corners):

1. `ai.set_mode('disabled')`
2. Apply a manual steering offset for 0.3–1.0s (vary magnitude and sign)
3. Re-enable the AI
4. **Mark every frame from steps 1–2 as excluded.** Resume `keep=0` when expert authority and time alignment are verified; do not wait until the vehicle is centered, which would discard the useful recovery. Treat physical reset transients separately from expert handover.

Retain only verified corrective behavior. Log perturbation start/end, magnitude, duration, expert handover, and recovery outcome. Begin with small bounded offsets at low speed; abort unsafe trials. Reapply and verify the intended route after re-enabling AI. The AI may fail to recover, and such actions must not become expert labels.

### 4b. Triple cameras (optional supplement)

Left / center / right cameras at ~0.6m are an optional augmentation. A fixed steering correction is only an approximation: validate it across speed and curvature, preserve quality masks, and measure the added render cost. Side views do not reproduce the dynamics of a physically displaced vehicle.

Given that render time is the binding constraint on my laptop, I'm treating this as optional. Method 4a is sufficient, but I may employ something like this in the future.

---

## 5. Camera configuration

| Setting | Value | Reasoning |
|---|---|---|
| Capture resolution | **320×240** | One quarter as many pixels as 640×480; actual render/decode savings must be measured |
| Aspect / FOV | **4:3 aspect; explicit vertical FOV to be chosen in pilot** | Aspect ratio is not FOV; log both FOV and camera calibration, preserving peripheral road edges |
| Crop (at load, not capture) | **Pilot-dependent; preserve raw capture** | Inspect hills and junctions before cropping; avoid losing useful road context and document resize/letterbox geometry |
| Capture rate | **10 Hz** | Higher yields near-duplicate frames |

640×480 is affordable on storage but expensive on collection throughput and dataloader throughput, and I train at 224×224 regardless, so the extra pixels get discarded every epoch.

---

## 6. Telemetry schema

I will log generously. I may need certain metrics in the future which I necessarily dont need now, and it's low cost in storage.

### Frame identity
| Field | Notes |
|---|---|
| `sim_time` | Simulation time |
| `frame_idx` | |
| `episode_id` | |
| `keep` | Integer reason code (section 7)|

### Sensor streams
| Field | Notes |
|---|---|
| RGB | Center camera |
| Depth | Auxiliary supervision target (section 8) |
| Semantic annotation | Secondary auxiliary target — (section 9) |

### Ego state
| Field |
|---|
| Position (x, y, z) |
| Orientation quaternion |
| Velocity vector + scalar speed |
| Yaw rate |
| Longitudinal / lateral acceleration |

### Controls: labels
| Field |
|---|
| Steering |
| Throttle |
| Brake |
| Gear |
| Handbrake |

### Context
| Field | Notes |
|---|---|
| `command` | Route-derived `follow_lane`, `left`, `right`, or `straight`; use the same command interface at evaluation |
| Time of day | |
| Weather preset | |
| Vehicle model | |
| Spawn point ID | |

### Required additions before implementation

These are proposed schema fields, not a claim that BeamNG exposes every value directly. During the pilot, map each field to a verified API, a documented derivation, or an explicit unavailable/null value. Never silently substitute zero for missing data.

| Group | Fields / purpose |
|---|---|
| Synchronization | `sim_step`, per-stream capture timestamp or step, telemetry sample timestamp, action timestamp, action validity interval, sensor age, dropped/duplicate frame flags. Camera receipt time is not necessarily capture time. |
| Route and intent | `route_id`, route manifest version, segment ID, target waypoint index, route progress/distance remaining, maneuver ID, distance to next maneuver, requested speed, route deviation flag. Needed for balancing, navigation, and wrong-turn detection. |
| Control provenance | `controller_source` (AI / perturbation / policy), requested controls where available, measured/applied control values separately, expert handover timestamp, control units/ranges and steering sign. Do not assume steering-wheel angle equals normalized steering input. |
| Quality and recovery | `phase` (clean / perturbation / handover / recovery / reset), `label_valid`, `exclusion_reasons`, perturbation ID, recovery success, intervention event, episode termination reason. Preserve multiple simultaneous exclusion reasons. |
| Evaluation signals | Damage and damage delta; collision/contact event if supported; off-road and lane-departure status, signed lateral and heading errors, lane/road ID and geometry source where reliable. Damage alone can miss contacts; unavailable lane geometry must be marked unknown. |
| Sensor integrity | RGB/depth/annotation availability, depth validity mask and encoding, sample-to-shard key, missing-data flags. Prevent silent image/label mismatches. |

### Episode/run metadata (store once, reference by ID)

- Dataset/schema version, collector revision, BeamNG.tech and BeamNGpy versions, map/version, vehicle configuration, AI settings, random seed, route manifest, and split.
- Camera intrinsics or full projection specification (resolution, FOV), extrinsics relative to ego, near/far planes, depth units/encoding/inversion/postprocessing, semantic palette/class mapping, graphics and lighting settings.
- Physics step rate, requested and observed capture rates, coordinate frames, units, quaternion component order, acceleration frame/gravity convention, and clock definitions.
- Initial vehicle state, reset method, and weather/road-surface configuration where supported. Record actual settings rather than only a preset name.

**Useful later:** wheel speeds/slip, RPM, ABS/traction-control activation, steering angle, and surface/material ID, where available. These help diagnose dynamics failures but are lower priority than synchronization, intent, and label validity. Keep simulator-only ground truth out of policy inputs unless explicitly part of the model design.

### Label timing contract

Define a sample as observation at simulation time `t` paired with the expert action governing the following control interval. Verify whether each exposed control signal represents a request, an applied value, or a past physics step. Use explicit stepping and a measured alignment test; flag stale/asynchronous samples rather than assuming all polls are simultaneous. Log low-cost state/control telemetry at the control rate when it exceeds the 10 Hz image rate.

### Critical: store raw pose, derive waypoints offline

Do not bake ego-frame future waypoints into the dataset at collection time. That freezes your horizon and spacing choices, and you will want to change them. Store the raw pose log and compute waypoints in the dataloader.

Also store the intended route: realized future poses describe what happened, while route waypoints describe navigation intent. Future-trajectory targets must not cross resets, episode ends, perturbations, invalid expert intervals, or missing telemetry. Mask any target whose required future horizon is invalid, even if its starting frame has `keep=0`.

---

## 7. The `keep` flag in detail

The boundary between *"car is in a bad state"* and *"car is being driven badly"*.

Why a column instead of simply not writing the file: you cannot reliably judge the boundary in the moment. Suspension settling, throttle lag, the exact frame the AI regains authority; I need to revisit these cutoffs after watching the first model drive. If the frames were deleted, revisiting can't exist. 

### Reason codes

| Code | Meaning |
|---|---|
| `0` | Keep: expert in control, label valid |
| `1` | Perturbation active: label is the injected action |
| `2` | Settling: post-teleport / post-release transient |
| `3` | Expert misbehaving: AI cut a corner, got stuck, collided |
| `4` | Episode boundary: first/last ~2s |
| `5` | Sensor/timing failure: missing, stale, duplicated, or misaligned sample |
| `6` | Route/command invalid or inconsistent with actual traversal |

Filter `keep == 0` at load time. Keep everything on disk. 

Keep `keep` for compatibility, but make `label_valid` and the complete `exclusion_reasons` list authoritative and derive the primary code from them. Replace the blanket first/last ~2s rule with measured initialization and target-horizon validity; an ordinary route ending does not automatically invalidate preceding control labels.

---

## 8. Depth as auxiliary supervision

A second head predicts the depth map from the same encoder features:

```
L = L_control + λ · L_depth        λ ≈ 0.1–1.0
```

Tune λ so gradient magnitudes are comparable. The depth head is discarded at inference: RGB in, controls out.

### Why it matters

With 2–3 hours of data, a steering-only loss gives one scalar of supervision per frame, a weak signal for learning what a road is. The depth head gives ~50,000 supervised values per frame, and can only be solved by learning 3D scene structure.

This may encourage geometric features and reduce memorization, but does not guarantee either. Its benefit must be demonstrated on held-out roads and closed-loop evaluation.

Depth supervision is a core research hypothesis of this project: simulator geometry may improve a policy that uses camera perception at inference. Navigation command and any chosen speed input remain part of the inference interface.

### Implementation

- Small decoder: 3–4 transposed conv layers. Predict at ¼ resolution. you don't need pixel-perfect depth, you need the encoder to have learned geometry.
- Predict inverse depth (`1/d`) or log depth. Raw metric depth is dominated by sky and distant terrain, and the loss gets swamped by errors on things that don't matter.
- Clip range (~0.5–80m), mask out sky pixels.
- Scale-invariant loss or plain L1 on inverse depth both work fine.

### Run the ablation

Train identical models at λ=0 and λ>0; compare closed-loop route completion, not validation loss. Important part to be sure of. 

---

## 9. Semantic annotation

Per-pixel class labels from BeamNG's annotation camera.

(Verify availability on West Coast USA during the 10-minute test collection, annotation values are not available on all BeamNG maps.)

Cheap to collect (~290 MB/hour at 224×224, single-channel PNG). What it gets us:

**Second auxiliary head.** Segmentation teaches category structure the way depth teaches geometry: depth says *something is 15m ahead*, segmentation says *it's a car, not a wall*. Complementary, and well-established in the driving literature. Collapse BeamNG's class list to 5–8 relevant classes (road, lane marking, vehicle, building, vegetation, sky, other); fine-grained classes add loss noise without helping.

**Diagnostic signals.** Semantic images help inspect failures, but a forward camera does not reliably see the ego footprint, and pixel proximity is not a collision test. Use validated road/lane geometry with ego pose for departures, and available physics contact/damage signals for collisions. Audit their coverage during the pilot.

**Failure analysis.** When the model fails at one specific corner, the semantic map combined with attention or gradient visualization gives us further insight

**Exact masking.** Excluding sky and hood from the depth loss becomes exact rather than heuristic.

**Priority:** depth first, ablated and working. Segmentation is the follow-on experiment. 

---

## 10. Simulation configuration notes

- **Enable deterministic mode.** Step the simulation explicitly rather than sleeping in a loop. Wall-clock-driven capture produces variable timesteps that silently corrupt velocity and waypoint derivations.
- **Lower graphics settings.** Texture quality barely affects the geometry the model learns from, and it meaningfully raises frames-per-hour.
- **Make the collector resumable.** BeamNG with cameras attached typically runs *slower* than realtime; 3 hours of driving data may take 6–12 wall hours.

---

## 11. Storage and file format

### Provisional estimates (10 Hz; remeasure with chosen depth encoding)

Do not choose 8-bit depth solely to match these estimates. Verify the camera API's quantization and metric-depth conversion; prefer calibrated 16-bit depth with an explicit scale and invalid value, or float depth if needed. Check reconstruction error over the intended range. The API exposes depth encoding/postprocessing options whose meaning must be verified against the installed version. [Official camera reference](https://documentation.beamng.com/api/beamngpy/master/beamngpy.html)

| Setup | Per hour | 8 hours |
|---|---|---|
| 224×224, center only | ~1.7 GB | ~14 GB |
| 224×224, triple cams | ~3 GB | ~24 GB |
| **320×240, center only** | **~3 GB** | **~24 GB** |
| 640×480, center only | ~7.5 GB | ~60 GB |

These are unverified budgeting estimates. Measure bytes per frame, compression, collection throughput, and loader throughput from the pilot; storage depends on image content and depth encoding, not resolution alone.

**Total project budget: 60–80 GB**, including BeamNG.tech (~30 GB+), checkpoints (~135 MB each for ResNet-18 + Adam state), and evaluation videos.

### File count is the real bottleneck

8 hours at 10 Hz across three image streams ≈ **800,000 files**. On NTFS that makes directory operations sluggish and can starve the dataloader — a GPU idling on disk, which a laptop cannot afford.

**Pack into shards at collection time**, not as a later migration:
- WebDataset (`.tar`, read sequentially) or HDF5
- A few hundred MB per shard
- Sequential reads instead of hundreds of thousands of random small ones
- Far faster to move or back up

Telemetry: one Parquet file per episode.

Write to **NVMe**, not external or spinning disk — the entire dataset is re-read every epoch.

---

## 12. Condition variation and holdout

Randomize per episode within its assigned split:
- Validated route and safe start pose
- Legal direction of travel, represented as a separate route
- Time of day and bounded target-speed profile
- Eligible perturbation schedule after a clean baseline is working

Keep one vehicle for training.

### Decide the holdout before collecting

Partition by road corridor/segment groups before collection. Different endpoint pairs that share most of their roads are not an unseen-road holdout. Keep shared connectors out of scored unseen-road sections or report them separately. Never randomly split adjacent frames; keep complete episodes and near-duplicate traversals together.

- **Training:** balanced routes and approved variations from training corridors.
- **Validation:** separate corridors/episodes for tuning the recovery ratio, model, and auxiliary losses.
- **Final test:** frozen unseen corridors and seeds, used after design choices are fixed. Report completion, collisions, departures, wrong turns, intervention rate per km, and distance traveled before failure.
- **Separate stress tests:** unseen lighting, held-out direction, and later another vehicle or map. A direction used in training is not a direction holdout. Random starts on familiar roads test robustness, not geographic generalization.

Compare the clean-only baseline, recovery-data variant, and depth/segmentation ablations on the same test episodes. Log the navigation commands supplied during policy evaluation; do not give the policy future expert poses.

## 13. Pilot before large-scale collection

1. Pin compatible simulator/API versions and verify waypoint routing, sensor fields, control semantics, and camera depth/annotation decoding.
2. Run each proposed route cleanly; inspect junction commands, actual segment coverage, arrival detection, AI failures, and speed behavior. Remove unreliable routes.
3. Capture a short pilot (approximately 10 minutes) with straight driving, turns, braking, a reset, and a small recovery trial. Check image/action alignment, missing frames, calibration, exclusion flags, and future-target masks.
4. Measure storage and simulation throughput with the actual encoding and graphics settings. Inspect images before reducing visual quality further.
5. Freeze route splits and the telemetry contract, then collect the clean baseline. Add recovery data only after confirming expert corrections are usable.

The next step is implementation of this reviewed plan; no collector changes are included in this document revision.

