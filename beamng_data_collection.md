# BeamNG Data Collection Plan
### Vision-based AV model Stage 1: closed loop, West Coast USA

---

## 0. Prerequisite

Everything below assumes BeamNG.tech + BeamNGpy.

---

## 1. Scope for this stage

| | |
|---|---|
| **Map** | West Coast USA, one small closed loop of public road |
| **Traffic** | None (Plan for a later stage) |
| **Task** | Lane following |
| **Command** | `follow_lane` on every frame (column exists for later use if variety of data is needed) |
| **Input** | RGB, center camera |
| **Aux targets** | Depth (primary), semantic annotation (secondary) |

Use a loop of ordinary road; verify the loop actually closes by driving it with the built-in AI first.

**Gate for stage 1:** 10 consecutive laps, zero interventions, both directions, random spawns, two lighting conditions.

---

## 2. Use BeamNG's built in AI driver

I will not drive manually. Instead of human driving with variable change for hours, the ai autopilot will drive around in the loop (perfect for long sessions)

```
ai.set_mode('span')    
ai.drive_in_lane(True)
ai.set_aggression(0.3-0.5)
```

The AI may have quirks like corner cutting, odd turning lines, etc. Whatever it does, the model copies exactly. I will let it run without collection and note recurring misbehaviors so you can flag them in the `keep` column.

---

## 3. The labels

**The car may be in a bad state. The recorded label must always be the correct action from that state.**

This is the single most important rule in the whole pipeline after doing research on data collection.

You want the dataset to contain off-center, badly-angled, drifting-toward-the-shoulder states; those are exactly what the policy hits at test time through covariate shift, and it has no idea what to do unless it has seen them.

You do not want to record the actions that produced those states. Logging your own drift as the label teaches the model to drift. 

I have to label the frames that gets the vehicle in poor positions to make sure they arent weighed in training.


---

## 4. Generating recovery data

I will target roughly **1 part clean : 2 parts recovery**. Most of the dataset being recovery data is ideal.

### 4a. Disengage–perturb–recover (primary method)

On a timer, every ~10–15 seconds:

1. `ai.set_mode('disabled')`
2. Apply a manual steering offset for 0.3–1.0s (vary magnitude and sign)
3. Re-enable the AI
4. **Mark every frame from steps 1–2 as excluded.** Resume `keep=0` only after the settling window.

The retained frames show a car pointed wrong with the expert's correction as the label. That is precisely the distribution the policy needs and would otherwise never see.

### 4b. Triple cameras (optional supplement)

Left / center / right cameras at ~0.6m with a fixed steering correction added to the side-camera labels (the NVIDIA PilotNet trick). Free recovery data with no masking logic, at 3× render cost.

Given that render time is the binding constraint on my laptop, I'm treating this as optional. Method 4a is sufficient, but I may employ something like this in the future.

---

## 5. Camera configuration

| Setting | Value | Reasoning |
|---|---|---|
| Capture resolution | **320×240** | ~2.5× cheaper than 640×480 on both render and decode; leaves headroom above the 224×224 training size |
| Aspect / FOV | **4:3** | Preserves peripheral road edges; square crops discard the sides where cross-traffic will appear |
| Crop (at load, not capture) | **Top ~25%, bottom ~10%** | Removes sky and hood, which carry no signal (might change % in the future) |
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
| `command` | `follow_lane` will be used for everything now, but in the future that may change|
| Time of day | |
| Weather preset | |
| Vehicle model | |
| Spawn point ID | |

### Critical: store raw pose, derive waypoints offline

Do not bake ego-frame future waypoints into the dataset at collection time. That freezes your horizon and spacing choices, and you will want to change them. Store the raw pose log and compute waypoints in the dataloader.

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

Filter `keep == 0` at load time. Keep everything on disk. 

---

## 8. Depth as auxiliary supervision

A second head predicts the depth map from the same encoder features:

```
L = L_control + λ · L_depth        λ ≈ 0.1–1.0
```

Tune λ so gradient magnitudes are comparable. The depth head is discarded at inference: RGB in, controls out.

### Why it matters

With 2–3 hours of data, a steering-only loss gives one scalar of supervision per frame, a weak signal for learning what a road is. The depth head gives ~50,000 supervised values per frame, and can only be solved by learning 3D scene structure.

This forces the encoder to represent geometry rather than latch onto whatever texture happens to correlate with steering on your particular loop. It is a regularizer against memorization, which is the main risk on a small map.

It is also the intellectual core of my project; the mechanism by which "camera-only" becomes plausible, and the closest analogue to what Tesla actually does.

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

**Free evaluation metrics.** Count road pixels under the ego footprint to detect lane departure; detect collisions via proximity of vehicle-class pixels. Cheaper than deriving these from physics state.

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

### Estimates from Claude (10 Hz, JPEG q90 RGB, 8-bit PNG depth)

| Setup | Per hour | 8 hours |
|---|---|---|
| 224×224, center only | ~1.7 GB | ~14 GB |
| 224×224, triple cams | ~3 GB | ~24 GB |
| **320×240, center only** | **~3 GB** | **~24 GB** |
| 640×480, center only | ~7.5 GB | ~60 GB |

At 224×224: RGB ~650 MB, depth ~790 MB, annotation ~290 MB per hour. Depth costs *more* than RGB because PNG is lossless — meaning resolution hurts roughly twice as fast as intuition suggests.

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

Randomize per episode:
- Spawn point along the loop
- Direction of travel
- Time of day (maybe, still considering)

Keep one vehicle for training.

### Decide the holdout before collecting

The generalization tests that reveal memorization:
- Reverse direction (never trained)
- Changed time of day / weather
- Random spawn points, not the start line
- Different vehicle (different hood shape, camera height)

