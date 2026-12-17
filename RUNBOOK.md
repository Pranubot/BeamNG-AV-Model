# Runbook: from a fresh Windows PC to a trained, tested policy

Every step, in order, for a machine with no data yet. Commands are PowerShell, run from the repo
root with the virtual environment active. Times and sizes are estimates from the README logbook.

## 1. Install (once)

- Git, Python 3.12, a current NVIDIA driver
- BeamNG.tech **0.40.6** (not BeamNG.drive) with its `tech.key` in the install folder.
  It must be 0.40: `beamngpy` 1.37 can't talk to other versions.
- About 30 GB free: ~20 GB of recordings plus the training cache

```powershell
git clone https://github.com/Pranubot/BeamNG-AV-Model.git
cd BeamNG-AV-Model
python -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# GPU PyTorch FIRST: plain `pip install torch` on Windows is CPU-only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python -c "import torch; print(torch.cuda.is_available())"   # must print True
python -m pytest tests                                         # all pass, no simulator needed
```

Point the code at BeamNG (then open a new terminal so it takes effect):

```powershell
setx BNG_HOME "C:\path\to\BeamNG.tech.v0.40.6.0"
```

## 2. Smoke test (10 minutes): does the simulator connect and record?

```powershell
python -m tools.collect --route-set stage1_cov --routes train_01 --max-frames 100 --run-name smoke
python -m tools.check_episodes data/stage1/smoke
```

BeamNG launches by itself, the AI drives 100 frames (10 s of sim time), and `check_episodes` should
pass its hard checks. Fix anything here before the long run. Delete `data/stage1/smoke` afterwards.

## 3. Record the coverage set (~2 hours, ~20 GB)

The 40 routes are already planned in `routes/stage1_cov` (24 train, 4 val, 12 test, no shared
roads). This repeats the `cov1` run: the AI drives every route with small random swerves, so the
data includes recoveries.

```powershell
python -m tools.collect --route-set stage1_cov --routes all --perturb --perturb-steer 0.05 0.15 --run-name cov1
python -m tools.collect --route-set stage1_cov --routes train_09 --start-m 50 --perturb --perturb-steer 0.05 0.15 --run-name cov1_retry
python -m tools.check_episodes data/stage1/cov1
python -m tools.check_episodes data/stage1/cov1_retry
```

`train_09` stalls at its own start, hence the retry from 50 m in. The swerve range 0.05-0.15 is
from the README; confirm with Pranav if possible. A run can be stopped with Ctrl+C: episodes
already finished are kept.

## 4. Build the training cache

```powershell
python -m tools.build_train_cache data/stage1/cov1 data/stage1/cov1_retry --name v1
python -m tools.relabel_commands cache v1 --approach-m 15 --exit-m 15
python -m tools.build_path_targets v1
python -m tools.preview_synth v1        # look at outputs/preview_synth_v1.png before using --synth-fraction
```

## 5. Train: a baseline first, then the changes

This data is smaller than Pranav's (~29k vs 132k frames), so his `p1` numbers are not a fair
comparison. Train a baseline on the same cache, then change one thing at a time.

```powershell
# baseline: p1's settings on this cache
python -m tools.train --cache v1 --run-name base --target path --no-speed-input --include-start --command-power 0.5 --weight-decay 0.01 --epochs 6
# p3: + lateral weight and more recovery frames
python -m tools.train --cache v1 --run-name p3 --target path --no-speed-input --include-start --command-power 0.5 --weight-decay 0.01 --epochs 6 --recovery-fraction 0.4 --lateral-weight 4
# p3 + synthetic recovery views
python -m tools.train --cache v1 --run-name p3s --target path --no-speed-input --include-start --command-power 0.5 --weight-decay 0.01 --epochs 6 --recovery-fraction 0.4 --lateral-weight 4 --synth-fraction 0.3
```

Compare `val_correction_ratio` in each `outputs/train/<run>/metrics.csv` (README gate: >= 0.7).
Out of GPU memory (RTX 2060 = 6 GB)? Add `--batch-size 64`.

## 6. Drive the test routes in the simulator

```powershell
python -m tools.drive --model base --routes test --save-frames 10 --run-name base_test
python -m tools.drive --model p3 --routes test --save-frames 10 --run-name p3_test
```

Results go to `outputs/drive/<run>/`: routes arrived, mean completion, lane departures per km.
Then break the results down by maneuver (right turns completed, lane error per command, where
each failure happened), side by side:

```powershell
python -m tools.maneuvers base_test p3_test
```

Runs vary by chance. Before trusting a difference, train each setting with 2-3 seeds (`--seed 1`,
`--seed 2`, run names ending `_s0`, `_s1`, ...) and compare them: `clear` means the seed ranges
don't overlap, `noise` means they do.

```powershell
python -m tools.compare base_s0,base_s1 p3_s0,p3_s1
python -m tools.compare base_s0_test,base_s1_test p3_s0_test,p3_s1_test
```

## If something goes wrong

| Symptom | Likely cause |
|---|---|
| BeamNG doesn't start or `beamngpy` can't connect | Wrong BeamNG version (needs 0.40.x), wrong `BNG_HOME`, or no `tech.key` |
| `torch.cuda.is_available()` is False | CPU-only PyTorch: reinstall with the `--index-url` line above |
| `CUDA out of memory` | `--batch-size 64` |
| `no cache data/train_cache/...` | Step 4 not run, or a different `--name` |
| An episode ends early (`off_route`, stall) | Check its reason in `check_episodes`; rerun that route alone with `--routes <id>` |
