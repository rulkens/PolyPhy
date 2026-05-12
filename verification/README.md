# PolyPhy headless verification

This directory contains a self-contained verification that PolyPhy can run
the **MCPM 3D discrete pipeline headlessly on Apple Silicon Metal**, taking
a CSV of `(x, y, z, weight)` points and producing a 3D trace cube. It exists
to de-risk the upstream `skymap-rhizome` task of generating full-sky
cosmic-web density cubes from 2MRS+GLADE.

## Summary

**Yes — PolyPhy's `3d_discrete -b` batch mode works out of the box on macOS
Apple Silicon, on Metal, with no source patches.** Wall-clock is fast (~5s
for 100 iterations on 1M agents over a 482×512×348 grid). Two minor surprises
in the output format are documented under "Gotchas" below — neither is a
blocker, both just need awareness when consuming the cubes downstream.

## Pinned environment

| Item | Value |
| --- | --- |
| macOS | 15.7.4 |
| Architecture | arm64 (Apple Silicon) |
| Python | 3.10.20 |
| PolyPhy | commit `5f9cef8` (this checkout, installed editable) |
| Taichi | 1.6.0 |
| NumPy | 1.22.0 |
| Matplotlib | 3.5.3 |
| Backend reported by Taichi | `[Taichi] Starting on arch=metal` → `Arch.metal` |
| Frozen lockfile | `verification/requirements-frozen.txt` (116 packages) |

## How to reproduce

From the repo root (`/Users/rulkens/Development/vendor/python/PolyPhy`):

```bash
# 1. Set up the venv (only needed once)
python3.10 -m venv verification/.venv
verification/.venv/bin/pip install --upgrade pip
verification/.venv/bin/pip install -r requirements.txt
verification/.venv/bin/pip install -e .

# 2. Generate the synthetic 3-blob input CSV (deterministic; seed=42)
verification/.venv/bin/python verification/make_blobs.py

# 3. Run PolyPhy MCPM in headless batch mode.
#    NOTE: must `cd src/polyphy` first — PolyPhy hardcodes ROOT='../../'
#    in src/polyphy/core/common.py:135 and resolves the -f path relative
#    to that. Do NOT have /tmp/flag present, or Taichi forces CPU.
cd src/polyphy && \
  ../../verification/.venv/bin/python polyphy.py \
    3d_discrete -b -n 100 -f data/csv/blobs_synthetic.csv

# 4. Stash the latest trace cube under a stable filename and inspect it
cd ../..
cp "$(ls -t data/fits/trace_*.npy | head -1)" verification/trace_output.npy
verification/.venv/bin/python verification/inspect_cube.py
```

## What was run

| Parameter | Value |
| --- | --- |
| Pipeline | `3d_discrete` |
| Iterations (`-n`) | 100 |
| Trace resolution (`-t`) | default (max axis 512, auto-scaled to domain aspect) |
| Other flags | `-b` (batch mode), `-f data/csv/blobs_synthetic.csv` |
| Input | 999 synthetic points: 333 each from three Gaussian blobs (σ=15 Mpc) at `(-80, -60, 40)`, `(70, 20, -30)`, `(0, 90, 60)` |
| Agents (PolyPhy default) | 1,000,000 |

## Output observed

| Item | Value |
| --- | --- |
| Trace cube (timestamped) | `data/fits/trace_2026-05-12_11-27-59.npy` |
| Stable copy | `verification/trace_output.npy` (328 MB) |
| Companion file | `data/fits/deposit_2026-05-12_11-27-59.npy` |
| Trace shape | `(482, 512, 348, 1)` — 4D, trailing channel singleton |
| Trace dtype | `float32` |
| Trace min / max / mean | `0.0 / 47.30 / 0.275` |
| Trace nonzero fraction | `0.326` |
| Deposit shape | `(482, 512, 348, 2)` — 4D with 2 channels (data deposit, agent deposit) |
| Wall-clock (synthetic run) | ~5 s (`time` reports 5.07 s total, 0.4 s pure MCPM kernel time) |
| Wall-clock (sample run) | ~8.5 s for the bundled `sample_3D_linW.csv` (324,901 points) |
| GPU memory allocated | 36 MB synthetic / 40 MB sample |
| Slice PNG | `verification/slice.png` — three distinct blobs visible in both trace (left, agent network) and deposit (right, data point sources) panels |

## Gotchas / friction encountered

- **Output cubes are 4D, not 3D.** `trace_*.npy` has shape `(X, Y, Z, 1)` and
  `deposit_*.npy` has shape `(X, Y, Z, 2)`. The deposit's second channel is
  the agent-deposit field; channel 0 is the data-deposit field.
  Downstream code consuming these cubes must `np.squeeze` the trace and
  pick a channel from the deposit. The plan assumed plain 3D — wrong
  assumption, easy fix.
- **`-f` path is resolved relative to the CWD that's `src/polyphy/`, not
  the project root.** Driven by `ROOT = '../../'` hardcoded in
  `src/polyphy/core/common.py:135`. So you must `cd src/polyphy` before
  running, and pass paths like `data/csv/foo.csv` (which then refers to
  the project-root `data/csv/`). There's a `# TODO: determine ROOT
  automatically` comment in PolyPhy noting this rough edge.
- **CI uses `/tmp/flag` to force CPU mode.** `discrete3D.py:24` reads:
  `ti.init(arch=ti.cpu if os.path.exists("/tmp/flag") else ti.gpu, ...)`.
  If `/tmp/flag` exists from a prior CI-style invocation, Taichi will
  silently fall back to CPU. Verified absent before our runs.
- **MCPM trace alone doesn't show "blobs" cleanly.** With only 999 data
  points and 1M wandering agents, the trace cube on a linear color scale
  looks like uniform diffuse noise. Switching to log-norm and adding a
  side-by-side deposit-channel-0 view makes the three blobs obvious. This
  is expected — MCPM is a network-formation algorithm, the trace shows
  agent occupancy not data intensity. For visualizing data points, look
  at the deposit field's data channel.
- **`numpy<=1.22.0` built fine** on Python 3.10 + arm64 from PyPI wheels
  (no compilation needed). This was the named risk; it didn't materialize.
- **Taichi 1.6.0 selected Metal automatically** with no environment
  variables. Banner: `[Taichi] Starting on arch=metal`.
- **`data/fits/` was auto-created** by PolyPhy (line 180 of `common.py`),
  no manual setup needed.
- **No deprecation warnings of note** during the run. PolyPhy emits a
  large block of INFO-level logging to stderr that's worth piping through
  `tail` if you don't want to scroll.

## Files in this directory

- `PLAN.md` — the implementation plan that drove this verification.
- `README.md` — this file.
- `make_blobs.py` — deterministic synthetic-blob CSV generator (seed=42).
- `inspect_cube.py` — loads `trace_output.npy` + the latest deposit, prints
  stats, writes `slice.png`.
- `requirements-frozen.txt` — `pip freeze` of the working environment.
- `trace_output.npy` — the 328 MB cube produced from the synthetic run.
- `slice.png` — visual confirmation: three blobs in trace and deposit views.
- `.venv/` — Python 3.10 venv (gitignored; recreate with steps above).

## Decisions left for the next session

- Real catalog data ingestion (2MRS + GLADE → CSV).
- Three-nested-cube geometry: ±125 / ±375 / ±750 Mpc, all 256³, with
  padding/cropping logic.
- MCPM hyperparameter tuning beyond defaults (sensing distance, step
  size, agent count, attenuation rates — all settable via CLI flags;
  see `cli_helper.py`).
- `.npy → .scfd` conversion for the skymap renderer (lives in skymap repo).
- R2 upload pipeline.
- Whether to fork PolyPhy for any in-tree patches (so far: no).
