# PolyPhy headless 3D verification — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove that PolyPhy can produce a 3D MCPM trace cube on this Apple-Silicon Mac, in batch (headless) mode, from a synthetic 3-Gaussian-blob CSV — and document exactly how, so it's re-runnable months from now.

**Architecture:** Use PolyPhy's existing `3d_discrete -b` batch pipeline as-is (no fork). Install from this checkout at a pinned SHA into a Python 3.10 venv. Generate a 1000-point synthetic CSV inside `data/csv/`, run PolyPhy with the documented batch invocation, then load the resulting `data/fits/trace_<TIMESTAMP>.npy`, sanity-check shape/dtype/range, and emit a slice PNG. All scratch artifacts live under `verification/` except the CSV (which must sit in `data/csv/`) and the cube (which PolyPhy writes to `data/fits/`).

**Tech Stack:** Python 3.10, PolyPhy @ `5f9cef8` (current HEAD), Taichi 1.6.0 (Metal backend, auto-selected via `ti.gpu`), NumPy ≤1.22, Matplotlib 3.5.3 — all pinned in `requirements.txt`.

---

## Key facts established during recon (don't re-derive)

- Batch invocation (from `.github/workflows/batch_mode.yml:31`):
  `cd src/polyphy && python3 polyphy.py 3d_discrete -b -n <iters> -f <csv-relative-to-src/polyphy>`
- The `-b/--batch-mode` flag REQUIRES `-n/--num-iterations`; omitting one raises an assertion.
- CSV format: headerless, comma-separated, 4 columns `(x, y, z, weight)`. Domain auto-computed from data min/max with 5% margin.
- Output: PolyPhy writes `.npy` files to `data/fits/` relative to the project root (NOT relative to `src/polyphy/`). Files are named `trace_<TIMESTAMP>.npy` and `deposit_<TIMESTAMP>.npy`. Per the CI check, a 3D run produces additional related files; expect ~2–4 new `.npy` files per run.
- Trace cube dtype is `float32`, shape derived from `-t/--trace-res-max` (default 512), auto-scaled to domain aspect ratio.
- Backend init (`src/polyphy/kernel/discrete3D.py:24`): `ti.init(arch=ti.cpu if os.path.exists("/tmp/flag") else ti.gpu, device_memory_GB=4)`. CI creates `/tmp/flag` to force CPU on GPU-less runners. **On this Mac we must NOT create `/tmp/flag`** so Taichi picks Metal.
- README (line 64) shows a 3D example with `-x 0 -y 0` — these flags exist but are not required; defaults are fine.

## File structure

Files created in this plan:

- `verification/PLAN.md` — this file.
- `verification/README.md` — written **last**, captures findings: what worked, what didn't, run time, parameters used, gotchas.
- `verification/make_blobs.py` — generates the synthetic 1000-point 3-blob CSV. Reproducible (fixed seed).
- `verification/inspect_cube.py` — loads the most recent `trace_*.npy`, prints shape/dtype/min/max/mean, saves a max-projection slice PNG.
- `data/csv/blobs_synthetic.csv` — generated input (untracked or tracked? leave untracked for now; `make_blobs.py` regenerates it deterministically).
- `verification/slice.png` — visual confirmation that the three blobs show up as bright regions.
- `verification/trace_output.npy` — copy of the trace cube PolyPhy produced (so we don't have to chase timestamps to find it later).

Not modified: any PolyPhy source. If we discover we *need* to patch PolyPhy, **STOP** and surface that to the user — a fork decision needs human input (per the original spec).

---

## Task 1: Set up pinned Python 3.10 venv with PolyPhy + deps

**Files:**
- Create: `verification/.python-version` (optional; documents the version)
- Modify: none (PolyPhy installed editable from current checkout)

- [ ] **Step 1: Confirm Python 3.10 is available**

Run: `python3.10 --version`
Expected: `Python 3.10.x` printed. If the binary isn't present, install via `brew install python@3.10` and re-run. Do NOT silently fall back to a different version — CI tests 3.9/3.10 and `numpy<=1.22.0` won't build on 3.12+.

- [ ] **Step 2: Create venv at `verification/.venv`**

Run: `python3.10 -m venv /Users/rulkens/Development/vendor/python/PolyPhy/verification/.venv`
Expected: directory `verification/.venv/bin/python` exists.

- [ ] **Step 3: Upgrade pip inside the venv**

Run: `verification/.venv/bin/pip install --upgrade pip`
Expected: pip upgrade succeeds, no errors.

- [ ] **Step 4: Install PolyPhy's pinned requirements**

Run: `verification/.venv/bin/pip install -r requirements.txt`
Expected: all packages install. Watch specifically for `taichi==1.6.0` and `numpy<=1.22.0` succeeding on macOS arm64. If `numpy<=1.22.0` fails to build on Python 3.10 arm64, **STOP** and report — this is the most likely Apple-Silicon-specific blocker.

- [ ] **Step 5: Install PolyPhy itself (editable, from this checkout)**

Run: `verification/.venv/bin/pip install -e .`
Expected: `polyphy` package installed; `verification/.venv/bin/polyphy` console script appears (per `setup.cfg` `console_scripts`).

- [ ] **Step 6: Smoke-test Taichi Metal backend**

Run: `verification/.venv/bin/python -c "import taichi as ti; ti.init(arch=ti.gpu); print('arch:', ti.lang.impl.current_cfg().arch)"`
Expected: prints `[Taichi]` init lines mentioning `Metal` (or `arch_metal`). If it falls back to CPU or errors, capture the message — Taichi 1.6.0 on Apple Silicon is the named risk in the spec.

- [ ] **Step 7: Record what we installed**

Run: `verification/.venv/bin/pip freeze > verification/requirements-frozen.txt`
Expected: file written, contains `polyphy==…`, `taichi==1.6.0`, `numpy==1.22.0`.

- [ ] **Step 8: Commit (skip if user prefers no intermediate commits — confirm first)**

This step is optional; the user has not asked for commits. Skip unless asked. If asked:

```bash
git add verification/PLAN.md verification/requirements-frozen.txt
git commit -m "Pin PolyPhy verification environment"
```

---

## Task 2: Smoke-run PolyPhy on the bundled 3D sample

**Why first:** Before introducing our own CSV, prove the canonical CI invocation works on this machine. If this fails, our synthetic CSV won't be the cause.

**Files:**
- Modify: none. Output goes to `data/fits/`.

- [ ] **Step 1: Note the existing `data/fits/` contents**

Run: `ls -1 data/fits/ 2>/dev/null | wc -l && ls -1 data/fits/ 2>/dev/null`
Expected: lists current files (may be empty). Capture this baseline so we can identify what the next run produces.

- [ ] **Step 2: Confirm `/tmp/flag` does NOT exist**

Run: `test -e /tmp/flag && echo PRESENT-MUST-REMOVE || echo absent`
Expected: `absent`. If present, run `rm /tmp/flag` — its presence forces CPU mode (CI artifact).

- [ ] **Step 3: Run the canonical CI 3D batch command**

Run:
```bash
cd src/polyphy && \
  /Users/rulkens/Development/vendor/python/PolyPhy/verification/.venv/bin/python \
  polyphy.py 3d_discrete -b -n 100 -f data/csv/sample_3D_linW.csv
```
Expected: process exits 0. Time the run (`time` prefix is fine). Capture the full stdout/stderr — Taichi prints its backend banner, which we want to confirm says Metal.

If it crashes: **stop and diagnose**. Likely failure modes — capture the error verbatim:
- `numpy` deprecation: PolyPhy may use APIs removed past 1.22.
- Taichi Metal init error: may need a Taichi version bump (would require touching `requirements.txt`).
- Missing module: editable install path issue.

- [ ] **Step 4: Verify outputs landed in `data/fits/`**

Run: `ls -lt data/fits/ | head -10`
Expected: at least one new `trace_<TIMESTAMP>.npy` and one new `deposit_<TIMESTAMP>.npy`. Note the count delta from Step 1 — the CI workflow expects 4 files total after running both 2D and 3D, so a 3D-only run should add ~2 files (or up to 4 if other artifacts emit).

- [ ] **Step 5: Quick numpy sanity-load of the smoke-test trace**

Run:
```bash
verification/.venv/bin/python -c "
import numpy as np, glob, os
f = max(glob.glob('data/fits/trace_*.npy'), key=os.path.getmtime)
a = np.load(f)
print('file:', f)
print('shape:', a.shape, 'dtype:', a.dtype)
print('min/max/mean:', a.min(), a.max(), a.mean())
"
```
Expected: 3-tuple shape, dtype `float32`, non-degenerate value range (max > min, mean > 0). If max == 0 the simulation didn't actually deposit anything — flag it.

---

## Task 3: Generate the synthetic 3-blob CSV

**Files:**
- Create: `verification/make_blobs.py`
- Create: `data/csv/blobs_synthetic.csv` (output of the script)

- [ ] **Step 1: Write the generator**

Create `verification/make_blobs.py`:

```python
"""Generate a synthetic 3-Gaussian-blob point cloud as PolyPhy CSV input.

Output: headerless CSV with columns (x, y, z, weight), units in Mpc-ish.
Reproducible: fixed seed.
"""
import numpy as np

OUT = "data/csv/blobs_synthetic.csv"
N_PER_BLOB = 333
RNG = np.random.default_rng(seed=42)

# Three blob centers spread across ~250 Mpc box, distinct enough to be
# visually identifiable as separate bright regions in a slice.
CENTERS = np.array([
    [-80.0, -60.0,  40.0],
    [ 70.0,  20.0, -30.0],
    [  0.0,  90.0,  60.0],
])
SIGMA = 15.0  # Mpc, isotropic
WEIGHT_MEAN = 10.0
WEIGHT_STD = 2.0


def main() -> None:
    rows = []
    for cx, cy, cz in CENTERS:
        xyz = RNG.normal(loc=(cx, cy, cz), scale=SIGMA, size=(N_PER_BLOB, 3))
        w = RNG.normal(loc=WEIGHT_MEAN, scale=WEIGHT_STD, size=(N_PER_BLOB, 1))
        w = np.clip(w, 0.5, None)  # PolyPhy expects positive weights
        rows.append(np.hstack([xyz, w]))
    data = np.vstack(rows)
    np.savetxt(OUT, data, delimiter=",", fmt="%.6f")
    print(f"wrote {len(data)} rows to {OUT}")
    print(f"x range: {data[:,0].min():.1f} .. {data[:,0].max():.1f}")
    print(f"y range: {data[:,1].min():.1f} .. {data[:,1].max():.1f}")
    print(f"z range: {data[:,2].min():.1f} .. {data[:,2].max():.1f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it**

Run: `verification/.venv/bin/python verification/make_blobs.py`
Expected: prints `wrote 999 rows to data/csv/blobs_synthetic.csv` and three coordinate ranges roughly within ±100 Mpc. (333 × 3 = 999 — close enough to the spec's "~1000".)

- [ ] **Step 3: Verify the file shape matches PolyPhy's expectation**

Run: `head -3 data/csv/blobs_synthetic.csv && echo --- && wc -l data/csv/blobs_synthetic.csv`
Expected: 3 lines of 4 comma-separated floats, no header, total 999 lines. Compare visually against `head -3 data/csv/sample_3D_linW.csv` to confirm formatting matches.

---

## Task 4: Run PolyPhy on the synthetic CSV

**Files:**
- Modify: none. Output goes to `data/fits/`.

- [ ] **Step 1: Snapshot `data/fits/` again**

Run: `ls -1 data/fits/ > /tmp/fits_before.txt; wc -l /tmp/fits_before.txt`
Expected: count is recorded so we can diff.

- [ ] **Step 2: Run PolyPhy on the blob CSV**

Run:
```bash
cd src/polyphy && \
  time /Users/rulkens/Development/vendor/python/PolyPhy/verification/.venv/bin/python \
  polyphy.py 3d_discrete -b -n 100 -f data/csv/blobs_synthetic.csv
```
Expected: exits 0. **Record the wall-clock time** for the README. Stdout should mention Metal backend and 100 iterations.

Note: PolyPhy resolves `-f data/csv/blobs_synthetic.csv` relative to `src/polyphy/`, but `data/csv/` is at the project root. Confirm by reading `cli_helper.py` whether the path is relative to cwd or to project ROOT. If it errors with "file not found", try `-f ../../data/csv/blobs_synthetic.csv` or the absolute path. The bundled sample works as `data/csv/sample_3D_linW.csv` from `src/polyphy/`, which is unintuitive — there's likely a symlink or a `data/` directory at both levels. Investigate before changing the invocation.

- [ ] **Step 3: Identify the new trace file**

Run:
```bash
ls -1 data/fits/ > /tmp/fits_after.txt
diff /tmp/fits_before.txt /tmp/fits_after.txt | grep '^>' | grep trace_
```
Expected: one new `trace_<TIMESTAMP>.npy` line.

- [ ] **Step 4: Copy the new trace cube to a stable filename**

Run (substitute `<TIMESTAMP>` with the value from Step 3):
```bash
cp data/fits/trace_<TIMESTAMP>.npy verification/trace_output.npy
```
Expected: `verification/trace_output.npy` exists, same size as source.

---

## Task 5: Inspect the cube and emit the slice PNG

**Files:**
- Create: `verification/inspect_cube.py`
- Create: `verification/slice.png` (output of the script)

- [ ] **Step 1: Write the inspector**

Create `verification/inspect_cube.py`:

```python
"""Inspect the PolyPhy 3D trace cube and emit a slice PNG."""
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CUBE = "verification/trace_output.npy"
PNG = "verification/slice.png"


def main() -> int:
    a = np.load(CUBE)
    print(f"file:  {CUBE}")
    print(f"shape: {a.shape}")
    print(f"dtype: {a.dtype}")
    print(f"min:   {a.min():.6g}")
    print(f"max:   {a.max():.6g}")
    print(f"mean:  {a.mean():.6g}")
    print(f"nonzero fraction: {(a > 0).mean():.4f}")

    if a.ndim != 3:
        print(f"ERROR: expected 3D cube, got ndim={a.ndim}", file=sys.stderr)
        return 1
    if a.max() <= 0:
        print("ERROR: cube has no positive values; simulation produced nothing",
              file=sys.stderr)
        return 1

    # Max-projection along Z — collapses depth so all three blobs are
    # visible regardless of where they sit on the Z axis.
    proj = a.max(axis=2)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(proj.T, origin="lower", cmap="magma")
    ax.set_title(f"trace max-projection (Z); shape={a.shape}")
    fig.colorbar(im, ax=ax, label="trace density")
    fig.tight_layout()
    fig.savefig(PNG, dpi=120)
    print(f"wrote {PNG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run it**

Run: `verification/.venv/bin/python verification/inspect_cube.py`
Expected: prints stats; exits 0; writes `verification/slice.png`. Stats should show `dtype: float32`, three-axis shape, non-zero `max`, `nonzero fraction` > 0.

- [ ] **Step 3: Eyeball the PNG**

Open `verification/slice.png` (e.g., `open verification/slice.png`).
Expected: three distinct bright regions corresponding to the blob centers. They may be smeared by MCPM agent diffusion — that's the expected behavior, not a bug. If the image is uniformly black or shows one blob covering everything, **STOP** and investigate (likely a domain/scale issue).

---

## Task 6: Write the findings README

**Files:**
- Create: `verification/README.md`

- [ ] **Step 1: Draft the README**

Create `verification/README.md`. Required sections — fill with **actual observations**, not the predictions in this plan. Anything labeled "TBD" here MUST be replaced with measured values:

```markdown
# PolyPhy headless verification

## Summary

One-paragraph verdict: did batch mode work out of the box on macOS Apple Silicon? Yes / No / With caveats.

## Pinned environment

- macOS: <`sw_vers -productVersion` output>
- Apple Silicon: <`uname -m` output>
- Python: 3.10.<patch>
- PolyPhy: commit `5f9cef8` (this checkout)
- Taichi: 1.6.0
- Backend reported by Taichi at init: <quote the line>
- Frozen lockfile: `verification/requirements-frozen.txt`

## How to reproduce

```bash
python3.10 -m venv verification/.venv
verification/.venv/bin/pip install --upgrade pip
verification/.venv/bin/pip install -r requirements.txt
verification/.venv/bin/pip install -e .

verification/.venv/bin/python verification/make_blobs.py

cd src/polyphy && \
  ../../verification/.venv/bin/python polyphy.py \
    3d_discrete -b -n 100 -f data/csv/blobs_synthetic.csv

# Find the newest trace_*.npy in data/fits/, copy to verification/trace_output.npy
verification/.venv/bin/python verification/inspect_cube.py
```

## What was run

- Iterations (`-n`): 100
- Trace resolution (`-t`): default (512 max axis)
- Other flags: none beyond `-b -f`

## Output observed

- Trace cube path: `data/fits/trace_<TIMESTAMP>.npy`
- Stable copy: `verification/trace_output.npy`
- Shape: <fill>
- Dtype: <fill>
- Min / Max / Mean: <fill>
- Nonzero fraction: <fill>
- Wall-clock time for the run: <fill>
- Slice PNG: `verification/slice.png` — three blobs visible? <yes/no, with brief comment>

## Gotchas / friction encountered

Bullet list. Be specific. Examples to look for:
- Did `numpy<=1.22.0` install cleanly on Python 3.10 arm64?
- Did Taichi pick Metal automatically, or did we have to coerce it?
- Did the `-f` path resolve relative to `src/polyphy/` or the project root?
- Any deprecation warnings worth flagging for future Taichi/NumPy upgrades?
- Did `data/fits/` need to be created manually, or did PolyPhy create it?

## Decisions left for the next session

- Real catalog data (2MRS+GLADE) ingestion.
- Three nested cube geometry / cropping / padding.
- MCPM parameter tuning beyond defaults.
- `.npy → .scfd` conversion (lives in skymap repo).
- Whether PolyPhy needs a fork for any reason discovered above.
```

- [ ] **Step 2: Verify README is filled with real values, not placeholders**

Run: `grep -nE 'TBD|<fill>|<quote' verification/README.md`
Expected: **no matches**. If any remain, fill them in.

- [ ] **Step 3: Final smoke check — re-run inspector to confirm reproducibility**

Run: `verification/.venv/bin/python verification/inspect_cube.py`
Expected: same stats as before; `slice.png` regenerated identically.

---

## Stop conditions (per spec)

Halt and surface to the user — do not patch PolyPhy without approval — if any of the following:

1. `numpy<=1.22.0` cannot build on Python 3.10 arm64.
2. Taichi 1.6.0 cannot initialize Metal on this machine.
3. The 3D batch invocation crashes inside PolyPhy code.
4. The trace cube is empty (all zeros) for both the bundled sample AND the synthetic CSV.
5. The `-f` path semantics are different from what the CI workflow suggests, and no obvious workaround exists.

In any of these cases: write what was found, what was tried, and what would need to change. A fork decision is human input.
