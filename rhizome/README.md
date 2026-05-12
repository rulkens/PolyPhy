# rhizome — PolyPhy MCPM calibration against the Wilde et al. SDSS cube

Sibling to `verification/`. Lives inside the [`rulkens/PolyPhy`](https://github.com/rulkens/PolyPhy)
fork on branch `rhizome-sdss-calibration`. Companion to skymap's spec
[`2026-05-12-rhizome-cosmic-web-volume-design.md`](https://github.com/rulkens/skymap/blob/main/docs/superpowers/specs/2026-05-12-rhizome-cosmic-web-volume-design.md).

## What this is

A four-script Python pipeline that reproduces the **SDSS_z_44-476mpc**
MCPM cube from Wilde et al. 2023 (the cube skymap currently ships as
`mcpm-large.scfd`) by running this PolyPhy fork on skymap's own SDSS
catalog. The goal is to lock in MCPM parameter values that match the
published recipe; once locked, those same parameters will be applied
unchanged to full-sky 2MRS+GLADE inputs in a later milestone.

See [`CALIBRATION.md`](./CALIBRATION.md) for the parameter sweep log
and the locked-in final values.

## Why inside the PolyPhy fork (not a separate repo)

- One repo, one branch, one venv, zero cross-repo coordination.
- Reuses the `verification/.venv/` proven working on Apple Silicon Metal.
- Calibration timeline is citable as a single fork branch (paper appendix).

No skymap-side code is touched by this calibration. Skymap's only role
is hosting `sdss-large.bin` and `mcpm_sdss_d2.npy` on R2; the scripts
here `curl` both at runtime.

## Setup

Reuses the verification venv at `verification/.venv/` (Python 3.10.20,
Taichi 1.6.0, NumPy 1.22.0, Matplotlib 3.5.3 — pinned, no `pip install`
needed if you already ran `verification/`'s setup):

```bash
# From fork root. If verification/.venv/ doesn't exist, run verification/'s
# setup steps first (see verification/README.md).
verification/.venv/bin/python --version  # → Python 3.10.20
```

## Running the full calibration loop

```bash
# 1. Build the CSV input from skymap's SDSS catalog (fetches sdss-large.bin
#    from R2 if cache/ is empty).
verification/.venv/bin/python rhizome/buildRhizomeInput.py

# 2. Run PolyPhy with the currently-frozen calibration parameters.
verification/.venv/bin/python rhizome/runRhizomePolyphy.py \
    --input rhizome/cache/sdss_calibration.csv \
    --output rhizome/output/sdss_reproduced.npy

# 3. Fetch the reference cube (idempotent).
mkdir -p rhizome/reference
curl -o rhizome/reference/mcpm_sdss_d2.npy \
    https://skymap-data.rulkens.com/data/raw/mcpm/mcpm_sdss_d2.npy

# 4. Compare reproduced vs reference.
verification/.venv/bin/python rhizome/compareCubes.py \
    --reproduced rhizome/output/sdss_reproduced.npy \
    --reference rhizome/reference/mcpm_sdss_d2.npy \
    --out rhizome/calibration/iter5_lockin/
```

Wall-clock: ~30 s for step 2 on Apple Silicon Metal at the locked-in
parameter set; step 1 dominated by the R2 download on first run.

## Running the tests

```bash
verification/.venv/bin/pytest rhizome/tests/ --no-cov
```

`--no-cov` is required because PolyPhy's `setup.cfg` enforces `--cov src`
in its top-level pytest config; our tests don't import from `src/polyphy/`
and would fail the coverage gate. We pass the explicit `rhizome/tests/`
path to override `testpaths = tests`. No edits to PolyPhy's pytest config.

## Repository layout

| Path | Purpose |
|---|---|
| `skymapBinDecoder.py` | Port of skymap's v4 PointCloud decoder (binary format from `pointCloudFormat.ts`) |
| `buildRhizomeInput.py` | Curl `sdss-large.bin` from R2, decode, filter to 44–476 Mpc shell, write CSV |
| `runRhizomePolyphy.py` | Subprocess wrapper around PolyPhy 3d_discrete; `RhizomeParams` lives here |
| `compareCubes.py` | Pearson correlation + max-projection PNG between reproduced and reference cube |
| `CANDIDATE_PARAMETERS.md` | Literature-research starting parameter set (Task 2) |
| `CALIBRATION.md` | Iteration-by-iteration tuning log + locked-in final parameter set |
| `calibration/` | Per-iteration artefacts (`iter0_baseline/`, `iter1_*/`, etc.) + `sources/` |
| `tests/` | pytest unit tests for the deterministic pieces |
| `cache/` (gitignored) | `sdss-large.bin` and `sdss_calibration.csv` |
| `reference/` (gitignored) | `mcpm_sdss_d2.npy` |
| `output/` (gitignored) | `sdss_reproduced.npy` + sidecar JSON |
