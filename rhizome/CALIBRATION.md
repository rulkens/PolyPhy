# SDSS Reproduction Calibration Log

**Goal:** match the structural appearance of Wilde et al. 2023's published
`SDSS_z_44-476mpc` MCPM cube (skymap's `mcpm_sdss_d2.npy`) by running
PolyPhy on our own SDSS catalog with parameter tuning.

**Acceptance criterion (provisional):** Pearson correlation ≥ 0.6 on at
least two of three axis max-projections. **iter 0 lands far below this bar
because MCPM agents aren't forming cohesive filaments on our input — the
bar may need to be redefined after iter 1 explores sensing/attenuation
parameters.**

**Hard iteration cap:** 5 iterations. If we're not converging by iter 5,
surface the upstream issue (wrong frame, wrong filter, wrong baseline,
fundamental model mismatch) rather than continuing to thrash on parameters.

## Critical findings from iter 0 setup

Multiple obvious-broken issues had to be fixed *before* iter 0 could be a
meaningful baseline. The plan's stated assumptions about input data and
comparison method turned out wrong; the corrections live in
`runRhizomePolyphy.py` and `buildRhizomeInput.py` and are summarised here
so the iter 0 entry below can be read alongside its derivation.

### Frame discovery: skymap's bin is equatorial Cartesian, not supergalactic

The spec and plan text both claim "skymap stores positions in supergalactic
Cartesian Mpc." This is wrong for `sdss-large.bin` — empirical evidence:

- Treating the raw bin positions as equatorial Cartesian places galaxies
  with Dec range **-11° to +70°** (87% Dec > 0) — exactly the SDSS-N
  Northern Galactic Cap footprint.
- Applying the SG→EQ rotation we ported from `superGalacticTransform.ts`
  *moves galaxies away from those positions*: e.g. the Coma cluster's
  known equatorial Dec = +27.98° ends up at -3.5° after the bogus rotation.
- The transform itself is correct (Virgo round-trips to its catalogued Dec
  within 0.01°); the input data wasn't in the frame the plan claimed.

Fix: `buildRhizomeInput.py` skips the rotation. `coordTransform.py` (the
port) is retained for future use — the eventual 2MRS+GLADE shell runs may
have SG inputs.

### Hemisphere selection: VAC is SDSS-N only, skymap covers both hemispheres

Even with the right frame, skymap's `sdss-large.bin` spans both galactic
hemispheres while Wilde's VAC was built only on the Northern Galactic Cap.
Without filtering, the southern galaxies would dump MCPM agents into
regions the VAC has no trace data for. Fix: `clip_to_sdss_n_hemisphere`
keeps only Dec > 0 galaxies (87% of the post-shell sample, matching the
published SDSS-N footprint).

### Bbox match: anchor points pin the auto-fit to VAC extent

PolyPhy auto-fits its bbox to the input cloud's actual extent, which would
otherwise differ from the VAC's published `(556.288 × 937.564 × 568.789)`
Mpc extent. Without bbox alignment, voxel-space Pearson comparison
compares different physical regions and collapses to noise. Fix:
`vac_bbox_corners()` returns 8 corner anchor points at the VAC's
published center `(−239.469, −16.5618, +201.275)` with weight `1e-6`; the
trace cube's bbox now matches the reference exactly.

### Comparison-frame mismatch: trace_res_max ≠ reference resolution

We run at `trace_res_max=512` (Apple Silicon Metal ceiling on Taichi 1.6.0;
1200 wedges the GPU per [the Metal large-grid memory](https://...) and
commit `f1a2cd8`). The reference is at full `1200×1200×728` axis (downsampled
by 2 to (356×600×364) in `mcpm_sdss_d2.npy`). `compareCubes.py` resamples
the smaller cube up to the reference's shape via trilinear interpolation
before computing the 3D Pearson.

## Iteration log

### iter 0 — baseline (Task 2 candidate parameters, post-fix data flow)

**Parameters:** `rhizome/calibration/iter0_baseline/params.json`. Sourced
from the frozen `RhizomeParams` defaults in `runRhizomePolyphy.py`. Same
candidate values from `CANDIDATE_PARAMETERS.md`, no parameter sweeping yet.

**Data flow:**
- 498,227 galaxies in `sdss-large.bin`
- → 235,371 after 44–476 Mpc comoving shell filter
- → 204,923 after SDSS-N hemisphere filter (Dec > 0; 87.1% kept — matches
  expected SDSS-N footprint)
- → 191,001 after VAC bbox clip (93.2% kept; the small drop is high-Dec
  outliers outside the reference cube's z extent)
- + 8 VAC-bbox corner anchors at weight 1e-6 (pins PolyPhy's auto-fit)
- = 191,009 rows in `sdss_calibration.csv`

**Stats** (from `rhizome/calibration/iter0_baseline/stats.json`):
- 3D Pearson: **-0.0001** (functionally zero)
- per-axis Pearson:
  - x max-projection: **-0.052**
  - y max-projection: **-0.062**
  - z max-projection: **-0.054**
- Reproduced cube shape: `(303, 512, 310)` — aspect 0.59 / 1.0 / 0.61
- Reference cube shape: `(356, 600, 364)` — aspect 0.59 / 1.0 / 0.61
- **Aspect ratios now match the reference within 1%** — bbox + anchor
  pinning works as designed.
- Reproduced min/max: `[0.0, 369.6]`
- Reference min/max: `[0.0, 81543.5]`
- Reproduced trace nonzero fraction: 8.80% (uniformly distributed)
- Reference trace nonzero fraction: 21.19% (concentrated in filaments)
- Reproduced trace max/mean ratio: 741 (low contrast — uniform haze)
- Reference trace max/mean ratio: 5110 (high contrast — sharp filaments)

**Wall-clock:** 14.1 s on Apple Silicon Metal. Trace grid `[303 512 310]`.
700 iters; 1M agents.

**Visual diagnostics:**
- `rhizome/calibration/iter0_baseline/compare.png` — 3×2 grid:
  reproduced vs reference, max-projections per axis.
- `rhizome/calibration/iter0_baseline/diagnostic_deposit_vs_trace.png` —
  3×3 grid showing our trace (col 1) vs our deposit channel 0 / galaxy
  positions (col 2) vs reference (col 3). **Col 2 and col 3 show the same
  half-disk hemisphere footprint shape**, confirming geometric alignment.
- `rhizome/calibration/iter0_baseline/diagnostic_alignment_overlay.png` —
  cyan (ours) over red (reference) overlay.

**Visual inspection:** our trace is **uniform diffuse haze**; the
reference has clear cosmic-web filaments inside the same hemispherical
volume. The deposit channel confirms that our 191k galaxies are in the
right physical region (matching the reference's footprint shape), so the
problem is purely MCPM dynamics — agents aren't entraining into a
network. Hypotheses for iter 1:

1. **`sense_distance_frac=0.005`** gives ~2.6 Mpc sensing range at
   trace_res_max=512, only ~0.5× the typical inter-galaxy spacing. Agents
   may be entrained locally but never chain into long-range filaments.
   Try `sense_distance_frac ∈ {0.01, 0.02, 0.04}`.
2. **`trace_attenuation=0.96`** means 4% decay per iteration; after 700
   iters the trace from iter 1 has decayed to `0.96^700 ≈ 2e-13`.
   Effectively only the last ~100 iterations contribute meaningfully.
   Try `trace_attenuation ∈ {0.98, 0.99, 0.995}`.
3. **PolyPhy hardcodes 1M agents** vs Wilde's 10M. At ~5× our galaxy
   count, every galaxy may already be saturated with agents nearby —
   leaving none for filament-chasing. Out of scope to fix without patching
   PolyPhy.

**Decision:** baseline recorded. **STOP-and-check with user**. Iter 1
should sweep `sense_distance_frac` + `trace_attenuation` jointly (named
"sensing + attenuation" rather than the plan's two separate iters), since
the diagnosis is that neither alone is enough.

**Known deviations from the published recipe** (carried over from
`CANDIDATE_PARAMETERS.md`):
- Agent count: 1M (PolyPhy hardcoded) vs VAC's 10M — 10× scale-down.
- Trace resolution: `trace_res_max=512` (Apple Silicon Metal ceiling on
  Taichi 1.6.0) vs VAC's 1200.
- Engine: PolyPhy at commit `63f3afc` (refactoring in progress) vs
  original Polyphorm (Cython binary, CreativeCodingLab).
- Frame conversion was assumed but is NOT applied — input data is already
  equatorial.
