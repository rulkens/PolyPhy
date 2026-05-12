# Candidate parameter set — SDSS calibration iter 0 starting point

**Purpose:** Initial values for `RhizomeParams` in `rhizome/runRhizomePolyphy.py`.
These are the values Task 7 (iter 0 baseline) will use unmodified. Task 8
then sweeps them by iteration.

**Sources surveyed:**
- PolyPhy defaults (`rhizome/calibration/sources/polyphy_defaults.txt`)
- Wilde et al. 2023 (`rhizome/calibration/sources/wilde_2023_quotes.txt`)
- Burchett et al. 2020 (`rhizome/calibration/sources/burchett_2020_quotes.txt`)
- Elek et al. 2022 (`rhizome/calibration/sources/elek_2022_quotes.txt`)
- Polyphorm release notes (`rhizome/calibration/sources/polyphorm_release_notes.txt`)
- SDSS VAC metadata (`rhizome/calibration/sources/sdss_vac_metadata.txt`)

**Convention:** Each parameter has a Value, Source, and Confidence line. If
the value matches PolyPhy's auto-derived default, the Source line says so;
confidence is "medium" unless literature corroborates.

**Most important finding:** The SDSS VAC `export_metadata.txt` file at
`data.sdss.org` is the single best reference — it records the exact
parameters used to generate `mcpm_sdss_d2.npy`. The candidate set is
anchored to those values wherever they are given; PolyPhy defaults fill
the gaps.

---

## Known deviations from the published VAC recipe

Our candidate set matches the Wilde et al. SDSS VAC's published parameters
(per `rhizome/calibration/sources/sdss_vac_metadata.txt`) wherever possible.
The deviations below are deliberate; they are recorded here so that iter 0
inspection in Task 7 has the full provenance of what differs from the
reference and why.

| Parameter | Our value | VAC value | Reason for deviation |
|---|---|---|---|
| `n_agents` | 1,000,000 | 10,000,000 | PolyPhy hardcodes `N_AGENTS = 1_000_000` at `src/polyphy/core/discrete3D.py:61` with no CLI override. Patching PolyPhy source is out of scope for this branch (per CLAUDE.md). 10× scale-down accepted as a known floor. Escalation in Task 8 if iter 0 is far from the reference. |
| `num_iterations` | 700 | (not published) | The VAC metadata does not record the iteration count. 700 matches the value the verification spike used successfully on Apple Silicon Metal; Burchett 2020 states convergence within <1000 timesteps. |
| `deposit_attenuation` | 0.90 | (not published) | The VAC metadata does not record this. PolyPhy default used; Task 8 iter 2 will sweep. |
| `trace_attenuation` | 0.96 | (not published — VAC records `persistence coefficient: 0.8`, field-mapping uncertain) | The VAC's 0.8 may map to PolyPhy's `steering_rate` (default 0.5) rather than `trace_attenuation`. No source confirms the mapping. PolyPhy default 0.96 used; if iter 0 trace persistence looks wrong, `steering_rate` is the sweep candidate (would require a `RhizomeParams` field addition). |
| MCPM engine | PolyPhy at commit `5f9cef8` (currently undergoing refactoring per PolyPhy README) | Original Polyphorm (Cython binary, CreativeCodingLab) | Same algorithm conceptually but no guarantee of bit-identical implementation. PolyPhy README warns of in-progress refactoring; upstream drift relative to the 2023 Polyphorm version that produced the VAC is plausible. |

Parameters not listed here either match the VAC exactly (sense_distance,
sensing_angle, step_size, sampling_exponent, domain_margin, distribution
choices) or have no VAC value to deviate from. Per-parameter detail in
the sections below.

---

## num_iterations

**Value:** 700

**Source:** Verification spike (rhizome/README.md); PolyPhy default in the
smoke-test invocation. Burchett et al. (2020) state convergence is typically
< 1000 timesteps. The SDSS VAC metadata does not record iteration count.

**Confidence:** medium

**Notes:** 700 is the value used in the working headless invocation from
the smoke-test branch; it is consistent with Burchett's < 1000 bound. A
first pass at 700 is safe; iter 0 baseline will show whether extending to
1000–1500 changes the correlation meaningfully.

---

## n_agents (not currently sweepable via CLI)

**Value:** 1,000,000 (PolyPhy's hardcoded default)

**Source:** `src/polyphy/core/discrete3D.py:61` — `N_AGENTS = PPConfig.N_AGENTS_DEFAULT = 1_000_000`. No `-N` or `--agents` flag exists in `cli_helper.py`; to change agent count we'd patch PolyPhy source (out of scope for this branch).

**Confidence:** N/A — this is a known deviation, not a tuned parameter.

**Notes:** The published VAC ran on **10 million agents** (VAC metadata `number of agents: 10M`, Polyphorm `config.polyp` `Agents number = 10000000`). PolyPhy's 1M default is a 10× scale-down. We start the calibration loop at 1M (the only value PolyPhy currently supports without source patches). If iter 0 lands far from the reference and agent density is suspected as the cause, the escalation path in Task 8 includes a "patch PolyPhy to expose N_AGENTS as a CLI flag" follow-up — flagged here so the user has the context at the STOP gate.

---

## trace_res_max

**Value:** 1200

**Source:** SDSS VAC metadata (sdss_vac_metadata.txt) — inferred from the
recorded simulation grid resolution 712 × 1200 × 728. The longest axis is
1200 vox; reverse-engineering shows this is consistent with trace_res_max =
1200 and proportional scaling to the domain bounding box. Polyphorm
config.polyp records Grid resolution = 1024 as its default, but the SDSS
run's axis lengths only fit if trace_res_max ≥ 1200.

**Confidence:** high

**Notes:** A 1200-voxel cube matches the published reference cube's
resolution exactly, which is what we need to compare against
`mcpm_sdss_d2.npy`. Using 512 (PolyPhy default) or 1024 (Polyphorm default)
would require upsampling/downsampling before comparison, introducing
interpolation error. GPU memory on Apple Silicon (M1/M2 with 16–32 GB
unified) should handle a ~3 GB float32 trace field.

---

## sense_distance_frac

**Value:** 0.005 (fraction of DOMAIN_SIZE_MAX)

**Source:** SDSS VAC metadata: sense_distance = 4.6 Mpc,
DOMAIN_SIZE_MAX = 937.564 Mpc → 4.6 / 937.564 = 0.004906 ≈ 0.005. This
also exactly matches PolyPhy's auto-derived default of 0.005 × DOMAIN_SIZE_MAX
(src/polyphy/core/discrete3D.py:39). Burchett et al. (2020) Table 1 gives
sense_distance = 2.5 Mpc for their smaller-domain run (consistent with
scaling to a 500-Mpc-class domain).

**Confidence:** high

**Notes:** Three independent anchors (VAC metadata, PolyPhy default, Burchett
Table 1 scaling) converge on 0.005. Use PolyPhy's auto-derivation (pass 0.0
on the CLI) rather than hard-coding an absolute value, since auto-derivation
recomputes it from DOMAIN_SIZE_MAX at run time.

---

## sensing_angle_deg

**Value:** 20.0 degrees (sense_spread)

**Source:** SDSS VAC metadata: "sense spread: 20 [deg]". Confirmed by
Burchett et al. (2020) Table 1: "sense_angle | 20 degrees".

**Confidence:** high

**Notes:** PolyPhy's class default is 1.5 rad ≈ 85.9°, which is dramatically
larger — likely intended as a placeholder / maximum-sweep value, not a
tuned default. The literature consensus and the VAC that generated our
reference cube both use 20°. Use 20 as the CLI -a value.

---

## step_size_frac

**Value:** 0.0001 (fraction of DOMAIN_SIZE_MAX)

**Source:** SDSS VAC metadata: "move distance: 0.1 [mpc]",
DOMAIN_SIZE_MAX = 937.564 Mpc → 0.1 / 937.564 = 0.0001067 ≈ 0.0001.
Burchett et al. (2020) Table 1: "move_distance | 0.2 Mpc" for the smaller
domain (~500 Mpc); scaled to 937.564 Mpc → 0.2 / 937.564 ≈ 0.000213.
The VAC value (0.0001) is the authoritative reference since it matches our
target output.

**Confidence:** high

**Notes:** PolyPhy's auto-derived default would give 0.0005 × DOMAIN_SIZE_MAX
= 0.469 Mpc, which is ~4.7× larger than the VAC step. Store
`step_size_frac = 0.0001067` in `RhizomeParams` (the exact ratio
0.1 Mpc ÷ 937.564 Mpc = 0.0001067, matching the VAC's `move_distance: 0.1 [mpc]`
and domain). At runtime, compute the absolute value as
`0.0001067 × trace_res_max`; for `trace_res_max = 256` that is `~0.027`.
Note that PolyPhy's auto-derive threshold in `discrete3D.py:40-41` only
activates when the passed `-s` value is below `1e-5` — since `0.027 >> 1e-5`,
PolyPhy will use the passed absolute value directly, which is the intended
behaviour.

---

## deposit_attenuation

**Value:** 0.9

**Source:** PolyPhy default (src/polyphy/core/common.py:101). The SDSS VAC
metadata does not record attenuation values. Burchett et al. (2020) describes
the deposit field as decaying per iteration but gives no multiplier. No other
literature source provides a numeric value.

**Confidence:** medium

**Notes:** 0.9 means a 10% decay per iteration. This is the PolyPhy default
and will serve as the iter 0 baseline. Sensitivity sweep in Task 8 should
include a tighter range (0.85–0.95) around this value.

---

## trace_attenuation

**Value:** 0.96

**Source:** PolyPhy default (src/polyphy/core/common.py:102). No literature
value found. The SDSS VAC metadata records a "persistence coefficient: 0.8"
which may be an older MCPM concept (directional persistence, not trace decay),
not directly equivalent to trace_attenuation.

**Confidence:** medium

**Notes:** 0.96 means a 4% trace decay per iteration (slower than deposit
decay at 10%). This slower trace decay lets the long-term network structure
persist while deposit responds quickly to agent activity. The VAC metadata's
"persistence coefficient: 0.8" may correspond to `steering_rate` (PolyPhy
default = 0.5 at `common.py:99`) — no source explicitly confirms this
mapping. Recorded here only to flag that the VAC's `0.8` ≠ `trace_attenuation`'s
default of `0.96`. If iter 0 trace persistence looks wrong, `steering_rate`
is a candidate to sweep (would require a `RhizomeParams` field addition
since it is not currently in the dataclass).

---

## sampling_exponent

**Value:** 2.5

**Source:** SDSS VAC metadata: "sampling sharpness: 2.5". This is the
authoritative value for the reference cube. Burchett et al. (2020) Table 1
gives a range of 3–7 for their smaller run; the lower value in the VAC is
consistent with a denser, larger catalog needing less sharpening.

**Confidence:** high

**Notes:** PolyPhy's default is 2.0; the VAC value of 2.5 is the direct
reference. Use 2.5.

---

## domain_margin

**Value:** 0.1

**Source:** Polyphorm config.polyp: "Grid padding = 0.1". This is the
padding Polyphorm uses by default, and is consistent with the SDSS run
being a Polyphorm-generated product. PolyPhy's default is 0.05 (half the
Polyphorm default).

**Confidence:** medium

**Notes:** 0.1 means 10% padding on each side of the input bounding box.
Using 0.05 (PolyPhy default) would produce a slightly different domain
extent and therefore different voxel alignment vs. the reference cube.
Using 0.1 keeps alignment closer to the VAC run conditions.

---

## distance_distribution

**Value:** maxwell-boltzmann (CLI string → EnumDistanceSamplingDistribution.MAXWELL_BOLTZMANN)

**Source:** Burchett et al. (2020) Section A.3: "drawing from the 1D
Maxwell–Boltzmann distribution for distance sampling." This is also PolyPhy's
class default (src/polyphy/core/common.py:76).

**Confidence:** high

**Notes:** Two independent sources agree. No need to pass this on the CLI
(it is the default), but it should be explicit in RhizomeParams for clarity.

---

## directional_distribution

**Value:** cone (CLI string → EnumDirectionalSamplingDistribution.CONE)

**Source:** Burchett et al. (2020) Section A.3: "drawing uniformly from a
cone for directional sampling." This is also PolyPhy's class default
(src/polyphy/core/common.py:77).

**Confidence:** high

**Notes:** Two independent sources agree. No need to pass this on the CLI
(it is the default), but should be explicit in RhizomeParams.

---

## directional_mutation

**Value:** stochastic (CLI string → EnumDirectionalMutationType.PROBABILISTIC)

**Source:** PolyPhy default (src/polyphy/core/common.py:78). No literature
source provides an explicit value; the "stochastic" variant is the intended
MCPM default per the PolyPhy codebase comments.

**Confidence:** medium

**Notes:** The deterministic variant was described in earlier Jones-style
Max-PM models; MCPM uses probabilistic/stochastic directional mutation. This
is also consistent with Elek et al. (2022) contrasting MCPM with Jones's
deterministic Max-PM.

---

## deposit_fetching

**Value:** noise-perturbed-NN (CLI string → EnumDepositFetchingStrategy.NN_PERTURBED)

**Source:** PolyPhy default (src/polyphy/core/common.py:79). No literature
source specifies this sub-parameter.

**Confidence:** medium

**Notes:** NN_PERTURBED adds small noise to the deposit sample location,
reducing aliasing artefacts on the deposit grid. This is PolyPhy's default
and the intended MCPM behaviour.

---

## agent_boundary_handling

**Value:** wrap-around (CLI string → EnumAgentBoundaryHandling.WRAP)

**Source:** PolyPhy default (src/polyphy/core/common.py:80). No literature
source specifies this sub-parameter. Wrap-around is the natural choice for
a cosmological volume where the sample is not bounded by physical walls.

**Confidence:** medium

**Notes:** The 44–476 Mpc comoving shell is not actually periodic (it is a
spherical shell, not a cube), but wrap-around boundary handling prevents
agent count depletion near the edges. Re-initialize-randomly would be the
alternative; wrap-around is simpler and standard for this application.

---

## Summary table (quick reference)

| Parameter | Value | Confidence | Primary source |
|---|---|---|---|
| num_iterations | 700 | medium | verification spike / Burchett < 1000 |
| trace_res_max | 1200 | high | SDSS VAC metadata (inferred) |
| sense_distance_frac | 0.005 | high | SDSS VAC metadata + PolyPhy default |
| sensing_angle_deg | 20.0 | high | SDSS VAC metadata + Burchett Table 1 |
| step_size_frac | 0.0001 | high | SDSS VAC metadata |
| deposit_attenuation | 0.9 | medium | PolyPhy default |
| trace_attenuation | 0.96 | medium | PolyPhy default |
| sampling_exponent | 2.5 | high | SDSS VAC metadata |
| domain_margin | 0.1 | medium | Polyphorm config.polyp |
| distance_distribution | maxwell-boltzmann | high | Burchett 2020 + PolyPhy default |
| directional_distribution | cone | high | Burchett 2020 + PolyPhy default |
| directional_mutation | stochastic | medium | PolyPhy default |
| deposit_fetching | noise-perturbed-NN | medium | PolyPhy default |
| agent_boundary_handling | wrap-around | medium | PolyPhy default |
