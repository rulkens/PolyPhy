# Data lineage: SDSS datasets across Polyphorm / PolyPhy / skymap

Empirical findings from cross-matching the three datasets (KD-tree matched,
2026-08-10). All three share the **same frame**: right-handed equatorial J2000
Cartesian, observer at origin, Mpc.

## The datasets

| Dataset | Points | Radial extent | Distance convention | Weight column |
|---|---|---|---|---|
| Polyphorm `bin/data/SDSS/galaxiesInSdssSlice_viz_bigger_lumdist_t=0.0.bin` | 37,655 | 66–149 Mpc | luminosity, H₀ ≈ 67.7 | mass, 10¹² M☉ |
| PolyPhy `data/csv/sample_3D_linW.csv` | 324,901 | 45–475 Mpc | luminosity, H₀ ≈ 67.7 | mass, 10⁹ M☉ |
| skymap `public/data/sdss-large.bin` (SKMP v8) | 498,208 | 4–1190 Mpc | **comoving, H₀ = 70** | none (ugriz mags) |

## Relationships

- **Polyphorm bin ⊂ PolyPhy CSV.** Same catalog: identical angular footprint;
  the bin is the 66–149 Mpc radial shell of the CSV. 94% of positions match
  bit-exactly; the remaining 6% differ by ~0.6 Mpc (median) — later
  catalog version with RSD-corrected positions (`rsdCorr` lineage).
  Matched weights are **exactly 1000×** (CSV in 10⁹, bin in 10¹² M☉);
  the mass values themselves are identical.
- **skymap vs CSV:** `r_csv = 1.0337 · (1+z) · r_skymap` (constant to 4
  decimals over 26k direction-matched galaxies). Factors: (1+z) =
  luminosity vs comoving distance; 1.0337 ≈ 70/67.7 = H₀ ratio.
- **skymap weights:** no masses stored. Photometric proxy fitted on 26k
  matched galaxies: `log10(W_csv) = −5.81 − 0.350 · M_r` (abs r-band mag,
  scatter 0.34 dex, r = −0.78).

## Consumption gotcha

Same weight, different meaning downstream:

- **Polyphorm** log-compresses at load: `w = log10(1 + W)`, then normalizes
  by count and mean weight (`main.cpp`).
- **PolyPhy** uses CSV weights **raw and linear** (`linW` = the log transform
  is expected to be pre-baked into the file; only 2D ships a `logW` variant).

Feeding the same file to both engines produces materially different
attractant fields (~10⁵× vs ~10²× dynamic range between the most massive
halo and the median galaxy).

## Mass provenance (literature)

- **Burchett et al. 2020** (ApJL 891, L35; the 37.6k sample): galaxies + stellar
  masses from the **NASA-Sloan Atlas**; **halo masses** derived via the
  Moster et al. 2013 stellar-to-halo-mass relation (abundance matching),
  method per Burchett et al. 2016. MCPM weight = halo mass, emitted "in
  linear proportion", but fitting is "normalized by each data point's mass
  to avoid overfitting to the most massive objects" (= Polyphorm's
  `log10(1+W)` + mean normalization).
- **Wilde et al. 2023** (arXiv:2301.02719, DR17 Cosmic Slime VAC; the 324.9k
  sample): z < 0.1 masses from NSA **elliptical Petrosian** photometry;
  eBOSS LRG (z ≈ 0.5) masses from the **Firefly VAC** (Maraston & Strömbäck
  2011 SPS models). Whether the Moster halo conversion is applied to the
  VAC weights was not verbatim-verifiable; the ~2×10¹⁵ M☉ top weight
  suggests halo masses.

## H₀ note

67.7 vs 70 is the Hubble tension (Planck ≈ 67.4 vs SH0ES ≈ 73; 70 is the
TRGB-ish compromise). Neither is "correct" — convert explicitly at dataset
boundaries and keep each project internally consistent.
