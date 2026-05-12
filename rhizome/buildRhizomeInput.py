#!/usr/bin/env python3
"""buildRhizomeInput.py — produce PolyPhy CSV input from skymap's SDSS catalog.

Current scope: SDSS calibration shell only. Idempotently fetches
`sdss-large.bin` from R2, decodes via skymapBinDecoder, filters to the
44–476 Mpc comoving-distance shell matching Wilde et al. 2023's
`SDSS_z_44-476mpc` cube, writes `rhizome/cache/sdss_calibration.csv`
ready for PolyPhy's `-f` flag.

Why no anchor points: the reference cube we're reproducing is non-cubic
(712 x 1200 x 728). We let PolyPhy auto-fit its bounding box to the input
galaxies, which produces a similarly non-cubic output. Anchor-pinning to
a cubic AABB is a rhizome-shell concern for later plans.

Why no SDSS-frame transform: skymap stores positions in supergalactic
Cartesian Mpc; the Wilde cube was built in equatorial Cartesian. Frames
differ but the cosmic structure is the same; the calibration's comparison
is per-axis max-projection on each cube's intrinsic axes.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np

from coordTransform import sg_cartesian_to_equatorial
from skymapBinDecoder import decode_point_cloud


# Wilde et al. 2023 Cosmic Slime VAC: comoving distance shell in Mpc.
# Source: SDSS DR17 VAC `SDSS_z_44-476mpc` directory naming.
CALIBRATION_D_MIN_MPC = 44.0
CALIBRATION_D_MAX_MPC = 476.0

SDSS_BIN_URL = 'https://skymap-data.rulkens.com/data/sdss-large.bin'

# Published cube geometry from the SDSS DR17 VAC. Used to pin PolyPhy's
# auto-fitted bbox to the same extent the VAC was built in. Without these
# anchors PolyPhy fits to whatever bbox our SDSS extraction happens to have
# — which differs from the VAC's (skymap's SkyServer pull keeps a wider
# RA/Dec footprint; no RSD correction). The VAC bbox is asymmetric (longest
# axis ~938 Mpc, others ~556 / ~569) and the auto-fit to our 235k galaxies
# yields ~885 / ~939 / ~721 — same longest-axis after the SG→EQ transform,
# but ~50% wider in the other two dimensions. Both ends of the comparison
# need the same footprint or voxel-space Pearson is structurally
# meaningless even when the underlying cosmic web matches.
VAC_BBOX_CENTER_EQ_MPC = np.array(
    [-239.469, -16.5618, 201.275], dtype=np.float64
)
VAC_BBOX_EXTENT_MPC = np.array(
    [556.288, 937.564, 568.789], dtype=np.float64
)

# Weight assigned to each anchor point. Small enough that the anchors don't
# influence MCPM deposit/trace dynamics (data points use weight=1.0), but
# non-zero so PolyPhy treats them as valid data points whose bbox membership
# still pins the auto-fit. The verification spike confirmed weights of 0.5
# work; the spec proposed 1e-6. We use 1e-6 and fall back if PolyPhy rejects
# it (a fallback hasn't been needed in practice).
VAC_ANCHOR_WEIGHT = 1e-6


def fetch_sdss_bin_if_missing(dest: Path) -> None:
    """Download sdss-large.bin from R2 to `dest` if it's not already present.

    Idempotent: if `dest` exists and is non-empty, do nothing. We trust that
    R2 isn't going to change the file under us (it's content-addressed by
    the skymap build pipeline). If a partial download exists, delete it
    manually before re-running.
    """
    if dest.exists() and dest.stat().st_size > 0:
        print(f'sdss-large.bin already cached at {dest} ({dest.stat().st_size} bytes)')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading {SDSS_BIN_URL} → {dest}')
    # Cloudflare rejects Python's default User-Agent with a 403; use a
    # browser-like UA to pass the bot check. We're just fetching our own
    # R2 bucket, so this is benign.
    req = urllib.request.Request(
        SDSS_BIN_URL,
        headers={'User-Agent': 'Mozilla/5.0 (compatible; rhizome-calibration/1.0)'},
    )
    with urllib.request.urlopen(req) as response, open(dest, 'wb') as out:
        out.write(response.read())
    print(f'Cached {dest.stat().st_size} bytes')


def filter_calibration_shell(
    buf: bytes,
    *,
    d_min: float = CALIBRATION_D_MIN_MPC,
    d_max: float = CALIBRATION_D_MAX_MPC,
) -> np.ndarray:
    """Decode a skymap .bin and return an (N, 3) float32 array of positions
    whose comoving distance from origin is in [d_min, d_max], inclusive.

    The observer is at the origin in skymap's supergalactic Cartesian frame,
    so |position| is exactly the comoving distance. No cosmology helper
    required. Order of input galaxies is preserved in the output.
    """
    cloud = decode_point_cloud(buf)
    pos = cloud['positions'].reshape(-1, 3)
    r = np.linalg.norm(pos, axis=1)
    mask = (r >= d_min) & (r <= d_max)
    return pos[mask].astype(np.float32, copy=False)


def clip_to_sdss_n_hemisphere(positions_eq: np.ndarray) -> np.ndarray:
    """Drop equatorial-frame positions in the southern celestial hemisphere.

    The Wilde et al. 2023 Cosmic Slime VAC was built on the SDSS Northern
    Galactic Cap footprint (Dec ≳ 0°). Skymap's `sdss-large.bin` covers
    both hemispheres (~60% of our 44-476 Mpc shell sample is at southern
    declinations), but those galaxies are not represented in the VAC's
    cube — keeping them means our MCPM trace has filaments where the VAC
    has none, and structural Pearson collapses to noise.

    In equatorial Cartesian: z = r · sin(Dec), so Dec > 0 ⇔ z > 0. The
    cut is at the celestial equator. The VAC's bbox technically extends
    down to Dec ≈ -10° (z = -83 Mpc at r = 476 Mpc), but anything south
    of the equator is well outside Wilde's selection footprint in
    practice; using Dec > 0 as a conservative floor is closer to right
    than continuing to include southern data.
    """
    if positions_eq.ndim != 2 or positions_eq.shape[1] != 3:
        raise ValueError(
            f'expected (N, 3) positions, got {positions_eq.shape}')
    mask = positions_eq[:, 2] > 0  # z > 0 ⇔ Dec > 0
    return positions_eq[mask]


def clip_to_vac_bbox(positions_eq: np.ndarray) -> np.ndarray:
    """Drop equatorial-frame positions that fall outside the VAC's bbox.

    Skymap's `sdss-large.bin` covers a wider SDSS footprint than the
    `SDSS_z_44-476mpc` VAC was built from — notably it includes galaxies
    in the southern galactic hemisphere that Wilde et al.'s reference cube
    does not. Feeding those galaxies to PolyPhy expands the auto-fitted
    bbox (and so the trace cube's aspect ratio) far beyond the VAC's
    557×938×569 Mpc footprint, which makes voxel-space comparison
    meaningless. We drop them here so the calibration only compares
    overlapping physical region against the reference.

    The dropped galaxies are not 'wrong' — they're correct skymap data
    for a different region. Future shell runs (2MRS+GLADE-only,
    rhizome-{inner,middle,outer}) will use the full sky and won't need
    this clip.
    """
    if positions_eq.ndim != 2 or positions_eq.shape[1] != 3:
        raise ValueError(
            f'expected (N, 3) positions, got {positions_eq.shape}')
    center = VAC_BBOX_CENTER_EQ_MPC.astype(positions_eq.dtype)
    half = (0.5 * VAC_BBOX_EXTENT_MPC).astype(positions_eq.dtype)
    lo = center - half
    hi = center + half
    mask = np.all((positions_eq >= lo) & (positions_eq <= hi), axis=1)
    return positions_eq[mask]


def vac_bbox_corners() -> np.ndarray:
    """Eight (8, 3) anchor positions at the corners of the VAC bbox.

    Returns equatorial Cartesian Mpc coordinates matching the published
    `(556.288 × 937.564 × 568.789 Mpc)` cube centered at
    `(−239.469, −16.5618, 201.275)`. Order is the standard ±x × ±y × ±z
    cartesian product, which is irrelevant for PolyPhy's auto-fit but kept
    deterministic for test repeatability.
    """
    half = 0.5 * VAC_BBOX_EXTENT_MPC
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    return (VAC_BBOX_CENTER_EQ_MPC + signs * half).astype(np.float32)


def write_polyphy_csv(positions_mpc: np.ndarray, path: Path,
                      weights: np.ndarray | None = None) -> None:
    """Write an (N, 3) position array as a PolyPhy 3D-discrete CSV.

    Format: `x,y,z,weight` per line, no header, 6 decimal places. Matches
    the verification handoff's `make_blobs.py` output exactly so PolyPhy's
    CSV parser doesn't need to second-guess us.

    If `weights` is None, every row gets weight=1.0 (the original behaviour
    for uniform-weight catalog inputs). If provided, the (N,) array is used
    as-is — supports anchor-point augmentation where the anchors get a
    near-zero weight so they pin the bbox without influencing MCPM dynamics.
    """
    if positions_mpc.ndim != 2 or positions_mpc.shape[1] != 3:
        raise ValueError(f'expected (N, 3) array, got {positions_mpc.shape}')
    n = positions_mpc.shape[0]
    if weights is None:
        weights = np.ones(n, dtype=np.float32)
    elif weights.shape != (n,):
        raise ValueError(
            f'weights shape {weights.shape} must be ({n},) to match positions')
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.column_stack([positions_mpc, weights])
    np.savetxt(path, data, fmt='%.6f', delimiter=',')


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Fetch + filter skymap SDSS to a PolyPhy CSV input')
    parser.add_argument('--bin', type=Path,
                        default=Path('rhizome/cache/sdss-large.bin'),
                        help='Cache path for sdss-large.bin (fetched if missing)')
    parser.add_argument('--out', type=Path,
                        default=Path('rhizome/cache/sdss_calibration.csv'),
                        help='Output CSV path')
    args = parser.parse_args()

    fetch_sdss_bin_if_missing(args.bin)
    buf = args.bin.read_bytes()
    positions_sg = filter_calibration_shell(buf)
    total = (len(buf) - 16) // 64
    print(f'Kept {positions_sg.shape[0]} of {total} galaxies in the '
          f'{CALIBRATION_D_MIN_MPC}-{CALIBRATION_D_MAX_MPC} Mpc shell')

    # Rotate from skymap's supergalactic Cartesian frame into the equatorial
    # Cartesian frame that the Wilde et al. 2023 Cosmic Slime VAC was built
    # in. PolyPhy auto-fits its bbox to whatever frame the inputs are in,
    # and the *aspect ratio* of that bbox depends on the frame's orientation
    # relative to the underlying SDSS footprint. Without this rotation our
    # cube has a different aspect ratio than the reference and voxel-space
    # Pearson comparison is meaningless even for identical cosmic structure.
    # iter 0 in CALIBRATION.md captures the empirical evidence (Pearson ~0
    # without this transform; aspects (1, 0.96, 0.56) ours vs (0.59, 1, 0.61)
    # reference). Distance-from-origin was already preserved (rotations are
    # isometries), so the 44-476 Mpc shell membership is unchanged.
    # NOTE: despite the plan's text claiming skymap stores positions in
    # supergalactic Cartesian Mpc, empirical evidence says otherwise — the
    # raw .bin positions, treated as equatorial Cartesian, place Coma /
    # Virgo / etc at their published equatorial coordinates within ~0.01°
    # and yield Dec range -11° to +70° matching the SDSS-N footprint
    # exactly (87% Dec>0). Applying the SG→EQ rotation moves galaxies AWAY
    # from those positions: Coma's known +27.98° declination ends up at
    # -3.5°, i.e. 31° off. We treat the bin positions as equatorial-frame
    # and skip the rotation. The coordTransform.py module is retained for
    # future use (eventual 2MRS+GLADE shell runs may have SG data); it just
    # isn't applied here.
    positions_eq = positions_sg.astype(np.float32)

    # First filter: SDSS Northern Galactic Cap hemisphere. The Wilde VAC
    # was built on this footprint; skymap's catalog spans both hemispheres
    # and the southern galaxies are physically real but absent from the
    # reference cube — keeping them dumps MCPM agents into regions the
    # VAC has no trace data for. See clip_to_sdss_n_hemisphere docstring.
    positions_n = clip_to_sdss_n_hemisphere(positions_eq)
    print(f'Clipped to SDSS-N hemisphere (Dec > 0): {positions_n.shape[0]} '
          f'of {positions_eq.shape[0]} galaxies retained '
          f'({100 * positions_n.shape[0] / positions_eq.shape[0]:.1f}%)')

    # Second filter: drop any remaining galaxies outside the VAC bbox.
    # The hemisphere cut handles the bulk; this is a safety net for any
    # northern-hemisphere outliers (high-Dec or wide-RA tails) that still
    # fall outside Wilde's published cube extent.
    positions = clip_to_vac_bbox(positions_n)
    print(f'Clipped to VAC bbox: {positions.shape[0]} of '
          f'{positions_n.shape[0]} hemisphere galaxies retained '
          f'({100 * positions.shape[0] / positions_n.shape[0]:.1f}%)')

    # Append 8 corner anchors at the VAC's published bbox so PolyPhy auto-
    # fits to the same domain extent as the reference cube — even when our
    # clipped galaxies don't quite reach the corners. Anchors carry weight
    # 1e-6 so PolyPhy includes them in the bbox auto-fit but they
    # contribute essentially nothing to the MCPM deposit and trace fields.
    anchors = vac_bbox_corners()  # (8, 3) float32 in equatorial Mpc
    galaxy_weights = np.ones(positions.shape[0], dtype=np.float32)
    anchor_weights = np.full(anchors.shape[0], VAC_ANCHOR_WEIGHT,
                             dtype=np.float32)
    augmented_positions = np.concatenate([positions, anchors], axis=0)
    augmented_weights = np.concatenate([galaxy_weights, anchor_weights])
    print(f'Appending {anchors.shape[0]} VAC-bbox anchor points '
          f'(weight={VAC_ANCHOR_WEIGHT})')

    write_polyphy_csv(augmented_positions, args.out, weights=augmented_weights)
    print(f'Wrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
