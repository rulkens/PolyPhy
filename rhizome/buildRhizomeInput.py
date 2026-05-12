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

from skymapBinDecoder import decode_point_cloud


# Wilde et al. 2023 Cosmic Slime VAC: comoving distance shell in Mpc.
# Source: SDSS DR17 VAC `SDSS_z_44-476mpc` directory naming.
CALIBRATION_D_MIN_MPC = 44.0
CALIBRATION_D_MAX_MPC = 476.0

SDSS_BIN_URL = 'https://skymap-data.rulkens.com/data/sdss-large.bin'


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


def write_polyphy_csv(positions_mpc: np.ndarray, path: Path) -> None:
    """Write an (N, 3) position array as a PolyPhy 3D-discrete CSV.

    Format: `x,y,z,weight` per line, no header, 6 decimal places, weight = 1.0
    for all rows. Matches the verification handoff's `make_blobs.py` output
    exactly so PolyPhy's CSV parser doesn't need to second-guess us.
    """
    if positions_mpc.ndim != 2 or positions_mpc.shape[1] != 3:
        raise ValueError(f'expected (N, 3) array, got {positions_mpc.shape}')
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = np.ones((positions_mpc.shape[0], 1), dtype=np.float32)
    data = np.hstack([positions_mpc, weights])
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
    positions = filter_calibration_shell(buf)
    total = (len(buf) - 16) // 64
    print(f'Kept {positions.shape[0]} of {total} galaxies in the '
          f'{CALIBRATION_D_MIN_MPC}-{CALIBRATION_D_MAX_MPC} Mpc shell')
    write_polyphy_csv(positions, args.out)
    print(f'Wrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
