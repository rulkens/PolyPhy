"""Coordinate-frame rotation: supergalactic Cartesian → equatorial Cartesian.

Source of truth: skymap's `src/data/superGalacticTransform.ts`. Keep this
file in lock-step with that one. We rebuild the rotation here in Python so
the rhizome calibration pipeline stays Python-only (no Node toolchain).

Why we need this: skymap stores galaxy positions in supergalactic Cartesian
Mpc (SGX → galactic (l=137.37°, b=0°), SGZ → galactic (l=47.37°, b=6.32°)).
The Wilde et al. 2023 Cosmic Slime VAC was built in equatorial Cartesian
(J2000). PolyPhy auto-fits its bbox to the input cloud, and the bbox
*aspect ratio* depends on which frame the points are expressed in. If we
feed PolyPhy SG-frame positions, our output cube has a different aspect
ratio than the VAC's, and voxel-space Pearson comparison is meaningless
even when the underlying cosmic structure matches.

Why we go SG → galactic → equatorial in two rotations: SG is defined by its
relationship to the galactic frame (Lahav 1991); galactic is defined by its
relationship to the equatorial frame (IAU 1958, J2000 epoch). Both rotations
are tabulated standards; composing them is one matrix multiply.
"""
import numpy as np


# ---------------------------------------------------------------------------
# Tabulated standards (J2000 epoch, Lahav 1991 SG convention).
# All angles in degrees.
# ---------------------------------------------------------------------------

# Supergalactic axes in galactic coordinates (Lahav 1991 / NED).
_SGX_GALACTIC_L = 137.37
_SGX_GALACTIC_B = 0.0
_SGZ_GALACTIC_L = 47.37
_SGZ_GALACTIC_B = 6.32

# Galactic-frame anchors in J2000 equatorial coordinates.
_GAL_CENTRE_RA = 266.4051     # galactic (0, 0) — galactic centre
_GAL_CENTRE_DEC = -28.9362
_GAL_POLE_RA = 192.8595       # galactic (l=anywhere, b=+90°) — north pole
_GAL_POLE_DEC = 27.1283


def _gal_lb_to_cart(l_deg: float, b_deg: float) -> np.ndarray:
    """Galactic Cartesian unit vector for galactic coords (l, b) in degrees."""
    l = np.radians(l_deg)
    b = np.radians(b_deg)
    return np.array([np.cos(l) * np.cos(b),
                     np.sin(l) * np.cos(b),
                     np.sin(b)], dtype=np.float64)


def _eq_radec_to_cart(ra_deg: float, dec_deg: float) -> np.ndarray:
    """Equatorial Cartesian unit vector for equatorial coords (RA, Dec) in degrees."""
    a = np.radians(ra_deg)
    d = np.radians(dec_deg)
    return np.array([np.cos(a) * np.cos(d),
                     np.sin(a) * np.cos(d),
                     np.sin(d)], dtype=np.float64)


def _build_sg_to_gal() -> np.ndarray:
    """Rotation taking SG-frame vectors to galactic-frame vectors.

    Columns of the result are the SGX/SGY/SGZ axes expressed in galactic
    Cartesian. SGY is recovered as SGZ × SGX (right-handed), then renormalised
    against the small numerical drift introduced by the cross product.
    """
    sgx = _gal_lb_to_cart(_SGX_GALACTIC_L, _SGX_GALACTIC_B)
    sgz = _gal_lb_to_cart(_SGZ_GALACTIC_L, _SGZ_GALACTIC_B)
    sgy = np.cross(sgz, sgx)
    sgy /= np.linalg.norm(sgy)
    return np.column_stack([sgx, sgy, sgz])


def _build_gal_to_eq() -> np.ndarray:
    """Rotation taking galactic-frame vectors to equatorial-frame vectors.

    Columns of the result are the gX/gY/gZ axes expressed in equatorial
    Cartesian. gY = gZ × gX (right-handed), renormalised.
    """
    gx = _eq_radec_to_cart(_GAL_CENTRE_RA, _GAL_CENTRE_DEC)
    gz = _eq_radec_to_cart(_GAL_POLE_RA, _GAL_POLE_DEC)
    gy = np.cross(gz, gx)
    gy /= np.linalg.norm(gy)
    return np.column_stack([gx, gy, gz])


def _reorthonormalise(m: np.ndarray) -> np.ndarray:
    """Single Gram-Schmidt pass on the columns to flush composition error.

    Building each leg of the composition introduces ~1e-16 per-element FP
    error; multiplying composes another ~1e-16. Without this pass the
    off-diagonal of `M @ M.T` can reach ~1e-7. One pass pulls it back below
    ~1e-15. (Matches the TS source's reasoning.)
    """
    c0 = m[:, 0] / np.linalg.norm(m[:, 0])
    c1 = m[:, 1] - np.dot(m[:, 1], c0) * c0
    c1 /= np.linalg.norm(c1)
    # Recover c2 as c0 × c1 rather than using the input column directly —
    # avoids carrying accumulated error from upstream multiplication.
    c2 = np.cross(c0, c1)
    return np.column_stack([c0, c1, c2])


SG_TO_EQ_MATRIX: np.ndarray = _reorthonormalise(
    _build_gal_to_eq() @ _build_sg_to_gal()
)
"""3×3 rotation matrix taking supergalactic Cartesian → equatorial Cartesian.

Row-major numpy convention. For a single vector `v_sg` (shape (3,)),
apply via `SG_TO_EQ_MATRIX @ v_sg`. For an (N, 3) batch of positions, use
`positions_sg @ SG_TO_EQ_MATRIX.T` (equivalent to applying the matrix to
each column-vector position).

Length is preserved (rotation, not affine). The same matrix transforms
positions and direction vectors identically — no separate "normal matrix"
required since rotations are isometries.
"""


def sg_cartesian_to_equatorial(positions_sg: np.ndarray) -> np.ndarray:
    """Apply the SG → equatorial rotation to an (N, 3) array of positions.

    Input and output are float arrays in the same length unit (Mpc, kpc,
    arbitrary). Rotation preserves length, so distance-from-origin filters
    are frame-invariant — feel free to filter before *or* after this call.
    """
    if positions_sg.ndim != 2 or positions_sg.shape[1] != 3:
        raise ValueError(
            f'expected (N, 3) positions, got shape {positions_sg.shape}')
    # (N, 3) @ (3, 3) → (N, 3); matrix is float64, output inherits dtype.
    return positions_sg @ SG_TO_EQ_MATRIX.T
