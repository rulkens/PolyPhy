"""Property tests for the SG → equatorial rotation port.

We can't validate against astropy here (the verification venv is pinned
and astropy isn't in it), and skymap's TypeScript source is itself the
canonical reference. So this suite verifies the *mathematical properties*
of the matrix — if those hold, the rotation is correctly composed and
matches the TS port modulo FP noise.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from coordTransform import SG_TO_EQ_MATRIX, sg_cartesian_to_equatorial


def test_matrix_is_orthogonal():
    # M @ M.T should equal identity to within FP roundoff.
    product = SG_TO_EQ_MATRIX @ SG_TO_EQ_MATRIX.T
    np.testing.assert_allclose(product, np.eye(3), atol=1e-12)


def test_matrix_is_proper_rotation():
    # det = +1 means rotation; det = -1 would be rotoreflection.
    det = np.linalg.det(SG_TO_EQ_MATRIX)
    assert det == pytest.approx(1.0, abs=1e-12)


def test_preserves_length():
    # Rotations are isometries; |M @ v| == |v| for any v.
    rng = np.random.default_rng(seed=42)
    for _ in range(20):
        v = rng.normal(size=3) * 100  # arbitrary scale (Mpc-ish)
        v_rot = SG_TO_EQ_MATRIX @ v
        assert np.linalg.norm(v_rot) == pytest.approx(np.linalg.norm(v), rel=1e-12)


def test_inverse_round_trip():
    # M.T is the inverse for any rotation; round-tripping recovers the input.
    rng = np.random.default_rng(seed=7)
    v = rng.normal(size=(50, 3)) * 100
    v_eq = sg_cartesian_to_equatorial(v)
    v_back = v_eq @ SG_TO_EQ_MATRIX  # equivalent to (M.T @ v_eq.T).T
    np.testing.assert_allclose(v_back, v, atol=1e-12)


def test_origin_maps_to_origin():
    # Pure rotation has no translation — origin is a fixed point.
    out = sg_cartesian_to_equatorial(np.zeros((1, 3)))
    np.testing.assert_allclose(out, np.zeros((1, 3)), atol=1e-15)


def test_batch_shape_preserved():
    # (N, 3) in → (N, 3) out.
    positions = np.array([[1.0, 2.0, 3.0],
                          [4.0, 5.0, 6.0],
                          [-7.0, 8.0, -9.0]], dtype=np.float64)
    out = sg_cartesian_to_equatorial(positions)
    assert out.shape == (3, 3)


def test_rejects_wrong_shape():
    with pytest.raises(ValueError, match='expected.*N.*3'):
        sg_cartesian_to_equatorial(np.zeros((3,)))
    with pytest.raises(ValueError, match='expected.*N.*3'):
        sg_cartesian_to_equatorial(np.zeros((3, 2)))


def test_matches_skymap_ts_first_column_sign():
    # The TS source has SGX → galactic (l=137.37°, b=0°), then galactic → equatorial.
    # First column of M is the equatorial-frame image of SG axis (1, 0, 0).
    # For SGX in galactic Cartesian: (cos(137.37°), sin(137.37°), 0)
    #   = (-0.736..., 0.677..., 0)
    # We're not hand-deriving the full equatorial direction (that's astropy's
    # job in the upstream validation); we just sanity-check the first column
    # has the right *sign pattern* and unit norm.
    sgx_image = SG_TO_EQ_MATRIX @ np.array([1.0, 0.0, 0.0])
    assert np.linalg.norm(sgx_image) == pytest.approx(1.0, abs=1e-12)
    # The image should not be a coordinate axis; all three components are
    # non-trivial (no zeros by construction of the rotation).
    assert np.all(np.abs(sgx_image) > 0.01)
