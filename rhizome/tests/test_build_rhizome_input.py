"""Test the SDSS calibration shell filter, CSV writer, and idempotent fetch."""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from buildRhizomeInput import (
    filter_calibration_shell,
    write_polyphy_csv,
    fetch_sdss_bin_if_missing,
    vac_bbox_corners,
    clip_to_vac_bbox,
    clip_to_sdss_n_hemisphere,
    CALIBRATION_D_MIN_MPC,
    CALIBRATION_D_MAX_MPC,
    VAC_BBOX_CENTER_EQ_MPC,
    VAC_BBOX_EXTENT_MPC,
    VAC_ANCHOR_WEIGHT,
)
from skymapBinDecoder import MAGIC, VERSION


def _make_cloud(positions_mpc):
    """Build a tiny v4 .bin from a list of (x, y, z) tuples."""
    n = len(positions_mpc)
    header = struct.pack('<IIII', MAGIC, VERSION, n, 0)
    body = b''
    for i, (x, y, z) in enumerate(positions_mpc):
        body += struct.pack(
            '<Qfffffffffff12x',
            i,  # objID
            x, y, z,
            18.0, 17.5, 17.0, 16.8, 16.5,  # mags
            0.7, 45.0, 30.0,  # axisRatio, PA, diameter
        )
    return header + body


def test_filter_keeps_shell_only():
    points = [
        (43.0, 0.0, 0.0),     # 43 Mpc — below shell
        (200.0, 0.0, 0.0),    # 200 Mpc — in shell
        (0.0, 300.0, 0.0),    # 300 Mpc — in shell
        (500.0, 0.0, 0.0),    # 500 Mpc — above shell
        (44.0, 0.0, 0.0),     # exactly d_min — kept (inclusive)
        (476.0, 0.0, 0.0),    # exactly d_max — kept (inclusive)
    ]
    buf = _make_cloud(points)
    kept = filter_calibration_shell(buf, d_min=44.0, d_max=476.0)
    assert kept.shape == (4, 3)
    # Order preserved.
    np.testing.assert_allclose(kept[:, 0], [200.0, 0.0, 44.0, 476.0])


def test_filter_uses_published_defaults():
    assert CALIBRATION_D_MIN_MPC == pytest.approx(44.0)
    assert CALIBRATION_D_MAX_MPC == pytest.approx(476.0)


def test_csv_round_trip(tmp_path: Path):
    pts = np.array([[1.5, 2.5, 3.5], [10.0, -20.0, 30.0]], dtype=np.float32)
    csv_path = tmp_path / 'out.csv'
    write_polyphy_csv(pts, csv_path)
    content = csv_path.read_text()
    lines = content.strip().split('\n')
    assert len(lines) == 2
    # Format: x,y,z,1.000000
    first = lines[0].split(',')
    assert len(first) == 4
    assert float(first[0]) == pytest.approx(1.5)
    assert float(first[3]) == pytest.approx(1.0)
    # 6 decimal places.
    assert '.' in first[0] and len(first[0].split('.')[1]) == 6


def test_vac_bbox_corners_shape_and_extent():
    corners = vac_bbox_corners()
    # 2^3 sign combinations → 8 corners; 3D positions.
    assert corners.shape == (8, 3)
    assert corners.dtype == np.float32
    # Each corner is at half-extent from the center along each axis. Tile
    # explicitly because numpy 1.22's assert_allclose doesn't broadcast.
    half = 0.5 * VAC_BBOX_EXTENT_MPC
    offsets = corners - VAC_BBOX_CENTER_EQ_MPC.astype(np.float32)
    expected_abs = np.tile(half, (8, 1))
    np.testing.assert_allclose(np.abs(offsets), expected_abs, atol=1e-3)


def test_vac_bbox_corners_span_all_sign_combinations():
    # The 8 corners must use every (sx, sy, sz) ∈ {-1,+1}^3 sign pattern,
    # so PolyPhy's bbox auto-fit gets pinned in every direction.
    corners = vac_bbox_corners()
    half = 0.5 * VAC_BBOX_EXTENT_MPC.astype(np.float32)
    offsets = corners - VAC_BBOX_CENTER_EQ_MPC.astype(np.float32)
    signs = np.sign(offsets / half[None, :])  # (8, 3) with values in {-1, +1}
    # Hash each row to a (signed) 3-bit code, expect all 8 unique values.
    codes = (signs.astype(int) > 0).dot([1, 2, 4])
    assert sorted(codes.tolist()) == list(range(8))


def test_clip_to_sdss_n_hemisphere_keeps_positive_z():
    positions = np.array([
        [10.0, 20.0, 5.0],     # z > 0, kept
        [-30.0, -40.0, 100.0], # z > 0, kept
        [1.0, 1.0, -1.0],      # z < 0, dropped
        [0.0, 0.0, 0.0],       # z = 0 exactly, dropped (strict > 0)
    ], dtype=np.float32)
    kept = clip_to_sdss_n_hemisphere(positions)
    assert kept.shape == (2, 3)
    np.testing.assert_allclose(kept[:, 2], [5.0, 100.0])


def test_clip_to_sdss_n_hemisphere_rejects_wrong_shape():
    with pytest.raises(ValueError, match='expected.*N.*3'):
        clip_to_sdss_n_hemisphere(np.zeros((3,), dtype=np.float32))


def test_clip_to_vac_bbox_keeps_inside_drops_outside():
    center = VAC_BBOX_CENTER_EQ_MPC.astype(np.float32)
    half = (0.5 * VAC_BBOX_EXTENT_MPC).astype(np.float32)
    inside_pt = center  # center of bbox is trivially inside
    just_outside_x = center.copy()
    just_outside_x[0] = center[0] + half[0] + 10.0
    boundary_pt = center + half  # exact corner is inclusive
    positions = np.array([inside_pt, just_outside_x, boundary_pt],
                         dtype=np.float32)
    kept = clip_to_vac_bbox(positions)
    # First (inside) and third (boundary) survive; second is dropped.
    assert kept.shape == (2, 3)
    np.testing.assert_allclose(kept[0], inside_pt, atol=1e-3)
    np.testing.assert_allclose(kept[1], boundary_pt, atol=1e-3)


def test_clip_to_vac_bbox_rejects_wrong_shape():
    with pytest.raises(ValueError, match='expected.*N.*3'):
        clip_to_vac_bbox(np.zeros((4,), dtype=np.float32))


def test_write_polyphy_csv_uniform_weight_default(tmp_path: Path):
    # Original contract: omitting `weights` writes weight=1.0 everywhere.
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    csv_path = tmp_path / 'uniform.csv'
    write_polyphy_csv(pts, csv_path)
    lines = csv_path.read_text().strip().split('\n')
    for line in lines:
        assert line.split(',')[-1] == '1.000000'


def test_write_polyphy_csv_explicit_weights(tmp_path: Path):
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    wts = np.array([0.5, VAC_ANCHOR_WEIGHT], dtype=np.float32)
    csv_path = tmp_path / 'weighted.csv'
    write_polyphy_csv(pts, csv_path, weights=wts)
    lines = csv_path.read_text().strip().split('\n')
    assert lines[0].split(',')[-1] == '0.500000'
    # VAC_ANCHOR_WEIGHT = 1e-6 rounds to '0.000001' at 6 decimal places.
    assert lines[1].split(',')[-1] == '0.000001'


def test_write_polyphy_csv_rejects_mismatched_weight_shape(tmp_path: Path):
    pts = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    wts = np.array([1.0, 1.0, 1.0], dtype=np.float32)  # wrong shape
    with pytest.raises(ValueError, match='weights shape'):
        write_polyphy_csv(pts, tmp_path / 'bad.csv', weights=wts)


def test_fetch_skips_when_present(tmp_path: Path, monkeypatch):
    """If the cache file already exists, fetch_sdss_bin_if_missing must not download.

    We patch the network entry points actually used by the production code
    (urllib.request.urlopen — and urlretrieve as a belt-and-braces guard
    in case a future refactor reverts to the simpler API). Either being
    called when the file is present indicates a regression in the
    cache-skip branch.
    """
    cache = tmp_path / 'sdss-large.bin'
    cache.write_bytes(b'pretend this is a valid bin')

    def fail_network(*args, **kwargs):
        raise AssertionError('should not have fetched')

    import urllib.request
    monkeypatch.setattr(urllib.request, 'urlopen', fail_network)
    monkeypatch.setattr(urllib.request, 'urlretrieve', fail_network)

    fetch_sdss_bin_if_missing(cache)  # must not raise
