"""Test the comparison harness on synthetic cube pairs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from compareCubes import (
    correlation_score,
    normalise_minmax,
    resample_to_match,
    max_projections,
    compare_pair,
)


def test_normalise_minmax_to_unit_range():
    cube = np.array([[[1.0, 3.0], [5.0, 7.0]]], dtype=np.float32)
    out = normalise_minmax(cube)
    assert out.min() == pytest.approx(0.0)
    assert out.max() == pytest.approx(1.0)


def test_normalise_minmax_handles_flat_input():
    cube = np.full((2, 2, 2), 3.5, dtype=np.float32)
    out = normalise_minmax(cube)
    # Flat input → all zeros (no range to scale into).
    assert np.allclose(out, 0.0)


def test_correlation_identity():
    rng = np.random.default_rng(seed=0)
    cube = rng.random((16, 16, 16), dtype=np.float32)
    r = correlation_score(cube, cube)
    assert r == pytest.approx(1.0)


def test_correlation_anticorrelated():
    rng = np.random.default_rng(seed=0)
    a = rng.random((8, 8, 8), dtype=np.float32)
    b = 1.0 - a
    r = correlation_score(a, b)
    assert r == pytest.approx(-1.0, abs=1e-5)


def test_resample_matches_shape():
    a = np.ones((10, 10, 10), dtype=np.float32)
    a_resampled = resample_to_match(a, (20, 20, 20))
    assert a_resampled.shape == (20, 20, 20)


def test_max_projections_returns_three_planes():
    cube = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    px, py, pz = max_projections(cube)
    assert px.shape == (3, 4)
    assert py.shape == (2, 4)
    assert pz.shape == (2, 3)


def test_compare_pair_writes_stats_json(tmp_path: Path):
    a = np.random.RandomState(0).rand(8, 8, 8).astype(np.float32)
    b = np.random.RandomState(1).rand(8, 8, 8).astype(np.float32)
    a_path = tmp_path / 'a.npy'
    b_path = tmp_path / 'b.npy'
    np.save(a_path, a)
    np.save(b_path, b)
    out_dir = tmp_path / 'out'
    stats = compare_pair(a_path, b_path, out_dir)
    assert (out_dir / 'compare.png').exists()
    assert (out_dir / 'stats.json').exists()
    loaded = json.loads((out_dir / 'stats.json').read_text())
    assert 'pearson_3d' in loaded
    assert 'pearson_x_projection' in loaded
    assert 'pearson_y_projection' in loaded
    assert 'pearson_z_projection' in loaded
    assert loaded['reproduced_shape'] == [8, 8, 8]
    assert loaded['reference_shape'] == [8, 8, 8]
    # Round-trip the same cube against itself: r ≈ 1.0.
    stats_same = compare_pair(a_path, a_path, tmp_path / 'out2')
    assert stats_same['pearson_3d'] == pytest.approx(1.0)
