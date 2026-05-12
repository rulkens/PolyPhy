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
    CALIBRATION_D_MIN_MPC,
    CALIBRATION_D_MAX_MPC,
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
