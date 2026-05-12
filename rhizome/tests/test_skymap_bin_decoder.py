"""Round-trip test for the v4 PointCloud decoder.

We hand-build a v4 buffer in pure Python (matching the byte layout
documented in skymap's src/data/pointCloudFormat.ts) and verify the decoder
recovers the expected values. The encoder lives in the skymap repo and is
itself unit-tested there — we only need to confirm our Python reader sees
the same bytes the TypeScript writer emits.
"""
import struct
import sys
from pathlib import Path

# Make rhizome/ importable for `from skymapBinDecoder import ...` regardless
# of cwd. (pytest collected from rhizome/tests/ doesn't auto-add the parent.)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from skymapBinDecoder import decode_point_cloud, MAGIC, VERSION


def build_v4_buffer(points):
    """Construct a v4 .bin buffer from a list of point dicts."""
    header = struct.pack('<IIII', MAGIC, VERSION, len(points), 0)
    records = b''
    for p in points:
        # objID (u64), x/y/z (f32 x3), magU/G/R/I/Z (f32 x5),
        # axisRatio (f32), positionAngleDeg (f32), diameterKpc (f32),
        # 12 bytes padding.
        records += struct.pack(
            '<Qfffffffffff12x',
            p['objID'],
            p['x'], p['y'], p['z'],
            p['magU'], p['magG'], p['magR'], p['magI'], p['magZ'],
            p['axisRatio'], p['positionAngleDeg'], p['diameterKpc'],
        )
    return header + records


def test_round_trip_two_points():
    points = [
        dict(objID=12345, x=1.5, y=-2.0, z=3.25,
             magU=18.0, magG=17.5, magR=17.0, magI=16.8, magZ=16.5,
             axisRatio=0.7, positionAngleDeg=45.0, diameterKpc=30.0),
        dict(objID=67890, x=-10.0, y=20.0, z=-30.0,
             magU=19.0, magG=18.5, magR=18.0, magI=17.8, magZ=17.5,
             axisRatio=0.9, positionAngleDeg=120.0, diameterKpc=42.0),
    ]
    buf = build_v4_buffer(points)
    result = decode_point_cloud(buf)
    assert result['count'] == 2
    np.testing.assert_array_equal(result['objIDs'], [12345, 67890])
    np.testing.assert_allclose(
        result['positions'].reshape(-1, 3),
        [[1.5, -2.0, 3.25], [-10.0, 20.0, -30.0]],
    )
    np.testing.assert_allclose(result['magR'], [17.0, 18.0])
    np.testing.assert_allclose(result['diameterKpc'], [30.0, 42.0])


def test_rejects_bad_magic():
    buf = struct.pack('<IIII', 0xDEADBEEF, VERSION, 0, 0)
    with pytest.raises(ValueError, match='bad magic'):
        decode_point_cloud(buf)


def test_rejects_old_version():
    buf = struct.pack('<IIII', MAGIC, 3, 0, 0)
    with pytest.raises(ValueError, match='unsupported version'):
        decode_point_cloud(buf)


def test_rejects_truncated_buffer():
    # Header claims 5 points but only 1 record's worth of bytes follow.
    buf = struct.pack('<IIII', MAGIC, VERSION, 5, 0) + b'\x00' * 64
    with pytest.raises(ValueError, match='truncated'):
        decode_point_cloud(buf)
