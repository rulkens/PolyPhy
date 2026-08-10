"""Round-trip test for the v8 GalaxyCatalog (PointCloud) decoder.

We hand-build a v8 buffer in pure Python (matching the byte layout
documented in skymap's src/data/galaxyCatalog/galaxyCatalogFormat.ts) and
verify the decoder recovers the expected values. The encoder lives in the
skymap repo and is itself unit-tested there — we only need to confirm our
Python reader sees the same bytes the TypeScript writer emits.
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


def build_v8_buffer(points):
    """Construct a v8 .bin buffer from a list of point dicts.

    v8 record layout (64 bytes, little-endian): objID u64; x/y/z f32;
    magU/G/R/I/Z f32; axisRatio, positionAngleDeg, diameterKpc f32;
    classByte, parentSurveyByte u8; spectroscopicZ f32 at offset 54
    (deliberately NOT 4-aligned — struct packs it back-to-back, matching
    the TS encoder's DataView path); orientationIsFallback,
    diameterIsFallback u8; 4 bytes tail padding.
    """
    header = struct.pack('<IIII', MAGIC, VERSION, len(points), 0)
    records = b''
    for p in points:
        records += struct.pack(
            '<Q11f2Bf2B4x',
            p['objID'],
            p['x'], p['y'], p['z'],
            p['magU'], p['magG'], p['magR'], p['magI'], p['magZ'],
            p['axisRatio'], p['positionAngleDeg'], p['diameterKpc'],
            p['classByte'], p['parentSurveyByte'],
            p['spectroscopicZ'],
            p['orientationIsFallback'], p['diameterIsFallback'],
        )
    return header + records


def make_point(**overrides):
    base = dict(objID=12345, x=1.5, y=-2.0, z=3.25,
                magU=18.0, magG=17.5, magR=17.0, magI=16.8, magZ=16.5,
                axisRatio=0.7, positionAngleDeg=45.0, diameterKpc=30.0,
                classByte=2, parentSurveyByte=0, spectroscopicZ=0.023,
                orientationIsFallback=0, diameterIsFallback=1)
    base.update(overrides)
    return base


def test_record_is_64_bytes():
    buf = build_v8_buffer([make_point()])
    assert len(buf) == 16 + 64


def test_round_trip_two_points():
    points = [
        make_point(),
        make_point(objID=67890, x=-10.0, y=20.0, z=-30.0,
                   magU=19.0, magG=18.5, magR=18.0, magI=17.8, magZ=17.5,
                   axisRatio=0.9, positionAngleDeg=120.0, diameterKpc=42.0,
                   classByte=1, parentSurveyByte=3, spectroscopicZ=0.107,
                   orientationIsFallback=1, diameterIsFallback=0),
    ]
    buf = build_v8_buffer(points)
    result = decode_point_cloud(buf)
    assert result['count'] == 2
    np.testing.assert_array_equal(result['objIDs'], [12345, 67890])
    np.testing.assert_allclose(
        result['positions'].reshape(-1, 3),
        [[1.5, -2.0, 3.25], [-10.0, 20.0, -30.0]],
    )
    np.testing.assert_allclose(result['magR'], [17.0, 18.0])
    np.testing.assert_allclose(result['diameterKpc'], [30.0, 42.0])


def test_round_trip_v8_fields():
    # The fields added in v5-v8, especially spectroscopicZ, whose offset 54
    # is the only unaligned multi-byte field in the record.
    points = [make_point(), make_point(objID=2, classByte=7,
                                       parentSurveyByte=1,
                                       spectroscopicZ=0.5,
                                       orientationIsFallback=1,
                                       diameterIsFallback=0)]
    buf = build_v8_buffer(points)
    result = decode_point_cloud(buf)
    np.testing.assert_array_equal(result['classByte'], [2, 7])
    np.testing.assert_array_equal(result['parentSurveyByte'], [0, 1])
    np.testing.assert_allclose(result['spectroscopicZ'], [0.023, 0.5],
                               rtol=1e-6)
    np.testing.assert_array_equal(result['orientationIsFallback'], [0, 1])
    np.testing.assert_array_equal(result['diameterIsFallback'], [1, 0])


def test_rejects_bad_magic():
    buf = struct.pack('<IIII', 0xDEADBEEF, VERSION, 0, 0)
    with pytest.raises(ValueError, match='bad magic'):
        decode_point_cloud(buf)


def test_rejects_old_version():
    # v4 files (the previous supported version) must now be rejected too:
    # the version header is the single source of truth for "do I understand
    # this file?", mirroring skymap's own decoder.
    buf = struct.pack('<IIII', MAGIC, 4, 0, 0)
    with pytest.raises(ValueError, match='unsupported version'):
        decode_point_cloud(buf)


def test_rejects_truncated_buffer():
    # Header claims 5 points but only 1 record's worth of bytes follow.
    buf = struct.pack('<IIII', MAGIC, VERSION, 5, 0) + b'\x00' * 64
    with pytest.raises(ValueError, match='truncated'):
        decode_point_cloud(buf)
