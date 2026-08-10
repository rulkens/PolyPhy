"""Python port of skymap's v8 GalaxyCatalog (né PointCloud) binary decoder.

Source of truth: skymap/src/data/galaxyCatalog/galaxyCatalogFormat.ts —
keep these two files in lock-step. (The TS file was renamed twice since
the v4 port: pointCloudFormat.ts → galaxyCatalogFormat.ts →
galaxyCatalog/galaxyCatalogFormat.ts.) The format is a 16-byte header +
64-byte per-point record; v5–v8 consumed 8 of v4's 12 trailing padding
bytes without changing the stride, so positions/magnitudes/objID are
byte-identical to v4. See the TypeScript docblock for the full layout.

Why a port rather than calling out to Node? Avoiding the Node dep keeps
this directory Python-only. The decode is trivial enough (one struct.unpack
via a NumPy structured dtype) that the port costs less than the toolchain
integration would.
"""
import struct
from typing import TypedDict

import numpy as np

# "SKMP" as little-endian uint32 — same constant as galaxyCatalogFormat.ts:71.
MAGIC = 0x504D4B53
VERSION = 8
HEADER_BYTES = 16
BYTES_PER_POINT = 64


class PointCloud(TypedDict):
    count: int
    objIDs: np.ndarray            # uint64, shape (N,)
    positions: np.ndarray         # float32, shape (3N,) — x0,y0,z0,x1,y1,z1,...
    magU: np.ndarray              # float32, shape (N,)
    magG: np.ndarray
    magR: np.ndarray
    magI: np.ndarray
    magZ: np.ndarray
    axisRatio: np.ndarray
    positionAngleDeg: np.ndarray
    diameterKpc: np.ndarray
    classByte: np.ndarray         # uint8, per-source class enum (v5)
    parentSurveyByte: np.ndarray  # uint8, Milliquas-only (v5)
    spectroscopicZ: np.ndarray    # float32 (v6)
    orientationIsFallback: np.ndarray  # uint8, 1 = hash-derived (v7)
    diameterIsFallback: np.ndarray     # uint8, 1 = flat 30 kpc default (v8)


def decode_point_cloud(buf: bytes) -> PointCloud:
    """Decode a v8 .bin buffer into a dict of NumPy arrays."""
    if len(buf) < HEADER_BYTES:
        raise ValueError(f'buffer too short ({len(buf)} bytes) for header')
    magic, version, count, _reserved = struct.unpack('<IIII', buf[:HEADER_BYTES])
    if magic != MAGIC:
        raise ValueError(f'bad magic 0x{magic:08x} — not a SKMP file')
    if version != VERSION:
        raise ValueError(
            f'unsupported version {version} — expected {VERSION}; '
            f'regenerate via skymap\'s "npm run build-tiers"')

    expected = HEADER_BYTES + count * BYTES_PER_POINT
    if len(buf) < expected:
        raise ValueError(f'truncated buffer: have {len(buf)} bytes, need {expected}')

    # Build per-field arrays by viewing the buffer through a structured dtype.
    # NumPy aliases without copying; per-field access copies for safety.
    record_dtype = np.dtype([
        ('objID', '<u8'),
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('magU', '<f4'), ('magG', '<f4'), ('magR', '<f4'),
        ('magI', '<f4'), ('magZ', '<f4'),
        ('axisRatio', '<f4'),
        ('positionAngleDeg', '<f4'),
        ('diameterKpc', '<f4'),
        ('classByte', '<u1'),
        ('parentSurveyByte', '<u1'),
        # Offset 54 — the record's only unaligned multi-byte field. The TS
        # encoder switches from its Float32Array fast path to DataView here;
        # NumPy's packed structured dtypes have no alignment requirement, so
        # listing the field in order is all it takes.
        ('spectroscopicZ', '<f4'),
        ('orientationIsFallback', '<u1'),
        ('diameterIsFallback', '<u1'),
        ('_padding', '<u1', 4),
    ])
    assert record_dtype.itemsize == BYTES_PER_POINT, 'dtype size mismatch'

    records = np.frombuffer(buf, dtype=record_dtype, count=count, offset=HEADER_BYTES)
    positions = np.empty(count * 3, dtype=np.float32)
    positions[0::3] = records['x']
    positions[1::3] = records['y']
    positions[2::3] = records['z']

    return {
        'count': int(count),
        'objIDs': records['objID'].copy(),
        'positions': positions,
        'magU': records['magU'].copy(),
        'magG': records['magG'].copy(),
        'magR': records['magR'].copy(),
        'magI': records['magI'].copy(),
        'magZ': records['magZ'].copy(),
        'axisRatio': records['axisRatio'].copy(),
        'positionAngleDeg': records['positionAngleDeg'].copy(),
        'diameterKpc': records['diameterKpc'].copy(),
        'classByte': records['classByte'].copy(),
        'parentSurveyByte': records['parentSurveyByte'].copy(),
        'spectroscopicZ': records['spectroscopicZ'].copy(),
        'orientationIsFallback': records['orientationIsFallback'].copy(),
        'diameterIsFallback': records['diameterIsFallback'].copy(),
    }
