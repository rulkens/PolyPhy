"""Unit tests for the pure helpers in runRhizomePolyphy.py."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from runRhizomePolyphy import (
    RhizomeParams,
    build_cli_args,
    find_new_trace,
    squeeze_and_save,
    write_sidecar,
    hash_file,
)


def test_params_are_frozen():
    p = RhizomeParams()
    with pytest.raises(Exception):
        p.num_iterations = 9999  # type: ignore[misc]


def test_build_cli_args_includes_required_flags():
    params = RhizomeParams(num_iterations=500, trace_res_max=256,
                           sense_distance_frac=0.01, step_size_frac=0.001,
                           sensing_angle_deg=20.0)
    args = build_cli_args(params, Path('data/csv/foo.csv'))
    assert '3d_discrete' in args
    assert '-b' in args
    assert '-n' in args and '500' in args
    assert '-t' in args and '256' in args
    assert '-f' in args and 'data/csv/foo.csv' in args
    # sense_distance_px = 0.01 * 256 = 2.56
    assert '-d' in args
    d_idx = args.index('-d')
    assert float(args[d_idx + 1]) == pytest.approx(2.56)
    # step_size_px = 0.001 * 256 = 0.256
    assert '-s' in args
    s_idx = args.index('-s')
    assert float(args[s_idx + 1]) == pytest.approx(0.256)
    # sensing_angle passes through.
    assert '-a' in args
    a_idx = args.index('-a')
    assert float(args[a_idx + 1]) == pytest.approx(20.0)


def test_find_new_trace_returns_latest_after_start(tmp_path: Path):
    old = tmp_path / 'trace_2026-01-01_00-00-00.npy'
    old.write_bytes(b'old')
    start = time.time()
    # Sleep just past the filesystem mtime granularity (typically 1s on macOS HFS+,
    # ~10ms on APFS).
    time.sleep(0.05)
    new = tmp_path / 'trace_2026-05-12_12-00-00.npy'
    new.write_bytes(b'new')

    found = find_new_trace(tmp_path, start)
    assert found == new


def test_find_new_trace_raises_if_none(tmp_path: Path):
    start = time.time()
    with pytest.raises(RuntimeError, match='no new trace'):
        find_new_trace(tmp_path, start)


def test_squeeze_and_save_4d_to_3d(tmp_path: Path):
    cube_4d = np.ones((4, 5, 6, 1), dtype=np.float32)
    src = tmp_path / 'raw.npy'
    dst = tmp_path / 'out.npy'
    np.save(src, cube_4d)
    result = squeeze_and_save(src, dst)
    assert result.shape == (4, 5, 6)
    reloaded = np.load(dst)
    assert reloaded.shape == (4, 5, 6)
    assert reloaded.dtype == np.float32


def test_squeeze_and_save_rejects_unexpected_shape(tmp_path: Path):
    cube_2d = np.ones((4, 5), dtype=np.float32)
    src = tmp_path / 'raw.npy'
    np.save(src, cube_2d)
    with pytest.raises(RuntimeError, match='unexpected trace cube shape'):
        squeeze_and_save(src, tmp_path / 'out.npy')


def test_write_sidecar_round_trip(tmp_path: Path):
    params = RhizomeParams()
    input_csv = tmp_path / 'input.csv'
    input_csv.write_text('1.0,2.0,3.0,1.0\n')
    out = tmp_path / 'out.npy'
    out.write_bytes(b'fake')

    write_sidecar(
        out, params=params, input_csv=input_csv,
        cube_shape=(256, 256, 256), elapsed_s=12.5, polyphy_commit='abc1234',
    )
    sidecar = tmp_path / 'out.json'
    data = json.loads(sidecar.read_text())
    assert data['params']['num_iterations'] == params.num_iterations
    assert data['cube_shape'] == [256, 256, 256]
    assert data['polyphy_commit'] == 'abc1234'
    assert 'input_csv_sha256' in data and len(data['input_csv_sha256']) == 64


def test_hash_file_is_deterministic(tmp_path: Path):
    p = tmp_path / 'x.txt'
    p.write_bytes(b'hello')
    h1 = hash_file(p)
    h2 = hash_file(p)
    assert h1 == h2
    assert len(h1) == 64
