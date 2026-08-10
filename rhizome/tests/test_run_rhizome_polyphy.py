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
    load_fit_sidecar,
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


def test_write_sidecar_polyphy_trace_v1_schema(tmp_path: Path):
    # Schema contract with skymap's buildRhizomeVolume.ts importer — see
    # skymap docs/superpowers/specs/2026-08-10-rhizome-scfd-importer-design.md.
    # Geometry at top level; run provenance folded under 'provenance'.
    params = RhizomeParams()
    input_csv = tmp_path / 'input.csv'
    input_csv.write_text('1.0,2.0,3.0,1.0\n')
    out = tmp_path / 'out.npy'
    out.write_bytes(b'fake')

    write_sidecar(
        out, params=params, input_csv=input_csv,
        dims=(256, 256, 256),
        origin_mpc=(-517.6, -485.3, -66.1),
        voxel_size_mpc=(1.8367, 1.8351, 1.8394),
        frame='equatorial-cartesian',
        elapsed_s=12.5, polyphy_commit='abc1234',
    )
    data = json.loads((tmp_path / 'out.json').read_text())
    assert data['format'] == 'polyphy-trace'
    assert data['version'] == 1
    assert data['dims'] == [256, 256, 256]
    assert data['origin_mpc'] == [-517.6, -485.3, -66.1]
    assert data['voxel_size_mpc'] == [1.8367, 1.8351, 1.8394]
    assert data['frame'] == 'equatorial-cartesian'
    prov = data['provenance']
    assert prov['params']['num_iterations'] == params.num_iterations
    assert prov['polyphy_commit'] == 'abc1234'
    assert 'input_csv_sha256' in prov and len(prov['input_csv_sha256']) == 64
    assert 'cube_shape' not in data  # superseded by dims


def test_load_fit_sidecar_reads_geometry(tmp_path: Path):
    # PolyPhy's store_fit writes fit_<stamp>.json next to trace_<stamp>.npy;
    # the orchestrator lifts origin/voxel geometry from it.
    trace = tmp_path / 'trace_2026-08-10_20-00-00.npy'
    trace.write_bytes(b'fake')
    fit = tmp_path / 'fit_2026-08-10_20-00-00.json'
    fit.write_text(json.dumps({
        'format': 'polyphy-fit', 'version': 1,
        'domain_min': [-517.6, -485.3, -66.1],
        'voxel_size': [1.8367, 1.8351, 1.8394],
    }))
    data = load_fit_sidecar(trace)
    assert data['domain_min'] == [-517.6, -485.3, -66.1]
    assert data['voxel_size'] == [1.8367, 1.8351, 1.8394]


def test_load_fit_sidecar_raises_when_missing(tmp_path: Path):
    trace = tmp_path / 'trace_2026-08-10_20-00-00.npy'
    trace.write_bytes(b'fake')
    with pytest.raises(RuntimeError, match='fit sidecar'):
        load_fit_sidecar(trace)


def test_load_fit_sidecar_raises_on_missing_geometry(tmp_path: Path):
    trace = tmp_path / 'trace_2026-08-10_20-00-00.npy'
    trace.write_bytes(b'fake')
    fit = tmp_path / 'fit_2026-08-10_20-00-00.json'
    fit.write_text(json.dumps({'format': 'polyphy-fit', 'version': 1}))
    with pytest.raises(RuntimeError, match='domain_min'):
        load_fit_sidecar(trace)


def test_hash_file_is_deterministic(tmp_path: Path):
    p = tmp_path / 'x.txt'
    p.write_bytes(b'hello')
    h1 = hash_file(p)
    h2 = hash_file(p)
    assert h1 == h2
    assert len(h1) == 64
