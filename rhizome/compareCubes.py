#!/usr/bin/env python3
"""compareCubes.py — visual + numerical reproducibility comparison.

Inputs: two 3D float32 .npy cubes (reproduced and reference).
Outputs (into --out directory):
  - compare.png: a 3x2 grid of max-projections (rows = X/Y/Z axis,
    cols = reproduced / reference), magma colourmap, LogNorm.
  - stats.json: 3D Pearson + three per-axis 2D Pearson scores plus
    both input shapes and normalisation diagnostics.

Cubes may differ in shape — the Wilde et al. reference is 712 x 1200 x 728;
our reproduction at trace_res_max=256 will be smaller on each axis with a
matching aspect ratio. For the 3D correlation we resample the smaller cube
up to the larger via trilinear interpolation; for max-projections we
compare each axis projection at native resolution after a separate 2D
resample of the smaller projection.

Why per-axis 2D max-projections in addition to 3D: (a) MCPM trace doesn't
carry consistent absolute intensity across the depth axis, (b) filament
continuity is easiest to read on a 2D projection, (c) 2D Pearson is much
less sensitive to small voxel-grid misalignments than 3D Pearson.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend; must be set before pyplot import.
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from scipy.ndimage import zoom


def normalise_minmax(cube: np.ndarray) -> np.ndarray:
    """Scale so min → 0 and max → 1. Flat input returns all-zeros."""
    lo = float(cube.min())
    hi = float(cube.max())
    span = hi - lo
    if span <= 0:
        return np.zeros_like(cube, dtype=np.float32)
    return ((cube - lo) / span).astype(np.float32)


def resample_to_match(cube: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Resample cube to target_shape via trilinear interpolation."""
    factors = tuple(t / s for t, s in zip(target_shape, cube.shape))
    return zoom(cube, factors, order=1).astype(np.float32)


def correlation_score(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation between two arrays of identical shape."""
    if a.shape != b.shape:
        raise ValueError(f'shape mismatch: {a.shape} vs {b.shape}')
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    af -= af.mean()
    bf -= bf.mean()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0:
        return 0.0
    return float(np.dot(af, bf) / denom)


def max_projections(cube: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (proj_x, proj_y, proj_z): max-projection along each axis."""
    return cube.max(axis=0), cube.max(axis=1), cube.max(axis=2)


def _safe_lognorm_imshow(ax, img, title):
    # LogNorm chokes on all-zero data. Add a tiny floor to be safe.
    vmax = float(img.max())
    vmin = max(vmax * 1e-4, 1e-6)
    norm = LogNorm(vmin=vmin, vmax=max(vmax, vmin * 10))
    ax.imshow(img.T, origin='lower', cmap='magma', norm=norm)
    ax.set_title(title)
    ax.axis('off')


def _load_3d(path: Path) -> np.ndarray:
    cube = np.load(path).astype(np.float32)
    if cube.ndim == 4 and cube.shape[-1] == 1:
        cube = cube.squeeze(-1)
    if cube.ndim != 3:
        raise ValueError(f'expected 3D cube from {path}, got shape {cube.shape}')
    return cube


def compare_pair(reproduced: Path, reference: Path, out_dir: Path) -> dict:
    """Load, normalise, resample, compare, render. Return the stats dict."""
    out_dir.mkdir(parents=True, exist_ok=True)

    a_raw = _load_3d(reproduced)
    b_raw = _load_3d(reference)
    a = normalise_minmax(a_raw)
    b = normalise_minmax(b_raw)

    # 3D correlation: resample the smaller cube up to the larger.
    a_vol = int(np.prod(a.shape))
    b_vol = int(np.prod(b.shape))
    target = a.shape if a_vol >= b_vol else b.shape
    a_3d = a if a.shape == target else resample_to_match(a, target)
    b_3d = b if b.shape == target else resample_to_match(b, target)
    r_3d = correlation_score(a_3d, b_3d)

    # Per-axis 2D correlations: project each, then resample each pair to a
    # common shape (largest of the two projections per axis).
    proj_a = max_projections(a)
    proj_b = max_projections(b)
    axis_names = ['x', 'y', 'z']
    stats = {
        'pearson_3d': r_3d,
        'reproduced_shape': list(a.shape),
        'reference_shape': list(b.shape),
        'reproduced_minmax': [float(a_raw.min()), float(a_raw.max())],
        'reference_minmax': [float(b_raw.min()), float(b_raw.max())],
    }
    proj_resampled_a, proj_resampled_b = [], []
    for name, pa, pb in zip(axis_names, proj_a, proj_b):
        target2d = pa.shape if np.prod(pa.shape) >= np.prod(pb.shape) else pb.shape
        pa_r = pa if pa.shape == target2d else zoom(
            pa, tuple(t / s for t, s in zip(target2d, pa.shape)), order=1)
        pb_r = pb if pb.shape == target2d else zoom(
            pb, tuple(t / s for t, s in zip(target2d, pb.shape)), order=1)
        stats[f'pearson_{name}_projection'] = correlation_score(pa_r, pb_r)
        proj_resampled_a.append(pa_r)
        proj_resampled_b.append(pb_r)

    # Render PNG (3 rows × 2 cols: rows = axis, cols = reproduced / reference).
    fig, axes = plt.subplots(3, 2, figsize=(8, 12))
    for row, name in enumerate(axis_names):
        _safe_lognorm_imshow(axes[row, 0], proj_resampled_a[row],
                             f'Reproduced — {name} max-projection')
        _safe_lognorm_imshow(axes[row, 1], proj_resampled_b[row],
                             f'Reference — {name} max-projection')
    fig.tight_layout()
    fig.savefig(out_dir / 'compare.png', dpi=120, bbox_inches='tight')
    plt.close(fig)

    (out_dir / 'stats.json').write_text(json.dumps(stats, indent=2))
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description='Compare reproduced cube vs reference')
    parser.add_argument('--reproduced', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True,
                        help='Directory; receives compare.png + stats.json')
    args = parser.parse_args()

    stats = compare_pair(args.reproduced, args.reference, args.out)
    print(f'Reproduced shape: {stats["reproduced_shape"]}, '
          f'min/max: {stats["reproduced_minmax"]}')
    print(f'Reference  shape: {stats["reference_shape"]}, '
          f'min/max: {stats["reference_minmax"]}')
    print(f'3D Pearson correlation: {stats["pearson_3d"]:+.4f}')
    for name in ('x', 'y', 'z'):
        print(f'  Pearson({name} max-projection): '
              f'{stats[f"pearson_{name}_projection"]:+.4f}')
    print(f'Wrote {args.out / "compare.png"}')
    print(f'Wrote {args.out / "stats.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
