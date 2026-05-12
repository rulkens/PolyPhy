"""Inspect the PolyPhy 3D trace cube and emit a slice PNG.

Loads the most recent deposit_*.npy alongside trace_output.npy so the
visualization shows both the data point sources (deposit) and the agent
trace network. Uses log-norm because MCPM output is heavy-tailed.
"""
import glob
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

TRACE_CUBE = "verification/trace_output.npy"
DEPOSIT_GLOB = "data/fits/deposit_*.npy"
PNG = "verification/slice.png"


def _stats(name: str, a: np.ndarray) -> None:
    print(f"{name:8s} shape={a.shape} dtype={a.dtype} "
          f"min={a.min():.4g} max={a.max():.4g} mean={a.mean():.4g} "
          f"nonzero={(a > 0).mean():.3f}")


def _project(a: np.ndarray, channel: int = 0) -> np.ndarray:
    # Trace cube: (X, Y, Z, 1). Deposit cube: (X, Y, Z, 2) — channel 0 is
    # the data-deposit field, channel 1 is the agent-deposit field.
    if a.ndim == 4:
        a = a[..., channel]
    return a.max(axis=2).T


def _lognorm(a: np.ndarray) -> LogNorm:
    pos = a[a > 0]
    return LogNorm(vmin=max(pos.min(), 1e-6), vmax=a.max())


def main() -> int:
    trace = np.load(TRACE_CUBE)
    _stats("trace", trace)
    if trace.max() <= 0:
        print("ERROR: trace cube has no positive values", file=sys.stderr)
        return 1

    deposit_files = sorted(glob.glob(DEPOSIT_GLOB), key=os.path.getmtime)
    deposit = np.load(deposit_files[-1]) if deposit_files else None
    if deposit is not None:
        _stats("deposit", deposit)

    trace_proj = _project(trace)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    im0 = axes[0].imshow(trace_proj, origin="lower", cmap="magma",
                         norm=_lognorm(trace_proj))
    axes[0].set_title(f"trace max-Z (log)  shape={np.squeeze(trace).shape}")
    fig.colorbar(im0, ax=axes[0], label="trace")

    if deposit is not None:
        deposit_proj = _project(deposit)
        im1 = axes[1].imshow(deposit_proj, origin="lower", cmap="viridis",
                             norm=_lognorm(deposit_proj))
        axes[1].set_title("deposit max-Z (log) — data point sources")
        fig.colorbar(im1, ax=axes[1], label="deposit")
    else:
        axes[1].set_visible(False)

    fig.tight_layout()
    fig.savefig(PNG, dpi=120)
    print(f"wrote {PNG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
