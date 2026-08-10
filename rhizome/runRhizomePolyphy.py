#!/usr/bin/env python3
"""runRhizomePolyphy.py — wraps PolyPhy's 3d_discrete batch mode.

Why a wrapper:
  1. PolyPhy hardcodes ROOT='../../' in core/common.py:135 — caller must
     cd to src/polyphy/ first. We pass cwd= to subprocess.run.
  2. PolyPhy emits timestamped trace_*.npy and deposit_*.npy into
     data/fits/ without naming the latest. We glob for files with
     mtime > start_time after the run.
  3. PolyPhy's CLI takes sensing-distance and step-size in pixel-space,
     but MCPM literature specifies them as fractions of DOMAIN_SIZE_MAX.
     We multiply (frac × trace_res_max) at invocation time.
  4. CI uses /tmp/flag as a "force CPU" sentinel (discrete3D.py:24).
     We unlink it defensively before every run.
  5. The output cube is 4D `(X, Y, Z, 1)`; we squeeze the trailing axis
     before saving to output/.

RhizomeParams near the top of this file are the *frozen* calibration
values. The initial values are the Task 2 candidate set (read from
rhizome/CANDIDATE_PARAMETERS.md). Task 8 mutates CALIBRATION_PARAMS via
successive commits; the final committed state is the locked-in
calibration set.
"""
import argparse
import hashlib
import json
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RhizomeParams:
    """All PolyPhy hyperparameters the calibration sweeps over.

    Frozen + dataclass so we can asdict() into the sidecar JSON for
    reproducibility, and so a typo at a call site fails at parse time
    rather than silently using a default.
    """
    # --- iteration / resolution ---
    num_iterations: int = 700
    # 512 matches the verification-spike's proven-stable Metal ceiling on
    # Apple Silicon + Taichi 1.6.0. The VAC ran at 1200, but that wedges
    # Metal on this stack (Alloc system memory ~15 GB → recoveryCount=1 →
    # Python stuck in uninterruptible kernel wait; only reboot recovers).
    # See rhizome/CALIBRATION.md for the trade-off vs the published cube.
    trace_res_max: int = 512

    # --- agent sensing & motion (fractions of trace_res_max in pixel units) ---
    # sense_distance_frac: VAC metadata sense_distance=4.6 Mpc / DOMAIN_SIZE_MAX=937.564 Mpc
    #   = 0.004906 ≈ 0.005. Also matches PolyPhy's auto-derived default. Three
    #   independent sources converge here (VAC metadata, PolyPhy default, Burchett 2020
    #   Table 1 scaling).
    sense_distance_frac: float = 0.005
    # step_size_frac: VAC metadata move_distance=0.1 Mpc / DOMAIN_SIZE_MAX=937.564 Mpc
    #   = 0.0001067 (exact ratio). The summary table shows 0.0001 (rounded), but the
    #   Notes section gives 0.0001067 as the authoritative value. PolyPhy's auto-derive
    #   activates only when the passed -s value is below 1e-5; since 0.0001067 × 1200
    #   = 0.128 >> 1e-5, PolyPhy uses the passed absolute value directly as intended.
    step_size_frac: float = 0.0001067
    sensing_angle_deg: float = 20.0

    # --- deposit / trace attenuation ---
    # PolyPhy defaults; VAC metadata does not record these. Task 8 sweeps 0.85–0.95
    # for deposit_attenuation. trace_attenuation's VAC "persistence coefficient: 0.8"
    # may map to steering_rate (default 0.5), not trace_attenuation — mapping unclear.
    deposit_attenuation: float = 0.90
    trace_attenuation: float = 0.96

    # --- sampling ---
    # sampling_exponent: VAC metadata "sampling sharpness: 2.5" — authoritative.
    # domain_margin: Polyphorm config.polyp "Grid padding = 0.1". PolyPhy default is
    #   0.05; using 0.1 keeps domain extent aligned with the VAC run.
    sampling_exponent: float = 2.5
    domain_margin: float = 0.1

    # --- sampling distributions (enum string values per cli_helper.py) ---
    # maxwell-boltzmann: Burchett 2020 Section A.3 + PolyPhy default — two sources agree.
    # cone: Burchett 2020 Section A.3 + PolyPhy default — two sources agree.
    # stochastic: PolyPhy default; MCPM uses probabilistic directional mutation
    #   (contrasting with Jones's deterministic Max-PM per Elek et al. 2022).
    # noise-perturbed-NN: PolyPhy default; adds small noise to deposit sample location,
    #   reducing aliasing artefacts on the deposit grid.
    # wrap-around: PolyPhy default; prevents agent depletion near cosmological box edges.
    #   Re-initialize-randomly would be the alternative; wrap-around is standard here.
    distance_distribution: str = 'maxwell-boltzmann'
    directional_distribution: str = 'cone'
    directional_mutation: str = 'stochastic'
    deposit_fetching: str = 'noise-perturbed-NN'
    agent_boundary_handling: str = 'wrap-around'


CALIBRATION_PARAMS = RhizomeParams()  # uses dataclass field defaults

REPO_ROOT = Path(__file__).resolve().parent.parent


def remove_cpu_force_flag() -> None:
    """PolyPhy's discrete3D.py:24 forces CPU if /tmp/flag exists. Unlink it."""
    flag = Path('/tmp/flag')
    if flag.exists():
        flag.unlink()


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


def polyphy_commit() -> str:
    """Return the short SHA of the fork's current HEAD."""
    out = subprocess.run(
        ['git', '-C', str(REPO_ROOT), 'rev-parse', '--short', 'HEAD'],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def build_cli_args(params: RhizomeParams, csv_relative_to_repo_root: Path) -> list[str]:
    """Translate a RhizomeParams into a list of PolyPhy CLI tokens.

    Note on pixel conversion: PolyPhy treats sense_distance and step_size in
    trace-grid pixel units. With `-t trace_res_max`, the trace's longest axis
    = trace_res_max in pixels, so "fraction of domain" × trace_res_max yields
    the pixel value PolyPhy expects.
    """
    sense_distance_px = params.sense_distance_frac * params.trace_res_max
    step_size_px = params.step_size_frac * params.trace_res_max
    return [
        '3d_discrete', '-b',
        '-n', str(params.num_iterations),
        '-t', str(params.trace_res_max),
        '-f', str(csv_relative_to_repo_root),
        '-d', f'{sense_distance_px:.6f}',
        '-s', f'{step_size_px:.6f}',
        '-a', f'{params.sensing_angle_deg:.3f}',
        '-X', f'{params.deposit_attenuation:.4f}',
        '-T', f'{params.trace_attenuation:.4f}',
        '-e', f'{params.sampling_exponent:.4f}',
        '-m', f'{params.domain_margin:.4f}',
        '--distance-distribution', params.distance_distribution,
        '--directional-distribution', params.directional_distribution,
        '--directional-mutation', params.directional_mutation,
        '--deposit-fetching', params.deposit_fetching,
        '--agent-boundary-handling', params.agent_boundary_handling,
    ]


def find_new_trace(fits_dir: Path, start_time: float) -> Path:
    """Find the trace_*.npy file produced after `start_time` (epoch seconds)."""
    candidates = [
        p for p in fits_dir.glob('trace_*.npy')
        if p.stat().st_mtime > start_time
    ]
    if not candidates:
        raise RuntimeError(f'no new trace produced in {fits_dir} after start')
    return max(candidates, key=lambda p: p.stat().st_mtime)


def squeeze_and_save(raw_path: Path, out_path: Path) -> np.ndarray:
    """Load the 4D (X, Y, Z, 1) trace, squeeze, save as 3D float32."""
    cube = np.load(raw_path)
    if cube.ndim == 4 and cube.shape[-1] == 1:
        cube = cube.squeeze(-1)
    if cube.ndim != 3:
        raise RuntimeError(f'unexpected trace cube shape {cube.shape}')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, cube.astype(np.float32))
    return cube


def load_fit_sidecar(trace_path: Path) -> dict:
    """Read the fit_<stamp>.json PolyPhy's store_fit() writes beside the trace.

    The fit sidecar is the authoritative geometry source: domain_min is the
    lower corner of voxel (0,0,0) (exactly what the .scfd importer wants as
    origin_mpc) and voxel_size is the per-axis grid pitch. Anything else in
    the file is a bonus; these two keys are load-bearing and their absence
    means the PolyPhy build predates the sidecar feature — a hard error
    beats silently emitting an un-importable cube.
    """
    fit_path = trace_path.with_name(
        trace_path.stem.replace('trace_', 'fit_') + '.json')
    if not fit_path.exists():
        raise RuntimeError(
            f'missing fit sidecar {fit_path.name} next to {trace_path.name} — '
            f'is src/polyphy older than the store_fit geometry export?')
    data = json.loads(fit_path.read_text())
    for key in ('domain_min', 'voxel_size'):
        if data.get(key) is None:
            raise RuntimeError(
                f'{fit_path.name} lacks required geometry key "{key}"')
    return data


def write_sidecar(out_path: Path, *, params: RhizomeParams, input_csv: Path,
                  dims: tuple, origin_mpc: tuple, voxel_size_mpc: tuple,
                  frame: str, elapsed_s: float,
                  polyphy_commit: str | None = None) -> None:
    """Write the polyphy-trace v1 sidecar consumed by skymap's importer.

    Schema contract: skymap's
    docs/superpowers/specs/2026-08-10-rhizome-scfd-importer-design.md.
    Geometry keys sit at top level; run provenance is folded under
    'provenance' as an opaque blob the importer passes through untouched.
    """
    sidecar = {
        'format': 'polyphy-trace',
        'version': 1,
        'dims': list(dims),
        'origin_mpc': list(origin_mpc),
        'voxel_size_mpc': list(voxel_size_mpc),
        'frame': frame,
        'value_units': 'mcpm-trace-density',
        'provenance': {
            'params': asdict(params),
            'input_csv': str(input_csv),
            'input_csv_sha256': hash_file(input_csv),
            'polyphy_commit': polyphy_commit if polyphy_commit is not None else '',
            'wall_clock_s': elapsed_s,
            'produced_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        },
    }
    sidecar_path = out_path.with_suffix('.json')
    sidecar_path.write_text(json.dumps(sidecar, indent=2))


def run_polyphy(csv_path: Path, params: RhizomeParams) -> tuple[Path, float]:
    """Invoke PolyPhy on csv_path. Return (path to new trace .npy, elapsed s)."""
    remove_cpu_force_flag()

    polyphy_csv_dir = REPO_ROOT / 'data' / 'csv'
    polyphy_csv_dir.mkdir(parents=True, exist_ok=True)
    staged_csv = polyphy_csv_dir / csv_path.name
    if staged_csv.resolve() != csv_path.resolve():
        import shutil
        shutil.copy(csv_path, staged_csv)
    csv_relative = Path('data/csv') / csv_path.name

    cli_args = build_cli_args(params, csv_relative)

    fits_dir = REPO_ROOT / 'data' / 'fits'
    fits_dir.mkdir(parents=True, exist_ok=True)

    print(f'Running PolyPhy: {" ".join(cli_args)}')
    start_time = time.time()
    t0 = time.perf_counter()

    # Popen + poll loop so we can emit a heartbeat during PolyPhy's silent
    # stretches. PolyPhy logs "Running MCPM... iteration N / num_iterations"
    # only when `num_iterations % curr_iteration == 0` (discrete3D.py:229),
    # so between iter 350 and iter 700 at -n 700 there are no log lines at all.
    # On a large grid that gap can be 5–20 minutes of Metal kernels running
    # silently. Without a heartbeat, the operator can't distinguish "still
    # working" from "Metal wedged". The child's stdout/stderr are inherited
    # so PolyPhy's own log lines still stream live.
    #
    # `start_new_session=True` puts PolyPhy in its own process group so we
    # can signal the whole group cleanly. Without this, Ctrl+C in the
    # operator's terminal goes to both processes (often racing the wrapper
    # to exit first), leaving PolyPhy orphaned to launchd while it spins on
    # a stuck Metal API call — exactly how we wedged the GPU during the
    # 2026-05-12 iter-0 attempt.
    process = subprocess.Popen(
        [sys.executable, '-u', 'polyphy.py', *cli_args],
        cwd=REPO_ROOT / 'src' / 'polyphy',
        start_new_session=True,
    )

    def _forward_signal_then_escalate(signum, _frame):
        # Try graceful shutdown first (SIGINT → SIGTERM → SIGKILL). PolyPhy
        # has no signal handler, so the default Python handler raises
        # KeyboardInterrupt and unwinds the iteration loop. If it's already
        # in a stuck Metal call, escalation reaches the OS but can't
        # interrupt the kernel-wait; in that case only reboot recovers.
        print(f'\n[interrupt] forwarding signal {signum} to PolyPhy '
              f'(PID {process.pid})', flush=True)
        for sig, label, grace in (
            (signal.SIGINT, 'SIGINT', 5.0),
            (signal.SIGTERM, 'SIGTERM', 5.0),
            (signal.SIGKILL, 'SIGKILL', 0.0),
        ):
            try:
                process.send_signal(sig)
            except ProcessLookupError:
                break  # already exited
            if grace <= 0:
                break
            try:
                process.wait(timeout=grace)
                break
            except subprocess.TimeoutExpired:
                print(f'[interrupt] {label} not honoured after {grace:.0f}s; '
                      f'escalating', flush=True)
        sys.exit(130 if signum == signal.SIGINT else 143)

    signal.signal(signal.SIGINT, _forward_signal_then_escalate)
    signal.signal(signal.SIGTERM, _forward_signal_then_escalate)

    HEARTBEAT_S = 10.0
    next_heartbeat = t0 + HEARTBEAT_S
    while process.poll() is None:
        now = time.perf_counter()
        if now >= next_heartbeat:
            elapsed = now - t0
            print(f'  [heartbeat] PolyPhy alive, elapsed {elapsed:.0f}s',
                  flush=True)
            next_heartbeat = now + HEARTBEAT_S
        time.sleep(1.0)
    if process.returncode != 0:
        raise subprocess.CalledProcessError(
            process.returncode,
            [sys.executable, 'polyphy.py', *cli_args])
    elapsed = time.perf_counter() - t0
    print(f'PolyPhy returned in {elapsed:.1f}s')

    trace_path = find_new_trace(fits_dir, start_time)
    return trace_path, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description='Run PolyPhy for rhizome calibration')
    parser.add_argument('--input', type=Path,
                        default=Path('rhizome/cache/sdss_calibration.csv'))
    parser.add_argument('--output', type=Path,
                        default=Path('rhizome/output/sdss_reproduced.npy'))
    parser.add_argument('--frame', type=str, default='equatorial-cartesian',
                        choices=['equatorial-cartesian',
                                 'supergalactic-cartesian', 'galactic'],
                        help="Coordinate frame of the input CSV, stamped into "
                             "the sidecar verbatim (skymap ScalarFieldFrameKind "
                             "strings). The calibration CSV is equatorial; the "
                             "later rhizome shells are supergalactic.")
    args = parser.parse_args()

    if not args.input.exists():
        print(f'ERROR: {args.input} not found. Run buildRhizomeInput.py first.',
              file=sys.stderr)
        return 1

    raw_trace, elapsed = run_polyphy(args.input, CALIBRATION_PARAMS)
    fit = load_fit_sidecar(raw_trace)
    cube = squeeze_and_save(raw_trace, args.output)

    write_sidecar(
        args.output, params=CALIBRATION_PARAMS, input_csv=args.input,
        dims=cube.shape,
        origin_mpc=fit['domain_min'],
        voxel_size_mpc=fit['voxel_size'],
        frame=args.frame,
        elapsed_s=elapsed,
        polyphy_commit=polyphy_commit(),
    )
    print(f'Saved reproduced cube to {args.output} (shape={cube.shape})')
    print(f'Sidecar at {args.output.with_suffix(".json")}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
