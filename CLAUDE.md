# Rhizome calibration — Claude onboarding

This is a working branch (`rhizome-sdss-calibration`) of the `rulkens/PolyPhy` fork. It exists to execute the **SDSS reproduction calibration** for the skymap project's "rhizome" cosmic-web density field. The smoke-test branch (`verification-spike`) that landed `verification/` proved PolyPhy runs headlessly on Apple silicon Metal; this branch builds on that proof.

## Where to start

Read these, in this order:

1. **`rhizome/docs/plan-sdss-calibration.md`** — the 9-task implementation plan. This is what you execute.
2. **`rhizome/docs/spec-rhizome-cosmic-web-volume.md`** — the design spec the plan implements. Treat as authoritative for architecture decisions.
3. **`verification/README.md`** — the PolyPhy smoke-test handoff. Authoritative for the working invocation, the pinned environment, and gotchas (`cd src/polyphy`, `/tmp/flag` forces CPU, output is 4D `(X,Y,Z,1)` float32 with a deposit companion file, etc.).

## What this branch is and is not

**In scope:**
- Execute the calibration plan task-by-task.
- All work happens in `rhizome/` (sibling to `verification/`); reuse `verification/.venv/` (pinned Python 3.10.20 + Taichi 1.6.0 + NumPy 1.22.0 + matplotlib, verified working on Metal).
- Run PolyPhy on skymap's SDSS catalog inside Wilde et al. 2023's 44–476 Mpc comoving shell. Compare the resulting `.npy` cube against the published `mcpm_sdss_d2.npy`. Tune `RhizomeParams` until the Pearson correlation crosses the acceptance bar. Freeze parameters in `runRhizomePolyphy.py`. Write `rhizome/CALIBRATION.md` documenting the sweep.
- Commits land on this branch. PRs target this fork's `main` (NOT upstream `PolyPhyHub/PolyPhy`).

**Out of scope:**
- Modifying anything in the skymap repo at `~/Development/js/skymap`. Skymap stays untouched during calibration. The skymap repo's role is read-only: the fork curls its published `.bin` and `.npy` files from R2 (`https://skymap-data.rulkens.com/...`).
- Modifying PolyPhy's **MCPM algorithm** — the propagation/deposit/trace math in the kernels and the default simulation dynamics. Tool and UI improvements under `src/polyphy/` are fine (GUI controls, CLI flags, export/reset plumbing, path fixes, new *opt-in* modes that leave default behavior untouched); document non-trivial ones in `rhizome/CALIBRATION.md`. If you find an algorithm-level bug worth fixing, log it and check with the user before touching the math. Upstream scaffolding (`tests/`, `docs/`, CI configs) stays untouched unless asked.
- Running PolyPhy on 2MRS+GLADE (the rhizome shells themselves). That's a later plan that uses the parameters this calibration locks in.
- Uploading `.npy` cubes to R2. The calibration cube stays local. R2 uploads happen with the production cubes in a later plan.

## Collaboration conventions (inlined from skymap's user memory)

The skymap project has accumulated collaboration constraints over many sessions. Honour them here too — they apply across projects, not just to skymap.

- **Naming: rhizome, never slime.** The full-sky MCPM density field is called "rhizome" everywhere except user-facing UI strings. "Slime" is the upstream algorithm nickname (Cosmic Slime VAC, slime-mould-inspired MCPM); "rhizome" is this project's own name. It's fine to *reference* MCPM as the underlying algorithm in comments and docs.

- **Commit identity:** use the user's git config (`git config user.name` / `user.email`). Never pass `--author=Claude...`. Co-author attribution belongs in the commit message body as a `Co-Authored-By:` trailer.

- **Commit messages:** pass via HEREDOC. Example:
  ```bash
  git commit -m "$(cat <<'EOF'
  feat(rhizome): add skymapBinDecoder for v4 PointCloud reader
  EOF
  )"
  ```

- **Branch + PR, never direct-push to default branch.** Every change ships on a feature branch via `gh pr create`. This branch (`rhizome-sdss-calibration`) is the long-lived working branch; smaller scoped sub-branches off it are fine if you want per-task PRs against this branch, but the simpler pattern is to commit directly to this branch and open one PR at the end against the fork's `main`. Do not push to `upstream/main` (the canonical PolyPhy repo) — that's not ours.

- **No `sed`/`awk`/`grep` via Bash.** The user has these default-denied for safety when working AFK. Use the `Read` tool, the `Grep` tool, and `find` instead. If you genuinely need a streaming transformation, ask first.

- **No planted traps.** Don't introduce deliberate errors into plans, specs, or code to "force the implementer to pay attention". Artefacts must be straightforwardly correct.

- **Verify external data before spec'ing.** If a paper or README promises a URL/dtype/dimension, confirm it with a real fetch before designing around it. Both lie.

- **Pause before implementing.** When a task has more than one viable approach, present the simpler one as a candidate before going straight to the bigger change. Consider CPU-side vs. shader-side, reuse existing types, the smallest diff that solves the problem.

- **Prefer immutability.** Readonly types, pure functions, copy-on-write. Isolate mutable state to a thin shell. Perf-critical hot paths get a carve-out.

- **Didactic comments.** This project (and skymap) uses learning-oriented comments. Explain *why* and *what the alternative was*, not just *what*. Match the existing style in `rhizome/` once it grows.

## How to execute the plan

Use `superpowers:subagent-driven-development` — fresh subagent per task with reviews between. The plan is structured for it: each task is bite-sized, TDD-shaped where applicable, with explicit STOP-and-check-with-user gates between iteration rounds in Task 8.

Per-task pattern:
1. Read the task in `rhizome/docs/plan-sdss-calibration.md`.
2. Dispatch a fresh subagent with that task as its self-contained brief.
3. Review the subagent's commit before moving to the next task.
4. At STOP gates: report to the user, wait for direction.

## Reference URLs (for input prep + calibration)

- SDSS catalog: `https://skymap-data.rulkens.com/data/sdss-large.bin`
- Published MCPM SDSS cube (reference): `https://skymap-data.rulkens.com/data/raw/mcpm/mcpm_sdss_d2.npy`
- skymap's v4 PointCloud format spec: see `rhizome/docs/spec-rhizome-cosmic-web-volume.md` (the format is fully documented in the spec) — there's no need to reach into the skymap repo

## Acceptance for the whole branch

When `rhizome/CALIBRATION.md` shows Pearson ≥ 0.6 on at least two of three axis projections (or whatever bar gets set after iter 0 inspection), with the final iteration's parameters frozen as constants in `RhizomeParams` and reproducible from a clean checkout, this branch is ready for the user to PR against the fork's `main`.
