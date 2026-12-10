# Reproducibility procedure

## Reference run

The reference run was produced on 10 November 2026 (Linux, Python 3.13, `requirements-lock.txt`) with `python run_all.py`. Its output checksums are committed in `outputs/MANIFEST.reference.sha256` and its results in `outputs/results_reference.json` (aggregate numbers only).

## Independent re-run (Gate 3)

1. Clone the repository on a computer that has not run it before.
2. Create a fresh environment from `requirements.txt` (or `requirements-lock.txt` on Python 3.13).
3. Copy the snapshot into `data/raw/`; `python run_all.py --stage check` must pass.
4. Run `python -m pytest -q` (all tests pass) and `python run_all.py`.
5. Run `python compare_run.py`. It passes when the derived data, tables and number macros have identical checksums and every number in `results.json` matches the reference within 1e-9.

Verified on 10 November 2026: a clean clone with a fresh environment (Linux, Python 3.13) gave identical checksums for every output, and the copy on the author's computer (Linux VM, Python 3.10) gave identical data, tables and macros, with `results.json` values equal to the reference within 2e-13 (floating-point noise) and PNG figures differing only in font rendering.

If the check fails:

- `results.json` differs: compare values; a difference beyond floating-point noise is a bug.
- Only PNG figures differ: check the matplotlib and freetype versions; values in `results.json` decide.
- Different library versions can change the last digits of floating-point output. Record the versions and compare `results.json` numerically (tolerance 1e-9).

## What is not committed

- `data/raw/` (confidential snapshot)
- generated files, except the reference manifest and reference results
