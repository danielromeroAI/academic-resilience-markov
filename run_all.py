"""One command rebuilds everything from the frozen data snapshot.

    python run_all.py            # all stages: check, analysis, models, figures, tables, numbers, consistency, manifest, paper
    python run_all.py --quick    # fewer bootstrap replicates, for a fast smoke test (not for reporting)
    python run_all.py --stage analysis

Works on Windows, macOS and Linux (the Makefile is a thin wrapper around this script).
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time

from src import config, data_io

STAGES = ["check", "analysis", "models", "figures", "tables", "numbers", "consistency", "manifest", "paper"]


def stage_check():
    data_io.verify_snapshot()
    print(f"  snapshot OK ({config.DATA_SHA256[:12]}...)")


def stage_analysis(quick):
    from src import analysis
    nb = 100 if quick else config.N_BOOT
    nbp = 100 if quick else config.N_BOOT_PERIOD
    analysis.run(n_boot=nb, n_boot_period=nbp)


def stage_models():
    from src import analysis
    analysis.run_models()


def stage_figures():
    from src import figures, alt
    figures.run()
    alt.run_figures()


def stage_tables():
    from src import tables, alt
    tables.run()
    alt.run_tables()


def stage_numbers():
    from src import numbers, alt
    numbers.run()
    alt.run_numbers()


def stage_manifest():
    """Checksums of every generated output, to compare two independent runs (Gate 3)."""
    lines = []
    for folder in (config.DERIVED, config.OUTPUTS):
        for root, _, files in os.walk(folder):
            for f in sorted(files):
                p = os.path.join(root, f)
                if f.startswith(".") or "reference" in f or p == str(config.MANIFEST) or f.endswith(".pdf"):
                    continue  # PDFs embed fonts and timestamps; compare them visually
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                lines.append(f"{h}  {os.path.relpath(p, config.ROOT)}")
    config.MANIFEST.write_text("\n".join(sorted(lines, key=lambda s: s.split("  ")[1])) + "\n")
    print(f"  {len(lines)} output files hashed -> {os.path.relpath(config.MANIFEST, config.ROOT)}")


def _has_manuscript():
    return (config.MANUSCRIPT_DIR / config.MANUSCRIPT_TEX).exists()


def stage_consistency():
    if not _has_manuscript():
        print("  manuscript sources are not part of the public repository: skipping the consistency check")
        return
    from src import consistency
    consistency.run()


def stage_paper():
    if not _has_manuscript():
        print("  manuscript sources are not part of the public repository: skipping the PDF build")
        return
    if shutil.which("latexmk") is None:
        print("  latexmk not found: skipping the PDF build (install TeX Live or MiKTeX to enable it)")
        return
    env = dict(os.environ, SOURCE_DATE_EPOCH="1767225600", FORCE_SOURCE_DATE="1")
    texs = [config.MANUSCRIPT_TEX, "title_page_EJEE.tex", "supplementary_EJEE.tex"]
    # alternative version (resilience as recovery under risk), built when its source is present
    texs += [t for t in ("manuscript_EJEE_alt.tex", "supplementary_EJEE_alt.tex", "title_page_EJEE_alt.tex") if (config.MANUSCRIPT_DIR / t).exists()]
    for tex in texs:
        r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", tex],
                           cwd=config.MANUSCRIPT_DIR, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit(f"LaTeX build failed for {tex}")
    # second build for co-author review: Phase 1-5 changes in blue (\new{...}), 12 November revision in red (\rev{...})
    marked = config.MANUSCRIPT_TEX.replace(".tex", "_marked")
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"-jobname={marked}",
                        "-usepretex=\\def\\MARKED{1}", config.MANUSCRIPT_TEX],
                       cwd=config.MANUSCRIPT_DIR, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        raise SystemExit("LaTeX build failed for the marked manuscript")
    print("  manuscript PDFs built in manuscript/ (clean and marked)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    for d in (config.DERIVED, config.TABLES, config.FIGURES, config.NUMBERS):
        d.mkdir(parents=True, exist_ok=True)
    todo = [a.stage] if a.stage else STAGES
    for s in todo:
        t0 = time.time()
        print(f"[{s}]")
        fn = globals()[f"stage_{s}"]
        fn(a.quick) if s == "analysis" else fn()
        print(f"  done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
