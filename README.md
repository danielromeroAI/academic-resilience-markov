# Performance-based academic resilience: analysis code

Code for the study "Performance-based academic resilience: a Markov chain framework for grade trajectory analysis in higher education". It rebuilds every number, table and figure reported in the paper from one frozen data snapshot, with one command.

## What is here

| Path | Content |
| --- | --- |
| `src/` | Cohort and state definitions, Markov chain, order and homogeneity tests, depth of the deficit, prediction, clustering, sensitivity analyses, figures, tables and number macros |
| `tests/` | Tests of the definitions and of the data snapshot (pytest) |
| `run_all.py` | One command for the whole build |
| `compare_run.py` | Compares a run with the reference run |
| `docs/` | Analysis plan (definitions) and reproducibility procedure |
| `outputs/aggregate_transition_counts.csv` | De-identified transition counts by evaluation and period |
| `outputs/results_reference.json` | Aggregate results of the reference run |
| `outputs/MANIFEST.reference.sha256` | Checksums of the outputs of the reference run |

## Data

The student records are confidential institutional data and are not part of this repository; they cannot be shared. `data/README.md` describes the snapshot and gives its SHA-256 checksum. The Markov chain results can be reproduced from the aggregate transition counts, and all reported numbers can be checked against the reference results.

## Running the analysis (requires the data snapshot)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # requirements-lock.txt pins every dependency (Python 3.13)

# copy "Datos definitivos 2018-2021.xlsx" to data/raw/
python -m pytest -q
python run_all.py                  # check, analysis, models, figures, tables, numbers, manifest
python compare_run.py              # must report REPRODUCED
```

`python run_all.py --quick` uses 100 bootstrap replicates for a fast smoke test; its outputs must not be reported. The stages that check and build the manuscript are skipped here because the manuscript sources are not part of the public repository.

## Reproducibility

The reference run (Linux, Python 3.13) was reproduced on a second computer (Python 3.10) with identical derived data, tables and number macros, and with results equal within 1e-9. See `docs/reproducibility.md`.

## Use of generative AI

A generative AI tool (Claude, Anthropic) assisted with writing and checking this code. The authors reviewed and verified all code and results.

## Citation

Romero-Rodriguez, D., Jubiz-Diaz, M., Ardila-Rueda, W., & Llinas, B. Performance-based academic resilience: a Markov chain framework for grade trajectory analysis in higher education. Manuscript submitted for publication.

## License

MIT (see `LICENSE`).
