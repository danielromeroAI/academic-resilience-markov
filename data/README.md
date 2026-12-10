# Data snapshot

| Item | Value |
| --- | --- |
| File | `Datos definitivos 2018-2021.xlsx` |
| SHA-256 | `445668b21f08900476eaa21e4d38bd02d74fc3658be0cb8e6507322f7e110e1d` |
| Size | 778,822 bytes |
| Frozen on | 10 November 2026 |
| Confidentiality | Anonymised institutional records; not distributed with this repository |

The records are confidential and cannot be shared. Without the snapshot the analysis cannot be re-run, but the Markov chain results can be reproduced from `outputs/aggregate_transition_counts.csv`, and every reported number can be checked against `outputs/results_reference.json`.

Sheets used:

| Sheet | Rows | Content |
| --- | --- | --- |
| `Analisis` | 1,005 | Data Analysis course, one row per enrolment (834 students, 2018-1 to 2021-3) |
| `Control` | 915 | Integrated Quality Control and Management course, one row per enrolment |
| `Variables sociodemograficas` | 1,075 | Gender, age at entry, origin, socioeconomic stratum, by student |

Key columns (sheet `Analisis`):

| Column | Meaning | Notes |
| --- | --- | --- |
| `CONSECUTIVO_CREE` | Anonymised student code | Links enrolments across courses |
| `PERIODO` | Semester (YYYYTT) | 10 = first semester, 30 = second |
| `P1`, `P2`, `P3`, `FINAL` | Assessment scores, 0-5 | Weights 25, 25, 30, 20 (constant) |
| `ESTADO_ASIGNATURA` | Official course status | APROBADA, PERDIDA, RETIRADA |
| `NOTA_RELATIVA` | Official final grade | Rounded to one decimal |
| `PGA_INICIAL` | Cumulative GPA | Measured at the start of the semester |
| `ESTADO_ACADEMICO` | Academic standing | Nine categories |
| `VECES_DADAS_ADD1` | Total attempts in the window | Same value on every row of a student: do not use as a predictor (leaks the outcome) |
| `REPITENTE_ADD1` | Repeat flag | Not used; repeat attempts are derived from the records |

Rule: the snapshot is never edited. A new extract requires a new checksum and an entry in this file.
