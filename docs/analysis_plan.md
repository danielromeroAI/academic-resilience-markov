# Analysis plan: definitions

Each definition is implemented once, in `src/cohort.py` and `src/config.py`, and tested in `tests/test_definitions.py`.

| # | Decision | Rule | Point to confirm with the institution |
| --- | --- | --- | --- |
| D1 | Unit of analysis | Enrolment (1,005 enrolments, 834 students); uncertainty by cluster bootstrap over students. Sensitivity: first enrolment per student (834) | none |
| D2 | Course outcome | Official status: APROBADA = Pass, PERDIDA = Fail, RETIRADA = Withdrawn | none |
| D3 | Pass threshold for cumulative states | Cumulative grade of 2.95 or more on the 0-5 scale, because grades are reported to one decimal (all 784 official passes meet it) | Confirm the rounding rule (half-up to one decimal) |
| D4 | Checkpoints | After P1, P2 and P3 (25%, 50% and 80% of the grade); the final state is the official outcome | none |
| D5 | Withdrawal timing | Withdrawn from the first checkpoint after the last assessment with a non-zero score, for RETIRADA students only. Zero scores without RETIRADA are graded as zeros | Confirm the withdrawal deadline in the academic calendar |
| D6 | At risk and resilient | At risk = failing at one or more of checkpoints 1-3. Resilient = at risk and official Pass | none |
| D7 | Prior attempts | Number of the student's earlier enrolments in the data (left-censored before 2018-1). VECES_DADAS_ADD1 and REPITENTE_ADD1 are both excluded: they describe the whole data window, so on a first enrolment they mark students who enrolled again later (leak the outcome) | Can attempts before 2018 be retrieved? How is REPITENTE_ADD1 assigned to rows? |
| D11 | Depth of the deficit (revision of 12 November 2026) | Failing states and the lowest failing cumulative grade in three bands of the grade rounded to one decimal: 2.5-2.9, 2.0-2.4, below 2.0 (cuts at 2.45 and 1.95 on the unrounded grade, as 2.95 for the pass mark). Sensitivity: two bands; cuts at 2.00 and 2.50 | none |
| D8 | GPA and standing | PGA_INICIAL and ESTADO_ACADEMICO as recorded | Are both measured at the start of the semester? |
| D9 | Period | 2018-2019 vs 2020-2021 (from 2020-1, remote or hybrid teaching) | Delivery mode per semester |
| D10 | Downstream course | First Quality Control enrolment after the first passing Data Analysis enrolment | Confirm that Data Analysis is a prerequisite |

## Alternative version: recovery under risk (16 November 2026)

An alternative analysis uses a different definition of adversity; the definitions above stay as they are for the main analysis. Implemented in `src/risk.py` and tested in `tests/test_definitions.py`.

| # | Decision | Rule |
| --- | --- | --- |
| R1 | Risk | Probability of passing at evaluations 1 to 3, from a logistic regression on the cumulative grade and the GPA at enrolment, fitted with the enrolments still in the course. Predicted out of fold (5 folds grouped by student, stratified, repeated 5 times, averaged) |
| R2 | High risk (adversity) | Probability of passing below 0.5 at some evaluation. Sensitivity: 0.4 and 0.6 |
| R3 | Severity | Probability at the first evaluation below 0.5: 0.2 to 0.5, or below 0.2 |
| R4 | Resilient | Reached high risk and official Pass |
| R5 | Risk states of the chain | Low (0.8 or more), Moderate (0.5 to 0.8), High (0.2 to 0.5), Severe (below 0.2). Sensitivity: cuts at 0.25, 0.5, 0.75; three states; two states |
| R6 | Expected recoveries | Sum of the probabilities of passing at the entry into high risk; ratio = observed / expected, by semester and class section |

## Evidence in the data snapshot (Phase 1)

Computed by `src/evidence.py` and stored under `evidence` in `outputs/results.json`. These checks support the draft rules but do not replace confirmation by the registrar.

| # | Check | Result | Bearing on the rule |
| --- | --- | --- | --- |
| D3 | Official status vs final grade rounded half-up to one decimal, compared with 3.0 | 868 of 868 graded enrolments agree; 46 official passes have an unrounded grade from 2.95 to 2.99; lowest pass 2.95, highest fail 2.93 | Supports 2.95 as the threshold for cumulative states |
| D5 | Last assessment with a non-zero score among the 137 official withdrawals | None 20, after P1 19, after P2 91, after P3 1, after the final 6 | Most withdrawals fall between the second and third evaluations; the 7 with later scores keep their graded states until the outcome |
| D8 | PGA_INICIAL of a repeat enrolment vs PGA at the end of the previous enrolment | Equal in 153 of 171 pairs; PGA_INICIAL equals the same-row PGA in only 7.9% of rows | Supports PGA_INICIAL as the GPA at the start of the semester; the 18 mismatches may reflect intervening semesters outside the course |
| D7 | Registrar's repeat flag and attempt count against the records | The attempt count equals the number of rows in the data for 834 of 834 students, and the flag is set on all rows but one for every student. For 17 students the unflagged row is not the first one, so 17 first enrolments carry the flag; all 17 ended in fail or withdrawal | Neither variable can show attempts before 2018. Repeat status is taken from the records only |
| D11 | Order tests by definition of the failing states (supplementary Table S6) | One failing state: first order rejected between evaluations 1 and 3. Three bands: not rejected (permutation p = .49); some dependence remains at the last step (permutation p = .04) | Supports grading the failing state by depth |
| D1 | First-enrolment sensitivity (834 enrolments) | Resilience 50.0% vs 50.6% for all enrolments; PG1 to FG2 15.6% vs 16.6% | Enrolment-level results are not driven by repeat attempts |
