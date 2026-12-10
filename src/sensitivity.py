"""Phase 4: sensitivity of the main results to the analysis decisions.

Each variant reruns the same quantities as the main analysis (markov.quantities) on a
changed cohort, so the variants differ only in the decision named.
"""
import numpy as np
import pandas as pd
from . import cohort, markov, models

KEYS = ["AtRisk->Pass", "Abs:F1->Pass", "Abs:F2->Pass", "Abs:F3->Pass", "T1:P1->F2", "T2:F2->W", "T2:F2->P3",
        "PathImplied:total", "PathObserved:total"]


def _summ(c: pd.DataFrame) -> dict:
    q = markov.quantities(markov._arrays(c))
    out = {"n": int(len(c)), "n_atrisk": int(c["atrisk"].sum()),
           "n_F1": int((c["S1"] == "F1").sum()), "n_F2": int((c["S2"] == "F2").sum()),
           "n_F3": int((c["S3"] == "F3").sum()), **{k: q[k] for k in KEYS}}
    out["largest_failing_state"] = max(("F1", "F2", "F3"), key=lambda s: out[f"n_{s}"])
    o = markov.order_test(c, 1)
    out["order_test_step1"] = [o[0], o[1], o[2]]
    return out


def run(raw: pd.DataFrame, c: pd.DataFrame) -> dict:
    res = {"main": _summ(c)}
    res["first_enrolment"] = _summ(c.sort_values("PERIODO").groupby("sid").head(1))
    res["threshold_3.00"] = _summ(cohort.build_cohort(raw, threshold=3.0))
    res["pre_pandemic"] = _summ(c[c["era"] == "2018-2019"])
    res["remote_hybrid"] = _summ(c[c["era"] == "2020-2021"])
    res["exclude_no_assessed_work"] = _summ(c[c["last_assessed"] > 0])
    # section effects: checkpoint-2 recovery model with section-level instead of student-level clustering
    gee = models.recovery_section_gee(c)["odds_ratios"]
    stu = models.recovery_at_checkpoint2(c)["odds_ratios"]
    res["section_effects"] = {"gpa_z": {"student_cluster": stu["gpa_z"], "section_gee": gee["gpa_z"]},
                              "gap_tenths": {"student_cluster": stu["gap_tenths"], "section_gee": gee["gap_tenths"]}}
    return res
