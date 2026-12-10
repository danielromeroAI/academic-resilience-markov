"""Phase 1: evidence in the data for the draft definitions (docs/analysis_plan.md).

These checks do not replace confirmation by the registrar; they record what the
snapshot itself shows about rounding, GPA timing and withdrawal timing.
"""
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd


def _half_up(x: float) -> float:
    return float(Decimal(str(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def rounding_rule(c: pd.DataFrame) -> dict:
    """Does the official pass/fail status equal 'final grade rounded half-up to one decimal >= 3.0'?"""
    graded = c[c["outcome"] != "Withdrawn"]
    rounded = graded["CF"].apply(_half_up)
    agree = ((rounded >= 3.0) == (graded["outcome"] == "Pass"))
    passes = c[c["outcome"] == "Pass"]
    return {
        "graded_enrolments": int(len(graded)),
        "status_agrees_with_half_up_rounding": int(agree.sum()),
        "official_passes_with_unrounded_grade_2.95_to_2.99": int(((passes["CF"] >= 2.95) & (passes["CF"] < 3.0)).sum()),
        "min_unrounded_final_grade_of_a_pass": float(passes["CF"].min()),
        "max_unrounded_final_grade_of_a_fail": float(c.loc[c["outcome"] == "Fail", "CF"].max()),
    }


def gpa_timing(c: pd.DataFrame) -> dict:
    """Is PGA_INICIAL the GPA at the start of the semester? Compare with the PGA of the previous enrolment."""
    s = c.sort_values(["sid", "PERIODO"])[["sid", "PERIODO", "PGA_INICIAL", "PGA"]].copy()
    s["prev_PGA"] = s.groupby("sid")["PGA"].shift()
    pairs = s.dropna(subset=["prev_PGA"])
    equal = np.isclose(pairs["PGA_INICIAL"], pairs["prev_PGA"])
    return {"repeat_enrolment_pairs": int(len(pairs)),
            "PGA_INICIAL_equals_previous_PGA": int(equal.sum()),
            "same_row_PGA_INICIAL_equals_PGA_share": float(np.isclose(c["PGA_INICIAL"], c["PGA"]).mean())}


def withdrawal_timing(c: pd.DataFrame) -> dict:
    """Last assessment with a non-zero score among official withdrawals."""
    w = c[c["outcome"] == "Withdrawn"]["last_assessed"].value_counts().sort_index()
    names = {0: "none", 1: "after_P1", 2: "after_P2", 3: "after_P3", 4: "after_FINAL"}
    return {names[int(k)]: int(v) for k, v in w.items()}


def repeat_flag(c: pd.DataFrame) -> dict:
    """What do REPITENTE_ADD1 and VECES_DADAS_ADD1 record? If they counted attempts before the data window,
    some students would show more attempts than rows. They never do: the count equals the number of rows
    of every student and the flag is set on all but one of those rows, not always the later ones."""
    g = c.groupby("sid").agg(rows=("sid", "size"), count=("VECES_DADAS_ADD1", "max"), flagged=("REPITENTE_ADD1", "sum"))
    rep, obs = c["REPITENTE_ADD1"] == 1, c["prior_attempts_observed"] > 0
    first_flagged = c[rep & ~obs]
    return {"students": int(len(g)),
            "attempt_count_equals_rows_in_window": int((g["count"] == g["rows"]).sum()),
            "flag_set_on_rows_minus_one": int((g["flagged"] == g["rows"] - 1).sum()),
            "flag_and_records_agree": int((rep == obs).sum()),
            "first_enrolments_flagged": int(len(first_flagged)),
            "first_enrolments_flagged_passed": int((first_flagged["outcome"] == "Pass").sum()),
            "later_enrolments_not_flagged": int((~rep & obs).sum()),
            "students_with_misplaced_flag": int(first_flagged["sid"].nunique())}


def run(c: pd.DataFrame) -> dict:
    return {"rounding": rounding_rule(c), "gpa_timing": gpa_timing(c), "withdrawal_last_assessed": withdrawal_timing(c),
            "repeat_flag": repeat_flag(c)}
