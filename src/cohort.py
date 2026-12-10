"""Cohort, cumulative grades, checkpoint states and outcomes.

These are the definitions in docs/analysis_plan.md.
They are implemented once here and imported by every analysis.
"""
import numpy as np
import pandas as pd
from . import config

STATES_BY_STEP = {1: ["P1", "F1", "W"], 2: ["P2", "F2", "W"], 3: ["P3", "F3", "W"],
                  4: ["Pass", "Fail", "Withdrawn"]}


def cumulative_grades(df: pd.DataFrame) -> pd.DataFrame:
    """Weighted cumulative grade after each assessment, on the 0-5 scale."""
    w = config.WEIGHTS
    out = pd.DataFrame(index=df.index)
    num = 0.0
    den = 0.0
    for k, (col, wk) in enumerate(zip(config.SCORE_COLUMNS, w), start=1):
        num = num + df[col] * wk
        den = den + wk
        out[f"C{k}" if k < 4 else "CF"] = num / den
    return out


def last_assessed(df: pd.DataFrame) -> pd.Series:
    """Index (1-4) of the last assessment with a non-zero score; 0 if none."""
    scores = df[list(config.SCORE_COLUMNS)].to_numpy()
    nonzero = scores > 0
    idx = np.where(nonzero.any(axis=1), 4 - np.argmax(nonzero[:, ::-1], axis=1), 0)
    return pd.Series(idx, index=df.index)


def official_outcome(df: pd.DataFrame) -> pd.Series:
    out = df["ESTADO_ASIGNATURA"].map(config.OFFICIAL_OUTCOME)
    if out.isna().any():
        raise ValueError(f"Unknown course status values: {df.loc[out.isna(), 'ESTADO_ASIGNATURA'].unique()}")
    return out


def checkpoint_states(df: pd.DataFrame, threshold: float = config.PASS_THRESHOLD) -> pd.DataFrame:
    """States S1-S3 (passing, failing, withdrawn) and S4 (official outcome).

    A student enters W at the first checkpoint after which they formally withdrew
    (official status RETIRADA) and recorded no further assessed work.
    Zero scores without a formal withdrawal are graded as zeros (failing), not withdrawal.
    """
    cum = cumulative_grades(df)
    outcome = official_outcome(df)
    last = last_assessed(df)
    st = pd.DataFrame(index=df.index)
    for t in (1, 2, 3):
        graded = np.where(cum[f"C{t}"] >= threshold, f"P{t}", f"F{t}")
        withdrawn_before = (outcome == "Withdrawn") & (last < t)
        st[f"S{t}"] = np.where(withdrawn_before, "W", graded)
    st["S4"] = outcome
    return st


def build_cohort(raw: pd.DataFrame, threshold: float = config.PASS_THRESHOLD) -> pd.DataFrame:
    """One row per enrolment with grades, states, outcome, period and flags."""
    df = raw.copy()
    weights_seen = df[["PESO_P1", "PESO_P2", "PESO_P3", "PESO_FINAL"]].drop_duplicates()
    if len(weights_seen) != 1 or tuple(weights_seen.iloc[0]) != config.WEIGHTS:
        raise ValueError(f"Assessment weights differ from config.WEIGHTS: {weights_seen.to_dict('records')}")
    df = pd.concat([df, cumulative_grades(df), checkpoint_states(df, threshold)], axis=1)
    df["outcome"] = df["S4"]
    df["last_assessed"] = last_assessed(df)
    df["atrisk"] = df[["S1", "S2", "S3"]].apply(lambda r: any(s.startswith("F") for s in r), axis=1)
    df["era"] = np.where(df["PERIODO"] < config.REMOTE_FROM_PERIOD, "2018-2019", "2020-2021")
    # prior attempts counted from earlier records only (left-censored before 2018)
    df = df.sort_values(["sid", "PERIODO"]).copy()
    df["prior_attempts_observed"] = df.groupby("sid").cumcount()
    return df.sort_index()
