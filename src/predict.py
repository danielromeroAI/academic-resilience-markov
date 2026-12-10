"""Phase 3: prediction of resilience, without leakage, under one validation protocol.

Two prediction moments:
  * pre-course: among at-risk enrolments, resilient (official pass) vs not, from
    variables known when the semester starts;
  * checkpoint 2: among enrolments failing at checkpoint 2, official pass vs not,
    adding the cumulative grade at checkpoint 2.

Protocol for every model: outer 5-fold cross-validation grouped by student and
stratified by outcome, repeated 5 times with fixed seeds; hyper-parameters tuned in
an inner 3-fold grouped cross-validation on the training folds only.
VECES_DADAS_ADD1 is never used (window total that includes later attempts).
"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, accuracy_score, precision_score,
                             recall_score, f1_score, brier_score_loss)
from sklearn.calibration import calibration_curve
from . import config

N_OUTER, N_REPEATS, N_INNER = 5, 5, 3
NUM = ["gpa", "prior_attempts"]
CAT = ["standing", "funding", "student_type"]


def features(c: pd.DataFrame) -> pd.DataFrame:
    """Pre-course features, each known at the start of the semester."""
    f = pd.DataFrame(index=c.index)
    f["gpa"] = c["PGA_INICIAL"]
    # prior attempts counted from the student's earlier records, capped at 2. REPITENTE_ADD1 is not used:
    # on a first enrolment it marks students who enrolled again later, so it would leak the outcome
    # (evidence.repeat_flag). Attempts before 2018 are not observed (left censoring).
    f["prior_attempts"] = c["prior_attempts_observed"].clip(upper=2)
    f["standing"] = c["ESTADO_ACADEMICO"].map(lambda v: "Normal" if v == "Normal" else
                                              "Distinguished" if v == "Estudiante Distinguido" else "Probation")
    f["funding"] = c["FINANCIAMIENTO_SEMESTRE"].map({"Ser Pilo Paga": "SerPiloPaga", "ICETEX": "ICETEX",
                                                     "Beca Empresarial/Institucional": "Scholarship",
                                                     "GEN E": "Scholarship"}).fillna("Other")
    f["student_type"] = np.where(c["DESC_TIPO_ESTUDIANTE"] == "Estudiante regular", "Regular", "Other")
    return f


def _prep(num, cat):
    return ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", drop=None), cat)])


def _models(seed):
    import xgboost as xgb
    return {
        "Logistic regression": (LogisticRegression(max_iter=5000), {"clf__C": [0.01, 0.1, 1.0, 10.0]}),
        "Neural network (MLP)": (MLPClassifier(max_iter=3000, random_state=seed),
                                 {"clf__hidden_layer_sizes": [(8,), (16,)], "clf__alpha": [0.01, 0.1, 1.0]}),
        "Random forest": (RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
                          {"clf__max_depth": [3, 5], "clf__min_samples_leaf": [5, 15]}),
        "XGBoost": (xgb.XGBClassifier(n_estimators=200, subsample=0.8, random_state=seed, n_jobs=1,
                                      eval_metric="logloss", tree_method="exact"),
                    {"clf__max_depth": [2, 3], "clf__learning_rate": [0.03, 0.1]}),
        "Naive Bayes (Gaussian)": (GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-3, 1e-2, 1e-1, 1.0]}),
    }


def _metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    return {"auc": roc_auc_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, yhat),
            "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "f1": f1_score(y, yhat, zero_division=0),
            "brier": brier_score_loss(y, p)}


def _fold(X, y, groups, estimator, grid, num, cat, r, k, tr, te, seed0):
    from sklearn.base import clone
    pipe = Pipeline([("prep", _prep(num, cat)), ("clf", clone(estimator))])
    if grid:
        inner = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=seed0 + 100 + r)
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner, n_jobs=1, refit=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gs.fit(X.iloc[tr], y[tr], groups=groups[tr])
        model = gs.best_estimator_
    else:
        model = pipe.fit(X.iloc[tr], y[tr])
    # rounded so that enrolments with identical features get exactly the same probability on every
    # platform; otherwise floating-point noise breaks those ties differently and moves the AUC in the
    # fifth decimal between computers
    p = np.round(model.predict_proba(X.iloc[te])[:, 1], 10)
    return r, k, te, p


def _cv(X, y, groups, estimator, grid, num, cat, seed0=config.SEED):
    """Repeated grouped CV with inner tuning. Folds run in parallel (config.N_JOBS); each fold has
    fixed seeds, so the results do not depend on the number of workers. Returns per-fold metrics
    and the out-of-fold predictions of the first repeat (for calibration)."""
    from joblib import Parallel, delayed
    tasks = []
    for r in range(N_REPEATS):
        outer = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=seed0 + r)
        for k, (tr, te) in enumerate(outer.split(X, y, groups)):
            tasks.append((r, k, tr, te))
    out = Parallel(n_jobs=config.N_JOBS)(delayed(_fold)(X, y, groups, estimator, grid, num, cat, r, k, tr, te, seed0)
                                         for r, k, tr, te in tasks)
    rows, oof = [], np.full(len(y), np.nan)
    for r, k, te, p in sorted(out, key=lambda t: (t[0], t[1])):
        rows.append({"repeat": r, "fold": k, **_metrics(y[te], p)})
        if r == 0:
            oof[te] = p
    return pd.DataFrame(rows), oof


def _summary(df):
    return {m: [float(df[m].mean()), float(df[m].std(ddof=1))] for m in
            ("auc", "balanced_accuracy", "accuracy", "precision", "recall", "f1", "brier")}


def _calibration(y, p, n_bins=5):
    frac, mean = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    return {"predicted": [float(v) for v in mean], "observed": [float(v) for v in frac]}


def precourse(c: pd.DataFrame) -> dict:
    ar = c[c["atrisk"]].reset_index(drop=True)
    X = features(ar)
    y = (ar["outcome"] == "Pass").astype(int).to_numpy()
    g = ar["sid"].to_numpy()
    out = {"n": int(len(ar)), "events": int(y.sum()), "majority_share": float(max(y.mean(), 1 - y.mean())),
           "features": NUM + CAT, "protocol": {"outer_folds": N_OUTER, "repeats": N_REPEATS, "inner_folds": N_INNER},
           "models": {}, "calibration": {}}
    for name, (est, grid) in _models(config.SEED).items():
        df, oof = _cv(X, y, g, est, grid, NUM, CAT)
        out["models"][name] = _summary(df)
        out["calibration"][name] = _calibration(y, oof)
    df, _ = _cv(X[["gpa"]], y, g, LogisticRegression(max_iter=5000), {}, ["gpa"], [])
    out["baseline_gpa_only"] = _summary(df)
    # majority-class baseline: always predict the more frequent outcome (AUC 0.5)
    out["baseline_majority"] = {"accuracy": out["majority_share"], "auc": 0.5,
                                "brier": float(np.mean((y - y.mean()) ** 2))}
    out["odds_ratios"] = precourse_odds_ratios(ar, X, y)
    return out


def precourse_odds_ratios(ar, X, y) -> dict:
    """Logistic regression on all at-risk enrolments; odds ratios with standard errors clustered by student.
    GPA per standard deviation of the full cohort. Sparse categories are merged to avoid separation:
    Distinguished standing (all at-risk Distinguished enrolments passed) with Normal, and the
    scholarship funding category with Other."""
    from .models import _tidy
    d = X.copy()
    d["y"] = y
    d["gpa_z"] = (d["gpa"] - config_gpa_mean) / config_gpa_sd
    d["repeat"] = (d["prior_attempts"] > 0).astype(int)
    d["probation"] = (d["standing"] == "Probation").astype(int)
    d["spp"] = (d["funding"] == "SerPiloPaga").astype(int)
    d["icetex"] = (d["funding"] == "ICETEX").astype(int)
    d["other_type"] = (d["student_type"] == "Other").astype(int)
    formula = "y ~ gpa_z + probation + spp + icetex + repeat + other_type"
    m = smf.glm(formula, data=d, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": ar["sid"]})
    out = {k: v for k, v in _tidy(m, exp=True).items() if k != "Intercept"}
    # earlier attempts cannot be seen for the first year of the records: refit without the 2018 semesters
    late = (ar["PERIODO"] >= 201910).to_numpy()
    m2 = smf.glm(formula, data=d[late], family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": ar.loc[late, "sid"]})
    out["repeat_excluding_2018"] = _tidy(m2, exp=True, keep=["repeat"])["repeat"]
    out["n_excluding_2018"] = int(late.sum())
    out["n_repeat"] = int(d["repeat"].sum())
    out["resilience_by_repeat"] = {str(k): float(v) for k, v in d.groupby("repeat")["y"].mean().items()}
    out["n_distinguished"] = int((d["standing"] == "Distinguished").sum())
    out["n_distinguished_passed"] = int(((d["standing"] == "Distinguished") & (d["y"] == 1)).sum())
    return out


config_gpa_mean = config_gpa_sd = None


def checkpoint2(c: pd.DataFrame) -> dict:
    """Second prediction moment: enrolments failing at checkpoint 2; does the cumulative grade
    at checkpoint 2 add to the pre-course variables?"""
    f2 = c[c["S2"] == "F2"].reset_index(drop=True)
    X = features(f2)
    X["gap"] = f2["C2"] - 3.0
    X["early_fail"] = (f2["S1"] == "F1").astype(int)
    y = (f2["outcome"] == "Pass").astype(int).to_numpy()
    g = f2["sid"].to_numpy()
    lr, grid = LogisticRegression(max_iter=5000), {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    res = {"n": int(len(f2)), "events": int(y.sum())}
    for name, num, cat in [("precourse_only", NUM, CAT), ("gpa_only", ["gpa"], []),
                           ("grade_only", ["gap"], []),
                           ("precourse_plus_grade", NUM + ["gap", "early_fail"], CAT)]:
        df, oof = _cv(X[num + cat], y, g, lr, grid if cat else {}, num, cat)
        res[name] = _summary(df)
        if name == "precourse_plus_grade":
            res["calibration"] = _calibration(y, oof)
    return res


def staged(c: pd.DataFrame) -> dict:
    """Early warning for the whole class: who will not pass (fail or withdraw), predicted with what is
    known at each moment. Pre-course: all enrolments. After evaluations 1 and 2: enrolments still in the
    course at that point, adding the cumulative grade. Logistic regression, same folds as above."""
    lr = LogisticRegression(max_iter=5000)      # no tuning, so that the rows of the table are comparable
    res = {}
    for name, keep, extra in [("precourse", np.ones(len(c), bool), []),
                              ("after_evaluation_1", (c["S1"] != "W").to_numpy(), ["C1"]),
                              ("after_evaluation_2", (c["S2"] != "W").to_numpy(), ["C2"])]:
        d = c[keep].reset_index(drop=True)
        X = features(d)
        for v in extra:
            X[v] = d[v]
        y = (d["outcome"] != "Pass").astype(int).to_numpy()
        g = d["sid"].to_numpy()
        df, _ = _cv(X[NUM + extra + CAT], y, g, lr, {}, NUM + extra, CAT)
        res[name] = {"n": int(len(d)), "events": int(y.sum()), **_summary(df)}
        if extra:
            df, _ = _cv(X[extra], y, g, lr, {}, extra, [])
            res[name]["grade_only"] = _summary(df)
        else:
            df, _ = _cv(X[["gpa"]], y, g, lr, {}, ["gpa"], [])
            res[name]["gpa_only"] = _summary(df)
    return res


def run(c: pd.DataFrame) -> dict:
    global config_gpa_mean, config_gpa_sd
    config_gpa_mean, config_gpa_sd = c["PGA_INICIAL"].mean(), c["PGA_INICIAL"].std()
    return {"precourse": precourse(c), "checkpoint2": checkpoint2(c), "staged": staged(c)}
