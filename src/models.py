"""Regression models: recovery among students failing at checkpoint 2, and downstream performance."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score


def _tidy(res, exp=False, keep=None):
    ci = res.conf_int()
    f = np.exp if exp else (lambda x: x)
    return {k: [float(f(res.params[k])), float(f(ci.loc[k, 0])), float(f(ci.loc[k, 1])), float(res.pvalues[k])]
            for k in res.params.index if keep is None or any(s in k for s in keep)}


def _repeat(d: pd.DataFrame) -> pd.Series:
    """Repeat enrolment: the student has an earlier enrolment in the records.
    REPITENTE_ADD1 is not used: it is set on n - 1 of each student's n rows, not always the later ones
    (evidence.repeat_flag), so on a first enrolment it only says that the student enrolled again."""
    return (d["prior_attempts_observed"] > 0).astype(int)


def recovery_at_checkpoint2(c: pd.DataFrame) -> dict:
    gm, gs = c["PGA_INICIAL"].mean(), c["PGA_INICIAL"].std()
    f2 = c[c["S2"] == "F2"].copy()
    f2["passed"] = (f2["outcome"] == "Pass").astype(int)
    f2["gpa_z"] = (f2["PGA_INICIAL"] - gm) / gs
    f2["gap_tenths"] = (f2["C2"] - 3.0) * 10
    f2["early_fail"] = (f2["S1"] == "F1").astype(int)
    f2["remote"] = (f2["era"] == "2020-2021").astype(int)
    f2["repeat"] = _repeat(f2)
    cl = {"groups": f2["sid"]}
    full = smf.glm("passed ~ gpa_z + gap_tenths + early_fail + repeat + remote", data=f2,
                   family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds=cl)
    hist = smf.glm("passed ~ early_fail", data=f2, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds=cl)
    gpa = smf.glm("passed ~ gpa_z", data=f2, family=sm.families.Binomial()).fit()
    bands = pd.cut(f2["C2"], [-0.01, 1.995, 2.495, 2.95], labels=["<2.0", "2.0-2.4", "2.5-2.9"])
    tab = pd.crosstab(bands, f2["outcome"], normalize="index")
    return {
        "n": int(len(f2)), "events": int(f2["passed"].sum()),
        "odds_ratios": _tidy(full, exp=True),
        "auc": float(roc_auc_score(f2["passed"], full.predict(f2))),
        "auc_gpa_only": float(roc_auc_score(f2["passed"], gpa.predict(f2))),
        "or_early_fail_alone": _tidy(hist, exp=True, keep=["early_fail"])["early_fail"],
        "mean_C2_by_S1": f2.groupby("S1")["C2"].mean().round(4).to_dict(),
        "deficit_bands": {str(b): {"n": int((bands == b).sum()), **{o: float(tab.loc[b, o]) for o in tab.columns}}
                          for b in tab.index},
    }


def downstream(c: pd.DataFrame, q: pd.DataFrame) -> dict:
    """Students' first passing Data Analysis enrolment linked to their next Quality Control enrolment."""
    gm, gs = c["PGA_INICIAL"].mean(), c["PGA_INICIAL"].std()
    ap = c[c["outcome"] == "Pass"].sort_values("PERIODO").groupby("sid").first().reset_index()
    ap["traj"] = np.where(~ap["atrisk"], "Never at risk",
                          np.where(ap["S3"] == "P3", "Recovered before final exam", "Recovered at final exam"))
    m = q.merge(ap[["sid", "PERIODO", "traj", "PGA_INICIAL"]].rename(columns={"PERIODO": "P_add", "PGA_INICIAL": "gpa_add"}), on="sid")
    m = m[m["PERIODO"] > m["P_add"]].sort_values("PERIODO").groupby("sid").first().reset_index()
    m["qpass"] = (m["ESTADO_ASIGNATURA"] == "APROBADA").astype(int)
    m["gpa_z"] = (m["gpa_add"] - gm) / gs
    m["qera"] = np.where(m["PERIODO"] < 202010, "pre", "remote")
    m["qper"] = m["PERIODO"].astype(str)
    order = ["Never at risk", "Recovered before final exam", "Recovered at final exam"]
    m["traj"] = pd.Categorical(m["traj"], categories=order)
    ols = smf.ols("NOTA_RELATIVA ~ C(traj) + gpa_z + C(qper)", data=m).fit(cov_type="HC3")
    ols0 = smf.ols("NOTA_RELATIVA ~ C(traj)", data=m).fit(cov_type="HC3")
    lg = smf.glm("qpass ~ C(traj) + gpa_z + C(qera)", data=m, family=sm.families.Binomial()).fit(cov_type="HC1")
    desc = {g: {"n": int(len(v)), "pass": float(v["qpass"].mean()), "grade": float(v["NOTA_RELATIVA"].mean()),
                "gpa": float(v["gpa_add"].mean())} for g, v in m.groupby("traj", observed=True)}
    # follow-up window: the records end in 2021, so later passers have had little time to reach the next course
    ap["linked"] = ap["sid"].isin(m["sid"])
    ap["year"] = (ap["PERIODO"] // 100).astype(str)
    year_group = ap["year"].map(lambda y: "2018-2019" if y in ("2018", "2019") else y)
    linkage = {k: {"passers": int(len(v)), "linked": int(v["linked"].sum())} for k, v in ap.groupby(year_group)}
    # sensitivity: without the students who withdrew from Quality Control (their grade includes zeros)
    stay = m[m["ESTADO_ASIGNATURA"] != "RETIRADA"]
    ols_stay = smf.ols("NOTA_RELATIVA ~ C(traj) + gpa_z + C(qper)", data=stay).fit(cov_type="HC3")
    return {"n_passers": int(len(ap)), "n_linked": int(len(m)), "groups": desc,
            "ols_adjusted": _tidy(ols, keep=["traj", "gpa"]), "ols_unadjusted": _tidy(ols0, keep=["traj"]),
            "r2_adjusted": float(ols.rsquared), "logit_adjusted": _tidy(lg, exp=True, keep=["traj", "gpa"]),
            "linkage_by_year_of_pass": linkage, "grade_sd": float(m["NOTA_RELATIVA"].std()),
            "n_withdrew_next_course": int(len(m) - len(stay)),
            "ols_adjusted_excluding_withdrawals": _tidy(ols_stay, keep=["traj"])}, m


def recovery_section_gee(c: pd.DataFrame) -> dict:
    """Checkpoint-2 recovery model with standard errors clustered by class section (GEE, exchangeable)."""
    gm, gs = c["PGA_INICIAL"].mean(), c["PGA_INICIAL"].std()
    f2 = c[c["S2"] == "F2"].copy()
    f2["passed"] = (f2["outcome"] == "Pass").astype(int)
    f2["gpa_z"] = (f2["PGA_INICIAL"] - gm) / gs
    f2["gap_tenths"] = (f2["C2"] - 3.0) * 10
    f2["early_fail"] = (f2["S1"] == "F1").astype(int)
    f2["remote"] = (f2["era"] == "2020-2021").astype(int)
    f2["repeat"] = _repeat(f2)
    f2["section"] = f2["PERIODO"].astype(str) + "-" + f2["COD_CLASE"].astype(str)
    f2 = f2.sort_values("section")
    gee = smf.gee("passed ~ gpa_z + gap_tenths + early_fail + repeat + remote", groups="section", data=f2,
                  family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    return {"odds_ratios": _tidy(gee, exp=True), "within_section_correlation": float(gee.cov_struct.dep_params),
            "sections": int(f2["section"].nunique())}


def gpa_by_recovery(c: pd.DataFrame) -> dict:
    """Initial GPA of resilient vs non-resilient at-risk enrolments (Welch t-test, Cohen's d)."""
    from scipy import stats
    ar = c[c["atrisk"]]
    a = ar.loc[ar["outcome"] == "Pass", "PGA_INICIAL"]
    b = ar.loc[ar["outcome"] != "Pass", "PGA_INICIAL"]
    t = stats.ttest_ind(a, b, equal_var=False)
    df_w = (a.var() / len(a) + b.var() / len(b)) ** 2 / ((a.var() / len(a)) ** 2 / (len(a) - 1) + (b.var() / len(b)) ** 2 / (len(b) - 1))
    d = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    return {"resilient": {"n": int(len(a)), "mean": float(a.mean()), "sd": float(a.std())},
            "non_resilient": {"n": int(len(b)), "mean": float(b.mean()), "sd": float(b.std())},
            "welch_t": float(t.statistic), "welch_df": float(df_w), "p": float(t.pvalue), "cohen_d": float(d)}
