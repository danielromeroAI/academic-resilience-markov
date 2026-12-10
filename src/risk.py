"""Alternative version of the paper: resilience as recovery under risk, read at the level of the course.

Adversity is defined by risk and not by the pass line. At each evaluation the probability of passing
the course is estimated from what is known at that point (cumulative grade and GPA at enrolment), with
predictions made out of fold so that an enrolment never informs its own risk. An enrolment is at high
risk when that probability falls below 0.5, that is, when failing or withdrawing is more likely than
passing. Resilience is passing after having been at high risk.

The unit of interpretation is the course as a system: how many enrolments it exposes to high risk
(exposure), how deep (severity at entry), how many it recovers and how fast (recovery, rapidity), and
under which conditions recovery is more frequent than the risk alone predicts (standardised recovery
ratio = observed / expected recoveries).

  risk_probabilities()  out-of-fold probability of passing at evaluations 1-3
  add_risk()            risk states, entry into high risk, severity, resilient flag
  summary()             exposure, recovery, rapidity, outcomes
  chain()               staged Markov chain on four risk states; observed vs implied; order tests
  conditions()          recovery at equal risk: odds ratios, sections, semesters
  exposure_model()      who enters high risk; variation across class sections
  benchmark()           what the ordinary variation between evaluations produces
  next_course()         Quality Control: performance of recovered students, and recovering again
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from . import config, data_io, graded
from .models import _tidy, _repeat

HIGH = 0.5                                   # high risk: passing less likely than not passing
CUTS = {"main": [0.2, 0.5, 0.8], "quarters": [0.25, 0.5, 0.75], "three_states": [0.5, 0.8], "two_states": [0.5]}
LABELS = {"main": ["V", "H", "M", "L"], "quarters": ["V", "H", "M", "L"], "three_states": ["H", "M", "L"],
          "two_states": ["H", "L"]}          # V severe, H high, M moderate, L low
N_FOLDS, N_REPEATS = 5, 5
N_PERM = 2000


# ---------------------------------------------------------------- risk model
def _design(grade, gpa_z):
    return np.column_stack([np.ones(len(grade)), grade, gpa_z])


def _fit(X, y):
    return sm.GLM(y, X, family=sm.families.Binomial()).fit().params


def _predict(beta, X):
    return 1.0 / (1.0 + np.exp(-(X @ beta)))


def _oof(grade, gpa_z, y, groups, seed=config.SEED):
    """Out-of-fold probabilities, averaged over repeated grouped folds (a student is never split)."""
    X = _design(grade, gpa_z)
    p = np.zeros(len(y))
    for r in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed + r)
        for tr, te in cv.split(X, y, groups):
            p[te] += _predict(_fit(X[tr], y[tr]), X[te])
    # rounded so that the risk states and the derived file are identical on every platform
    return np.round(p / N_REPEATS, 8)


def risk_probabilities(c: pd.DataFrame) -> pd.DataFrame:
    gm, gs = c["PGA_INICIAL"].mean(), c["PGA_INICIAL"].std()
    out = pd.DataFrame(index=c.index, columns=["p1", "p2", "p3"], dtype=float)
    for t in (1, 2, 3):
        d = c[c[f"S{t}"] != "W"]
        y = (d["outcome"] == "Pass").astype(float).to_numpy()
        out.loc[d.index, f"p{t}"] = _oof(d[f"C{t}"].to_numpy(), ((d["PGA_INICIAL"] - gm) / gs).to_numpy(), y,
                                         d["sid"].to_numpy())
    return out


def add_risk(c: pd.DataFrame) -> pd.DataFrame:
    """Cohort with risk probabilities, risk states (R1-R3), entry into high risk and resilience."""
    c = c.copy()
    P = risk_probabilities(c)
    c[["p1", "p2", "p3"]] = P
    below = (P < HIGH).to_numpy()                       # NaN (withdrawn) compares False
    c["high_risk"] = below.any(axis=1)
    c["entry"] = np.where(c["high_risk"], below.argmax(axis=1) + 1, 0)
    Pm = P.to_numpy()
    c["p_entry"] = np.where(c["high_risk"], Pm[np.arange(len(c)), np.maximum(c["entry"].to_numpy() - 1, 0)], np.nan)
    c["severity"] = np.where(~c["high_risk"], "none", np.where(c["p_entry"] < CUTS["main"][0], "severe", "high"))
    c["resilient"] = c["high_risk"] & (c["outcome"] == "Pass")
    # evaluations spent at high risk before leaving it (4 = left only with the final outcome)
    leave = np.full(len(c), 0)
    for i in np.flatnonzero(c["high_risk"].to_numpy()):
        k = int(c["entry"].iat[i])
        nxt = [t for t in range(k + 1, 4) if not np.isnan(Pm[i, t - 1]) and Pm[i, t - 1] >= HIGH]
        leave[i] = nxt[0] if nxt else 4
    c["left_high_risk_at"] = leave
    for name in CUTS:
        g = risk_states(c, name)
        if name == "main":
            c[["R1", "R2", "R3"]] = g[["G1", "G2", "G3"]].to_numpy()
    return c


def risk_states(c: pd.DataFrame, name: str = "main") -> pd.DataFrame:
    cuts, labels = CUTS[name], LABELS[name]
    g = pd.DataFrame(index=c.index)
    for t in (1, 2, 3):
        p = c[f"p{t}"].to_numpy()
        idx = np.searchsorted(cuts, np.nan_to_num(p, nan=0.0), side="right")
        g[f"G{t}"] = np.where(c[f"S{t}"] == "W", "W", np.array(labels, dtype=object)[idx])
    g["G4"] = c["outcome"].to_numpy()
    return g


def model_quality(c: pd.DataFrame) -> dict:
    gm, gs = c["PGA_INICIAL"].mean(), c["PGA_INICIAL"].std()
    out = {}
    for t in (1, 2, 3):
        d = c[c[f"S{t}"] != "W"]
        y = (d["outcome"] == "Pass").astype(int).to_numpy()
        p = d[f"p{t}"].to_numpy()
        z = ((d["PGA_INICIAL"] - gm) / gs).to_numpy()
        beta = _fit(_design(d[f"C{t}"].to_numpy(), z), y.astype(float))
        out[str(t)] = {"n": int(len(d)), "auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
                       "mean_predicted": float(p.mean()), "observed": float(y.mean()),
                       "coef": [float(b) for b in beta],
                       # cumulative grade at which passing and not passing are equally likely, by GPA
                       "grade_at_half": {k: float(-(beta[0] + beta[2] * v) / beta[1]) for k, v in
                                         (("gpa_minus_1sd", -1.0), ("gpa_mean", 0.0), ("gpa_plus_1sd", 1.0))},
                       "by_period": {e: {"mean_predicted": float(d.loc[d["era"] == e, f"p{t}"].mean()),
                                         "observed": float((d.loc[d["era"] == e, "outcome"] == "Pass").mean())}
                                     for e in sorted(d["era"].unique())}}
    return out


# ---------------------------------------------------------------- description
def _boot_share(flag: np.ndarray, sid: np.ndarray, n_boot: int, seed: int):
    uniq = np.unique(sid)
    rows = {s: np.flatnonzero(sid == s) for s in uniq}
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        v.append(flag[idx].mean())
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def summary(c: pd.DataFrame, n_boot: int) -> dict:
    hr = c[c["high_risk"]]
    oc = lambda d: {k: int(v) for k, v in d["outcome"].value_counts().items()}
    share = lambda d: {"n": int(len(d)), "passed": float((d["outcome"] == "Pass").mean()),
                       "failed": float((d["outcome"] == "Fail").mean()),
                       "withdrew": float((d["outcome"] == "Withdrawn").mean()),
                       "expected_pass": float(d["p_entry"].mean()),
                       "passed_ci": _boot_share((d["outcome"] == "Pass").to_numpy(), d["sid"].to_numpy(), n_boot, config.SEED)}
    rec = hr[hr["resilient"]]
    wait = (rec["left_high_risk_at"] - rec["entry"]).to_numpy()
    at_final = (rec["left_high_risk_at"] == 4).to_numpy()
    return {
        "n": int(len(c)), "high_risk_n": int(len(hr)), "high_risk_share": float(c["high_risk"].mean()),
        "high_risk_ci": _boot_share(c["high_risk"].to_numpy(), c["sid"].to_numpy(), n_boot, config.SEED),
        "high_risk_outcomes": oc(hr), "never_high_risk": {"n": int((~c["high_risk"]).sum()), **oc(c[~c["high_risk"]])},
        "all": share(hr), "by_entry": {str(k): share(hr[hr["entry"] == k]) for k in (1, 2, 3)},
        "by_severity": {k: share(hr[hr["severity"] == k]) for k in ("high", "severe")},
        "by_period": {e: {"enrolments": int((c["era"] == e).sum()), "high_risk_share": float(c.loc[c["era"] == e, "high_risk"].mean()),
                          **share(hr[hr["era"] == e])} for e in sorted(c["era"].unique())},
        "rapidity": {"recovered": int(len(rec)), "left_by_next_evaluation": int(((wait == 1) & ~at_final).sum()),
                     "left_later": int(((wait > 1) & ~at_final).sum()), "left_only_at_outcome": int(at_final.sum())},
        "pass_line_rule": {"at_risk": int(c["atrisk"].sum()), "also_high_risk": int((c["atrisk"] & c["high_risk"]).sum()),
                           "not_high_risk": int((c["atrisk"] & ~c["high_risk"]).sum()),
                           "not_high_risk_passed": float((c.loc[c["atrisk"] & ~c["high_risk"], "outcome"] == "Pass").mean()),
                           "high_risk_not_at_risk": int((~c["atrisk"] & c["high_risk"]).sum())},
    }


# ---------------------------------------------------------------- Markov chain on risk states
def _coded(g: pd.DataFrame):
    states = sorted(set(np.unique(g.to_numpy())) | {"Pass", "Fail", "Withdrawn", "W"})
    code = {s: i for i, s in enumerate(states)}
    return np.column_stack([g[f"G{k}"].map(code).to_numpy() for k in (1, 2, 3, 4)]), states, code


def _trans(G, a, b, n):
    t = np.bincount(G[:, a] * n + G[:, b], minlength=n * n).reshape(n, n).astype(float)
    tot = t.sum(axis=1, keepdims=True)
    return np.divide(t, tot, out=np.zeros_like(t), where=tot > 0)


def _implied_resilience(G, states, code, high):
    """P(high risk at some evaluation and pass) implied by the first-order chain: P(pass) minus the
    probability of passing along paths that never visit a high-risk state."""
    n = len(states)
    start = np.bincount(G[:, 0], minlength=n) / len(G)
    T12, T23, T34 = _trans(G, 0, 1, n), _trans(G, 1, 2, n), _trans(G, 2, 3, n)
    passed = np.zeros(n); passed[code["Pass"]] = 1.0
    all_pass = start @ T12 @ T23 @ T34 @ passed
    keep = np.array([s not in high for s in states], dtype=float)       # mask that removes high-risk states
    D = np.diag(keep)
    safe_pass = (start * keep) @ T12 @ D @ T23 @ D @ T34 @ passed
    return float(all_pass - safe_pass)


def chain(c: pd.DataFrame, n_boot: int, seed: int = config.SEED) -> dict:
    labels = LABELS["main"]
    g = risk_states(c, "main")
    G, states, code = _coded(g)
    n = len(states)
    high = {"V", "H"}
    order = ["L", "M", "H", "V", "W"]
    counts = {t: {s: int((g[f"G{t}"] == s).sum()) for s in order} for t in (1, 2, 3)}
    trans = {}
    for t in (1, 2, 3):
        dst = order if t < 3 else ["Pass", "Fail", "Withdrawn"]
        T = _trans(G, t - 1, t, n)
        trans[str(t)] = {s: {d: float(T[code[s], code[d]]) for d in dst} for s in order[:-1]}
    point = graded._pass_table(G, labels[::-1], states)
    obs_res = float(((g[["G1", "G2", "G3"]].isin(list(high))).any(axis=1) & (g["G4"] == "Pass")).mean())
    imp_res = _implied_resilience(G, states, code, high)
    # cluster bootstrap by student; the risk probabilities are held fixed
    sid = c["sid"].to_numpy(); uniq = np.unique(sid)
    rows = {s: np.flatnonzero(sid == s) for s in uniq}
    rng = np.random.default_rng(seed)
    draws = {k: {"observed": [], "implied": []} for k in point}
    imp_draws = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        b = graded._pass_table(G[idx], labels[::-1], states)
        for k in point:
            for w in ("observed", "implied"):
                draws[k][w].append(b[k][w])
        imp_draws.append(_implied_resilience(G[idx], states, code, high))
    for k in point:
        for w in ("observed", "implied"):
            lo, hi = np.nanpercentile(draws[k][w], [2.5, 97.5])
            point[k][f"{w}_ci"] = [float(lo), float(hi)]
    gaps = [abs(v["implied"] - v["observed"]) for k, v in point.items() if not k.startswith("3:") and v["n"] > 0]
    n_perm = N_PERM if n_boot >= 1000 else 200
    tests = {}
    for name in CUTS:
        gg = risk_states(c, name)
        Gn, st_n, code_n = _coded(gg)
        tab = graded._pass_table(Gn, LABELS[name], st_n)
        tests[name] = {"cuts": CUTS[name], "steps_1_to_3": graded.order_test(gg, 1, n_perm),
                       "steps_2_to_outcome": graded.order_test(gg, 2, n_perm),
                       "max_gap": float(max(abs(v["implied"] - v["observed"]) for k, v in tab.items()
                                            if not k.startswith("3:") and v["n"] > 0))}
    return {"counts": {str(k): v for k, v in counts.items()}, "transitions": trans, "pass_by_state": point,
            "max_gap": float(max(gaps)), "resilience_observed": obs_res, "resilience_implied": imp_res,
            "resilience_implied_ci": [float(v) for v in np.percentile(imp_draws, [2.5, 97.5])], "order_tests": tests}


# ---------------------------------------------------------------- conditions of recovery
def _covariates(c: pd.DataFrame) -> pd.DataFrame:
    from .predict import features
    d = c.copy()
    f = features(d)
    socio = data_io.socio_records().drop_duplicates("sid")[["sid", "GENERO", "ESTRATO"]]
    d = d.merge(socio, on="sid", how="left")
    gm, gs = c["PGA_INICIAL"].mean(), c["PGA_INICIAL"].std()
    d["gpa_z"] = (d["PGA_INICIAL"] - gm) / gs
    d["spp"] = (f["funding"] == "SerPiloPaga").astype(int).to_numpy()
    d["icetex"] = (f["funding"] == "ICETEX").astype(int).to_numpy()
    d["probation"] = (f["standing"] == "Probation").astype(int).to_numpy()
    d["repeat"] = _repeat(d).to_numpy()
    d["remote"] = (d["era"] == "2020-2021").astype(int)
    d["female"] = (d["GENERO"] == "F").astype(int)
    d["low_stratum"] = (d["ESTRATO"] == "1 & 2").astype(int)
    d["section"] = d["PERIODO"].astype(str) + "-" + d["COD_CLASE"].astype(str)
    d["semester"] = d["PERIODO"].astype(str)
    return d


def _perm_sections(resid, section, semester, n_perm, seed):
    """Do residuals cluster by class section more than by chance? Sections are shuffled within semester."""
    def stat(lab):
        s = pd.Series(resid).groupby(lab)
        return float((s.sum() ** 2 / s.size()).sum())
    obs = stat(section)
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(semester == p) for p in np.unique(semester)]
    hits = 0
    for _ in range(n_perm):
        lab = section.copy()
        for i in idx:
            lab[i] = rng.permutation(section[i])
        hits += stat(lab) >= obs - 1e-12
    return float((hits + 1) / (n_perm + 1))


def _ratios(d: pd.DataFrame, by: str, min_n: int = 1) -> dict:
    g = d.groupby(by).agg(n=("y", "size"), observed=("y", "sum"), expected=("p_entry", "sum"))
    g = g[g["n"] >= min_n]
    return {str(k): {"n": int(r["n"]), "observed": int(r["observed"]), "expected": float(r["expected"]),
                     "ratio": float(r["observed"] / r["expected"])} for k, r in g.iterrows()}


def conditions(c: pd.DataFrame, n_perm: int = N_PERM) -> dict:
    d = _covariates(c)
    hr = d[d["high_risk"]].copy()
    hr["y"] = (hr["outcome"] == "Pass").astype(int)
    hr["wd"] = (hr["outcome"] == "Withdrawn").astype(int)
    hr["logit_entry"] = np.log(hr["p_entry"] / (1 - hr["p_entry"]))
    rhs = "logit_entry + C(entry) + spp + icetex + probation + repeat + female + low_stratum + remote"
    cl = {"groups": hr["sid"]}
    fit = lambda y, data=hr, kw=cl: smf.glm(f"{y} ~ {rhs}", data=data, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds=kw)
    rec, wd = fit("y"), fit("wd")
    hs = hr.sort_values("section")
    gee = smf.gee(f"y ~ {rhs}", groups="section", data=hs, family=sm.families.Binomial(),
                  cov_struct=sm.cov_struct.Exchangeable()).fit()
    counts = {k: {"n": int(hr[k].sum()), "recovered": int(hr.loc[hr[k] == 1, "y"].sum()),
                  "n_other": int((hr[k] == 0).sum()), "recovered_other": int(hr.loc[hr[k] == 0, "y"].sum())}
              for k in ("spp", "icetex", "probation", "repeat", "female", "low_stratum", "remote")}
    # semesters: does recovery differ from what the risk at entry predicts?
    off = hr["logit_entry"].to_numpy()
    m0 = sm.GLM(hr["y"], np.ones((len(hr), 1)), family=sm.families.Binomial(), offset=off).fit()
    X1 = pd.get_dummies(hr["semester"], dtype=float)
    m1 = sm.GLM(hr["y"], X1, family=sm.families.Binomial(), offset=off).fit()
    lr = float(2 * (m1.llf - m0.llf)); dof = int(X1.shape[1] - 1)
    resid = (hr["y"] - hr["p_entry"]).to_numpy()
    sec = _ratios(hr, "section", min_n=8)
    return {"n": int(len(hr)), "events": int(hr["y"].sum()), "expected": float(hr["p_entry"].sum()),
            "recovery": _tidy(rec, exp=True), "withdrawal": _tidy(wd, exp=True),
            "recovery_section_gee": _tidy(gee, exp=True),
            "within_section_correlation": float(gee.cov_struct.dep_params),
            "counts": counts,
            "by_semester": _ratios(hr, "semester"), "semester_test": [lr, dof, float(stats.chi2.sf(lr, dof))],
            "by_section": sec, "sections_with_high_risk": int(hr["section"].nunique()),
            "section_ratio_range": [float(min(v["ratio"] for v in sec.values())), float(max(v["ratio"] for v in sec.values()))],
            "section_perm_p": _perm_sections(resid, hr["section"].to_numpy(), hr["semester"].to_numpy(), n_perm, config.SEED)}


def exposure_model(c: pd.DataFrame, n_perm: int = N_PERM) -> dict:
    d = _covariates(c)
    d["hr"] = d["high_risk"].astype(int)
    m = smf.glm("hr ~ gpa_z + spp + icetex + probation + repeat + female + low_stratum + remote", data=d,
                family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d["sid"]})
    base = smf.glm("hr ~ gpa_z + C(semester)", data=d, family=sm.families.Binomial()).fit()
    resid = (d["hr"] - base.predict(d)).to_numpy()
    sec = d.groupby("section").agg(n=("hr", "size"), share=("hr", "mean"))
    big = sec[sec["n"] >= 20]
    return {"odds_ratios": _tidy(m, exp=True), "sections": int(len(sec)), "sections_20_or_more": int(len(big)),
            "share_range": [float(big["share"].min()), float(big["share"].max())],
            "section_perm_p": _perm_sections(resid, d["section"].to_numpy(), d["semester"].to_numpy(), n_perm, config.SEED + 1)}


# ---------------------------------------------------------------- chance benchmark
def benchmark(c: pd.DataFrame, n_perm: int = N_PERM, seed: int = config.SEED) -> dict:
    """Share of graded enrolments that would be at high risk and pass if each student kept the same four
    scores but in a random order. The mean of each evaluation in each semester is kept in place, so the
    difficulty of the evaluations is not shuffled. The risk model is the one fitted on the full data."""
    gm, gs = c["PGA_INICIAL"].mean(), c["PGA_INICIAL"].std()
    beta = {}
    for t in (1, 2, 3):
        d = c[c[f"S{t}"] != "W"]
        beta[t] = _fit(_design(d[f"C{t}"].to_numpy(), ((d["PGA_INICIAL"] - gm) / gs).to_numpy()),
                       (d["outcome"] == "Pass").astype(float).to_numpy())
    gr = c[c["outcome"] != "Withdrawn"]
    cols = list(config.SCORE_COLUMNS)
    S = gr[cols].to_numpy(dtype=float)
    mu = gr.groupby("PERIODO")[cols].transform("mean").to_numpy()
    resid = S - mu
    z = ((gr["PGA_INICIAL"] - gm) / gs).to_numpy()
    w = np.array(config.WEIGHTS, dtype=float)
    thr = config.PASS_THRESHOLD - 1e-9

    def summ(X):
        cum = np.cumsum(X * w, axis=1) / np.cumsum(w)
        p = np.column_stack([_predict(beta[t], _design(cum[:, t - 1], z)) for t in (1, 2, 3)])
        hr, ps = (p < HIGH).any(axis=1), cum[:, 3] >= thr
        sev = (p[np.arange(len(p)), (p < HIGH).argmax(axis=1)] < CUTS["main"][0]) & hr
        return [hr.mean(), (hr & ps).mean(), (sev & ps).mean(), (hr & ~sev & ps).mean()]

    obs = summ(S)
    rng = np.random.default_rng(seed)
    sims = np.array([summ(np.clip(mu + np.take_along_axis(resid, np.argsort(rng.random(S.shape), axis=1), axis=1), 0, 5))
                     for _ in range(n_perm)])
    keys = ("high_risk", "high_risk_and_passed", "severe_and_passed", "high_and_passed")
    out = {"n_graded": int(len(gr)), "n_perm": int(n_perm)}
    for i, k in enumerate(keys):
        out[k] = {"observed": float(obs[i]), "benchmark": float(sims[:, i].mean()),
                  "benchmark_ci": [float(v) for v in np.percentile(sims[:, i], [2.5, 97.5])]}
    return out


# ---------------------------------------------------------------- next course
def next_course(c: pd.DataFrame, q: pd.DataFrame) -> dict:
    gm, gs = c["PGA_INICIAL"].mean(), c["PGA_INICIAL"].std()
    ap = c[c["outcome"] == "Pass"].sort_values("PERIODO").groupby("sid").first().reset_index()
    ap["recovered"] = ap["high_risk"].astype(int)
    # risk in Quality Control from its two partial examinations and the GPA at that enrolment
    q = q.copy()
    q["qpass"] = (q["ESTADO_ASIGNATURA"] == "APROBADA").astype(int)
    q["qz"] = (q["PGA_INICIAL"] - gm) / gs
    q["e1"] = q["P1"]
    q["e2"] = (q["P1"] * q["PESO_P1"] + q["P2"] * q["PESO_P2"]) / (q["PESO_P1"] + q["PESO_P2"])
    inq = q[q["P1"] > 0]
    for k in ("e1", "e2"):
        q.loc[inq.index, f"p_{k}"] = _oof(inq[k].to_numpy(), inq["qz"].to_numpy(), inq["qpass"].astype(float).to_numpy(),
                                         inq["sid"].to_numpy())
    Pq = q[["p_e1", "p_e2"]]
    q["q_high"] = (Pq < HIGH).any(axis=1)
    below = (Pq < HIGH).to_numpy()
    q["q_p_entry"] = np.where(q["q_high"], Pq.to_numpy()[np.arange(len(q)), below.argmax(axis=1)], np.nan)
    m = q.merge(ap[["sid", "PERIODO", "recovered", "PGA_INICIAL"]].rename(columns={"PERIODO": "P_add", "PGA_INICIAL": "gpa_add"}), on="sid")
    m = m[m["PERIODO"] > m["P_add"]].sort_values("PERIODO").groupby("sid").first().reset_index()
    m["gpa_z"] = (m["gpa_add"] - gm) / gs
    m["qper"] = m["PERIODO"].astype(str)
    m["qera"] = np.where(m["PERIODO"] < config.REMOTE_FROM_PERIOD, "pre", "remote")
    ols0 = smf.ols("NOTA_RELATIVA ~ recovered", data=m).fit(cov_type="HC3")
    ols = smf.ols("NOTA_RELATIVA ~ recovered + gpa_z + C(qper)", data=m).fit(cov_type="HC3")
    lg = smf.glm("qpass ~ recovered + gpa_z + C(qera)", data=m, family=sm.families.Binomial()).fit(cov_type="HC1")
    groups = {("recovered" if k == 1 else "never_high_risk"): {
        "n": int(len(v)), "grade": float(v["NOTA_RELATIVA"].mean()), "pass": float(v["qpass"].mean()),
        "gpa": float(v["gpa_add"].mean()), "high_risk_again": float(v["q_high"].mean())} for k, v in m.groupby("recovered")}
    ap["linked"] = ap["sid"].isin(m["sid"])
    # recovering again: among linked students at high risk in Quality Control
    qa = m[m["q_high"]].copy()
    qa["logit_entry"] = np.log(qa["q_p_entry"].clip(1e-6, 1 - 1e-6) / (1 - qa["q_p_entry"].clip(1e-6, 1 - 1e-6)))
    again = smf.glm("qpass ~ recovered + logit_entry", data=qa, family=sm.families.Binomial()).fit(cov_type="HC1")
    expo = smf.glm("q_high ~ recovered + gpa_z + C(qera)", data=m.assign(q_high=m["q_high"].astype(int)),
                   family=sm.families.Binomial()).fit(cov_type="HC1")
    return {"n_linked": int(len(m)), "groups": groups,
            "linked_share": {("recovered" if k == 1 else "never_high_risk"): float(v["linked"].mean()) for k, v in ap.groupby("recovered")},
            "grade_unadjusted": _tidy(ols0, keep=["recovered"])["recovered"],
            "grade_adjusted": _tidy(ols, keep=["recovered"])["recovered"],
            "pass_adjusted": _tidy(lg, exp=True, keep=["recovered"])["recovered"],
            "high_risk_next_n": int(len(qa)),
            "again": {("recovered" if k == 1 else "never_high_risk"): {"n": int(len(v)), "passed": float(v["qpass"].mean())}
                      for k, v in qa.groupby("recovered")},
            "again_or": _tidy(again, exp=True, keep=["recovered"])["recovered"],
            "exposure_or": _tidy(expo, exp=True, keep=["recovered"])["recovered"]}


def sensitivity(c: pd.DataFrame) -> dict:
    """Exposure and recovery under other thresholds for high risk, and for first enrolments only."""
    P = c[["p1", "p2", "p3"]]
    out = {}
    for thr in (0.4, 0.5, 0.6):
        hr = (P < thr).any(axis=1)
        out[f"threshold_{thr}"] = {"n": int(hr.sum()), "share": float(hr.mean()),
                                   "passed": float((c.loc[hr, "outcome"] == "Pass").mean())}
    first = c.sort_values("PERIODO").groupby("sid").head(1)
    out["first_enrolment"] = {"enrolments": int(len(first)), "n": int(first["high_risk"].sum()),
                              "share": float(first["high_risk"].mean()),
                              "passed": float((first.loc[first["high_risk"], "outcome"] == "Pass").mean())}
    return out


def run(c: pd.DataFrame, n_boot: int):
    """Returns the results and the cohort with the risk columns (written to data/derived)."""
    n_perm = N_PERM if n_boot >= 1000 else 200
    r = add_risk(c)
    res = {"definition": {"high_risk_below": HIGH, "state_cuts": CUTS["main"], "folds": N_FOLDS, "repeats": N_REPEATS},
           "model": model_quality(r), "summary": summary(r, n_boot), "chain": chain(r, n_boot),
           "conditions": conditions(r, n_perm), "exposure": exposure_model(r, n_perm),
           "benchmark": benchmark(r, n_perm), "next_course": next_course(r, data_io.downstream_records()),
           "sensitivity": sensitivity(r)}
    return res, r
