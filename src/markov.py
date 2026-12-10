"""Staged Markov chain over assessment checkpoints: transitions, absorption,
cluster bootstrap by student, order and homogeneity tests."""
import numpy as np
import pandas as pd
from scipy import stats
from .cohort import STATES_BY_STEP

TRANSIENT = ["START", "P1", "F1", "P2", "F2", "P3", "F3"]
ABSORBING = ["Pass", "Fail", "Withdrawn"]


def _arrays(df):
    return {k: df[k].to_numpy() for k in ("S1", "S2", "S3", "S4")} | {"atrisk": df["atrisk"].to_numpy()}


PATHS = [(s1, s2, s3) for s1 in ("P1", "F1") for s2 in ("P2", "F2") for s3 in ("P3", "F3")
         if "F" in (s1[0], s2[0], s3[0])]   # the seven recovery pathways (at least one failing state)


def path_name(p):
    return "START>" + ">".join(p) + ">Pass"


def quantities(a: dict) -> dict:
    """All proportions reported in the paper, from state arrays (keys S1..S4, atrisk)."""
    q = {}
    for j in STATES_BY_STEP[1]:
        q[f"T0:START->{j}"] = (a["S1"] == j).mean()
    for t in (1, 2, 3):
        src, dst = a[f"S{t}"], a[f"S{t+1}"]
        for i in STATES_BY_STEP[t]:
            m = src == i
            n = m.sum()
            for j in STATES_BY_STEP[t + 1]:
                q[f"T{t}:{i}->{j}"] = ((dst[m] == j).sum() / n) if n else np.nan
    out = a["S4"]
    for t in (1, 2, 3):
        for st in (f"P{t}", f"F{t}"):
            m = a[f"S{t}"] == st
            n = m.sum()
            for o in ABSORBING:
                q[f"Abs:{st}->{o}"] = ((out[m] == o).sum() / n) if n else np.nan
    q["Start->Pass"] = (out == "Pass").mean()
    ar = a["atrisk"]
    q["AtRisk->Pass"] = (out[ar] == "Pass").mean()
    for h in ("P1", "F1"):
        m = (a["S2"] == "F2") & (a["S1"] == h)
        n = m.sum()
        q[f"Hist:F2|{h}->Pass"] = (out[m] == "Pass").sum() / n if n else np.nan
        q[f"Hist:F2|{h}->W"] = (out[m] == "Withdrawn").sum() / n if n else np.nan
        q[f"Hist:F2|{h}->P3"] = (a["S3"][m] == "P3").sum() / n if n else np.nan
    # recovery pathways: probability implied by the first-order chain vs observed share
    total = 0.0
    for p in PATHS:
        s1, s2, s3 = p
        imp = q[f"T0:START->{s1}"] * q[f"T1:{s1}->{s2}"] * q[f"T2:{s2}->{s3}"] * q[f"T3:{s3}->Pass"]
        q[f"PathImplied:{path_name(p)}"] = imp
        q[f"PathObserved:{path_name(p)}"] = ((a["S1"] == s1) & (a["S2"] == s2) & (a["S3"] == s3) & (out == "Pass")).mean()
        total += imp
    q["PathImplied:total"] = total
    q["PathObserved:total"] = (ar & (out == "Pass")).mean()
    return {k: float(v) for k, v in q.items()}


def cluster_bootstrap(df: pd.DataFrame, n_boot: int, seed: int, cluster: str = "sid"):
    """Percentile intervals resampling students (all of a student's enrolments together)."""
    rng = np.random.default_rng(seed)
    a = _arrays(df)
    groups = [np.flatnonzero(g) for g in (df[cluster].to_numpy()[:, None] == np.unique(df[cluster].to_numpy())).T]
    point = quantities(a)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        draws.append(quantities({k: v[idx] for k, v in a.items()}))
    bt = pd.DataFrame(draws)
    ci = {k: (float(np.nanpercentile(bt[k], 2.5)), float(np.nanpercentile(bt[k], 97.5))) for k in bt.columns}
    return point, ci


def transition_counts(df: pd.DataFrame, t: int) -> pd.DataFrame:
    return pd.crosstab(df[f"S{t}"], df[f"S{t+1}"])


def full_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Transition matrix over START, checkpoint states and absorbing outcomes.
    Withdrawal at a checkpoint is mapped to the absorbing Withdrawn state."""
    names = TRANSIENT + ABSORBING
    M = pd.DataFrame(0.0, index=names, columns=names)
    mapw = lambda s: "Withdrawn" if s == "W" else s
    s1 = df["S1"].map(mapw).value_counts(normalize=True)
    for k, v in s1.items():
        M.loc["START", k] = v
    for t in (1, 2, 3):
        src = df[df[f"S{t}"] != "W"]
        tab = pd.crosstab(src[f"S{t}"], src[f"S{t+1}"].map(mapw), normalize="index")
        for i in tab.index:
            for j in tab.columns:
                M.loc[i, j] = tab.loc[i, j]
    for o in ABSORBING:
        M.loc[o, o] = 1.0
    return M


def absorption(M: pd.DataFrame) -> pd.DataFrame:
    """B = N R with N = (I - Q)^-1 (Kemeny and Snell)."""
    Q = M.loc[TRANSIENT, TRANSIENT].to_numpy()
    R = M.loc[TRANSIENT, ABSORBING].to_numpy()
    N = np.linalg.inv(np.eye(len(TRANSIENT)) - Q)
    return pd.DataFrame(N @ R, index=TRANSIENT, columns=ABSORBING)


def _g2(tables):
    g, dof = 0.0, 0
    for tab in tables:
        tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]
        if min(tab.shape) < 2:
            continue
        e = np.outer(tab.sum(1), tab.sum(0)) / tab.sum()
        m = tab > 0
        g += 2 * (tab[m] * np.log(tab[m] / e[m])).sum()
        dof += (tab.shape[0] - 1) * (tab.shape[1] - 1)
    return float(g), int(dof), float(stats.chi2.sf(g, dof)) if dof else float("nan")


def order_test(df: pd.DataFrame, t: int):
    """Second- vs first-order likelihood-ratio test (Anderson and Goodman 1957) for S_t, S_t+1 -> S_t+2."""
    x = df[(df[f"S{t}"] != "W") & (df[f"S{t+1}"] != "W")]
    tabs = [pd.crosstab(sub[f"S{t}"], sub[f"S{t+2}"]).to_numpy().astype(float) for _, sub in x.groupby(f"S{t+1}")]
    return _g2(tabs)


def homogeneity_test(df: pd.DataFrame, t: int, by: str = "era"):
    """Are step-t transition probabilities equal across groups (e.g. periods)?"""
    x = df[df[f"S{t}"] != "W"]
    tabs = [pd.crosstab(sub[by], sub[f"S{t+1}"]).to_numpy().astype(float) for _, sub in x.groupby(f"S{t}")]
    return _g2(tabs)


def section_permutation_test(df: pd.DataFrame, state: str = "F2", t: int = 2, n_perm: int = 2000, seed: int = 2026):
    """Do step-t transitions out of `state` differ across class sections?
    G2 statistic with a permutation p-value (sections are small, so the chi-square reference is unreliable)."""
    x = df[df[f"S{t}"] == state]
    sec = (x["PERIODO"].astype(str) + "-" + x["COD_CLASE"].astype(str)).to_numpy()
    nxt = x[f"S{t+1}"].to_numpy()
    def g2(labels):
        tab = pd.crosstab(labels, nxt).to_numpy().astype(float)
        return _g2([tab])[0]
    obs = g2(sec)
    rng = np.random.default_rng(seed)
    perm = np.array([g2(rng.permutation(sec)) for _ in range(n_perm)])
    return {"state": state, "n": int(len(x)), "sections": int(len(set(sec))), "G2": float(obs),
            "p_perm": float((1 + (perm >= obs).sum()) / (n_perm + 1))}


def section_bootstrap(df: pd.DataFrame, keys, n_boot: int, seed: int):
    """Intervals resampling whole class sections (a stricter clustering than students)."""
    d = df.assign(_sec=df["PERIODO"].astype(str) + "-" + df["COD_CLASE"].astype(str))
    _, ci = cluster_bootstrap(d, n_boot, seed, cluster="_sec")
    return {k: ci[k] for k in keys}
