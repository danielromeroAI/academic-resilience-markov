"""Depth of the deficit: severity of the adversity, deficit-graded Markov chain, score-order benchmark.

The binary chain (passing / failing cumulative grade) loses the size of the deficit. Here the failing
state is split into bands of the cumulative grade as the institution reports it (one decimal):
2.5-2.9, 2.0-2.4 and below 2.0, that is, cuts at 2.45 and 1.95 on the unrounded grade.

  * severity():        outcomes of at-risk enrolments by their lowest failing cumulative grade
  * order_tests():     second- vs first-order tests for each state definition, with permutation p-values
                       (the graded tables are sparse, so the chi-square reference alone is not reliable)
  * pass_by_state():   probability of passing from each failing state, observed and implied by the chain
  * order_benchmark(): share of enrolments labelled at risk and passed when the order of the four
                       scores is permuted within each graded enrolment (ordinary variability between
                       evaluations, with no recovery process)
"""
import numpy as np
import pandas as pd
from scipy import stats
from . import config
from .markov import _g2

BANDS = {  # name -> (cuts on the unrounded cumulative grade, labels from deepest to shallowest)
    "binary": ([], ["F"]),
    "two_bands": ([2.45], ["F<2.5", "F2.5-2.9"]),
    "three_bands": ([1.95, 2.45], ["F<2.0", "F2.0-2.4", "F2.5-2.9"]),
    "three_bands_unrounded": ([2.0, 2.5], ["F<2.0", "F2.0-2.4", "F2.5-2.9"]),
}
MAIN = "three_bands"
N_PERM = 2000


def _band(grade: np.ndarray, cuts, labels, threshold) -> np.ndarray:
    edges = [-np.inf] + list(cuts) + [threshold - 1e-9, np.inf]
    idx = np.searchsorted(edges, grade, side="right") - 1
    return np.array(labels + ["P"], dtype=object)[idx]


def graded_states(c: pd.DataFrame, name: str = MAIN, threshold: float = config.PASS_THRESHOLD) -> pd.DataFrame:
    """States at checkpoints 1-3 with the failing state split by depth; W as in the binary chain."""
    cuts, labels = BANDS[name]
    g = pd.DataFrame(index=c.index)
    for t in (1, 2, 3):
        g[f"G{t}"] = np.where(c[f"S{t}"] == "W", "W", _band(c[f"C{t}"].to_numpy(), cuts, labels, threshold))
    g["G4"] = c["outcome"].to_numpy()
    return g


def _codes(x):
    u, inv = np.unique(x, return_inverse=True)
    return inv, len(u)


def _order_stat(prev, cur, nxt, n_prev, n_cur, n_nxt):
    """G2 for 'next state independent of previous state given current state', from integer codes."""
    tabs = []
    for s in range(n_cur):
        m = cur == s
        tabs.append(np.bincount(prev[m] * n_nxt + nxt[m], minlength=n_prev * n_nxt).reshape(n_prev, n_nxt).astype(float))
    return _g2(tabs)


def order_test(g: pd.DataFrame, t: int, n_perm: int = N_PERM, seed: int = config.SEED) -> dict:
    """Is the state at step t+2 independent of the state at step t, given the state at step t+1?
    Enrolments withdrawn by step t+1 are left out. The permutation shuffles the step-t state within
    each step-(t+1) state."""
    x = g[(g[f"G{t}"] != "W") & (g[f"G{t+1}"] != "W")]
    (prev, n_prev), (cur, n_cur), (nxt, n_nxt) = (_codes(x[f"G{k}"].to_numpy()) for k in (t, t + 1, t + 2))
    g2, dof, p = _order_stat(prev, cur, nxt, n_prev, n_cur, n_nxt)
    rng = np.random.default_rng(seed + t)
    groups = [np.flatnonzero(cur == s) for s in range(n_cur)]
    hits = 0
    for _ in range(n_perm):
        sh = prev.copy()
        for idx in groups:
            sh[idx] = rng.permutation(prev[idx])
        hits += _order_stat(sh, cur, nxt, n_prev, n_cur, n_nxt)[0] >= g2 - 1e-9
    return {"G2": g2, "df": dof, "p": p, "p_perm": float((hits + 1) / (n_perm + 1))}


def order_tests(c: pd.DataFrame, n_perm: int = N_PERM) -> dict:
    out = {}
    for name in BANDS:
        g = graded_states(c, name)
        out[name] = {"cuts": BANDS[name][0], "steps_1_to_3": order_test(g, 1, n_perm),
                     "steps_2_to_outcome": order_test(g, 2, n_perm)}
    return out


def _pass_table(G: np.ndarray, labels, states) -> dict:
    """Observed and chain-implied probability of passing by checkpoint and failing state.
    G: integer codes (rows = enrolments, columns = checkpoints 1-3 and outcome); states: code -> name."""
    n = len(states)
    code = {s: i for i, s in enumerate(states)}
    def trans(a, b):                                    # row-normalised transition counts a -> b
        t = np.bincount(G[:, a] * n + G[:, b], minlength=n * n).reshape(n, n).astype(float)
        tot = t.sum(axis=1, keepdims=True)
        return np.divide(t, tot, out=np.full_like(t, np.nan), where=tot > 0)
    p3 = trans(2, 3)[:, code["Pass"]]
    p2 = np.nansum(trans(1, 2) * np.nan_to_num(p3), axis=1)
    p1 = np.nansum(trans(0, 1) * np.nan_to_num(p2), axis=1)
    imp, out = {1: p1, 2: p2, 3: p3}, {}
    passed = G[:, 3] == code["Pass"]
    for t in (1, 2, 3):
        for s in labels:
            m = G[:, t - 1] == code[s]
            k = int(m.sum())
            out[f"{t}:{s}"] = {"n": k, "observed": float(passed[m].mean()) if k else float("nan"),
                               "implied": float(imp[t][code[s]]) if k else float("nan")}
    return out


def pass_by_state(c: pd.DataFrame, n_boot: int, seed: int = config.SEED) -> dict:
    """Observed and chain-implied probability of passing from every failing state, for the binary and the
    graded chain, with percentile intervals from a cluster bootstrap by student."""
    res = {}
    sid = c["sid"].to_numpy()
    uniq = np.unique(sid)
    rows = {s: np.flatnonzero(sid == s) for s in uniq}
    for name in ("binary", MAIN):
        labels = BANDS[name][1][::-1]            # shallowest first
        g = graded_states(c, name)
        states = sorted(set(np.unique(g.to_numpy())) | {"Pass"})
        code = {s: i for i, s in enumerate(states)}
        G = np.column_stack([g[f"G{k}"].map(code).to_numpy() for k in (1, 2, 3, 4)])
        point = _pass_table(G, labels, states)
        rng = np.random.default_rng(seed)
        draws = {k: {"observed": [], "implied": []} for k in point}
        for _ in range(n_boot):
            idx = np.concatenate([rows[s] for s in rng.choice(uniq, len(uniq), replace=True)])
            b = _pass_table(G[idx], labels, states)
            for k in point:
                for w in ("observed", "implied"):
                    draws[k][w].append(b[k][w])
        for k in point:
            for w in ("observed", "implied"):
                lo, hi = np.nanpercentile(draws[k][w], [2.5, 97.5])
                point[k][f"{w}_ci"] = [float(lo), float(hi)]
        res[name] = point
    return res


def lowest_failing_band(c: pd.DataFrame, name: str = MAIN) -> pd.Series:
    """Band of the lowest failing cumulative grade of each at-risk enrolment (NaN if never at risk)."""
    cuts, labels = BANDS[name]
    C = c[["C1", "C2", "C3"]].to_numpy()
    failing = (c[["S1", "S2", "S3"]].to_numpy() == np.array(["F1", "F2", "F3"]))
    low = np.where(failing, C, np.inf).min(axis=1)
    band = _band(np.where(np.isfinite(low), low, 5.0), cuts, labels, config.PASS_THRESHOLD)
    return pd.Series(np.where(np.isfinite(low), band, None), index=c.index)


def severity(c: pd.DataFrame, n_boot: int, seed: int = config.SEED) -> dict:
    """Outcomes of at-risk enrolments by the depth of their deepest deficit."""
    d = c.assign(band=lowest_failing_band(c))
    ar = d[d["atrisk"]].reset_index(drop=True)
    sid = ar["sid"].to_numpy()
    uniq = np.unique(sid)
    rows = {s: np.flatnonzero(sid == s) for s in uniq}
    rng = np.random.default_rng(seed)
    labels = BANDS[MAIN][1][::-1]
    draws = {b: [] for b in labels}
    band, passed = ar["band"].to_numpy(), (ar["outcome"] == "Pass").to_numpy()
    for _ in range(n_boot):
        idx = np.concatenate([rows[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        for b in labels:
            m = band[idx] == b
            draws[b].append(passed[idx][m].mean() if m.any() else np.nan)
    out = {}
    for b in labels:
        v = ar[ar["band"] == b]
        o = v["outcome"].value_counts(normalize=True)
        out[b] = {"n": int(len(v)), "pass": float(o.get("Pass", 0.0)), "fail": float(o.get("Fail", 0.0)),
                  "withdrawn": float(o.get("Withdrawn", 0.0)),
                  "pass_ci": [float(x) for x in np.nanpercentile(draws[b], [2.5, 97.5])],
                  "share_of_resilient": float(((ar["band"] == b) & (ar["outcome"] == "Pass")).sum() / passed.sum())}
    n_fail = (ar[["S1", "S2", "S3"]].to_numpy() == np.array(["F1", "F2", "F3"])).sum(axis=1)
    res = ar["outcome"] == "Pass"
    out["failing_checkpoints"] = {str(k): {"n": int((n_fail == k).sum()), "resilient": int(((n_fail == k) & res).sum())}
                                  for k in (1, 2, 3)}
    return out


def order_benchmark(c: pd.DataFrame, n_perm: int = N_PERM, seed: int = config.SEED) -> dict:
    """How often would an enrolment be labelled at risk and passed if its four scores came in a random order?
    Graded enrolments only (withdrawals have structural zeros). Weights stay with the position; a pass is a
    final grade at or above the threshold, which equals the official status for every graded enrolment."""
    gr = c[c["outcome"] != "Withdrawn"]
    S = gr[list(config.SCORE_COLUMNS)].to_numpy(dtype=float)
    w = np.array(config.WEIGHTS, dtype=float)
    thr = config.PASS_THRESHOLD - 1e-9

    def summ(X):
        cum = np.cumsum(X * w, axis=1) / np.cumsum(w)
        ar, ps = (cum[:, :3] < thr).any(axis=1), cum[:, 3] >= thr
        return ar.mean(), (ar & ps).mean(), ps[ar].mean()

    obs = summ(S)
    rng = np.random.default_rng(seed)
    sims = np.array([summ(np.take_along_axis(S, np.argsort(rng.random(S.shape), axis=1), axis=1)) for _ in range(n_perm)])
    keys = ("at_risk", "at_risk_and_passed", "passed_among_at_risk")
    out = {"n_graded": int(len(gr)), "n_perm": int(n_perm)}
    for i, k in enumerate(keys):
        out[k] = {"observed": float(obs[i]), "benchmark": float(sims[:, i].mean()),
                  "benchmark_ci": [float(v) for v in np.percentile(sims[:, i], [2.5, 97.5])]}
    out["share_reproduced"] = float(out["at_risk_and_passed"]["benchmark"] / out["at_risk_and_passed"]["observed"])
    out["mean_scores"] = {e: {k: float(v) for k, v in sub[list(config.SCORE_COLUMNS)].mean().items()}
                          for e, sub in gr.groupby("era")}
    out["mean_scores"]["All"] = {k: float(v) for k, v in gr[list(config.SCORE_COLUMNS)].mean().items()}
    return out


def run(c: pd.DataFrame, n_boot: int) -> dict:
    n_perm = N_PERM if n_boot >= 1000 else 200          # --quick runs use fewer permutations
    return {"main_definition": MAIN, "severity": severity(c, n_boot), "order_tests": order_tests(c, n_perm),
            "pass_by_state": pass_by_state(c, n_boot), "order_benchmark": order_benchmark(c, n_perm)}
