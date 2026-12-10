"""Phase 3: clustering of at-risk trajectories on the in-course cumulative grades only.

Inputs: C1, C2, C3 (cumulative grade after evaluations 1-3), standardised. The final grade
and the outcome are not inputs; the outcome is used only to validate the clusters.
k is chosen by mean silhouette and checked by bootstrap stability (students resampled,
adjusted Rand index against the full-sample solution).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from . import config

VARS = ["C1", "C2", "C3"]
K_RANGE = range(2, 7)
N_BOOT_STAB = 200


def _fit(Z, k, seed=config.SEED):
    return KMeans(n_clusters=k, n_init=50, random_state=seed).fit(Z)


def _relabel(km, Z):
    """Order clusters by mean C3 (descending) so labels are stable across runs and platforms."""
    order = np.argsort(-km.cluster_centers_[:, 2])
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[l] for l in km.labels_]), km.cluster_centers_[order]


def stability(Z, sids, k, ref, n_boot=N_BOOT_STAB, seed=config.SEED):
    rng = np.random.default_rng(seed)
    uniq = np.unique(sids)
    idx_by = {s: np.flatnonzero(sids == s) for s in uniq}
    aris = []
    for b in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by[s] for s in pick])
        km = KMeans(n_clusters=k, n_init=10, random_state=seed + b).fit(Z[idx])
        aris.append(adjusted_rand_score(ref, km.predict(Z)))
    return float(np.mean(aris)), float(np.percentile(aris, 2.5)), float(np.percentile(aris, 97.5))


def run(c: pd.DataFrame) -> dict:
    ar = c[c["atrisk"]].reset_index(drop=True)
    scaler = StandardScaler().fit(ar[VARS])
    Z = scaler.transform(ar[VARS])
    sids = ar["sid"].to_numpy()
    sel = {}
    for k in K_RANGE:
        km = _fit(Z, k)
        sel[k] = {"silhouette": float(silhouette_score(Z, km.labels_)),
                  "stability_ari": stability(Z, sids, k, km.labels_)}
    # the same search without the enrolments that withdrew (their missed evaluations enter as zeros)
    stay = (ar["outcome"] != "Withdrawn").to_numpy()
    Zs = StandardScaler().fit_transform(ar.loc[stay, VARS])
    sel_stay = {k: float(silhouette_score(Zs, _fit(Zs, k).labels_)) for k in K_RANGE}
    k_best = max(sel, key=lambda k: sel[k]["silhouette"])
    km = _fit(Z, k_best)
    labels, centers = _relabel(km, Z)
    sil = silhouette_samples(Z, labels)
    ar["cluster"] = labels
    prof = {}
    for g, v in ar.groupby("cluster"):
        out = v["outcome"].value_counts(normalize=True)
        prof[int(g)] = {"n": int(len(v)), **{f"mean_{x}": float(v[x].mean()) for x in VARS + ["CF"]},
                        "pass": float(out.get("Pass", 0)), "fail": float(out.get("Fail", 0)),
                        "withdrawn": float(out.get("Withdrawn", 0)),
                        "silhouette": float(sil[labels == g].mean()),
                        "share_failing_cp1": float((v["S1"] == "F1").mean()),
                        "share_failing_cp2": float((v["S2"] == "F2").mean()),
                        "share_failing_cp3": float((v["S3"] == "F3").mean())}
    # external validation: outcome by cluster, and whether clusters add to the checkpoint-2 grade
    tab = pd.crosstab(ar["cluster"], ar["outcome"])
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    pca = PCA(n_components=2, random_state=config.SEED).fit(Z)
    pd.DataFrame({"sid": ar["sid"], "PERIODO": ar["PERIODO"], "cluster": labels,
                  # rounded so that floating-point noise across platforms does not change the checksum
                  "pc1": np.round(pca.transform(Z)[:, 0], 8), "pc2": np.round(pca.transform(Z)[:, 1], 8)}).to_csv(
        config.DERIVED / "clusters.csv", index=False)
    return {"n": int(len(ar)), "inputs": VARS, "selection": {str(k): v for k, v in sel.items()},
            "k": int(k_best), "silhouette": float(sil.mean()), "profiles": {str(k): v for k, v in prof.items()},
            "outcome_by_cluster_chi2": [float(chi2), int(dof), float(p)],
            "without_withdrawals": {"n": int(stay.sum()), "silhouette": {str(k): v for k, v in sel_stay.items()}},
            "withdrawn_by_cluster": {str(int(g)): int((v["outcome"] == "Withdrawn").sum()) for g, v in ar.groupby("cluster")},
            "pca_explained": [float(v) for v in pca.explained_variance_ratio_]}
