"""Runs every analysis and writes outputs/results.json (the only source of reported numbers)."""
import json
import numpy as np
import pandas as pd
from . import config, data_io, cohort, markov, models, evidence, predict, clusters, sensitivity, graded, risk


def run(n_boot: int = config.N_BOOT, n_boot_period: int = config.N_BOOT_PERIOD) -> dict:
    raw = data_io.course_records()
    c = cohort.build_cohort(raw)
    c.to_csv(config.DERIVED / "cohort_states.csv", index=False)
    R = {"meta": {"data_sha256": config.DATA_SHA256, "seed": config.SEED, "n_boot": n_boot,
                  "pass_threshold": config.PASS_THRESHOLD}}

    # cohort description
    R["cohort"] = {
        "n_enrolments": int(len(c)), "n_students": int(c["sid"].nunique()),
        "n_repeat_enrolments": int(len(c) - c["sid"].nunique()), "n_sections": int(c.groupby(["PERIODO", "COD_CLASE"]).ngroups),
        "outcomes": c["outcome"].value_counts().to_dict(),
        "atrisk_n": int(c["atrisk"].sum()), "atrisk_outcomes": c.loc[c["atrisk"], "outcome"].value_counts().to_dict(),
        "states": {t: c[f"S{t}"].value_counts().to_dict() for t in (1, 2, 3)},
        "withdrawal_timing": {
            "before_cp1": int(((c.outcome == "Withdrawn") & (c.S1 == "W")).sum()),
            "between_cp1_cp2": int(((c.outcome == "Withdrawn") & (c.S1 != "W") & (c.S2 == "W")).sum()),
            "between_cp2_cp3": int(((c.outcome == "Withdrawn") & (c.S2 != "W") & (c.S3 == "W")).sum()),
            "after_cp3": int(((c.outcome == "Withdrawn") & (c.S3 != "W")).sum())},
        "official_pass_below_3": int(((c.outcome == "Pass") & (c.CF < 3.0)).sum()),
    }

    # Phase 1: evidence for the definitions and the cohort flow
    R["evidence"] = evidence.run(c)
    ar = c[c["atrisk"]]
    R["flow"] = {"records": int(len(raw)), "enrolments": int(len(c)), "students": int(c["sid"].nunique()),
                 "first_enrolments": int(c["sid"].nunique()), "repeat_enrolments": int(len(c) - c["sid"].nunique()),
                 "atrisk": int(len(ar)), "never_atrisk": int((~c["atrisk"]).sum()),
                 "atrisk_passed": int((ar["outcome"] == "Pass").sum()), "atrisk_failed": int((ar["outcome"] == "Fail").sum()),
                 "atrisk_withdrew": int((ar["outcome"] == "Withdrawn").sum()),
                 "atrisk_passed_recovered_by_cp3": int(((ar["outcome"] == "Pass") & (ar["S3"] == "P3")).sum()),
                 "atrisk_passed_at_final": int(((ar["outcome"] == "Pass") & (ar["S3"] == "F3")).sum())}
    R["gpa_by_recovery"] = models.gpa_by_recovery(c)
    R["sample"] = {"gpa_mean": float(c["PGA_INICIAL"].mean()), "gpa_sd": float(c["PGA_INICIAL"].std()),
                   "atrisk_share": c.groupby("era")["atrisk"].mean().astype(float).to_dict(),
                   "repeat_share": float(models._repeat(c).mean())}

    # transitions with cluster bootstrap by student
    point, ci = markov.cluster_bootstrap(c, n_boot, config.SEED)
    R["estimates"] = {k: {"est": v, "lo": ci[k][0], "hi": ci[k][1]} for k, v in point.items()}
    R["transition_counts"] = {t: markov.transition_counts(c, t).to_dict("index") for t in (1, 2, 3)}
    M = markov.full_matrix(c)
    B = markov.absorption(M)
    R["absorption_from_start"] = B.loc["START"].to_dict()
    R["absorption_by_state"] = B.to_dict("index")
    R["order_test"] = {"S1-S2-S3": markov.order_test(c, 1), "S2-S3-S4": markov.order_test(c, 2)}
    R["period_homogeneity"] = {f"step{t}": markov.homogeneity_test(c, t) for t in (1, 2, 3)}
    R["by_period"] = {}
    for e, sub in c.groupby("era"):
        p, pci = markov.cluster_bootstrap(sub, n_boot_period, config.SEED)
        R["by_period"][e] = {"n": int(len(sub)),
                             **{k: {"est": p[k], "lo": pci[k][0], "hi": pci[k][1]} for k in
                                ("Abs:F1->Pass", "Abs:F2->Pass", "Abs:F3->Pass", "Abs:F2->Withdrawn", "T1:P1->F2", "Start->Pass")}}

    # Phase 2: class-section heterogeneity
    R["sections"] = {
        "permutation_F2": markov.section_permutation_test(c, "F2", 2, seed=config.SEED),
        "permutation_F1": markov.section_permutation_test(c, "F1", 1, seed=config.SEED),
        "section_bootstrap": {k: list(v) for k, v in markov.section_bootstrap(
            c, ["Abs:F2->Pass", "Abs:F2->Withdrawn", "T2:F2->W", "T2:F2->P3", "AtRisk->Pass"], n_boot, config.SEED).items()},
        "gee_F2": models.recovery_section_gee(c)}
    R["full_matrix"] = M.to_dict("index")

    # depth of the deficit: severity of the adversity, graded chain, score-order benchmark
    R["graded"] = graded.run(c, n_boot)

    # alternative version of the paper: recovery under risk (manuscript_EJEE_alt.tex)
    R["risk"], cr = risk.run(c, n_boot)
    cr.to_csv(config.DERIVED / "cohort_risk.csv", index=False)

    # models
    R["recovery_checkpoint2"] = models.recovery_at_checkpoint2(c)
    ds, linked = models.downstream(c, data_io.downstream_records())
    rng = np.random.default_rng(config.SEED)
    for g, v in linked.groupby("traj", observed=True):
        pv, gv = [], []
        for _ in range(n_boot):
            s = v.iloc[rng.integers(0, len(v), len(v))]
            pv.append(s["qpass"].mean()); gv.append(s["NOTA_RELATIVA"].mean())
        ds["groups"][g]["pass_ci"] = [float(np.percentile(pv, 2.5)), float(np.percentile(pv, 97.5))]
        ds["groups"][g]["grade_ci"] = [float(np.percentile(gv, 2.5)), float(np.percentile(gv, 97.5))]
    R["downstream"] = ds
    linked.to_csv(config.DERIVED / "downstream_linked.csv", index=False)

    # sensitivity: first enrolment per student
    first = c.sort_values("PERIODO").groupby("sid").head(1)
    R["sensitivity_first_enrolment"] = {"n": int(len(first)), **markov.quantities(markov._arrays(first))}

    # de-identified aggregate file for the data availability statement: transition counts by period
    rows = []
    for era, sub in c.groupby("era"):
        for j, n in sub["S1"].value_counts().items():
            rows.append({"period": era, "step": 0, "from": "START", "to": j, "n": int(n)})
        for t in (1, 2, 3):
            for (i, j), n in sub.groupby([f"S{t}", f"S{t+1}"]).size().items():
                rows.append({"period": era, "step": t, "from": i, "to": j, "n": int(n)})
    pd.DataFrame(rows).sort_values(["period", "step", "from", "to"]).to_csv(
        config.ROOT / "outputs" / "aggregate_transition_counts.csv", index=False)

    config.RESULTS_JSON.write_text(json.dumps(R, indent=1, sort_keys=True, default=str))
    return R


def run_models() -> dict:
    """Phase 3 (prediction, clustering) and Phase 4 (sensitivity); adds to results.json.
    A separate stage so each stage stays short on slower computers."""
    raw = data_io.course_records()
    c = cohort.build_cohort(raw)
    R = json.loads(config.RESULTS_JSON.read_text())
    R["prediction"] = predict.run(c)
    R["clusters"] = clusters.run(c)
    R["sensitivity"] = sensitivity.run(raw, c)
    config.RESULTS_JSON.write_text(json.dumps(R, indent=1, sort_keys=True, default=str))
    return R
