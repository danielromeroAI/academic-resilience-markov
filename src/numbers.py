"""Writes outputs/numbers/results.tex: one LaTeX macro per reported number.

The manuscript must use these macros instead of typed numbers (Phase 5).
Macro names use letters only, as LaTeX requires.
"""
import json
from . import config


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def macros(R: dict) -> dict:
    co, e = R["cohort"], R["estimates"]
    m = {
        "NEnrolments": f"{co['n_enrolments']:,}", "NStudents": f"{co['n_students']:,}",
        "NRepeatEnrolments": str(co["n_repeat_enrolments"]), "NSections": str(co["n_sections"]),
        "NPassed": str(co["outcomes"]["Pass"]), "NFailed": str(co["outcomes"]["Fail"]),
        "NWithdrawn": str(co["outcomes"]["Withdrawn"]),
        "NAtRisk": str(co["atrisk_n"]), "PctAtRisk": pct(co["atrisk_n"] / co["n_enrolments"]),
        "NAtRiskPassed": str(co["atrisk_outcomes"]["Pass"]),
        "PctAtRiskPassed": pct(e["AtRisk->Pass"]["est"]),
        "PctPassFOne": pct(e["Abs:F1->Pass"]["est"]), "PctPassFTwo": pct(e["Abs:F2->Pass"]["est"]),
        "PctPassFThree": pct(e["Abs:F3->Pass"]["est"]),
        "PctWithdrawFTwo": pct(e["Abs:F2->Withdrawn"]["est"]),
        "PctPOneToFTwo": pct(e["T1:P1->F2"]["est"]), "PctFTwoToPThree": pct(e["T2:F2->P3"]["est"]),
        "PctFTwoToW": pct(e["T2:F2->W"]["est"]),
        "NWithdrawBetweenTwoThree": str(co["withdrawal_timing"]["between_cp2_cp3"]),
        "OrderGTwoStepOne": f"{R['order_test']['S1-S2-S3'][0]:.2f}",
        "ORDeficit": f"{R['recovery_checkpoint2']['odds_ratios']['gap_tenths'][0]:.2f}",
        "ORGPA": f"{R['recovery_checkpoint2']['odds_ratios']['gpa_z'][0]:.2f}",
        "NDownstream": str(R["downstream"]["n_linked"]),
    }
    m.update(phase12(R))
    m.update(phase345(R))
    m.update(revision(R))
    return m


def _p(p):
    return "$p < .001$" if p < 0.001 else "$p = " + f"{p:.3f}".lstrip("0") + "$"


def _ci(e, k, d=1):
    return f"[{pct(e[k]['lo'], d)}, {pct(e[k]['hi'], d)}]"


def phase12(R: dict) -> dict:
    """Macros for the Phase 1 (definitions, cohort) and Phase 2 (Markov) sentences."""
    from .markov import PATHS, path_name
    e, co, f, ev, g = R["estimates"], R["cohort"], R["flow"], R["evidence"], R["gpa_by_recovery"]
    lab = {"P1": "PG1", "F1": "FG1", "P2": "PG2", "F2": "FG2", "P3": "PG3", "F3": "FG3"}
    pname = lambda p: "START $\\to$ " + " $\\to$ ".join(lab[s] for s in p) + " $\\to$ Pass"
    imp = {p: e[f"PathImplied:{path_name(p)}"]["est"] for p in PATHS}
    obs = {p: e[f"PathObserved:{path_name(p)}"]["est"] for p in PATHS}
    top_i, top_o = max(imp, key=imp.get), max(obs, key=obs.get)
    ab, sec, ot, ph = R["absorption_from_start"], R["sections"], R["order_test"], R["period_homogeneity"]
    bp = R["by_period"]; se = R["sensitivity_first_enrolment"]
    N = co["n_enrolments"]
    m = {
        # Phase 1: cohort and definitions
        "NNonResilient": str(f["atrisk_failed"] + f["atrisk_withdrew"]),
        "NAtRiskFailed": str(f["atrisk_failed"]), "NAtRiskWithdrew": str(f["atrisk_withdrew"]),
        "NNeverAtRisk": str(f["never_atrisk"]),
        "NRecoveredByThree": str(f["atrisk_passed_recovered_by_cp3"]), "NRecoveredAtFinal": str(f["atrisk_passed_at_final"]),
        "CIAtRiskPassed": _ci(e, "AtRisk->Pass"),
        "PctPassedAll": pct(co["outcomes"]["Pass"] / N), "PctFailedAll": pct(co["outcomes"]["Fail"] / N),
        "PctWithdrawnAll": pct(co["outcomes"]["Withdrawn"] / N),
        "NGraded": str(ev["rounding"]["graded_enrolments"]),
        "NRoundingAgree": str(ev["rounding"]["status_agrees_with_half_up_rounding"]),
        "NPassBelowThree": str(ev["rounding"]["official_passes_with_unrounded_grade_2.95_to_2.99"]),
        "NGPAPairs": str(ev["gpa_timing"]["repeat_enrolment_pairs"]),
        "NGPAPairsEqual": str(ev["gpa_timing"]["PGA_INICIAL_equals_previous_PGA"]),
        "NWithdrawAfterPTwo": str(ev["withdrawal_last_assessed"].get("after_P2", 0)),
        "GPAResMean": f"{g['resilient']['mean']:.2f}", "GPAResSD": f"{g['resilient']['sd']:.2f}",
        "GPANonResMean": f"{g['non_resilient']['mean']:.2f}", "GPANonResSD": f"{g['non_resilient']['sd']:.2f}",
        "GPAWelchT": f"{g['welch_t']:.2f}", "GPAWelchDF": f"{g['welch_df']:.1f}", "GPAWelchP": _p(g["p"]),
        "GPACohenD": f"{g['cohen_d']:.2f}",
        # Phase 2: transitions (cluster bootstrap by student)
        "PctStartFOne": pct(e["T0:START->F1"]["est"]), "CIStartFOne": _ci(e, "T0:START->F1"),
        "PrStartPOne": f"{M(R, 'START', 'P1'):.2f}",
        "PctPOneToPTwo": pct(e["T1:P1->P2"]["est"]), "CIPOneToFTwo": _ci(e, "T1:P1->F2"),
        "PctFOneToFTwo": pct(e["T1:F1->F2"]["est"]), "PctFOneToPTwo": pct(e["T1:F1->P2"]["est"]),
        "CIFTwoToPThree": _ci(e, "T2:F2->P3"), "CIFTwoToW": _ci(e, "T2:F2->W"),
        "PctFTwoToFThree": pct(e["T2:F2->F3"]["est"]),
        "PctPTwoToPThree": pct(e["T2:P2->P3"]["est"]),
        "PctPThreeToPass": pct(e["T3:P3->Pass"]["est"]),
        "CIFThreeToPass": _ci(e, "T3:F3->Pass"),
        "PrPOneToFTwo": f"{e['T1:P1->F2']['est']:.2f}", "PrFTwoToPThree": f"{e['T2:F2->P3']['est']:.2f}",
        "CIPassFTwo": _ci(e, "Abs:F2->Pass"), "CIWithdrawFTwo": _ci(e, "Abs:F2->Withdrawn"),
        # absorption
        "PctAbsPass": pct(ab["Pass"]), "PctAbsFail": pct(ab["Fail"]), "PctAbsWithdrawn": pct(ab["Withdrawn"]),
        # pathways
        "PathImpliedTotal": f"{e['PathImplied:total']['est']:.3f}",
        "PathImpliedTotalCI": f"[{e['PathImplied:total']['lo']:.3f}, {e['PathImplied:total']['hi']:.3f}]",
        "PctPathImpliedTotal": pct(e["PathImplied:total"]["est"]), "PctPathObservedTotal": pct(e["PathObserved:total"]["est"]),
        "PctPathImpliedAtRisk": pct(e["PathImplied:total"]["est"] / (co["atrisk_n"] / N)),
        "PathTopImplied": pname(top_i), "PathTopImpliedPr": f"{imp[top_i]:.3f}",
        "PathTopObserved": pname(top_o), "PathTopObservedN": str(round(obs[top_o] * N)),
        # order and homogeneity tests
        "OrderGTwoA": f"{ot['S1-S2-S3'][0]:.2f}", "OrderDFA": str(ot["S1-S2-S3"][1]), "OrderPA": _p(ot["S1-S2-S3"][2]),
        "OrderGTwoB": f"{ot['S2-S3-S4'][0]:.2f}", "OrderDFB": str(ot["S2-S3-S4"][1]), "OrderPB": _p(ot["S2-S3-S4"][2]),
        "PctFTwoPassAfterFOne": pct(e["Hist:F2|F1->Pass"]["est"]), "PctFTwoPassAfterPOne": pct(e["Hist:F2|P1->Pass"]["est"]),
        "HomGTwoA": f"{ph['step1'][0]:.2f}", "HomPA": _p(ph["step1"][2]),
        "HomGTwoB": f"{ph['step2'][0]:.2f}", "HomPB": _p(ph["step2"][2]),
        "HomGTwoC": f"{ph['step3'][0]:.2f}", "HomPC": _p(ph["step3"][2]),
        "PctPOneToFTwoPre": pct(bp["2018-2019"]["T1:P1->F2"]["est"]), "PctPOneToFTwoRemote": pct(bp["2020-2021"]["T1:P1->F2"]["est"]),
        "PctPassFTwoPre": pct(bp["2018-2019"]["Abs:F2->Pass"]["est"]), "PctPassFTwoRemote": pct(bp["2020-2021"]["Abs:F2->Pass"]["est"]),
        # class sections
        "SecNFTwo": str(sec["permutation_F2"]["sections"]), "SecGTwoFTwo": f"{sec['permutation_F2']['G2']:.2f}",
        "SecPFTwo": _p(sec["permutation_F2"]["p_perm"]),
        "SecGTwoFOne": f"{sec['permutation_F1']['G2']:.2f}", "SecPFOne": _p(sec["permutation_F1"]["p_perm"]),
        "SecCIPassFTwo": "[" + ", ".join(pct(v) for v in sec["section_bootstrap"]["Abs:F2->Pass"]) + "]",
        "SecCIAtRiskPassed": "[" + ", ".join(pct(v) for v in sec["section_bootstrap"]["AtRisk->Pass"]) + "]",
        "SecICC": f"{sec['gee_F2']['within_section_correlation']:.2f}",
        # sensitivity: first enrolment per student
        "NFirstEnrolments": f"{se['n']:,}", "PctAtRiskPassedFirst": pct(se["AtRisk->Pass"]),
        "PctPOneToFTwoFirst": pct(se["T1:P1->F2"]),
        "NBoot": f"{R['meta']['n_boot']:,}",
        "NFOne": str(co["states"]["1"]["F1"]), "NFTwo": str(co["states"]["2"]["F2"]), "NFThree": str(co["states"]["3"]["F3"]),
        "PctFTwoPThreeAfterFOne": pct(e["Hist:F2|F1->P3"]["est"]), "PctFTwoPThreeAfterPOne": pct(e["Hist:F2|P1->P3"]["est"]),
        "GPAMean": f"{R['sample']['gpa_mean']:.2f}", "GPASD": f"{R['sample']['gpa_sd']:.2f}",

        "PctAtRiskPre": pct(R["sample"]["atrisk_share"]["2018-2019"]), "PctAtRiskRemote": pct(R["sample"]["atrisk_share"]["2020-2021"]),
    }
    # observed and chain-implied counts for each pathway, e.g. \PathObsPFP / \PathExpPFP for PG1-FG2-PG3
    for p in PATHS:
        code = "".join(s[0] for s in p)
        m[f"PathObs{code}"] = str(round(obs[p] * N))
        m[f"PathExp{code}"] = str(round(imp[p] * N))
    return m


def phase345(R: dict) -> dict:
    """Macros for Phase 3 (prediction, clustering) and Phase 4 (downstream course, sensitivity)."""
    P, Q, C, S = R["prediction"]["precourse"], R["prediction"]["checkpoint2"], R["clusters"], R["sensitivity"]
    o = P["odds_ratios"]
    orci = lambda v: f"{v[0]:.2f}, 95\\% CI [{v[1]:.2f}, {v[2]:.2f}]"
    aucs = [v["auc"][0] for v in P["models"].values()]
    accs = [v["accuracy"][0] for v in P["models"].values() if v["balanced_accuracy"][0] > 0.6]
    rc = R["recovery_checkpoint2"]
    d = R["downstream"]
    g = d["groups"]
    ou, oa, lg = d["ols_unadjusted"], d["ols_adjusted"], d["logit_adjusted"]
    kb, ka = "C(traj)[T.Recovered before final exam]", "C(traj)[T.Recovered at final exam]"
    k = C["profiles"]
    m = {
        # Phase 3: pre-course prediction
        "AUCPreLR": f"{P['models']['Logistic regression']['auc'][0]:.2f}",
        "AUCPreMin": f"{min(aucs):.2f}", "AUCPreMax": f"{max(aucs):.2f}",
        "AccPreMin": pct(min(accs)), "AccPreMax": pct(max(accs)),
        "AccPreLR": pct(P["models"]["Logistic regression"]["accuracy"][0]),
        "AUCPreGPA": f"{P['baseline_gpa_only']['auc'][0]:.2f}", "AccPreGPA": pct(P["baseline_gpa_only"]["accuracy"][0]),
        "PctMajority": pct(P["majority_share"]),
        "ORPreGPA": orci(o["gpa_z"]), "ORPreSPP": orci(o["spp"]), "ORPreProbation": orci(o["probation"]),
        "ORPreRepeat": orci(o["repeat"]), "PPreRepeat": _p(o["repeat"][3]),
        "NDistinguishedAtRisk": str(o["n_distinguished"]),
        "ORPreRepeatLate": orci(o["repeat_excluding_2018"]),
        "PctResRepeat": pct(o["resilience_by_repeat"]["1"]), "PctResFirst": pct(o["resilience_by_repeat"]["0"]),
        # Phase 3: checkpoint-2 prediction
        "NFTwoModel": str(Q["n"]),
        "AUCCPTwoGPA": f"{Q['gpa_only']['auc'][0]:.2f}", "AUCCPTwoPre": f"{Q['precourse_only']['auc'][0]:.2f}",
        "AUCCPTwoGrade": f"{Q['grade_only']['auc'][0]:.2f}", "AUCCPTwo": f"{Q['precourse_plus_grade']['auc'][0]:.2f}",
        "AccCPTwo": pct(Q["precourse_plus_grade"]["accuracy"][0]),
        "ORCPTwoDeficit": orci(rc["odds_ratios"]["gap_tenths"]), "ORCPTwoGPA": orci(rc["odds_ratios"]["gpa_z"]),
        "ORCPTwoEarly": orci(rc["odds_ratios"]["early_fail"]), "ORCPTwoEarlyAlone": orci(rc["or_early_fail_alone"]),
        "MeanCTwoAfterFOne": f"{rc['mean_C2_by_S1']['F1']:.2f}", "MeanCTwoAfterPOne": f"{rc['mean_C2_by_S1']['P1']:.2f}",
        # Phase 3: clusters
        "ClusterK": str(C["k"]), "ClusterSil": f"{C['silhouette']:.3f}",
        "ClusterARI": f"{C['selection'][str(C['k'])]['stability_ari'][0]:.3f}",
        "ClusterSilThree": f"{C['selection']['3']['silhouette']:.3f}",
        "ClusterARIThree": f"{C['selection']['3']['stability_ari'][0]:.3f}",
        "ClusterNOne": str(k["0"]["n"]), "ClusterNTwo": str(k["1"]["n"]),
        "ClusterOneLow": f"{min(k['0']['mean_C1'], k['0']['mean_C2'], k['0']['mean_C3']):.2f}",
        "ClusterOneHigh": f"{max(k['0']['mean_C1'], k['0']['mean_C2'], k['0']['mean_C3']):.2f}",
        "ClusterOnePass": pct(k["0"]["pass"]), "ClusterOneWithdrawn": pct(k["0"]["withdrawn"]),
        "ClusterTwoStart": f"{k['1']['mean_C1']:.2f}", "ClusterTwoEnd": f"{k['1']['mean_C3']:.2f}",
        "ClusterTwoPass": pct(k["1"]["pass"]), "ClusterTwoWithdrawn": pct(k["1"]["withdrawn"]),
        "ClusterTwoFail": pct(k["1"]["fail"]),
        # Phase 4: downstream course
        "NPassers": str(d["n_passers"]),
        "NDownNever": str(g["Never at risk"]["n"]), "NDownBefore": str(g["Recovered before final exam"]["n"]),
        "NDownFinal": str(g["Recovered at final exam"]["n"]),
        "DiffUnadjBefore": f"{ou[kb][0]:.2f}", "DiffUnadjFinal": f"{ou[ka][0]:.2f}",
        "DiffAdjBefore": f"{oa[kb][0]:.2f}, 95\\% CI [{oa[kb][1]:.2f}, {oa[kb][2]:.2f}]",
        "DiffAdjFinal": f"{oa[ka][0]:.2f}, 95\\% CI [{oa[ka][1]:.2f}, {oa[ka][2]:.2f}]",
        "ORPassBefore": orci(lg[kb]), "ORPassFinal": orci(lg[ka]),
        "PctDownPassNever": pct(g["Never at risk"]["pass"]), "PctDownPassBefore": pct(g["Recovered before final exam"]["pass"]),
        "PctDownPassFinal": pct(g["Recovered at final exam"]["pass"]),
        # Phase 4: sensitivity
        "SensResMin": pct(min(v["AtRisk->Pass"] for kk, v in S.items() if kk != "section_effects")),
        "SensResMax": pct(max(v["AtRisk->Pass"] for kk, v in S.items() if kk != "section_effects")),
        "SensPassFTwoMin": pct(min(v["Abs:F2->Pass"] for kk, v in S.items() if kk != "section_effects")),
        "SensPassFTwoMax": pct(max(v["Abs:F2->Pass"] for kk, v in S.items() if kk != "section_effects")),
        "NFOnePre": str(S["pre_pandemic"]["n_F1"]), "NFTwoPre": str(S["pre_pandemic"]["n_F2"]),
        "NFOneRemote": str(S["remote_hybrid"]["n_F1"]), "NFTwoRemote": str(S["remote_hybrid"]["n_F2"]),
        "PctRepeat": pct(R["sample"]["repeat_share"]),
    }
    return m


def revision(R: dict) -> dict:
    """Macros added in the November 2026 revision: depth of the deficit, graded chain, score-order
    benchmark, staged prediction, clusters without withdrawals, follow-up window of the next course."""
    G, P, C, d = R["graded"], R["prediction"], R["clusters"], R["downstream"]
    S, O, B, T = G["severity"], G["order_tests"], G["order_benchmark"], G["pass_by_state"]
    a, b, c_ = S["F2.5-2.9"], S["F2.0-2.4"], S["F<2.0"]
    ci = lambda v: f"[{pct(v[0])}, {pct(v[1])}]"
    pp = lambda p: "$p < .001$" if p < 0.001 else "$p = " + f"{p:.3f}".lstrip("0") + "$"
    bin_, gr = T["binary"], T["three_bands"]
    gaps = [abs(v["implied"] - v["observed"]) for k, v in gr.items() if not k.startswith("3:")]
    st = P["staged"]
    link = d["linkage_by_year_of_pass"]
    lk = lambda k: pct(link[k]["linked"] / link[k]["passers"])
    oa, os_ = d["ols_adjusted"], d["ols_adjusted_excluding_withdrawals"]
    kb, ka = "C(traj)[T.Recovered before final exam]", "C(traj)[T.Recovered at final exam]"
    ms, ww = B["mean_scores"], C["without_withdrawals"]
    og, ob = O["three_bands"], O["binary"]
    return {
        # depth of the deficit
        "SevNA": str(a["n"]), "SevNB": str(b["n"]), "SevNC": str(c_["n"]),
        "SevPassA": pct(a["pass"]), "SevPassB": pct(b["pass"]), "SevPassC": pct(c_["pass"]),
        "SevWithdrawC": pct(c_["withdrawn"]), "SevShareA": pct(a["share_of_resilient"]),
        "NResOneFail": str(S["failing_checkpoints"]["1"]["resilient"]),
        # score-order benchmark
        "BenchObs": pct(B["at_risk_and_passed"]["observed"]), "BenchNull": pct(B["at_risk_and_passed"]["benchmark"]),
        "BenchCI": ci(B["at_risk_and_passed"]["benchmark_ci"]), "NBenchPerm": f"{B['n_perm']:,}",
        # absorption implied by the chain with one failing state, against the observed shares
        "PctImpFOne": pct(bin_["1:F"]["implied"]), "PctImpFTwo": pct(bin_["2:F"]["implied"]),
        "CIPassFOne": ci(bin_["1:F"]["observed_ci"]), "CIImpFOne": ci(bin_["1:F"]["implied_ci"]),
        "GapFOne": f"{100 * (bin_['1:F']['implied'] - bin_['1:F']['observed']):.0f}",
        # graded chain
        "GrOrderGTwoA": f"{og['steps_1_to_3']['G2']:.2f}", "GrOrderDFA": str(og["steps_1_to_3"]["df"]),
        "GrOrderPA": pp(og["steps_1_to_3"]["p"]), "GrOrderPermA": pp(og["steps_1_to_3"]["p_perm"]),
        "GrOrderPermB": pp(og["steps_2_to_outcome"]["p_perm"]), "OrderPermB": pp(ob["steps_2_to_outcome"]["p_perm"]),
        "GrMaxGap": f"{100 * max(gaps):.0f}",
        "GrPassTwoA": pct(gr["2:F2.5-2.9"]["observed"]), "GrPassTwoB": pct(gr["2:F2.0-2.4"]["observed"]),
        "GrPassTwoC": pct(gr["2:F<2.0"]["observed"]),
        "GrPassOneA": pct(gr["1:F2.5-2.9"]["observed"]), "GrPassOneC": pct(gr["1:F<2.0"]["observed"]),
        # staged prediction for the whole class
        "AUCStagePre": f"{st['precourse']['auc'][0]:.2f}", "AUCStagePreGPA": f"{st['precourse']['gpa_only']['auc'][0]:.2f}",
        "AUCStageOne": f"{st['after_evaluation_1']['auc'][0]:.2f}", "AUCStageTwo": f"{st['after_evaluation_2']['auc'][0]:.2f}",
        # clusters
        "ClusterNStay": str(ww["n"]), "ClusterSilStayMax": f"{max(ww['silhouette'].values()):.3f}",
        "ClusterTwoNWithdrawn": str(C["withdrawn_by_cluster"]["1"]),
        # next course
        "PctLinkedEarly": lk("2018-2019"), "PctLinkedTwenty": lk("2020"), "PctLinkedLate": lk("2021"),
        "DownBoundBefore": f"{-oa[kb][1]:.2f}", "DownBoundFinal": f"{-oa[ka][1]:.2f}",
        "DiffAdjFinalStay": f"{os_[ka][0]:.2f}, 95\\% CI [{os_[ka][1]:.2f}, {os_[ka][2]:.2f}]",
        "NDownWithdrew": str(d["n_withdrew_next_course"]),
        # difficulty of the evaluations by period (graded enrolments)
        "MeanPOnePre": f"{ms['2018-2019']['P1']:.2f}", "MeanPTwoPre": f"{ms['2018-2019']['P2']:.2f}",
        "MeanPOneRemote": f"{ms['2020-2021']['P1']:.2f}", "MeanPTwoRemote": f"{ms['2020-2021']['P2']:.2f}",
    }


def M(R, i, j):
    return R["full_matrix"][i][j]


def run():
    R = json.loads(config.RESULTS_JSON.read_text())
    lines = ["% Generated by src/numbers.py from outputs/results.json. Do not edit by hand."]
    import re
    minus = lambda v: re.sub(r"(?<![\w$])-(?=\d)", "$-$", v)   # typographic minus for negative numbers
    lines += [f"\\newcommand{{\\{k}}}{{{minus(v)}}}" for k, v in sorted(macros(R).items())]
    (config.NUMBERS / "results.tex").write_text("\n".join(lines) + "\n")
