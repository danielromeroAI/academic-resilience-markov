"""Tables, number macros and figures of the alternative version (manuscript_EJEE_alt.tex).

Everything is read from outputs/results.json (key "risk") and data/derived/cohort_risk.csv, both
written by the analysis stage. Macro names start with Rk so they cannot collide with results.tex.
"""
import json
import numpy as np
import pandas as pd
from . import config

STATE_NAMES = {"L": "Low (0.8 or more)", "M": "Moderate (0.5 to 0.8)", "H": "High (0.2 to 0.5)", "V": "Severe (below 0.2)"}
SHORT = {"L": "Low", "M": "Moderate", "H": "High", "V": "Severe", "W": "Withdrawn"}
ORDER = ["L", "M", "H", "V"]


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def _ci(v, d=1):
    return f"[{pct(v[0], d)}, {pct(v[1], d)}]"


def _or(v):
    return f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"


def _p(p):
    return "$p < .001$" if p < 0.001 else "$p = " + f"{p:.3f}".lstrip("0") + "$"


def semester_label(p) -> str:
    p = int(p)
    return f"{p // 100}-{1 if p % 100 == 10 else 2}"


def _tab(header, rows, align):
    return "\n".join(["\\begin{tabular}{" + align + "}", "\\toprule", header + " \\\\", "\\midrule", *rows,
                      "\\bottomrule", "\\end{tabular}"])


# ---------------------------------------------------------------- tables
def exposure_table(K: dict) -> str:
    S = K["summary"]
    def row(name, v):
        return (f"{name} & {v['n']} & {pct(v['passed'])} {_ci(v['passed_ci'])} & {pct(v['expected_pass'])} & "
                f"{pct(v['failed'])} & {pct(v['withdrew'])} \\\\")
    rows = [row("All high-risk enrolments", S["all"]), "\\midrule",
            "\\multicolumn{6}{l}{\\textit{Evaluation at which high risk was reached}} \\\\"]
    rows += [row(f"\\quad Evaluation {k}", S["by_entry"][k]) for k in ("1", "2", "3")]
    rows += ["\\multicolumn{6}{l}{\\textit{Probability of passing at that moment}} \\\\",
             row("\\quad 0.2 to 0.5", S["by_severity"]["high"]), row("\\quad Below 0.2", S["by_severity"]["severe"]),
             "\\multicolumn{6}{l}{\\textit{Period}} \\\\"]
    rows += [row(f"\\quad {e.replace('-', '--')}", S["by_period"][e]) for e in sorted(S["by_period"])]
    return _tab("Group & n & Passed (\\%) [95\\% CI] & Expected (\\%) & Failed (\\%) & Withdrew (\\%)", rows, "lccccc")


def pass_by_state_table(K: dict) -> str:
    P = K["chain"]["pass_by_state"]
    cell = lambda v, w: f"{pct(v[w])} {_ci(v[w + '_ci'])}"
    rows = []
    for t in (1, 2, 3):
        for i, s in enumerate(ORDER):
            v = P[f"{t}:{s}"]
            rows.append(f"{t if i == 0 else ''} & {STATE_NAMES[s]} & {v['n']} & {cell(v, 'observed')} & {cell(v, 'implied')} \\\\")
        if t < 3:
            rows.append("\\addlinespace")
    return _tab("Evaluation & Risk state (probability of passing) & n & Observed (\\%) [95\\% CI] & Implied by the chain (\\%) [95\\% CI]",
                rows, "llccc")


def conditions_table(K: dict) -> str:
    Q = K["conditions"]
    r, w, n = Q["recovery"], Q["withdrawal"], Q["counts"]
    names = [("spp", "Funding: Ser Pilo Paga"), ("icetex", "Funding: ICETEX loan"), ("probation", "Standing: probation or related"),
             ("repeat", "Repeat attempt"), ("female", "Women"), ("low_stratum", "Socioeconomic strata 1 and 2"),
             ("remote", "Period 2020--2021")]
    rows = [f"Risk at entry (per unit of log odds) & {Q['n']} & {Q['events']} & {_or(r['logit_entry'])} & {_or(w['logit_entry'])} \\\\",
            f"Entry at evaluation 2 (reference: 1) & & & {_or(r['C(entry)[T.2]'])} & {_or(w['C(entry)[T.2]'])} \\\\",
            f"Entry at evaluation 3 (reference: 1) & & & {_or(r['C(entry)[T.3]'])} & {_or(w['C(entry)[T.3]'])} \\\\", "\\midrule"]
    rows += [f"{lab} & {n[k]['n']} & {n[k]['recovered']} & {_or(r[k])} & {_or(w[k])} \\\\" for k, lab in names]
    return _tab("Condition & High-risk enrolments & Recovered & Odds ratio of recovery & Odds ratio of withdrawal", rows, "lcccc")


def semesters_table(K: dict, c: pd.DataFrame) -> str:
    B = K["conditions"]["by_semester"]
    rows = []
    for p, sub in c.groupby("PERIODO"):
        b = B[str(p)]
        rows.append(f"{semester_label(p)} & {len(sub)} & {pct(sub['high_risk'].mean())} & {b['n']} & {b['observed']} & "
                    f"{b['expected']:.1f} & {b['ratio']:.2f} \\\\")
    tot = K["conditions"]
    rows += ["\\midrule", f"All & {len(c):,} & {pct(c['high_risk'].mean())} & {tot['n']} & {tot['events']} & "
                          f"{tot['expected']:.1f} & {tot['events'] / tot['expected']:.2f} \\\\"]
    return _tab("Semester & Enrolments & At high risk (\\%) & High-risk enrolments & Recovered & Expected & Ratio", rows, "lcccccc")


def model_table(K: dict) -> str:
    rows = []
    for t in ("1", "2", "3"):
        m = K["model"][t]; g = m["grade_at_half"]
        rows.append(f"{t} & {m['n']} & {m['coef'][0]:.2f} & {m['coef'][1]:.2f} & {m['coef'][2]:.2f} & {m['auc']:.3f} & ".replace("-", "$-$") +
                    f"{m['brier']:.3f} & {g['gpa_minus_1sd']:.2f} & {g['gpa_mean']:.2f} & {g['gpa_plus_1sd']:.2f} \\\\")
    head = ("Evaluation & n & Intercept & Cumulative grade & GPA (per SD) & AUC & Brier & "
            "GPA $-1$ SD & Mean GPA & GPA $+1$ SD")
    return _tab(head, rows, "lccccccccc")


def transitions_table(K: dict) -> str:
    T, n = K["chain"]["transitions"], K["chain"]["counts"]
    f = lambda x: "$-$" if x == 0 else ("$<$0.01" if x < 0.005 else f"{x:.2f}")
    rows = []
    for t in ("1", "2"):
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{From evaluation {t} to evaluation {int(t) + 1}}}}} \\\\")
        for s in ORDER:
            rows.append(f"\\quad {SHORT[s]} & {n[t][s]} & " + " & ".join(f(T[t][s][d]) for d in ORDER + ["W"]) + " \\\\")
    rows.append("\\midrule")
    rows.append("\\multicolumn{7}{l}{\\textit{From evaluation 3 to the outcome}} \\\\")
    rows.append(" & n & Passed & Failed & Withdrew & & \\\\")
    for s in ORDER:
        rows.append(f"\\quad {SHORT[s]} & {n['3'][s]} & " + " & ".join(f(T["3"][s][d]) for d in ("Pass", "Fail", "Withdrawn")) + " & & \\\\")
    return _tab("From state & n & Low & Moderate & High & Severe & Withdrawn", rows, "lcccccc")


def order_tests_table(K: dict) -> str:
    O = K["chain"]["order_tests"]
    names = [("two_states", "Two states (cut at 0.5)"), ("three_states", "Three states (cuts at 0.5 and 0.8)"),
             ("main", "Four states (cuts at 0.2, 0.5 and 0.8)"), ("quarters", "Four states (cuts at 0.25, 0.5 and 0.75)")]
    pf = lambda p: "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")
    cell = lambda v: f"{v['G2']:.2f} & {v['df']} & {pf(v['p'])} & {pf(v['p_perm'])}"
    rows = [f"{n} & {cell(O[k]['steps_1_to_3'])} & {cell(O[k]['steps_2_to_outcome'])} & {100 * O[k]['max_gap']:.1f} \\\\" for k, n in names]
    return "\n".join(["\\begin{tabular}{lccccccccc}", "\\toprule",
                      " & \\multicolumn{4}{c}{Evaluations 1 to 3} & \\multicolumn{4}{c}{Evaluation 2 to outcome} & \\\\",
                      "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
                      "Risk states & $G^2$ & df & $p$ & $p$ (perm.) & $G^2$ & df & $p$ & $p$ (perm.) & Largest gap \\\\", "\\midrule",
                      *rows, "\\bottomrule", "\\end{tabular}"])


def exposure_model_table(K: dict) -> str:
    o = K["exposure"]["odds_ratios"]
    names = [("gpa_z", "GPA at enrolment (per SD)"), ("spp", "Funding: Ser Pilo Paga"), ("icetex", "Funding: ICETEX loan"),
             ("probation", "Standing: probation or related"), ("repeat", "Repeat attempt"), ("female", "Women"),
             ("low_stratum", "Socioeconomic strata 1 and 2"), ("remote", "Period 2020--2021")]
    pf = lambda p: "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")
    return _tab("Variable & Odds ratio of reaching high risk [95\\% CI] & $p$",
                [f"{lab} & {_or(o[k])} & {pf(o[k][3])} \\\\" for k, lab in names], "lcc")


def sections_table(K: dict) -> str:
    B = K["conditions"]["by_section"]
    rows = []
    for i, (k, v) in enumerate(sorted(B.items()), start=1):
        rows.append(f"{semester_label(k.split('-')[0])} & {i} & {v['n']} & {v['observed']} & {v['expected']:.1f} & {v['ratio']:.2f} \\\\")
    return _tab("Semester & Class section & High-risk enrolments & Recovered & Expected & Ratio", rows, "lccccc")


def sensitivity_table(K: dict) -> str:
    s, pl, b = K["sensitivity"], K["summary"]["pass_line_rule"], K["benchmark"]
    row = lambda name, v: f"{name} & {v['n']} & {pct(v['share'])} & {pct(v['passed'])} \\\\"
    rows = [row("High risk below 0.5 (main definition)", s["threshold_0.5"]), row("High risk below 0.4", s["threshold_0.4"]),
            row("High risk below 0.6", s["threshold_0.6"]),
            row(f"First enrolment of each student ($n = {s['first_enrolment']['enrolments']}$)", s["first_enrolment"]), "\\midrule",
            f"Below the pass line at some evaluation (earlier rule) & {pl['at_risk']} & & \\\\",
            f"\\quad of which not at high risk & {pl['not_high_risk']} & & {pct(pl['not_high_risk_passed'])} \\\\",
            f"\\quad at high risk without being below the pass line & {pl['high_risk_not_at_risk']} & & \\\\", "\\midrule",
            f"Graded enrolments at high risk that passed, observed & & {pct(b['high_risk_and_passed']['observed'])} & \\\\",
            f"\\quad with the scores in random order [95\\% interval] & & {pct(b['high_risk_and_passed']['benchmark'])} "
            f"{_ci(b['high_risk_and_passed']['benchmark_ci'])} & \\\\"]
    return _tab("Definition & Enrolments & Share of enrolments (\\%) & Passed (\\%)", rows, "lccc")


def run_tables():
    R = json.loads(config.RESULTS_JSON.read_text())
    K = R["risk"]
    c = pd.read_csv(config.DERIVED / "cohort_risk.csv")
    out = {"exposure": exposure_table(K), "pass_by_state": pass_by_state_table(K), "conditions": conditions_table(K),
           "semesters": semesters_table(K, c), "model": model_table(K), "transitions": transitions_table(K),
           "order_tests": order_tests_table(K), "exposure_model": exposure_model_table(K),
           "sections": sections_table(K), "sensitivity": sensitivity_table(K)}
    for k, v in out.items():
        (config.TABLES / f"table_alt_{k}.tex").write_text(v + "\n")


# ---------------------------------------------------------------- number macros
def macros(R: dict) -> dict:
    K = R["risk"]
    S, C, Q, E, B, D, M, Z = (K["summary"], K["chain"], K["conditions"], K["exposure"], K["benchmark"],
                              K["next_course"], K["model"], K["sensitivity"])
    orci = lambda v: f"{v[0]:.2f}, 95\\% CI [{v[1]:.2f}, {v[2]:.2f}]"
    T, P, O = C["transitions"], C["pass_by_state"], C["order_tests"]
    ent, sev, per = S["by_entry"], S["by_severity"], S["by_period"]
    n = Q["counts"]
    rate = lambda k, other=False: pct(n[k]["recovered_other" if other else "recovered"] / n[k]["n_other" if other else "n"])
    sem = Q["by_semester"]
    top = max(sem, key=lambda k: sem[k]["ratio"])
    g = D["groups"]
    m = {
        # exposure and recovery
        "RkNHigh": str(S["high_risk_n"]), "RkPctHigh": pct(S["high_risk_share"]), "RkCIHigh": _ci(S["high_risk_ci"]),
        "RkNRec": str(S["high_risk_outcomes"]["Pass"]), "RkPctRec": pct(S["all"]["passed"]), "RkCIRec": _ci(S["all"]["passed_ci"]),
        "RkPctExp": pct(S["all"]["expected_pass"]),
        "RkNFail": str(S["high_risk_outcomes"]["Fail"]), "RkNWd": str(S["high_risk_outcomes"]["Withdrawn"]),
        "RkPctWd": pct(S["all"]["withdrew"]),
        "RkNNever": str(S["never_high_risk"]["n"]), "RkPctNeverPass": pct(S["never_high_risk"]["Pass"] / S["never_high_risk"]["n"]),
        "RkNEntryOne": str(ent["1"]["n"]), "RkNEntryTwo": str(ent["2"]["n"]), "RkNEntryThree": str(ent["3"]["n"]),
        "RkPctRecEntryOne": pct(ent["1"]["passed"]), "RkPctRecEntryTwo": pct(ent["2"]["passed"]),
        "RkPctRecEntryThree": pct(ent["3"]["passed"]),
        "RkNSevHigh": str(sev["high"]["n"]), "RkPctRecSevHigh": pct(sev["high"]["passed"]),
        "RkNSevere": str(sev["severe"]["n"]), "RkPctRecSevere": pct(sev["severe"]["passed"]),
        "RkPctWdSevere": pct(sev["severe"]["withdrew"]),
        "RkPctHighPre": pct(per["2018-2019"]["high_risk_share"]), "RkPctHighRemote": pct(per["2020-2021"]["high_risk_share"]),
        "RkPctRecPre": pct(per["2018-2019"]["passed"]), "RkPctRecRemote": pct(per["2020-2021"]["passed"]),
        "RkNLeftNext": str(S["rapidity"]["left_by_next_evaluation"]), "RkNLeftLater": str(S["rapidity"]["left_later"]),
        "RkNLeftFinal": str(S["rapidity"]["left_only_at_outcome"]),
        "RkNLineOnly": str(S["pass_line_rule"]["not_high_risk"]), "RkPctLineOnlyPass": pct(S["pass_line_rule"]["not_high_risk_passed"]),
        "RkNBoth": str(S["pass_line_rule"]["also_high_risk"]), "RkNRiskOnly": str(S["pass_line_rule"]["high_risk_not_at_risk"]),
        # risk model
        "RkAUCOne": f"{M['1']['auc']:.2f}", "RkAUCTwo": f"{M['2']['auc']:.2f}", "RkAUCThree": f"{M['3']['auc']:.2f}",
        "RkGradeHalfOneLow": f"{M['1']['grade_at_half']['gpa_minus_1sd']:.1f}",
        "RkGradeHalfOneMean": f"{M['1']['grade_at_half']['gpa_mean']:.1f}",
        "RkGradeHalfTwoMean": f"{M['2']['grade_at_half']['gpa_mean']:.1f}",
        "RkGradeHalfThreeMean": f"{M['3']['grade_at_half']['gpa_mean']:.1f}",
        "RkNFolds": str(K["definition"]["folds"]), "RkNRepeats": str(K["definition"]["repeats"]),
        # chain
        "RkOrderGTwoA": f"{O['main']['steps_1_to_3']['G2']:.2f}", "RkOrderDFA": str(O["main"]["steps_1_to_3"]["df"]),
        "RkOrderPA": _p(O["main"]["steps_1_to_3"]["p"]), "RkOrderPermA": _p(O["main"]["steps_1_to_3"]["p_perm"]),
        "RkOrderPB": _p(O["main"]["steps_2_to_outcome"]["p"]), "RkOrderPermB": _p(O["main"]["steps_2_to_outcome"]["p_perm"]),
        "RkQuartPermA": _p(O["quarters"]["steps_1_to_3"]["p_perm"]), "RkQuartPermB": _p(O["quarters"]["steps_2_to_outcome"]["p_perm"]),
        "RkMaxGap": f"{100 * C['max_gap']:.1f}", "RkQuartMaxGap": f"{100 * O['quarters']['max_gap']:.1f}",
        "RkTwoStateGap": f"{100 * O['two_states']['max_gap']:.1f}",
        "RkPctResObs": pct(C["resilience_observed"]), "RkPctResImp": pct(C["resilience_implied"]),
        "RkCIResImp": _ci(C["resilience_implied_ci"]),
        "RkPctMOneToL": pct(T["1"]["M"]["L"]), "RkPctHOneOut": pct(T["1"]["H"]["L"] + T["1"]["H"]["M"]),
        "RkPctHOneToV": pct(T["1"]["H"]["V"]), "RkPctVTwoToW": pct(T["2"]["V"]["W"]), "RkPctHTwoToW": pct(T["2"]["H"]["W"]),
        "RkPctLOneStay": pct(T["1"]["L"]["L"]),
        "RkPassLThree": pct(P["3:L"]["observed"]), "RkPassMTwo": pct(P["2:M"]["observed"]), "RkPassHTwo": pct(P["2:H"]["observed"]),
        "RkPassVTwo": pct(P["2:V"]["observed"]), "RkPassHOne": pct(P["1:H"]["observed"]), "RkPassVOne": pct(P["1:V"]["observed"]),
        "RkPassHThree": pct(P["3:H"]["observed"]), "RkNVTwo": str(P["2:V"]["n"]),
        # conditions of recovery
        "RkOREntry": orci(Q["recovery"]["logit_entry"]), "RkORSPP": orci(Q["recovery"]["spp"]),
        "RkORICETEX": orci(Q["recovery"]["icetex"]), "RkORFemale": orci(Q["recovery"]["female"]),
        "RkORRepeat": orci(Q["recovery"]["repeat"]), "RkORRemote": orci(Q["recovery"]["remote"]),
        "RkORProbation": orci(Q["recovery"]["probation"]), "RkORStratum": orci(Q["recovery"]["low_stratum"]),
        "RkORWdFemale": orci(Q["withdrawal"]["female"]),
        "RkORSPPSec": orci(Q["recovery_section_gee"]["spp"]), "RkORFemaleSec": orci(Q["recovery_section_gee"]["female"]),
        "RkNFemale": str(n["female"]["n"]), "RkPctRecFemale": rate("female"), "RkPctRecMale": rate("female", True),
        "RkNSPP": str(n["spp"]["n"]), "RkPctRecSPP": rate("spp"), "RkPctRecNoSPP": rate("spp", True),
        "RkNExpected": f"{Q['expected']:.1f}",
        "RkSemChi": f"{Q['semester_test'][0]:.2f}", "RkSemDF": str(Q["semester_test"][1]), "RkSemP": _p(Q["semester_test"][2]),
        "RkRatioMin": f"{min(v['ratio'] for v in sem.values()):.2f}", "RkRatioMax": f"{sem[top]['ratio']:.2f}",
        "RkTopSemester": semester_label(top), "RkObsTop": str(sem[top]["observed"]), "RkExpTop": f"{sem[top]['expected']:.1f}",
        "RkNSecHigh": str(len(Q["by_section"])), "RkSecRatioMin": f"{Q['section_ratio_range'][0]:.2f}",
        "RkSecRatioMax": f"{Q['section_ratio_range'][1]:.2f}", "RkSecP": _p(Q["section_perm_p"]),
        # exposure
        "RkORExpGPA": orci(E["odds_ratios"]["gpa_z"]), "RkORExpProbation": orci(E["odds_ratios"]["probation"]),
        "RkORExpRepeat": orci(E["odds_ratios"]["repeat"]), "RkORExpRemote": orci(E["odds_ratios"]["remote"]),
        "RkORExpFemale": orci(E["odds_ratios"]["female"]), "RkORExpSPP": orci(E["odds_ratios"]["spp"]),
        "RkSecShareMin": pct(E["share_range"][0]), "RkSecShareMax": pct(E["share_range"][1]),
        "RkNSecBig": str(E["sections_20_or_more"]), "RkSecExpP": _p(E["section_perm_p"]),
        # benchmark
        "RkBenchObs": pct(B["high_risk_and_passed"]["observed"]), "RkBenchNull": pct(B["high_risk_and_passed"]["benchmark"]),
        "RkBenchCI": _ci(B["high_risk_and_passed"]["benchmark_ci"]), "RkNPerm": f"{B['n_perm']:,}",
        # next course
        "RkNLinked": str(D["n_linked"]), "RkNDownRec": str(g["recovered"]["n"]), "RkNDownNever": str(g["never_high_risk"]["n"]),
        "RkDiffUnadj": f"{D['grade_unadjusted'][0]:.2f}", "RkDiffAdj": orci(D["grade_adjusted"]),
        "RkORDownPass": orci(D["pass_adjusted"]),
        "RkPctAgainRec": pct(g["recovered"]["high_risk_again"]), "RkPctAgainNever": pct(g["never_high_risk"]["high_risk_again"]),
        "RkORAgainExposure": orci(D["exposure_or"]), "RkNHighNext": str(D["high_risk_next_n"]),
        "RkNHighNextRec": str(D["again"]["recovered"]["n"]), "RkPctRecAgainRec": pct(D["again"]["recovered"]["passed"]),
        "RkPctRecAgainNever": pct(D["again"]["never_high_risk"]["passed"]),
        # sensitivity
        "RkNHighForty": str(Z["threshold_0.4"]["n"]), "RkPctRecForty": pct(Z["threshold_0.4"]["passed"]),
        "RkNHighSixty": str(Z["threshold_0.6"]["n"]), "RkPctRecSixty": pct(Z["threshold_0.6"]["passed"]),
        "RkPctHighFirst": pct(Z["first_enrolment"]["share"]), "RkPctRecFirst": pct(Z["first_enrolment"]["passed"]),
    }
    return m


def run_numbers():
    import re
    R = json.loads(config.RESULTS_JSON.read_text())
    minus = lambda v: re.sub(r"(?<![\w$])-(?=\d)", "$-$", v)
    lines = ["% Generated by src/alt.py from outputs/results.json. Do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{minus(v)}}}" for k, v in sorted(macros(R).items())]
    (config.NUMBERS / "results_alt.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- figures
def run_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, PathPatch
    from matplotlib.path import Path
    from .figures import _save, BLUE, ORANGE, GRAY, INK, INK2
    R = json.loads(config.RESULTS_JSON.read_text())
    K = R["risk"]
    c = pd.read_csv(config.DERIVED / "cohort_risk.csv")
    RED, AMBER, LIGHT = "#b5482a", "#d9a441", "#8fb3d9"

    # Figure: probability of passing along the course for high-risk enrolments, by outcome
    hr = c[c["high_risk"]]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (o, name, col) in zip(axs, [("Pass", "Recovered: passed", BLUE), ("Fail", "Failed", ORANGE), ("Withdrawn", "Withdrew", "#6b6a66")]):
        d = hr[hr["outcome"] == o]
        Pm = d[["p1", "p2", "p3"]].to_numpy()
        for row in Pm:
            ax.plot([1, 2, 3], row, color=col, lw=0.5, alpha=0.18)
        k = (~np.isnan(Pm)).sum(axis=0)
        mean = np.where(k >= 10, np.nanmean(Pm, axis=0), np.nan)
        ax.plot([1, 2, 3], mean, color=INK, lw=2)
        ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
        ax.set_title(f"{name} (n = {len(d)})", fontsize=8, loc="left", color=INK)
        ax.set_xticks([1, 2, 3]); ax.set_xlabel("Evaluation"); ax.set_ylim(0, 1); ax.set_xlim(0.8, 3.2)
    axs[0].set_ylabel("Estimated probability of passing")
    fig.tight_layout(); _save(fig, "fig_alt_curves")

    # Figure: flows across risk states
    col = {"START": "#6b6a66", "L": BLUE, "M": LIGHT, "H": AMBER, "V": RED, "W": GRAY, "Pass": BLUE, "Fail": ORANGE, "Withdrawn": GRAY}
    lab = {"START": "Enrolled", "L": "Low", "M": "Moderate", "H": "High", "V": "Severe", "W": "Withdrawn",
           "Pass": "Passed", "Fail": "Failed", "Withdrawn": "Withdrawn"}
    d = c.copy(); d["R0"] = "START"; d["R4"] = d["outcome"]
    cols = [["START"], ["L", "M", "H", "V", "W"], ["L", "M", "H", "V", "W"], ["L", "M", "H", "V", "W"], ["Pass", "Fail", "Withdrawn"]]
    keys = ["R0", "R1", "R2", "R3", "R4"]
    N, gap, width = len(d), 34, 0.16
    H = N + 4 * gap
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    pos = {}
    for ci, (cl, key) in enumerate(zip(cols, keys)):
        counts, y = d[key].value_counts(), H
        for s in cl:
            n = int(counts.get(s, 0))
            if n == 0:
                continue
            y0 = y - n
            pos[(ci, s)] = [y0, y, 0, 0]
            ax.add_patch(Rectangle((ci - width / 2, y0), width, n, color=col[s], lw=0))
            if ci == 0:
                ax.text(ci - width / 2 - 0.04, y0 + n / 2, f"{lab[s]}\n{n}", ha="right", va="center", fontsize=7.5, color=INK)
            elif ci == 4:
                ax.text(ci + width / 2 + 0.04, y0 + n / 2, f"{lab[s]}\n{n}", ha="left", va="center", fontsize=7.5, color=INK)
            elif s == "L":
                ax.text(ci, y0 + n / 2, f"{lab[s]}\n{n}", ha="center", va="center", fontsize=7.5, color="white")
            else:
                ax.text(ci + width / 2 + 0.03, y0 + n / 2, f"{lab[s]} {n}", ha="left", va="center", fontsize=6.5, color=INK)
            y = y0 - gap
    for ci in range(4):
        fl = d.groupby([keys[ci], keys[ci + 1]]).size()
        for s in cols[ci]:
            for t in cols[ci + 1]:
                n = int(fl.get((s, t), 0))
                if n == 0:
                    continue
                src, dst = pos[(ci, s)], pos[(ci + 1, t)]
                st = src[1] - src[2]; sb = st - n; src[2] += n
                dt = dst[1] - dst[3]; db = dt - n; dst[3] += n
                x0, x1 = ci + width / 2, ci + 1 - width / 2; xm = (x0 + x1) / 2
                verts = [(x0, st), (xm, st), (xm, dt), (x1, dt), (x1, db), (xm, db), (xm, sb), (x0, sb), (x0, st)]
                codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
                ax.add_patch(PathPatch(Path(verts, codes), facecolor=col[s], alpha=0.28, lw=0))
    for ci, t in enumerate(["Course start", "Evaluation 1\n(25%)", "Evaluation 2\n(50%)", "Evaluation 3\n(80%)", "Official outcome\n(100%)"]):
        ax.text(ci, H + 50, t, ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xlim(-0.55, 4.75); ax.set_ylim(-40, H + 150); ax.axis("off")
    _save(fig, "fig_alt_flows")

    # Figure: observed against expected recoveries by semester and by class section
    Q = K["conditions"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    sem = sorted(Q["by_semester"].items())
    x = np.arange(len(sem))
    ax.bar(x - 0.19, [v["expected"] for _, v in sem], 0.38, color="#c9c8c3", label="Expected from the risk at entry")
    ax.bar(x + 0.19, [v["observed"] for _, v in sem], 0.38, color=BLUE, label="Observed")
    ax.set_xticks(x); ax.set_xticklabels([semester_label(k) for k, _ in sem], fontsize=7, rotation=45)
    ax.set_ylim(0, 1.35 * max(max(v["observed"], v["expected"]) for _, v in sem))
    ax.set_ylabel("Recovered enrolments"); ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("(a) By semester", fontsize=9, loc="left", color=INK)
    ax = axs[1]
    sec = sorted(Q["by_section"].items(), key=lambda kv: kv[1]["ratio"])
    y = np.arange(len(sec))
    ax.axvline(1.0, color=INK2, lw=0.8, ls="--")
    ax.scatter([v["ratio"] for _, v in sec], y, s=[6 * v["n"] for _, v in sec], color=BLUE, alpha=0.8, lw=0)
    ax.set_yticks(y); ax.set_yticklabels([f"{semester_label(k.split('-')[0])} (n={v['n']})" for k, v in sec], fontsize=6.5)
    ax.set_xlabel("Observed / expected recoveries"); ax.set_xlim(0, max(2.5, max(v["ratio"] for _, v in sec) + 0.2))
    ax.set_title("(b) By class section", fontsize=9, loc="left", color=INK)
    fig.tight_layout(w_pad=1.5); _save(fig, "fig_alt_ratios")
