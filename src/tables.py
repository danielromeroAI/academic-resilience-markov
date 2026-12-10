"""LaTeX tables generated from data/derived and outputs/results.json."""
import json
import pandas as pd
from . import config, data_io, models


def _pct(x):
    return f"{100 * x:.1f}"


def sample_table(c: pd.DataFrame) -> str:
    socio = data_io.socio_records()
    rows = []
    def col(sub):
        s = socio[socio["sid"].isin(sub["sid"])]
        out = sub["outcome"].value_counts(normalize=True)
        standing = sub["ESTADO_ACADEMICO"].map(
            lambda v: "Normal" if v == "Normal" else "Distinguished" if v == "Estudiante Distinguido" else "Probation or out of program")
        return {
            "Enrolments": f"{len(sub):,}", "Students": f"{sub['sid'].nunique():,}",
            "Repeat enrolments (\\%)": _pct(models._repeat(sub).mean()),
            "GPA at enrolment, mean (SD)": f"{sub['PGA_INICIAL'].mean():.2f} ({sub['PGA_INICIAL'].std():.2f})",
            "Women (\\% of students)": _pct((s["GENERO"] == "F").mean()),
            "Standing: Normal (\\%)": _pct((standing == "Normal").mean()),
            "Standing: Distinguished (\\%)": _pct((standing == "Distinguished").mean()),
            "Standing: probation or out of program (\\%)": _pct((standing == "Probation or out of program").mean()),
            "Funding: Ser Pilo Paga (\\%)": _pct((sub["FINANCIAMIENTO_SEMESTRE"] == "Ser Pilo Paga").mean()),
            "Funding: ICETEX loan (\\%)": _pct((sub["FINANCIAMIENTO_SEMESTRE"] == "ICETEX").mean()),
            "Funding: scholarships incl. Generaci\\'on E (\\%)": _pct(sub["FINANCIAMIENTO_SEMESTRE"].isin(["Beca Empresarial/Institucional", "GEN E"]).mean()),
            "Funding: other (\\%)": _pct((sub["FINANCIAMIENTO_SEMESTRE"] == "Otro tipo de financiacion").mean()),
            "At risk at one or more checkpoints (\\%)": _pct(sub["atrisk"].mean()),
            "Outcome: passed (\\%)": _pct(out.get("Pass", 0)), "Outcome: failed (\\%)": _pct(out.get("Fail", 0)),
            "Outcome: withdrew (\\%)": _pct(out.get("Withdrawn", 0)),
            **{f"Mean score, {name}": f"{sub.loc[sub['outcome'] != 'Withdrawn', col_].mean():.2f}"
               for col_, name in zip(config.SCORE_COLUMNS, ("evaluation 1", "evaluation 2", "evaluation 3", "final examination"))},
        }
    cols = {"2018--2019": col(c[c["era"] == "2018-2019"]), "2020--2021": col(c[c["era"] == "2020-2021"]), "All": col(c)}
    lines = ["\\begin{tabular}{lccc}", "\\toprule", " & 2018--2019 & 2020--2021 & All \\\\", "\\midrule"]
    for k in cols["All"]:
        lines.append(f"{k} & {cols['2018--2019'][k]} & {cols['2020--2021'][k]} & {cols['All'][k]} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def transition_table(R: dict) -> str:
    e = R["estimates"]; n = R["cohort"]["states"]
    f = lambda k: f"{e[k]['est']:.3f} [{e[k]['lo']:.3f}, {e[k]['hi']:.3f}]"
    lines = ["\\begin{tabular}{llccc}", "\\toprule", "Step & From state (n) & To passing & To failing & To withdrawn \\\\", "\\midrule"]
    for t, nxt, lab in [(1, 2, "Checkpoint 1 $\\to$ 2"), (2, 3, "Checkpoint 2 $\\to$ 3"), (3, 4, "Checkpoint 3 $\\to$ outcome")]:
        for i, s in enumerate((f"P{t}", f"F{t}")):
            p, fl, w = ((f"T{t}:{s}->Pass", f"T{t}:{s}->Fail", f"T{t}:{s}->Withdrawn") if t == 3
                        else (f"T{t}:{s}->P{nxt}", f"T{t}:{s}->F{nxt}", f"T{t}:{s}->W"))
            name = "Passing" if s.startswith("P") else "Failing"
            lines.append(f"{lab if i == 0 else ''} & {name} ({n[str(t)][s]}) & {f(p)} & {f(fl)} & {f(w)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def transition_matrix_table(R: dict) -> str:
    """Matrix layout used in the manuscript (rows: START and checkpoint states; columns: next states)."""
    M = R["full_matrix"]
    rows = ["START", "P1", "F1", "P2", "F2", "P3", "F3"]
    cols = ["P1", "F1", "P2", "F2", "P3", "F3", "Pass", "Fail", "Withdrawn"]
    lab = {"START": "START", "P1": "PG1", "F1": "FG1", "P2": "PG2", "F2": "FG2", "P3": "PG3", "F3": "FG3",
           "Pass": "P", "Fail": "F", "Withdrawn": "D"}
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "From & " + " & ".join(lab[c] for c in cols) + " \\\\", "\\midrule"]
    for r in rows:
        cells = [("$<$0.01" if M[r][c] < 0.005 else f"{M[r][c]:.2f}") if M[r][c] > 0 else "$-$" for c in cols]
        lines.append(f"{lab[r]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def pathways_table(R: dict) -> str:
    from .markov import PATHS, path_name
    e, N = R["estimates"], R["cohort"]["n_enrolments"]
    lab = {"P1": "PG1", "F1": "FG1", "P2": "PG2", "F2": "FG2", "P3": "PG3", "F3": "FG3"}
    rows = sorted(PATHS, key=lambda p: -e[f"PathImplied:{path_name(p)}"]["est"])
    lines = ["\\begin{tabular}{lccc}", "\\toprule", "Pathway & Implied probability & 95\\% CI & Observed (n) \\\\", "\\midrule"]
    for p in rows:
        k = path_name(p); i, o = e[f"PathImplied:{k}"], e[f"PathObserved:{k}"]
        name = "START $\\to$ " + " $\\to$ ".join(lab[s] for s in p) + " $\\to$ Pass"
        lines.append(f"{name} & {i['est']:.4f} & [{i['lo']:.3f}, {i['hi']:.3f}] & {round(o['est'] * N)} \\\\")
    i, o = e["PathImplied:total"], e["PathObserved:total"]
    lines += ["\\midrule", f"Total resilience probability & {i['est']:.4f} & [{i['lo']:.3f}, {i['hi']:.3f}] & {round(o['est'] * N)} \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def flow_table(R: dict) -> str:
    f = R["flow"]
    rows = [("Enrolment records in the Data Analysis course, 2018-1 to 2021-3", f"{f['enrolments']:,}"),
            ("\\quad Students (first enrolments)", f"{f['students']:,}"),
            ("\\quad Repeat enrolments by the same students", f"{f['repeat_enrolments']:,}"),
            ("Never in a failing state at checkpoints 1--3", f"{f['never_atrisk']:,}"),
            ("At risk (failing at one or more checkpoints)", f"{f['atrisk']:,}"),
            ("\\quad Passed (resilient)", f"{f['atrisk_passed']:,}"),
            ("\\qquad Passing again by checkpoint 3", f"{f['atrisk_passed_recovered_by_cp3']:,}"),
            ("\\qquad Passing only after the final examination", f"{f['atrisk_passed_at_final']:,}"),
            ("\\quad Failed", f"{f['atrisk_failed']:,}"),
            ("\\quad Withdrew", f"{f['atrisk_withdrew']:,}")]
    lines = ["\\begin{tabular}{lr}", "\\toprule", "Group & n \\\\", "\\midrule"]
    lines += [f"{a} & {b} \\\\" for a, b in rows] + ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def run():
    R = json.loads(config.RESULTS_JSON.read_text())
    c = pd.read_csv(config.DERIVED / "cohort_states.csv")
    (config.TABLES / "table_sample.tex").write_text(sample_table(c) + "\n")
    (config.TABLES / "table_transitions.tex").write_text(transition_table(R) + "\n")
    (config.TABLES / "table_transition_matrix.tex").write_text(transition_matrix_table(R) + "\n")
    (config.TABLES / "table_pathways.tex").write_text(pathways_table(R) + "\n")
    (config.TABLES / "table_flow.tex").write_text(flow_table(R) + "\n")
    run_phase34()


def models_table(R: dict) -> str:
    """Table 4: pre-course prediction of resilience among at-risk enrolments, grouped CV by student."""
    P = R["prediction"]["precourse"]
    ms = lambda v: f"{v[0]:.3f} ({v[1]:.3f})"
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Model & AUC & Balanced acc. & Accuracy & Precision & Recall & Brier \\\\", "\\midrule"]
    for name, m in sorted(P["models"].items(), key=lambda kv: -kv[1]["auc"][0]):
        lines.append(f"{name} & {ms(m['auc'])} & {m['balanced_accuracy'][0]:.3f} & {ms(m['accuracy'])} & "
                     f"{m['precision'][0]:.3f} & {m['recall'][0]:.3f} & {m['brier'][0]:.3f} \\\\")
    g, mj = P["baseline_gpa_only"], P["baseline_majority"]
    lines += ["\\midrule",
              f"Baseline: GPA only & {ms(g['auc'])} & {g['balanced_accuracy'][0]:.3f} & {ms(g['accuracy'])} & "
              f"{g['precision'][0]:.3f} & {g['recall'][0]:.3f} & {g['brier'][0]:.3f} \\\\",
              f"Baseline: majority class & 0.500 & 0.500 & {mj['accuracy']:.3f} & $-$ & $-$ & {mj['brier']:.3f} \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def checkpoint2_table(R: dict) -> str:
    Q = R["prediction"]["checkpoint2"]
    lab = [("gpa_only", "GPA only"), ("precourse_only", "Pre-course variables"),
           ("grade_only", "Cumulative grade at checkpoint 2 only"),
           ("precourse_plus_grade", "Pre-course variables + checkpoint-2 grade + early failure")]
    ms = lambda v: f"{v[0]:.3f} ({v[1]:.3f})"
    lines = ["\\begin{tabular}{lcccc}", "\\toprule", "Predictors & AUC & Balanced acc. & Accuracy & Brier \\\\", "\\midrule"]
    for k, name in lab:
        m = Q[k]
        lines.append(f"{name} & {ms(m['auc'])} & {m['balanced_accuracy'][0]:.3f} & {ms(m['accuracy'])} & {m['brier'][0]:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def sensitivity_table(R: dict) -> str:
    S = R["sensitivity"]
    cols = [("main", "Main"), ("first_enrolment", "First enrolment"), ("threshold_3.00", "Threshold 3.00"),
            ("pre_pandemic", "2018--2019"), ("remote_hybrid", "2020--2021"), ("exclude_no_assessed_work", "Assessed work")]
    rows = [("Enrolments", lambda d: f"{d['n']:,}"), ("At risk", lambda d: f"{d['n_atrisk']}"),
            ("Resilient among at risk (\\%)", lambda d: f"{100 * d['AtRisk->Pass']:.1f}"),
            ("Pass from FG1 (\\%)", lambda d: f"{100 * d['Abs:F1->Pass']:.1f}"),
            ("Pass from FG2 (\\%)", lambda d: f"{100 * d['Abs:F2->Pass']:.1f}"),
            ("Pass from FG3 (\\%)", lambda d: f"{100 * d['Abs:F3->Pass']:.1f}"),
            ("PG1 $\\to$ FG2 (\\%)", lambda d: f"{100 * d['T1:P1->F2']:.1f}"),
            ("FG2 $\\to$ D (\\%)", lambda d: f"{100 * d['T2:F2->W']:.1f}"),
            ("Enrolments in FG1 / FG2 / FG3", lambda d: f"{d['n_F1']} / {d['n_F2']} / {d['n_F3']}"),
            ("Implied / observed path total", lambda d: f"{d['PathImplied:total']:.3f} / {d['PathObserved:total']:.3f}"),
            ("Order test, steps 1--3: $G^2$ (df)", lambda d: f"{d['order_test_step1'][0]:.1f} ({d['order_test_step1'][1]})")]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             " & " + " & ".join(n for _, n in cols) + " \\\\", "\\midrule"]
    for name, f in rows:
        lines.append(name + " & " + " & ".join(f(S[k]) for k, _ in cols) + " \\\\")
    se = S["section_effects"]
    o = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
    lines += ["\\midrule",
              f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{Checkpoint-2 recovery model, odds ratios: clustered by student vs. GEE by class section}} \\\\",
              f"\\quad Deficit (per 0.1 point) & \\multicolumn{{3}}{{c}}{{{o(se['gap_tenths']['student_cluster'])}}} & \\multicolumn{{3}}{{c}}{{{o(se['gap_tenths']['section_gee'])}}} \\\\",
              f"\\quad GPA (per SD) & \\multicolumn{{3}}{{c}}{{{o(se['gpa_z']['student_cluster'])}}} & \\multicolumn{{3}}{{c}}{{{o(se['gpa_z']['section_gee'])}}} \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def cluster_selection_table(R: dict) -> str:
    C = R["clusters"]
    ww = C["without_withdrawals"]["silhouette"]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "$k$ & Mean silhouette & Stability (mean ARI) & ARI 95\\% interval & Silhouette without withdrawals \\\\", "\\midrule"]
    for k, v in C["selection"].items():
        a = v["stability_ari"]
        lines.append(f"{k} & {v['silhouette']:.3f} & {a[0]:.3f} & [{a[1]:.3f}, {a[2]:.3f}] & {ww[k]:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def cluster_profile_table(R: dict) -> str:
    C = R["clusters"]
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             "Cluster & n & CG1 & CG2 & CG3 & Final grade & Passed (\\%) & Failed (\\%) & Withdrew (\\%) \\\\", "\\midrule"]
    for k, v in C["profiles"].items():
        lines.append(f"{int(k) + 1} & {v['n']} & {v['mean_C1']:.2f} & {v['mean_C2']:.2f} & {v['mean_C3']:.2f} & "
                     f"{v['mean_CF']:.2f} & {100 * v['pass']:.1f} & {100 * v['fail']:.1f} & {100 * v['withdrawn']:.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


BAND_NAMES = {"F2.5-2.9": "2.5 to 2.9", "F2.0-2.4": "2.0 to 2.4", "F<2.0": "Below 2.0"}
BAND_ORDER = ["F2.5-2.9", "F2.0-2.4", "F<2.0"]


def severity_table(R: dict) -> str:
    """Outcomes of at-risk enrolments by the lowest failing cumulative grade."""
    S, f = R["graded"]["severity"], R["flow"]
    e = R["estimates"]["AtRisk->Pass"]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Lowest failing cumulative grade & n & Passed (\\%) [95\\% CI] & Failed (\\%) & Withdrew (\\%) \\\\", "\\midrule"]
    for b in BAND_ORDER:
        v = S[b]
        lines.append(f"{BAND_NAMES[b]} & {v['n']} & {_pct(v['pass'])} [{_pct(v['pass_ci'][0])}, {_pct(v['pass_ci'][1])}] & "
                     f"{_pct(v['fail'])} & {_pct(v['withdrawn'])} \\\\")
    n = f["atrisk"]
    lines += ["\\midrule",
              f"All at-risk enrolments & {n} & {_pct(e['est'])} [{_pct(e['lo'])}, {_pct(e['hi'])}] & "
              f"{_pct(f['atrisk_failed'] / n)} & {_pct(f['atrisk_withdrew'] / n)} \\\\", "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def pass_by_state_table(R: dict) -> str:
    """Probability of passing from each failing state: observed, and implied by the first-order chain."""
    P = R["graded"]["pass_by_state"]
    cell = lambda v, w: f"{_pct(v[w])} [{_pct(v[w + '_ci'][0])}, {_pct(v[w + '_ci'][1])}]"
    lines = ["\\begin{tabular}{llccc}", "\\toprule",
             "Evaluation & Failing state & n & Observed (\\%) [95\\% CI] & Implied by the chain (\\%) [95\\% CI] \\\\", "\\midrule",
             "\\multicolumn{5}{l}{\\textit{Chain with one failing state}} \\\\"]
    for t in (1, 2, 3):
        v = P["binary"][f"{t}:F"]
        lines.append(f"{t} & FG{t} & {v['n']} & {cell(v, 'observed')} & {cell(v, 'implied')} \\\\")
    lines += ["\\midrule", "\\multicolumn{5}{l}{\\textit{Chain with the failing state divided by the cumulative grade}} \\\\"]
    for t in (1, 2, 3):
        for i, b in enumerate(BAND_ORDER):
            v = P["three_bands"][f"{t}:{b}"]
            lines.append(f"{t if i == 0 else ''} & {BAND_NAMES[b]} & {v['n']} & {cell(v, 'observed')} & {cell(v, 'implied')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def order_tests_table(R: dict) -> str:
    O = R["graded"]["order_tests"]
    names = [("binary", "One failing state"), ("two_bands", "Two failing states (cut at 2.45)"),
             ("three_bands", "Three failing states (cuts at 1.95 and 2.45)"),
             ("three_bands_unrounded", "Three failing states (cuts at 2.00 and 2.50)")]
    pf = lambda p: "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")
    cell = lambda v: f"{v['G2']:.2f} & {v['df']} & {pf(v['p'])} & {pf(v['p_perm'])}"
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             " & \\multicolumn{4}{c}{Evaluations 1 to 3} & \\multicolumn{4}{c}{Evaluation 2 to outcome} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
             "States & $G^2$ & df & $p$ & $p$ (perm.) & $G^2$ & df & $p$ & $p$ (perm.) \\\\", "\\midrule"]
    for k, n in names:
        lines.append(f"{n} & {cell(O[k]['steps_1_to_3'])} & {cell(O[k]['steps_2_to_outcome'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def staged_table(R: dict) -> str:
    S = R["prediction"]["staged"]
    ms = lambda v: f"{v[0]:.3f} ({v[1]:.3f})"
    rows = [("precourse", "Before the course", "Pre-course variables", "gpa_only", "GPA only"),
            ("after_evaluation_1", "After evaluation 1", "Pre-course variables + cumulative grade", "grade_only", "Cumulative grade only"),
            ("after_evaluation_2", "After evaluation 2", "Pre-course variables + cumulative grade", "grade_only", "Cumulative grade only")]
    lines = ["\\begin{tabular}{llccccc}", "\\toprule",
             "Moment & Predictors & n & Not passing & AUC & Balanced acc. & Brier \\\\", "\\midrule"]
    for k, moment, name, bk, bname in rows:
        v = S[k]; b = v[bk]
        lines.append(f"{moment} & {bname} & {v['n']:,} & {v['events']} & {ms(b['auc'])} & {b['balanced_accuracy'][0]:.3f} & {b['brier'][0]:.3f} \\\\")
        lines.append(f" & {name} & & & {ms(v['auc'])} & {v['balanced_accuracy'][0]:.3f} & {v['brier'][0]:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def run_phase34():
    R = json.loads(config.RESULTS_JSON.read_text())
    (config.TABLES / "table_models.tex").write_text(models_table(R) + "\n")
    (config.TABLES / "table_checkpoint2.tex").write_text(checkpoint2_table(R) + "\n")
    (config.TABLES / "table_sensitivity.tex").write_text(sensitivity_table(R) + "\n")
    (config.TABLES / "table_cluster_selection.tex").write_text(cluster_selection_table(R) + "\n")
    (config.TABLES / "table_cluster_profiles.tex").write_text(cluster_profile_table(R) + "\n")
    (config.TABLES / "table_severity.tex").write_text(severity_table(R) + "\n")
    (config.TABLES / "table_pass_by_state.tex").write_text(pass_by_state_table(R) + "\n")
    (config.TABLES / "table_order_tests.tex").write_text(order_tests_table(R) + "\n")
    (config.TABLES / "table_staged.tex").write_text(staged_table(R) + "\n")
