"""Figures drawn only from outputs/results.json and data/derived (no hand-entered values)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path
from . import config

BLUE, ORANGE, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#9a9893", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.hashsalt": "resilience", "pdf.fonttype": 42})
OUTS = [("Pass", BLUE, "Passed"), ("Fail", ORANGE, "Failed"), ("Withdrawn", GRAY, "Withdrew")]


def _save(fig, name):
    fig.savefig(config.FIGURES / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(config.FIGURES / f"{name}.png", dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def flows(c):
    c = c.copy(); c["S0"] = "START"
    cols = [["START"], ["P1", "F1", "W"], ["P2", "F2", "W"], ["P3", "F3", "W"], ["Pass", "Fail", "Withdrawn"]]
    keys = ["S0", "S1", "S2", "S3", "S4"]
    lab = {"START": "Enrolled", "W": "Withdrawn", "Pass": "Passed", "Fail": "Failed", "Withdrawn": "Withdrawn",
           **{f"P{t}": "Passing" for t in (1, 2, 3)}, **{f"F{t}": "Failing" for t in (1, 2, 3)}}
    col = {"START": "#6b6a66", "W": GRAY, "Withdrawn": GRAY, "Pass": BLUE, "Fail": ORANGE,
           **{f"P{t}": BLUE for t in (1, 2, 3)}, **{f"F{t}": ORANGE for t in (1, 2, 3)}}
    N, gap, width = len(c), 40, 0.16
    H = N + 2 * gap
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    pos = {}
    for ci, (cl, key) in enumerate(zip(cols, keys)):
        counts, y = c[key].value_counts(), H
        for s in cl:
            n = int(counts.get(s, 0))
            if n == 0:
                continue
            y0 = y - n
            pos[(ci, s)] = [y0, y, 0, 0]
            ax.add_patch(Rectangle((ci - width / 2, y0), width, n, color=col[s], lw=0))
            txt = f"{lab[s]}\n{n}"
            if ci == 0:
                ax.text(ci - width / 2 - 0.04, y0 + n / 2, txt, ha="right", va="center", fontsize=7.5, color=INK)
            elif ci == 4:
                ax.text(ci + width / 2 + 0.04, y0 + n / 2, txt, ha="left", va="center", fontsize=7.5, color=INK)
            elif n > 60:
                ax.text(ci, y0 + n / 2, txt, ha="center", va="center", fontsize=7.5, color="white")
            else:
                ax.text(ci + width / 2 + 0.03, y0 - 8, f"{lab[s]} {n}", ha="left", va="top", fontsize=6.8, color=INK)
            y = y0 - gap
    for ci in range(4):
        fl = c.groupby([keys[ci], keys[ci + 1]]).size()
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
    for ci, t in enumerate(["Course start", "Checkpoint 1\n(25%)", "Checkpoint 2\n(50%)", "Checkpoint 3\n(80%)", "Official outcome\n(100%)"]):
        ax.text(ci, H + 60, t, ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xlim(-0.55, 4.75); ax.set_ylim(-60, H + 150); ax.axis("off")
    _save(fig, "fig_flows")


def recovery(R):
    q = R["estimates"]; n = R["cohort"]["states"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axs[0]
    for st, cc, mk, off, name in [("P", BLUE, "o", -0.06, "Passing cumulative grade"), ("F", ORANGE, "s", 0.06, "Failing cumulative grade")]:
        v = [q[f"Abs:{st}{t}->Pass"] for t in (1, 2, 3)]
        x = np.array([1, 2, 3]) + off
        ax.errorbar(x, [p["est"] for p in v], yerr=[[p["est"] - p["lo"] for p in v], [p["hi"] - p["est"] for p in v]],
                    fmt=mk + "-", color=cc, ms=6, lw=1.6, elinewidth=1.4, label=name)
        for xi, p in zip(x, v):
            ax.text(xi + 0.1, p["est"] + (-0.07 if st == "P" else 0), f"{p['est']*100:.0f}%", ha="left", va="center", fontsize=7.5, color=INK)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["Checkpoint\n1", "Checkpoint\n2", "Checkpoint\n3"])
    ax.set_ylim(0, 1.05); ax.set_xlim(0.6, 3.45); ax.set_ylabel("Probability of passing the course")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.grid(axis="y", color="#e6e5e1", lw=0.6)
    ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.set_title("(a) Passing probability by state", fontsize=9, loc="left", color=INK)
    ax = axs[1]; cats = ["F1", "F2", "F3"]; left = np.zeros(3)
    for o, cc, nm in OUTS:
        vals = np.array([q[f"Abs:{s}->{o}"]["est"] for s in cats])
        ax.barh(range(3), vals, left=left, color=cc, height=0.55, edgecolor="white", lw=1.5, label=nm)
        for i, (l, v) in enumerate(zip(left, vals)):
            if v > 0.07:
                ax.text(l + v / 2, i, f"{v*100:.0f}%", ha="center", va="center", fontsize=7.5, color="white")
        left += vals
    ax.set_yticks(range(3)); ax.set_yticklabels([f"Failing at\ncheckpoint {t} (n={n[str(t)][s] if str(t) in n else n[t][s]})" for t, s in zip((1, 2, 3), cats)], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of enrolments by official outcome")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("(b) Outcomes of students in a failing state", fontsize=9, loc="left", color=INK)
    fig.tight_layout(); _save(fig, "fig_recovery")


def deficit(R):
    b = R["recovery_checkpoint2"]["deficit_bands"]; order = ["<2.0", "2.0-2.4", "2.5-2.9"]
    names = {"<2.0": "Below 2.0", "2.0-2.4": "2.0 to 2.4", "2.5-2.9": "2.5 to 2.9"}
    fig, ax = plt.subplots(figsize=(5.6, 2.4)); left = np.zeros(3)
    for o, cc, nm in OUTS:
        vals = np.array([b[k].get(o, 0.0) for k in order])
        ax.barh(range(3), vals, left=left, color=cc, height=0.55, edgecolor="white", lw=1.5, label=nm)
        for i, (l, v) in enumerate(zip(left, vals)):
            if v > 0.06:
                ax.text(l + v / 2, i, f"{v*100:.0f}%", ha="center", va="center", fontsize=7.5, color="white")
        left += vals
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{names[k]} (n={b[k]['n']})" for k in order], fontsize=8)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of enrolments by official outcome"); ax.set_ylabel("Cumulative grade at\ncheckpoint 2 (0-5 scale)", fontsize=8)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout(); _save(fig, "fig_deficit")


def downstream_fig(R):
    d = R["downstream"]; groups = ["Never at risk", "Recovered before final exam", "Recovered at final exam"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    ax = axs[0]
    for i, g in enumerate(groups):
        m = d["groups"][g]["grade"]; lo, hi = d["groups"][g]["grade_ci"]
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=BLUE if i == 0 else ORANGE, ms=6, elinewidth=1.4)
        ax.text(hi + 0.03, i, f"{m:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{g}\n(n={d['groups'][g]['n']})" for g in groups], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(3.2, 4.0); ax.set_xlabel("Mean grade in Quality Control (0-5)"); ax.set_title("(a) Observed means", fontsize=9, loc="left")
    ax.grid(axis="x", color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
    ax = axs[1]; ax.axvline(0, color=INK2, lw=0.8); ax.plot(0, 0, "o", color=BLUE, ms=6)
    ax.text(0.02, 0, "reference", va="center", fontsize=7.5, color=INK2)
    for i, g in enumerate(groups[1:], start=1):
        key = f"C(traj)[T.{g}]"; u = d["ols_unadjusted"][key]; a = d["ols_adjusted"][key]
        ax.errorbar(u[0], i - 0.12, xerr=[[u[0] - u[1]], [u[2] - u[0]]], fmt="s", mfc="white", color=INK2, ms=5, elinewidth=1.2, label="Unadjusted" if i == 1 else None)
        ax.errorbar(a[0], i + 0.12, xerr=[[a[0] - a[1]], [a[2] - a[0]]], fmt="o", color=ORANGE, ms=6, elinewidth=1.4, label="Adjusted for prior GPA and semester" if i == 1 else None)
    ax.set_xlim(-0.6, 0.3); ax.set_xlabel("Difference from never at risk (grade points)")
    ax.set_title("(b) Differences with 95% CI", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    ax.grid(axis="x", color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.5); _save(fig, "fig_downstream")


def trajectories(c):
    """Cumulative grade after each assessment for at-risk enrolments, by official outcome.
    Lines of students who withdrew stop at their last assessed checkpoint."""
    from . import config as cf
    ar = c[c["atrisk"]].copy()
    cols = ["C1", "C2", "C3", "CF"]
    x = np.arange(1, 5)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for ax, (o, colr, lab) in zip(axes, OUTS):
        g = ar[ar["outcome"] == o]
        Y = g[cols].to_numpy(dtype=float)
        if o == "Withdrawn":
            mask = np.arange(1, 5)[None, :] > g["last_assessed"].to_numpy()[:, None]
            Y = np.where(mask, np.nan, Y)
        for row in Y:
            ax.plot(x, row, color=colr, alpha=0.10, lw=0.6)
        n_obs = np.sum(~np.isnan(Y), axis=0)
        mean = np.where(n_obs >= 10, np.nanmean(Y, axis=0), np.nan)   # mean shown only where 10+ enrolments remain
        ax.plot(x, mean, color=INK, lw=1.8)
        ax.axhline(cf.PASS_THRESHOLD, color=INK2, lw=0.8, ls="--")
        name = {"Pass": "Resilient: passed", "Fail": "Non-resilient: failed", "Withdrawn": "Non-resilient: withdrew"}[o]
        ax.set_title(f"{name} (n = {len(g)})", fontsize=8.5, loc="left")
        ax.set_xticks(x); ax.set_xticklabels(["1", "2", "3", "Final"]); ax.set_xlabel("Assessment")
        ax.set_ylim(0, 5)
    axes[0].set_ylabel("Cumulative grade (0-5)")
    fig.tight_layout(w_pad=1.0); _save(fig, "fig_trajectories")


def clusters_fig(R):
    """(a) PCA projection of the standardised C1-C3; (b) mean cumulative grade by cluster
    (the final grade is shown for reference only; it is not a clustering input)."""
    from . import config as cf
    cl = pd.read_csv(config.DERIVED / "clusters.csv")
    C = R["clusters"]
    cols = [BLUE, ORANGE, GRAY, "#6b6a66", "#2f9e6e", "#b04fbf"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for k in sorted(cl["cluster"].unique()):
        v = cl[cl["cluster"] == k]
        a.scatter(v["pc1"], v["pc2"], s=8, alpha=0.6, color=cols[k], label=f"Cluster {k + 1} (n = {len(v)})")
    ev = C["pca_explained"]
    a.set_xlabel(f"PC1 ({100 * ev[0]:.0f}% of variance)"); a.set_ylabel(f"PC2 ({100 * ev[1]:.0f}%)")
    a.legend(frameon=False, fontsize=7); a.set_title("(a) Principal components of CG1-CG3", fontsize=9, loc="left")
    x = np.arange(1, 5)
    for k, p in C["profiles"].items():
        k = int(k)
        y = [p["mean_C1"], p["mean_C2"], p["mean_C3"], p["mean_CF"]]
        b.plot(x[:3], y[:3], "-o", color=cols[k], ms=4, label=f"Cluster {k + 1}")
        b.plot(x[2:], y[2:], "--", color=cols[k], lw=1)
    b.axhline(cf.PASS_THRESHOLD, color=INK2, lw=0.8, ls=":")
    b.set_xticks(x); b.set_xticklabels(["1", "2", "3", "Final"]); b.set_xlabel("Evaluation")
    b.set_ylabel("Mean cumulative grade (0-5)"); b.set_ylim(0, 5)
    b.set_title("(b) Mean cumulative grade by cluster", fontsize=9, loc="left"); b.legend(frameon=False, fontsize=7)
    fig.tight_layout(w_pad=2.0); _save(fig, "fig_clusters")


def calibration_fig(R):
    P, Q = R["prediction"]["precourse"]["calibration"], R["prediction"]["checkpoint2"]["calibration"]
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
    ax.plot(P["Logistic regression"]["predicted"], P["Logistic regression"]["observed"], "-o", color=BLUE, ms=4,
            label="Pre-course, at-risk enrolments")
    ax.plot(Q["predicted"], Q["observed"], "-s", color=ORANGE, ms=4, label="Checkpoint 2, FG2 enrolments")
    ax.set_xlabel("Mean predicted probability of passing"); ax.set_ylabel("Observed share passing")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(); _save(fig, "fig_calibration")


def run():
    R = json.loads(config.RESULTS_JSON.read_text())
    c = pd.read_csv(config.DERIVED / "cohort_states.csv")
    flows(c); trajectories(c); clusters_fig(R); calibration_fig(R); recovery(R); deficit(R); downstream_fig(R)
