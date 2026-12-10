"""Tests for the cohort definitions (docs/analysis_plan.md) and data snapshot integrity.

Run with:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src import config, cohort, data_io, markov


def _row(p1, p2, p3, fin, status="APROBADA"):
    return {"P1": p1, "P2": p2, "P3": p3, "FINAL": fin, "ESTADO_ASIGNATURA": status}


# ---------- pure definition tests (no data needed) -------------------------
def test_cumulative_grade_formula():
    df = pd.DataFrame([_row(3.0, 2.0, 4.0, 5.0)])
    c = cohort.cumulative_grades(df).iloc[0]
    assert c["C1"] == pytest.approx(3.0)
    assert c["C2"] == pytest.approx((3 * 25 + 2 * 25) / 50)
    assert c["C3"] == pytest.approx((3 * 25 + 2 * 25 + 4 * 30) / 80)
    assert c["CF"] == pytest.approx((3 * 25 + 2 * 25 + 4 * 30 + 5 * 20) / 100)


def test_threshold_uses_one_decimal_rounding():
    df = pd.DataFrame([_row(2.95, 2.95, 2.95, 2.95), _row(2.94, 2.94, 2.94, 2.94, "PERDIDA")])
    st = cohort.checkpoint_states(df)
    assert list(st["S1"]) == ["P1", "F1"]
    assert config.PASS_THRESHOLD == 2.95


def test_withdrawal_state_starts_after_last_assessed_work():
    df = pd.DataFrame([_row(2.0, 2.0, 0.0, 0.0, "RETIRADA")])
    st = cohort.checkpoint_states(df).iloc[0]
    assert (st["S1"], st["S2"], st["S3"], st["S4"]) == ("F1", "F2", "W", "Withdrawn")


def test_zero_scores_without_withdrawal_are_failing_not_withdrawn():
    df = pd.DataFrame([_row(3.5, 0.0, 0.0, 0.0, "PERDIDA")])
    st = cohort.checkpoint_states(df).iloc[0]
    assert "W" not in (st["S1"], st["S2"], st["S3"])
    assert st["S4"] == "Fail"


def test_unknown_status_is_rejected():
    with pytest.raises(ValueError):
        cohort.official_outcome(pd.DataFrame([_row(3, 3, 3, 3, "OTRO")]))


# ---------- snapshot tests ------------------------------------------------
needs_data = pytest.mark.skipif(not config.DATA_FILE.exists(), reason="data snapshot not present")


@needs_data
def test_snapshot_checksum():
    assert data_io.sha256(config.DATA_FILE) == config.DATA_SHA256


@pytest.fixture(scope="module")
def built():
    return cohort.build_cohort(data_io.course_records())


@needs_data
def test_cohort_counts(built):
    assert len(built) == 1005
    assert built["sid"].nunique() == 834
    assert built["outcome"].value_counts().to_dict() == {"Pass": 784, "Withdrawn": 137, "Fail": 84}


@needs_data
def test_every_official_pass_meets_threshold(built):
    assert (built.loc[built["outcome"] == "Pass", "CF"] >= config.PASS_THRESHOLD).all()


@needs_data
def test_prior_attempts_zero_on_first_observed_enrolment(built):
    first = built.sort_values("PERIODO").groupby("sid").head(1)
    assert (first["prior_attempts_observed"] == 0).all()


@needs_data
def test_absorption_from_start_equals_observed_outcomes(built):
    B = markov.absorption(markov.full_matrix(built))
    obs = built["outcome"].value_counts(normalize=True)
    for o in markov.ABSORBING:
        assert B.loc["START", o] == pytest.approx(obs[o], abs=1e-12)


# ---------- Phase 1 and 2 checks -------------------------------------------
@needs_data
def test_official_status_agrees_with_half_up_rounding(built):
    from src import evidence
    r = evidence.rounding_rule(built)
    assert r["status_agrees_with_half_up_rounding"] == r["graded_enrolments"] == 868


@needs_data
def test_flow_counts(built):
    ar = built[built["atrisk"]]
    assert len(ar) == 385
    assert ar["outcome"].value_counts().to_dict() == {"Pass": 195, "Withdrawn": 109, "Fail": 81}
    passed = ar[ar["outcome"] == "Pass"]
    assert (passed["S3"] == "P3").sum() == 114 and (passed["S3"] == "F3").sum() == 81


@needs_data
def test_pathway_total_is_sum_of_paths_and_observed_matches_flow(built):
    q = markov.quantities(markov._arrays(built))
    paths = sum(q[f"PathImplied:{markov.path_name(p)}"] for p in markov.PATHS)
    assert q["PathImplied:total"] == pytest.approx(paths, abs=1e-12)
    obs = sum(q[f"PathObserved:{markov.path_name(p)}"] for p in markov.PATHS)
    assert obs == pytest.approx(q["PathObserved:total"], abs=1e-12) == pytest.approx(195 / 1005)


@needs_data
def test_transition_matrix_rows_sum_to_one(built):
    M = markov.full_matrix(built)
    assert np.allclose(M.sum(axis=1), 1.0)


# ---------- Phase 3 to 5 checks ---------------------------------------------
def test_consistency_check_catches_hand_typed_numbers(tmp_path):
    from src import consistency
    t = tmp_path / "x.tex"
    t.write_text("\\begin{document}\nWe found 80.5\\% of 1,005 students in 2019 \\citep{a2010b}, \\NAtRisk{} at risk.\n")
    assert [b[1] for b in consistency.check(t)] == ["80.5", "1,005"]


@needs_data
def test_precourse_features_known_at_start(built):
    from src import predict
    f = predict.features(built)
    assert list(f.columns) == predict.NUM + predict.CAT
    assert not any("VECES" in c for c in f.columns)
    first = built.sort_values("PERIODO").groupby("sid").head(1).index
    # a student's first observed enrolment never counts as a repeat (the registrar flag is not used)
    assert (f.loc[first, "prior_attempts"] == 0).all()
    assert not any("REPITENTE" in c for c in f.columns)


@needs_data
def test_repeat_flag_refers_to_the_data_window_not_to_earlier_attempts(built):
    """REPITENTE_ADD1 and VECES_DADAS_ADD1 cannot show attempts before 2018: the count equals the number
    of rows of every student and the flag is set on all rows but one. If this ever fails with a new
    extract, the repeat definition (analysis plan D7) has to be reviewed."""
    from src import evidence
    r = evidence.repeat_flag(built)
    assert r["attempt_count_equals_rows_in_window"] == r["flag_set_on_rows_minus_one"] == r["students"] == 834
    assert r["first_enrolments_flagged_passed"] == 0     # a flagged first enrolment always ends in a later attempt


# ---------- revision checks: chain-implied absorption and graded states ------
@needs_data
def test_implied_pass_probability_is_the_fundamental_matrix_value(built):
    """What the paper calls 'implied by the chain' must be B = NR, not the observed share."""
    from src import graded
    B = markov.absorption(markov.full_matrix(built))
    g = graded.graded_states(built, "binary")
    states = sorted(set(np.unique(g.to_numpy())) | {"Pass"})
    code = {s: i for i, s in enumerate(states)}
    G = np.column_stack([g[f"G{k}"].map(code).to_numpy() for k in (1, 2, 3, 4)])
    tab = graded._pass_table(G, ["F"], states)
    for t in (1, 2, 3):
        assert tab[f"{t}:F"]["implied"] == pytest.approx(B.loc[f"F{t}", "Pass"], abs=1e-12)
        observed = (built.loc[built[f"S{t}"] == f"F{t}", "outcome"] == "Pass").mean()
        assert tab[f"{t}:F"]["observed"] == pytest.approx(observed, abs=1e-12)
    assert abs(tab["1:F"]["implied"] - tab["1:F"]["observed"]) > 0.05    # they differ: memory in the chain


@needs_data
def test_graded_states_refine_the_binary_states(built):
    from src import graded
    g = graded.graded_states(built)
    for t in (1, 2, 3):
        failing = g[f"G{t}"].str.startswith("F")
        assert (failing == (built[f"S{t}"] == f"F{t}")).all()
        assert ((g[f"G{t}"] == "W") == (built[f"S{t}"] == "W")).all()
    band = graded.lowest_failing_band(built)
    assert band.notna().sum() == built["atrisk"].sum() == 385


def test_band_limits_follow_one_decimal_rounding():
    from src import graded
    cuts, labels = graded.BANDS["three_bands"]
    b = graded._band(np.array([1.94, 1.95, 2.44, 2.45, 2.94, 2.95]), cuts, labels, config.PASS_THRESHOLD)
    assert list(b) == ["F<2.0", "F2.0-2.4", "F2.0-2.4", "F2.5-2.9", "F2.5-2.9", "P"]


def test_grouped_folds_never_split_a_student():
    from sklearn.model_selection import StratifiedGroupKFold
    g = np.repeat(np.arange(60), 2)
    y = np.tile([0, 1], 60)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(np.zeros(120), y, g):
        assert not set(g[tr]) & set(g[te])


# ---------- alternative version: recovery under risk ---------------------------
@pytest.fixture(scope="module")
def risky(built):
    from src import risk
    return risk.add_risk(built)


@needs_data
def test_risk_is_defined_only_while_the_student_is_in_the_course(risky):
    for t in (1, 2, 3):
        withdrawn = risky[f"S{t}"] == "W"
        assert risky.loc[withdrawn, f"p{t}"].isna().all()
        p = risky.loc[~withdrawn, f"p{t}"]
        assert p.notna().all() and ((p >= 0) & (p <= 1)).all()


@needs_data
def test_high_risk_and_resilience_follow_the_definition(risky):
    from src import risk
    below = (risky[["p1", "p2", "p3"]] < risk.HIGH).any(axis=1)
    assert (below == risky["high_risk"]).all()
    assert (risky["resilient"] == (risky["high_risk"] & (risky["outcome"] == "Pass"))).all()
    hr = risky[risky["high_risk"]]
    assert (hr["p_entry"] < risk.HIGH).all() and hr["entry"].isin([1, 2, 3]).all()
    # the risk is calibrated: recoveries expected from the risk at entry are close to the observed ones
    assert abs(hr["p_entry"].sum() - hr["resilient"].sum()) < 0.1 * len(hr)
    # the high-risk states of the chain are the same enrolments
    in_states = risky[["R1", "R2", "R3"]].isin(["H", "V"]).any(axis=1)
    assert (in_states == risky["high_risk"]).all()


@needs_data
def test_implied_resilience_equals_the_sum_over_paths(risky):
    """P(high risk and pass) from the matrix formula must equal the explicit sum over all paths."""
    import itertools
    from src import risk
    g = risk.risk_states(risky)
    G, states, code = risk._coded(g)
    n = len(states)
    start = np.bincount(G[:, 0], minlength=n) / len(G)
    T12, T23, T34 = (risk._trans(G, a, a + 1, n) for a in (0, 1, 2))
    total = 0.0
    for a, b, c_ in itertools.product(range(n), repeat=3):
        if {states[a], states[b], states[c_]} & {"H", "V"}:
            total += start[a] * T12[a, b] * T23[b, c_] * T34[c_, code["Pass"]]
    assert risk._implied_resilience(G, states, code, {"H", "V"}) == pytest.approx(total, abs=1e-12)
