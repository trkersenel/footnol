"""Day 3: clustering pipeline and interpretation (synthetic data with known structure)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import cluster_interpretation as ci
from footnol.analytics import clustering as cl

A = cl.FEATURE_SETS[cl.PRIMARY_FEATURE_SET]


def synthetic_possessions(n_matches: int = 12, per_match: int = 60, seed: int = 0) -> pd.DataFrame:
    """Two clearly different styles in every match: short-passing build-up from deep (style 0)
    and direct long balls (style 1). Columns as in the possession table."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        for i in range(per_match):
            style = i % 2
            n_passes = int(rng.integers(8, 14)) if style == 0 else int(rng.integers(1, 3))
            duration = float(rng.uniform(25, 40)) if style == 0 else float(rng.uniform(3, 6))
            rows.append({
                "match_id": 1000 + m, "possession": i + 1, "team": "Arsenal" if i % 4 < 2 else f"Team{m}",
                "n_events": 3 + 2 * n_passes, "n_passes": n_passes,
                "n_forward_passes": max(1, n_passes // 3) if style == 0 else n_passes,
                "n_carries": n_passes if style == 0 else 0, "duration_s": duration,
                "start_x": float(rng.uniform(10, 30)) if style == 0 else float(rng.uniform(15, 35)),
                "start_y": float(rng.uniform(0, 80)),
                "forward_distance": float(rng.uniform(40, 60)) if style == 0 else float(rng.uniform(45, 60)),
                "mean_pass_length": float(rng.uniform(12, 18)) if style == 0 else float(rng.uniform(40, 55)),
                "central_share": float(rng.uniform(0.4, 0.6)), "true_style": style,
                "end_x": float(rng.uniform(60, 110)), "end_y": 40.0, "net_progression_x": 50.0,
                "n_final_third_entries": int(rng.integers(0, 2)), "reached_attacking_third": bool(rng.integers(0, 2)),
                "has_shot": bool(rng.random() < (0.3 if style == 0 else 0.1)), "has_goal": False,
                "is_counter": False, "from_restart": style == 1, "n_players": n_passes, "play_pattern": "Regular Play",
            })
    return cl.add_style_features(pd.DataFrame(rows))


@pytest.fixture(scope="module")
def data():
    df = synthetic_possessions()
    tr_ids, te_ids = cl.match_split(df["match_id"], test_share=0.25, seed=1)
    return df, *cl.split_by_match(df, tr_ids, te_ids)


# --- feature selection and leakage --------------------------------------------------------------------

@pytest.mark.parametrize("name", list(cl.FEATURE_SETS))
def test_feature_sets_contain_no_outcome_information(name):
    feats = cl.FEATURE_SETS[name]
    cl.check_feature_inputs(feats)
    assert not set(feats) & cl.FORBIDDEN_INPUTS
    for outcome in ("has_shot", "has_goal", "xg", "n_shots", "outcome", "end_reason", "end_x", "max_x",
                    "n_final_third_entries", "reached_attacking_third", "net_progression_x", "pass_completion_ratio"):
        assert outcome in cl.FORBIDDEN_INPUTS


@pytest.mark.parametrize(("features", "error"), [
    ([], "no clustering features"), (["start_x", "start_x"], "duplicate"),
    (["start_x", "has_shot"], "outcome information"), (["start_x", "xg"], "outcome information"),
    (["start_x", "end_x"], "outcome information"), (["start_x", "net_progression_x"], "outcome information"),
    (["start_x", "made_up"], "documented definition")])
def test_invalid_feature_lists_are_refused(features, error):
    with pytest.raises(ValueError, match=error):
        cl.check_feature_inputs(features)


def test_outcome_columns_cannot_reach_the_model(data):
    _, train, _ = data
    with pytest.raises(ValueError, match="outcome information"):
        cl.fit_kmeans(train, A + ["has_shot"], k=2, seed=0)
    pipe = cl.fit_kmeans(train, A, k=2, seed=0)
    assert list(pipe.named_steps["prep"].get_feature_names_out()) == A           # inputs exactly as listed


def test_every_selected_and_excluded_feature_is_documented():
    for feats in cl.FEATURE_SETS.values():
        assert set(feats) <= set(cl.FEATURE_DEFINITIONS)
    assert "pass_completion_ratio" in cl.EXCLUDED_FEATURES and "net_progression_x" in cl.EXCLUDED_FEATURES


def test_style_features_definitions():
    df = pd.DataFrame({"n_passes": [4, 0], "n_forward_passes": [3, 0], "n_carries": [4, 0],
                       "forward_distance": [30.0, 5.0], "duration_s": [10.0, 0.0]})
    out = cl.add_style_features(df)
    assert out["tempo"].tolist() == [3.0, 5.0]                       # duration floored at 1 s
    assert out.loc[0, "forward_pass_ratio"] == 0.75 and np.isnan(out.loc[1, "forward_pass_ratio"])
    assert out.loc[0, "carry_share"] == 0.5 and np.isnan(out.loc[1, "carry_share"])


def test_scope_reports_every_exclusion():
    df = pd.DataFrame({"n_events": [1, 2, 3, 5, 9], "n_passes": [1, 0, 0, 2, 4]})
    kept, rep = cl.scope_possessions(df)
    assert rep == {"input": 5, "fewer_than_3_own_events": 2, "no_pass_attempt": 1, "kept": 2, "kept_share": 0.4}
    assert kept["n_events"].tolist() == [5, 9]
    with pytest.raises(ValueError, match="no possessions"):
        cl.scope_possessions(df.iloc[0:0])


# --- split ---------------------------------------------------------------------------------------------

def test_match_split_is_deterministic_disjoint_and_complete():
    ids = list(range(100, 200)) * 3                                    # repeated ids (one per possession)
    a_tr, a_te = cl.match_split(ids, test_share=0.3, seed=7)
    b_tr, b_te = cl.match_split(ids, test_share=0.3, seed=7)
    assert np.array_equal(a_tr, b_tr) and np.array_equal(a_te, b_te)
    assert not set(a_tr) & set(a_te) and set(a_tr) | set(a_te) == set(range(100, 200))
    assert len(a_te) == 30
    c_tr, _ = cl.match_split(ids, test_share=0.3, seed=8)
    assert not np.array_equal(a_tr, c_tr)


@pytest.mark.parametrize(("ids", "share", "error"), [([1], 0.3, "two matches"), ([1, 2, 3], 0.0, "test_share"),
                                                     ([1, 2, 3], 1.0, "test_share")])
def test_match_split_invalid(ids, share, error):
    with pytest.raises(ValueError, match=error):
        cl.match_split(ids, test_share=share)


def test_no_match_in_both_sets(data):
    df, train, test = data
    assert not set(train["match_id"]) & set(test["match_id"])
    assert len(train) + len(test) == len(df)
    with pytest.raises(ValueError, match="both sets"):
        cl.split_by_match(df, [1000, 1001], [1001])


def test_preprocessing_is_fitted_on_training_matches_only(data):
    _, train, test = data
    pipe = cl.fit_kmeans(train, A, k=2, seed=0)
    scaler = pipe.named_steps["prep"].named_steps["scale"]
    logged = train[A].astype(float).copy()
    for c in set(A) & cl.LOG1P_FEATURES:
        logged[c] = np.log1p(logged[c])
    assert np.allclose(scaler.mean_, logged.mean().to_numpy())                # training statistics
    assert scaler.n_samples_seen_ == len(train)
    Xte = cl.transform(pipe, test, A)
    assert not np.allclose(Xte.mean(axis=0), 0, atol=1e-9)                     # not re-centred on test data


# --- invalid inputs ------------------------------------------------------------------------------------

def test_design_matrix_refuses_empty_missing_and_nan(data):
    _, train, _ = data
    with pytest.raises(ValueError, match="empty"):
        cl.design_matrix(train.iloc[0:0], A)
    with pytest.raises(KeyError, match="missing feature"):
        cl.design_matrix(train.drop(columns="tempo"), A)
    bad = train.copy()
    bad.loc[0, "mean_pass_length"] = np.nan
    with pytest.raises(ValueError, match="mean_pass_length"):
        cl.design_matrix(bad, A)
    bad.loc[0, "mean_pass_length"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        cl.design_matrix(bad, A)


# --- clustering ----------------------------------------------------------------------------------------

def test_clustering_is_deterministic(data):
    _, train, test = data
    a, b = cl.fit_kmeans(train, A, 3, seed=11), cl.fit_kmeans(train, A, 3, seed=11)
    assert np.array_equal(a.named_steps["kmeans"].labels_, b.named_steps["kmeans"].labels_)
    assert np.allclose(a.named_steps["kmeans"].cluster_centers_, b.named_steps["kmeans"].cluster_centers_)
    assert np.array_equal(a.predict(cl.design_matrix(test, A)), b.predict(cl.design_matrix(test, A)))


def test_known_structure_is_recovered_on_held_out_matches(data):
    _, train, test = data
    pipe = cl.fit_kmeans(train, A, 2, seed=0)
    pred = pipe.predict(cl.design_matrix(test, A))
    from sklearn.metrics import adjusted_rand_score
    assert adjusted_rand_score(test["true_style"], pred) == 1.0


def test_evaluate_kmeans_reports_every_k(data):
    _, train, test = data
    ev = cl.evaluate_kmeans(train, test, A, ks=[2, 3], seeds=range(3), sample_size=500)
    assert ev["k"].tolist() == [2, 3]
    row = ev.set_index("k").loc[2]
    assert row["silhouette_test"] > 0.5 and row["replication_ari"] == 1.0 and row["seed_ari_min"] == 1.0
    assert 0 < row["min_cluster_share"] <= 0.5
    assert {"davies_bouldin_test", "calinski_harabasz_test", "inertia_train", "length_slicing_ari"} <= set(ev)


def test_null_silhouette_is_below_real_structure(data):
    _, train, _ = data
    res = cl.null_silhouette(train, A, 2, n_null=2, sample_size=500)
    assert res["silhouette_real"] > res["silhouette_null_max"]


def test_size_order_makes_cluster_zero_the_largest():
    mapping = cl.size_order(np.array([2, 2, 2, 0, 1, 1]))
    assert mapping.tolist() == [2, 1, 0]
    assert np.bincount(mapping[np.array([2, 2, 2, 0, 1, 1])]).tolist() == [3, 2, 1]


def test_temporal_split_needs_dates(data):
    df, _, _ = data
    dated = df.assign(match_date=pd.to_datetime("2015-08-01") + pd.to_timedelta(df["match_id"] - 1000, unit="D"))
    res = cl.temporal_split_ari(dated, A, 2)
    assert res["first_half_matches"] == 6 and res["ari_first_vs_second_half_model"] == 1.0


# --- interpretation ------------------------------------------------------------------------------------

def test_cluster_profile_hand_checked():
    df = pd.DataFrame({
        "duration_s": [10.0, 20.0, 5.0], "n_passes": [2, 4, 1], "forward_distance": [10.0, 30.0, 50.0],
        "net_progression_x": [5.0, 15.0, 40.0], "start_x": [20.0, 40.0, 30.0], "start_y": [40.0] * 3,
        "end_x": [25.0, 55.0, 70.0], "end_y": [40.0] * 3, "n_players": [2, 3, 1], "mean_pass_length": [10.0, 20.0, 45.0],
        "forward_pass_ratio": [0.5, 0.5, 1.0], "central_share": [1.0, 0.0, 0.5], "carry_share": [0.5, 0.5, 0.0],
        "tempo": [1.0, 1.5, 10.0], "n_final_third_entries": [0, 1, 0], "reached_attacking_third": [False, True, False],
        "has_shot": [False, True, False], "has_goal": [False, True, False], "is_counter": [False, False, True],
        "from_restart": [True, False, False]})
    p = ci.cluster_profile(df, [0, 0, 1])
    assert p.loc[0, "n_possessions"] == 2 and p.loc[0, "share"] == pytest.approx(2 / 3)
    assert p.loc[0, "duration_s"] == 15.0 and p.loc[0, "n_passes"] == 3.0 and p.loc[0, "start_x"] == 30.0
    assert p.loc[0, "shot_rate"] == 0.5 and p.loc[0, "goal_rate"] == 0.5 and p.loc[0, "final_third_entry_rate"] == 0.5
    assert p.loc[1, "forward_distance"] == 50.0 and p.loc[1, "counter_rate"] == 1.0 and p.loc[1, "restart_rate"] == 0.0
    with pytest.raises(ValueError, match="labels for"):
        ci.cluster_profile(df, [0, 1])
    with pytest.raises(ValueError, match="empty"):
        ci.cluster_profile(df.iloc[0:0], [])


def test_eta_squared_and_standardized_differences():
    X = np.array([[0.0, 1.0], [0.0, -1.0], [2.0, 1.0], [2.0, -1.0]])
    labels = np.array([0, 0, 1, 1])
    eta = ci.eta_squared(X, labels, ["a", "b"])
    assert eta["a"] == pytest.approx(1.0) and eta["b"] == pytest.approx(0.0)
    d = ci.standardized_differences(X, labels, ["a", "b"])
    assert d.loc[0, "a"] == 0.0 and d.loc[1, "a"] == 2.0 and d.loc[1, "b"] == 0.0


def test_representatives_are_closest_to_centre():
    X = np.array([[0.0], [0.1], [5.0], [9.9], [10.0], [10.4]])
    labels = np.array([0, 0, 0, 1, 1, 1])
    reps = ci.representatives(X, labels, np.array([[0.0], [10.0]]), n=2)
    assert reps[0].tolist() == [0, 1] and reps[1].tolist() == [4, 3]


def test_team_concentration_and_team_vs_league(data):
    df, _, _ = data
    labels = df["true_style"].to_numpy()
    conc = ci.team_concentration(df, labels)
    assert conc.loc[0, "top_team"] == "Arsenal" and conc.loc[0, "lift"] == pytest.approx(1.0)
    tvl = ci.team_vs_league(df, labels, "Arsenal", n_boot=50)
    assert tvl["Arsenal_share"].sum() == pytest.approx(1.0) and tvl["league_share"].sum() == pytest.approx(1.0)
    assert (tvl["Arsenal_lo"] <= tvl["Arsenal_share"]).all() and (tvl["Arsenal_share"] <= tvl["Arsenal_hi"]).all()
    with pytest.raises(ValueError, match="not in data"):
        ci.team_vs_league(df, labels, "Nobody FC")


def test_match_dispersion_counts_matches(data):
    df, _, _ = data
    disp = ci.match_dispersion(df, df["true_style"].to_numpy(), min_possessions=10)
    assert disp["matches_present"].tolist() == [12, 12] and disp["share_median"].tolist() == [0.5, 0.5]


def test_cluster_figures_render(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from footnol.visualization import clusters as vc
    df, train, test = data
    ev = cl.evaluate_kmeans(train, test, A, ks=[2, 3], seeds=range(2), sample_size=300)
    null = pd.DataFrame([cl.null_silhouette(train, A, 2, n_null=1, sample_size=300)])
    pipe = cl.fit_kmeans(train, A, 2, seed=0)
    lab = pipe.predict(cl.design_matrix(test, A))
    prof = ci.cluster_profile(test, lab)
    diffs = ci.standardized_differences(cl.transform(pipe, test, A), lab, A)
    path = pd.DataFrame({"x": [10.0, 50.0], "y": [40.0, 30.0]})
    figs = [vc.plot_k_selection(ev, 2, null, len(train), len(test), "A"),
            vc.plot_correlation(train[A].corr(method="spearman"), A, len(train)),
            vc.plot_profile_heatmap(diffs, prof["share"], len(test)),
            vc.plot_football_metrics(prof, {"shot_rate": 0.2}, len(test)),
            vc.plot_location_density(test, lab, "synthetic"),
            vc.plot_representative_paths({0: [path], 1: [path]}, {0: ["a"], 1: ["b"]}),
            vc.plot_team_vs_league(ci.team_vs_league(df, df["true_style"].to_numpy(), "Arsenal", n_boot=20), "Arsenal")]
    assert all(len(f.axes) > 0 for f in figs)
    plt.close("all")


def test_match_context_score_state_hand_checked():
    """Home scores in possession 2, away scores in possession 4 (an own goal credited as opponent goal
    in away's chain 3 would count the same way)."""
    p = pd.DataFrame({"match_id": [1] * 5, "possession": [1, 2, 3, 4, 5], "period": [1] * 5,
                      "start_clock_s": [0.0, 10, 20, 30, 40], "team": ["H", "H", "A", "A", "H"],
                      "n_goals": [0, 1, 0, 1, 0], "n_opponent_goals": [0, 0, 0, 0, 0]})
    m = pd.DataFrame({"match_id": [1], "home_team": ["H"], "away_team": ["A"]})
    c = ci.add_match_context(p, m)
    assert c["score_diff_before"].tolist() == [0, 0, -1, -1, 0]
    assert c["game_state"].tolist() == ["level", "level", "trailing", "trailing", "level"]
    assert c["is_home"].tolist() == [True, True, False, False, True]
    assert c["opponent"].tolist() == ["A", "A", "H", "H", "A"]
    with pytest.raises(ValueError, match="missing in the match table"):
        ci.add_match_context(p.assign(match_id=2), m)


def test_cramers_v_bounds():
    assert ci.cramers_v([0, 0, 1, 1], ["a", "a", "b", "b"]) == pytest.approx(1.0)
    assert ci.cramers_v([0, 1, 0, 1], ["a", "a", "b", "b"]) == pytest.approx(0.0)
    assert ci.cramers_v([0, 0], ["a", "a"]) == 0.0


def test_day4_configuration_is_leak_free():
    from footnol.analytics import protocol as P
    for name, feats in P.DAY4_FEATURE_SETS.items():
        cl.check_feature_inputs(feats)
        assert "start_x" not in feats or name == "A_style"
    assert P.DAY4_FEATURE_SETS["A_style"] == cl.FEATURE_SETS["A_style"]       # Day 3 baseline unchanged
    assert {c[2] for c in P.DAY4_CANDIDATES} <= set(P.DAY4_FEATURE_SETS)


def test_bimodality_separates_two_groups_from_one_cloud():
    rng = np.random.default_rng(0)
    one = rng.normal(size=(2000, 2))
    two = np.vstack([rng.normal(-3, 1, size=(1000, 2)), rng.normal(3, 1, size=(1000, 2))])
    centers = np.array([[-1.0, 0.0], [1.0, 0.0]])
    assert ci.two_cluster_projection(two, centers)["bimodality_coefficient"] > 0.555
    assert ci.two_cluster_projection(one, centers)["bimodality_coefficient"] < 0.555
    with pytest.raises(ValueError, match="two clusters"):
        ci.two_cluster_projection(one, np.zeros((3, 2)))
    with pytest.raises(ValueError, match="at least 4"):
        ci.bimodality_coefficient([1.0, 2.0])
