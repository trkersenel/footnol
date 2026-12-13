"""Possession-style clustering experiments (Day 3).

Pipeline: scope possessions -> derive style features -> split **by match** ->
fit ``log1p -> StandardScaler -> KMeans`` on training matches only -> apply the
fitted pipeline to held-out matches -> evaluate (internal indices, seed
stability, replication on held-out matches, "length-axis" check).

Design decisions (documented in docs/CLUSTERING_METHODOLOGY.md):

* Inputs describe *how* the ball moved, never the result: goals, shots, xG,
  outcome/end reason and columns that encode where the possession ended
  (end location, max x, final-third entries, net progression) are refused by
  :func:`check_feature_inputs`.
* The unit of independence is the **match**: no match contributes possessions
  to both the training and the held-out set, and every transformation is fitted
  on training matches only (scikit-learn ``Pipeline``).
* Everything random takes an explicit seed.
"""

from __future__ import annotations

import logging
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from footnol.analytics.features import LABEL_COLUMNS, OUTCOME_ADJACENT

log = logging.getLogger(__name__)

# --- scope, split ------------------------------------------------------------------------------------
SCOPE_MIN_OWN_EVENTS = 3     # single actions / clearances are not "sequences"
SCOPE_MIN_PASSES = 1         # pass-based features are undefined without a pass
SPLIT_SEED = 2016
TEST_SHARE = 0.30
TEMPO_MIN_DURATION_S = 1.0   # duration floor for tempo (2,418 chains last 0 s; all outside the scope)

# --- features ----------------------------------------------------------------------------------------
FEATURE_SETS: dict[str, list[str]] = {
    # primary: one length variable + rate and shape variables
    "A_style": ["start_x", "n_passes", "tempo", "forward_pass_ratio", "mean_pass_length",
                "central_share", "carry_share"],
    # sensitivity 1: without the two progression-related variables (leakage / dependence check)
    "B_no_progression": ["start_x", "n_passes", "mean_pass_length", "central_share", "carry_share"],
    # sensitivity 2: with two more length variables (does length then dominate?)
    "C_plus_length": ["start_x", "n_passes", "tempo", "forward_pass_ratio", "mean_pass_length",
                      "central_share", "carry_share", "duration_s", "n_players"],
}
PRIMARY_FEATURE_SET = "A_style"
LOG1P_FEATURES = frozenset({"n_passes", "tempo", "mean_pass_length", "duration_s", "n_players"})

FEATURE_DEFINITIONS = {
    "start_x": "x of the first own on-ball event (0 = own goal line, 120 = opponent's)",
    "n_passes": "own pass attempts (log1p): the single 'length' variable",
    "tempo": "forward ball-path distance / duration (yd/s, duration floored at 1 s, log1p)",
    "forward_pass_ratio": "forward pass attempts / pass attempts",
    "mean_pass_length": "mean length of own pass attempts (yd, log1p)",
    "central_share": "share of own on-ball events in the central channel (26.7 <= y <= 53.3)",
    "carry_share": "carries / (carries + pass attempts)",
    "duration_s": "first to last own event (s, log1p); set C only",
    "n_players": "distinct players of the possession team (log1p); set C only",
}

# Candidate columns left out, with the reason (train-match Spearman rho where relevant).
EXCLUDED_FEATURES = {
    "n_completed_passes": "redundant with n_passes (rho 0.95); completion also tracks the outcome",
    "pass_completion_ratio": "leaks the outcome: an incomplete pass usually *is* the turnover that ends the chain",
    "n_players": "redundant with n_passes (rho 0.91); used to interpret 'many players' afterwards (set C tests it)",
    "duration_s": "redundant with n_passes (rho 0.87); enters tempo; set C tests it",
    "n_events": "redundant with n_passes (rho 0.95)",
    "n_carries": "redundant with n_passes (rho 0.87); expressed as carry_share",
    "lateral_distance": "redundant with n_passes (rho 0.87) and duration (0.89)",
    "width_y": "redundant with length (rho 0.70-0.75 with n_passes / duration)",
    "lateral_share": "redundant with tempo (rho -0.82)",
    "long_pass_share": "redundant with mean_pass_length (rho 0.79)",
    "passes_per_10s": "dominated by the duration denominator; tempo kept as the speed variable",
    "forward_distance": "redundant with length (rho 0.70-0.81); with start_x it encodes how far the chain got",
    "net_progression_x": "start_x + net_progression_x = end_x: encodes where the possession ended",
    "start_y": "left/right is not a style; throw-ins on the touchline would drive it; central_share kept",
    "n_dribbles": "rare (median 0); unstable after scaling",
    "end_x, end_y, end_zone, max_x, furthest_third": "outcome-adjacent: shots and final-third entries end near goal",
    "n_final_third_entries, reached_attacking_third": "outcome of interest (hypothesis H7), interpretation only",
    "has_shot, n_shots, xg, n_goals, has_goal, outcome, end_reason": "labels: interpretation only",
    "play_pattern, start_event_type, from_restart, is_counter": "categorical context; used to describe clusters",
}

# Never allowed as clustering inputs.
FORBIDDEN_INPUTS = frozenset(
    LABEL_COLUMNS + OUTCOME_ADJACENT
    + ["n_final_third_entries", "net_progression_x", "pass_completion_ratio", "n_goals",
       "n_opponent_shots", "opponent_xg", "n_opponent_goals", "opponent_goal",
       "next_possession_team", "next_play_pattern"])


def check_feature_inputs(features: list[str]) -> None:
    """Raise if a feature list is empty, duplicated or contains outcome information."""
    if not features:
        raise ValueError("no clustering features given")
    if len(set(features)) != len(features):
        raise ValueError(f"duplicate features: {features}")
    leak = sorted(set(features) & FORBIDDEN_INPUTS)
    if leak:
        raise ValueError(f"outcome information in clustering features: {leak}")
    unknown = sorted(set(features) - set(FEATURE_DEFINITIONS))
    if unknown:
        raise ValueError(f"features without a documented definition: {unknown}")


def add_style_features(possessions: pd.DataFrame) -> pd.DataFrame:
    """Derived rate/shape columns (NaN where undefined; scoping removes those rows)."""
    p = possessions.copy()
    passes = p["n_passes"].where(p["n_passes"] > 0)
    p["tempo"] = p["forward_distance"] / p["duration_s"].clip(lower=TEMPO_MIN_DURATION_S)
    p["forward_pass_ratio"] = p["n_forward_passes"] / passes
    p["carry_share"] = p["n_carries"] / (p["n_carries"] + p["n_passes"]).where(lambda s: s > 0)
    return p


def scope_possessions(possessions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep possessions with >= 3 own events and >= 1 pass; report every exclusion."""
    if possessions.empty:
        raise ValueError("no possessions given")
    short = possessions["n_events"] < SCOPE_MIN_OWN_EVENTS
    no_pass = ~short & (possessions["n_passes"] < SCOPE_MIN_PASSES)
    kept = possessions[~short & ~no_pass]
    report = {"input": len(possessions), f"fewer_than_{SCOPE_MIN_OWN_EVENTS}_own_events": int(short.sum()),
              "no_pass_attempt": int(no_pass.sum()), "kept": len(kept),
              "kept_share": round(len(kept) / len(possessions), 4)}
    return kept.reset_index(drop=True), report


def match_split(match_ids, test_share: float = TEST_SHARE, seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic split of *matches* (not possessions) into training and held-out sets."""
    ids = np.array(sorted(set(int(m) for m in match_ids)))
    if len(ids) < 2:
        raise ValueError("need at least two matches to split")
    if not 0 < test_share < 1:
        raise ValueError("test_share must be in (0, 1)")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(ids)
    n_test = max(1, min(len(ids) - 1, int(round(test_share * len(ids)))))
    return np.sort(shuffled[n_test:]), np.sort(shuffled[:n_test])


def split_by_match(df: pd.DataFrame, train_ids, test_ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    overlap = set(map(int, train_ids)) & set(map(int, test_ids))
    if overlap:
        raise ValueError(f"matches in both sets: {sorted(overlap)[:5]}")
    train = df[df["match_id"].isin(train_ids)].reset_index(drop=True)
    test = df[df["match_id"].isin(test_ids)].reset_index(drop=True)
    return train, test


def design_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Raw (untransformed) model input; refuses outcome columns, empty input and missing values."""
    check_feature_inputs(features)
    if df.empty:
        raise ValueError("empty input")
    missing_cols = [c for c in features if c not in df]
    if missing_cols:
        raise KeyError(f"missing feature columns {missing_cols}")
    X = df[features].astype(float)
    bad = X.columns[~np.isfinite(X).all()].tolist()
    if bad:
        raise ValueError(f"missing or infinite values in {bad}: scope or impute before clustering")
    return X


def preprocessor(features: list[str]) -> Pipeline:
    """log1p (skewed counts / durations / lengths) then z-scores, fitted on whatever ``fit`` gets.

    One transformer per column, in input order, so output column j is ``features[j]``
    (a single ColumnTransformer with ``remainder`` would move the log columns to the front)."""
    log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    steps = [(f, log1p if f in LOG1P_FEATURES else "passthrough", [f]) for f in features]
    return Pipeline([("log", ColumnTransformer(steps, verbose_feature_names_out=False)),
                     ("scale", StandardScaler())])


def make_kmeans_pipeline(features: list[str], k: int, seed: int, n_init: int = 10) -> Pipeline:
    check_feature_inputs(features)
    return Pipeline([("prep", preprocessor(features)),
                     ("kmeans", KMeans(n_clusters=k, n_init=n_init, random_state=seed))])


def fit_kmeans(train: pd.DataFrame, features: list[str], k: int, seed: int, n_init: int = 10) -> Pipeline:
    """Fit preprocessing *and* K-Means on training matches only."""
    return make_kmeans_pipeline(features, k, seed, n_init).fit(design_matrix(train, features))


def transform(pipe: Pipeline, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return pipe.named_steps["prep"].transform(design_matrix(df, features))


def _sample(n: int, size: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(n, size=min(n, size), replace=False))


def internal_indices(Xt: np.ndarray, labels: np.ndarray, sample_size: int, seed: int) -> dict:
    if len(np.unique(labels)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    idx = _sample(len(Xt), sample_size, seed)
    return {"silhouette": float(silhouette_score(Xt[idx], labels[idx])),
            "davies_bouldin": float(davies_bouldin_score(Xt, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(Xt, labels))}


def length_slicing_ari(df: pd.DataFrame, labels: np.ndarray) -> float:
    """ARI between the clusters and k quantile bins of pass count: near 1 = clusters just slice length."""
    k = len(np.unique(labels))
    bins = pd.qcut(df["n_passes"].rank(method="first"), q=k, labels=False)
    return float(adjusted_rand_score(bins, labels))


def evaluate_kmeans(train: pd.DataFrame, test: pd.DataFrame, features: list[str], ks=range(2, 11),
                    seeds=range(10), sample_size: int = 10_000, base_seed: int = SPLIT_SEED) -> pd.DataFrame:
    """One row per k: internal indices on training and held-out matches, sizes, seed stability,
    replication on held-out matches and the length-slicing check."""
    rows = []
    for k in ks:
        pipe = fit_kmeans(train, features, k, base_seed)
        Xtr, Xte = transform(pipe, train, features), transform(pipe, test, features)
        ltr, lte = pipe.named_steps["kmeans"].labels_, pipe.named_steps["kmeans"].predict(Xte)
        itr, ite = internal_indices(Xtr, ltr, sample_size, base_seed), internal_indices(Xte, lte, sample_size, base_seed)
        # seed stability: same preprocessing, K-Means restarted with other seeds (n_init=1 exposes local optima)
        seed_labels = [KMeans(n_clusters=k, n_init=1, random_state=s).fit(Xtr).predict(Xte) for s in seeds]
        seed_ari = [adjusted_rand_score(a, b) for a, b in combinations(seed_labels, 2)]
        # replication: an independent model fitted on held-out matches vs the training model's predictions
        rep = fit_kmeans(test, features, k, base_seed)
        rep_ari = adjusted_rand_score(rep.predict(design_matrix(test, features)), lte)
        sizes = np.bincount(ltr, minlength=k) / len(ltr)
        rows.append({
            "k": k, "inertia_train": float(pipe.named_steps["kmeans"].inertia_),
            **{f"{m}_train": v for m, v in itr.items()}, **{f"{m}_test": v for m, v in ite.items()},
            "min_cluster_share": float(sizes.min()), "max_cluster_share": float(sizes.max()),
            "seed_ari_mean": float(np.mean(seed_ari)), "seed_ari_min": float(np.min(seed_ari)),
            "replication_ari": float(rep_ari), "length_slicing_ari": length_slicing_ari(test, lte),
        })
        log.info("k=%d done", k)
    return pd.DataFrame(rows)


def ward_vs_kmeans(train: pd.DataFrame, features: list[str], k: int, sample_size: int = 8_000,
                   seed: int = SPLIT_SEED) -> dict:
    """Ward clustering on a random sample of training possessions vs K-Means on the same rows.

    Ward needs the full pairwise structure (memory ~ n^2): 44k possessions would need ~8 GB,
    so it runs on a sample; preprocessing is the one fitted on all training matches."""
    pipe = fit_kmeans(train, features, k, seed)
    idx = _sample(len(train), sample_size, seed)
    Xs = transform(pipe, train.iloc[idx], features)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
    km = pipe.named_steps["kmeans"].predict(Xs)
    return {"k": k, "sample": len(idx), "ari_ward_vs_kmeans": float(adjusted_rand_score(ward, km)),
            "ward_sizes": np.bincount(ward, minlength=k).tolist(), "kmeans_sizes": np.bincount(km, minlength=k).tolist(),
            "silhouette_ward": float(silhouette_score(Xs, ward)), "silhouette_kmeans": float(silhouette_score(Xs, km))}


def dbscan_probe(train: pd.DataFrame, features: list[str], sample_size: int = 10_000, seed: int = SPLIT_SEED,
                 eps_quantiles=(0.5, 0.75, 0.9)) -> pd.DataFrame:
    """DBSCAN on a sample, eps from the k-distance distribution (k = 2 x dimensions)."""
    prep = preprocessor(features).fit(design_matrix(train, features))
    idx = _sample(len(train), sample_size, seed)
    Xs = prep.transform(design_matrix(train.iloc[idx], features))
    min_samples = 2 * len(features)
    kdist = NearestNeighbors(n_neighbors=min_samples).fit(Xs).kneighbors(Xs)[0][:, -1]
    rows = []
    for q in eps_quantiles:
        eps = float(np.quantile(kdist, q))
        lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Xs)
        sizes = pd.Series(lab[lab >= 0]).value_counts()
        rows.append({"eps_quantile": q, "eps": eps, "min_samples": min_samples,
                     "n_clusters": int(sizes.size), "noise_share": float((lab < 0).mean()),
                     "largest_cluster_share": float(sizes.max() / len(lab)) if sizes.size else 0.0})
    return pd.DataFrame(rows)


def leakage_probe(train: pd.DataFrame, test: pd.DataFrame, feature_sets: dict[str, list[str]],
                  targets=("has_shot", "reached_attacking_third", "has_goal")) -> pd.DataFrame:
    """How much outcome information do the (outcome-free) inputs still carry?

    Logistic regression fitted on training matches, ROC AUC on held-out matches. AUC 0.5 =
    no information. This does not make a feature illegal (start location *should* relate to
    shots); it measures how far a cluster's shot rate can be "explained" by its inputs."""
    rows = []
    for name, feats in feature_sets.items():
        for target in targets:
            model = Pipeline([("prep", preprocessor(feats)), ("lr", LogisticRegression(max_iter=1000))])
            model.fit(design_matrix(train, feats), train[target].astype(int))
            p = model.predict_proba(design_matrix(test, feats))[:, 1]
            rows.append({"feature_set": name, "target": target,
                         "test_auc": float(roc_auc_score(test[target].astype(int), p)),
                         "test_base_rate": float(test[target].mean())})
    return pd.DataFrame(rows)


def feature_set_agreement(train: pd.DataFrame, test: pd.DataFrame, k: int, sets: dict[str, list[str]],
                          reference: str = PRIMARY_FEATURE_SET, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """ARI on held-out matches between the reference feature set's clusters and each alternative."""
    ref = fit_kmeans(train, sets[reference], k, seed).predict(design_matrix(test, sets[reference]))
    rows = []
    for name, feats in sets.items():
        lab = fit_kmeans(train, feats, k, seed).predict(design_matrix(test, feats))
        rows.append({"feature_set": name, "k": k, "ari_vs_" + reference: float(adjusted_rand_score(ref, lab))})
    return pd.DataFrame(rows)


def match_bootstrap_ari(train: pd.DataFrame, test: pd.DataFrame, features: list[str], k: int,
                        n_boot: int = 20, seed: int = SPLIT_SEED) -> np.ndarray:
    """Refit on bootstrap resamples of *training matches*; ARI of held-out labels vs the full-train model."""
    ref = fit_kmeans(train, features, k, seed).predict(design_matrix(test, features))
    matches = np.array(sorted(train["match_id"].unique()))
    rng = np.random.default_rng(seed)
    by_match = {m: g for m, g in train.groupby("match_id")}
    out = []
    for _ in range(n_boot):
        sample = pd.concat([by_match[m] for m in rng.choice(matches, size=len(matches), replace=True)],
                           ignore_index=True)
        lab = fit_kmeans(sample, features, k, seed).predict(design_matrix(test, features))
        out.append(adjusted_rand_score(ref, lab))
    return np.array(out)


def null_silhouette(train: pd.DataFrame, features: list[str], k: int, n_null: int = 5,
                    sample_size: int = 10_000, seed: int = SPLIT_SEED) -> dict:
    """Silhouette of the real data vs data whose columns were permuted independently.

    Permuting each (preprocessed) column keeps every marginal distribution but destroys the
    joint structure. If the real silhouette is not clearly above the null, the "clusters" are
    a partition of skewed marginals, not groups present in the data."""
    pipe = fit_kmeans(train, features, k, seed)
    Xt = transform(pipe, train, features)
    real = internal_indices(Xt, pipe.named_steps["kmeans"].labels_, sample_size, seed)["silhouette"]
    rng = np.random.default_rng(seed)
    nulls = []
    for i in range(n_null):
        Xn = np.column_stack([rng.permutation(Xt[:, j]) for j in range(Xt.shape[1])])
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed + i).fit_predict(Xn)
        nulls.append(internal_indices(Xn, lab, sample_size, seed)["silhouette"])
    return {"k": k, "silhouette_real": float(real), "silhouette_null_mean": float(np.mean(nulls)),
            "silhouette_null_max": float(np.max(nulls))}


def temporal_split_ari(df: pd.DataFrame, features: list[str], k: int, seed: int = SPLIT_SEED) -> dict:
    """Fit on the first half of the season and on the second half separately; ARI of the two
    models' labels on all possessions (do the same groups appear in both halves?)."""
    dates = df[["match_id", "match_date"]].drop_duplicates().sort_values(["match_date", "match_id"])
    first = set(dates["match_id"].iloc[: len(dates) // 2])
    a, b = df[df["match_id"].isin(first)], df[~df["match_id"].isin(first)]
    X = design_matrix(df, features)
    la = fit_kmeans(a, features, k, seed).predict(X)
    lb = fit_kmeans(b, features, k, seed).predict(X)
    return {"k": k, "first_half_matches": len(first), "second_half_matches": len(dates) - len(first),
            "ari_first_vs_second_half_model": float(adjusted_rand_score(la, lb))}


def size_order(train_labels) -> np.ndarray:
    """Mapping old label -> new label so that cluster 0 is the largest on training matches
    (ties broken by the old label). Makes "C1..Ck" readable and stable for a fixed seed."""
    labels = np.asarray(train_labels)
    k = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=k)
    order = sorted(range(k), key=lambda c: (-counts[c], c))
    mapping = np.empty(k, dtype=int)
    mapping[order] = np.arange(k)
    return mapping


# Candidate columns examined in the correlation audit (Day 3 and Day 4).
CANDIDATE_COLUMNS = ["start_x", "start_y", "n_passes", "n_completed_passes", "n_players", "duration_s", "n_events",
                     "n_carries", "forward_distance", "lateral_distance", "net_progression_x", "width_y", "tempo",
                     "passes_per_10s", "lateral_share", "carry_share", "mean_pass_length", "long_pass_share",
                     "forward_pass_ratio", "central_share", "pass_completion_ratio"]


def candidate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived candidates used only in the correlation audit (not model inputs)."""
    d = df.copy()
    d["passes_per_10s"] = 10 * d["n_passes"] / d["duration_s"].clip(lower=1)
    d["lateral_share"] = d["lateral_distance"] / (d["forward_distance"] + d["lateral_distance"]).where(lambda s: s > 0)
    d["long_pass_share"] = d["n_long_passes"] / d["n_passes"]
    d["pass_completion_ratio"] = d["n_completed_passes"] / d["n_passes"]
    return d
