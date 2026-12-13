"""Day 4 evaluation protocol: match-level train / validation / test split, validation-only model
selection with rules fixed in code before the experiment, and a lock on the final test set.

* :func:`three_way_match_split` - deterministic, by match, stratified over the season.
* :func:`evaluate_candidate` - everything model selection may look at, computed on training and
  validation matches only (the function never receives test possessions).
* :func:`select_model` - the pre-registered selection rule.
* :func:`freeze` / :func:`check_frozen` - the chosen configuration is written (with a hash) before
  the test set is opened; the test stage refuses to run without it and refuses a configuration that
  changed after a test evaluation was recorded.
"""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from footnol.analytics.clustering import design_matrix, internal_indices, length_slicing_ari, preprocessor

SPLIT_SEED = 2026
SPLITS = ("train", "validation", "test")
BLOCK_SIZE = 5                      # 5 consecutive matches by date -> 3 train, 1 validation, 1 test
BLOCK_ALLOCATION = ("train", "train", "train", "validation", "test")

# Pre-registered selection rule (fixed before the Day 4 experiment was run).
GATE_SEED_ARI_MIN = 0.6             # Day 2 research note
GATE_BOOTSTRAP_ARI_MIN = 0.6
GATE_MIN_CLUSTER_SHARE = 0.05
N_SEEDS = 10
N_BOOTSTRAP = 20
SILHOUETTE_SAMPLE = 10_000


# --- split -------------------------------------------------------------------------------------------

def three_way_match_split(matches: pd.DataFrame, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Assign every match to train / validation / test (60 / 20 / 20), deterministically.

    1. Order matches by (date, match_id) and cut them into blocks of 5 consecutive matches; each block
       gives 3 matches to train, 1 to validation, 1 to test, so every split covers the whole season.
    2. Inside a block, choose which match goes to validation and which to test among the 20 possible
       placements: the one that keeps every team closest to 20% of its matches so far in validation and
       in test (sum of squared deviations). Ties are broken by a seeded random order.
    A trailing block of fewer than 5 matches is filled train, validation, test, train.
    Limitations: greedy (not a global optimum); team balance is approximate, reported by
    :func:`team_representation`.
    """
    need = {"match_id", "match_date", "home_team", "away_team"}
    if need - set(matches.columns):
        raise KeyError(f"matches need columns {sorted(need)}")
    m = matches.drop_duplicates("match_id").sort_values(["match_date", "match_id"]).reset_index(drop=True)
    if len(m) < 3:
        raise ValueError("need at least 3 matches for a three-way split")
    rng = np.random.default_rng(seed)
    teams = sorted(set(m["home_team"]) | set(m["away_team"]))
    played = dict.fromkeys(teams, 0)
    held = {"validation": dict.fromkeys(teams, 0), "test": dict.fromkeys(teams, 0)}
    split = np.empty(len(m), dtype=object)
    for start in range(0, len(m), BLOCK_SIZE):
        block = m.iloc[start:start + BLOCK_SIZE]
        n = len(block)
        if n < BLOCK_SIZE:
            split[start:start + n] = ["train", "validation", "test", "train"][:n]
            continue
        for t in pd.concat([block["home_team"], block["away_team"]]):
            played[t] += 1
        options = [(v, t) for v in range(n) for t in range(n) if v != t]
        best, best_cost = None, None
        for v, t in (options[i] for i in rng.permutation(len(options))):
            cost = 0.0
            for name, idx in (("validation", v), ("test", t)):
                row = block.iloc[idx]
                trial = dict(held[name])
                trial[row["home_team"]] += 1
                trial[row["away_team"]] += 1
                cost += sum((trial[x] - 0.2 * played[x]) ** 2 for x in teams)
            if best_cost is None or cost < best_cost - 1e-12:
                best, best_cost = (v, t), cost
        labels = ["train"] * n
        labels[best[0]], labels[best[1]] = "validation", "test"
        for name, idx in (("validation", best[0]), ("test", best[1])):
            held[name][block.iloc[idx]["home_team"]] += 1
            held[name][block.iloc[idx]["away_team"]] += 1
        split[start:start + n] = labels
    out = m.assign(split=split)
    check_split(out)
    return out


def check_split(assignment: pd.DataFrame) -> None:
    """Every match exactly once, only known split names, all three splits used."""
    if assignment["match_id"].duplicated().any():
        raise ValueError("a match appears in more than one split")
    unknown = set(assignment["split"]) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown split names {sorted(unknown)}")
    if set(assignment["split"]) != set(SPLITS):
        raise ValueError("every split needs at least one match")


def split_ids(assignment: pd.DataFrame, name: str) -> np.ndarray:
    if name not in SPLITS:
        raise ValueError(f"unknown split {name}")
    return np.sort(assignment.loc[assignment["split"] == name, "match_id"].to_numpy())


def take(df: pd.DataFrame, assignment: pd.DataFrame, name: str) -> pd.DataFrame:
    """Possessions of one split (by match id)."""
    return df[df["match_id"].isin(split_ids(assignment, name))].reset_index(drop=True)


def selection_data(df: pd.DataFrame, assignment: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and validation possessions only. The test matches are dropped here, before any
    statistic is computed, so nothing in model selection can depend on them."""
    train, val = take(df, assignment, "train"), take(df, assignment, "validation")
    test_ids = set(split_ids(assignment, "test"))
    assert not (set(train["match_id"]) | set(val["match_id"])) & test_ids
    return train, val


def team_representation(assignment: pd.DataFrame) -> pd.DataFrame:
    """Matches per team in each split (needs home_team / away_team)."""
    long = pd.concat([assignment[["match_id", "split", "home_team"]].rename(columns={"home_team": "team"}),
                      assignment[["match_id", "split", "away_team"]].rename(columns={"away_team": "team"})])
    return pd.crosstab(long["team"], long["split"]).reindex(columns=list(SPLITS), fill_value=0)


# --- candidate models --------------------------------------------------------------------------------

def make_model(method: str, features: list[str], k: int, seed: int, n_init: int = 10) -> Pipeline:
    """``kmeans`` or ``gmm`` (full-covariance Gaussian mixture) behind the training-fitted
    log1p + scaler preprocessing of Day 3."""
    if method == "kmeans":
        est = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    elif method == "gmm":
        est = GaussianMixture(n_components=k, covariance_type="full", n_init=max(1, n_init // 5),
                              random_state=seed, reg_covar=1e-4)
    else:
        raise ValueError(f"unknown method {method}")
    return Pipeline([("prep", preprocessor(features)), ("model", est)])


def _labels_on(model: Pipeline, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return model.predict(design_matrix(df, features))


def _refit_estimator(method: str, k: int, seed: int, Xtr: np.ndarray):
    est = (KMeans(n_clusters=k, n_init=1, random_state=seed) if method == "kmeans"
           else GaussianMixture(n_components=k, covariance_type="full", n_init=1, random_state=seed, reg_covar=1e-4))
    return est.fit(Xtr)


def evaluate_candidate(train: pd.DataFrame, val: pd.DataFrame, method: str, features: list[str], k: int,
                       seed: int = SPLIT_SEED, n_seeds: int = N_SEEDS, n_boot: int = N_BOOTSTRAP,
                       sample_size: int = SILHOUETTE_SAMPLE) -> dict:
    """All selection statistics for one (method, features, k), from training and validation only.

    * silhouette on validation and its null (validation columns permuted independently, refitted);
    * seed stability: pairwise ARI of validation labels from ``n_seeds`` single-start fits;
    * match bootstrap: refits on bootstrap resamples of *training matches*, ARI vs the reference;
    * replication: a model fitted on validation vs the training model's validation labels;
    * smallest/largest cluster share on validation, length-bins ARI, validation log-likelihood (GMM).
    """
    model = make_model(method, features, k, seed).fit(design_matrix(train, features))
    prep = model.named_steps["prep"]
    Xtr = prep.transform(design_matrix(train, features))
    Xva = prep.transform(design_matrix(val, features))
    lab = model.named_steps["model"].predict(Xva)
    sizes = np.bincount(lab, minlength=k) / len(lab)
    sil = internal_indices(Xva, lab, sample_size, seed)["silhouette"]
    rng = np.random.default_rng(seed)
    Xnull = np.column_stack([rng.permutation(Xva[:, j]) for j in range(Xva.shape[1])])
    null_lab = _refit_estimator(method, k, seed, Xnull).predict(Xnull)
    sil_null = internal_indices(Xnull, null_lab, sample_size, seed)["silhouette"]
    seed_labels = [_refit_estimator(method, k, s, Xtr).predict(Xva) for s in range(n_seeds)]
    seed_ari = [adjusted_rand_score(a, b) for a, b in combinations(seed_labels, 2)]
    matches = np.array(sorted(train["match_id"].unique()))
    by_match = {m: g for m, g in train.groupby("match_id")}
    boot = []
    for _ in range(n_boot):
        sample = pd.concat([by_match[m] for m in rng.choice(matches, size=len(matches), replace=True)],
                           ignore_index=True)
        boot.append(adjusted_rand_score(lab, _labels_on(make_model(method, features, k, seed).fit(
            design_matrix(sample, features)), val, features)))
    rep = make_model(method, features, k, seed).fit(design_matrix(val, features))
    out = {"method": method, "k": k, "n_features": len(features),
           "silhouette_val": sil, "silhouette_null_val": sil_null, "silhouette_gap": sil - sil_null,
           "seed_ari_mean": float(np.mean(seed_ari)), "seed_ari_min": float(np.min(seed_ari)),
           "bootstrap_ari_mean": float(np.mean(boot)), "bootstrap_ari_min": float(np.min(boot)),
           "replication_ari": float(adjusted_rand_score(rep.predict(design_matrix(val, features)), lab)),
           "min_cluster_share": float(sizes.min()), "max_cluster_share": float(sizes.max()),
           "length_slicing_ari": length_slicing_ari(val, lab)}
    if method == "gmm":
        out["val_loglik_per_possession"] = float(model.named_steps["model"].score(Xva))
    return out


def passes_gates(row: pd.Series | dict) -> bool:
    return (row["seed_ari_min"] >= GATE_SEED_ARI_MIN and row["bootstrap_ari_min"] >= GATE_BOOTSTRAP_ARI_MIN
            and row["min_cluster_share"] >= GATE_MIN_CLUSTER_SHARE)


def select_model(results: pd.DataFrame) -> dict:
    """Pre-registered rule: keep candidates passing all three stability/size gates; choose the
    largest silhouette gap over the null on validation; ties -> smaller k, then K-Means.
    If nothing passes, return the best-gap candidate flagged ``passed_gates=False`` (a negative result
    that the test stage then checks on untouched matches)."""
    if results.empty:
        raise ValueError("no candidates")
    r = results.assign(passed_gates=results.apply(passes_gates, axis=1),
                       _method_order=(results["method"] != "kmeans").astype(int))
    pool = r[r["passed_gates"]] if r["passed_gates"].any() else r
    best = pool.sort_values(["silhouette_gap", "k", "_method_order"], ascending=[False, True, True]).iloc[0]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in best.drop("_method_order").items()}


# --- freeze / test lock --------------------------------------------------------------------------------

def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def freeze(path: Path, config: dict, assignment: pd.DataFrame) -> dict:
    """Write the chosen configuration before the test set is opened."""
    record = {"config": config, "train_ids": split_ids(assignment, "train").tolist(),
              "validation_ids": split_ids(assignment, "validation").tolist(),
              "test_ids": split_ids(assignment, "test").tolist()}
    record["config_sha256"] = _digest(record["config"])
    record["split_sha256"] = _digest([record["train_ids"], record["validation_ids"], record["test_ids"]])
    path.parent.mkdir(parents=True, exist_ok=True)
    test_record = path.with_name("final_test_results.json")
    if test_record.exists():
        previous = json.loads(test_record.read_text())
        if previous.get("config_sha256") != record["config_sha256"]:
            raise RuntimeError("a final test was already evaluated with a different configuration: "
                               "changing the model after seeing test results is not allowed")
    path.write_text(json.dumps(record, indent=1))
    return record


def check_frozen(path: Path, assignment: pd.DataFrame) -> dict:
    """Load the frozen configuration; refuse if missing or if the split changed since freezing."""
    if not path.exists():
        raise RuntimeError("no frozen configuration: run model selection first, the test set stays closed")
    record = json.loads(path.read_text())
    if record["config_sha256"] != _digest(record["config"]):
        raise RuntimeError("frozen configuration was edited after freezing")
    split_now = _digest([split_ids(assignment, s).tolist() for s in SPLITS])
    if record["split_sha256"] != split_now:
        raise RuntimeError("the match split differs from the one used for selection")
    return record


def record_test(path: Path, frozen: dict, results: dict) -> None:
    """Store test results tied to the frozen configuration's hash."""
    path.write_text(json.dumps({"config_sha256": frozen["config_sha256"], "results": results}, indent=1,
                               default=float))


def apply_frozen(frozen_config: dict, train: pd.DataFrame, features: list[str]) -> Pipeline:
    """Refit the frozen configuration on the training matches (deterministic: same seed)."""
    c = frozen_config
    return make_model(c["method"], features, int(c["k"]), int(c["seed"])).fit(design_matrix(train, features))




# --- Day 4 experiment configuration (fixed and committed before the experiment was run) ---------------

DAY4_FEATURE_SETS = {
    # Day 3 primary set (baseline A, and experiments B / D on open play)
    "A_style": ["start_x", "n_passes", "tempo", "forward_pass_ratio", "mean_pass_length", "central_share",
                "carry_share"],
    # reduced: without the length variable (n_passes, rho 0.74-0.97 with 7 others in open-play training
    # matches) and without start location, to test whether groups exist beyond length and location
    "R_shape": ["tempo", "forward_pass_ratio", "mean_pass_length", "central_share", "carry_share"],
}
DAY4_CANDIDATES = (                 # (experiment, method, feature set)
    ("B_open_play_kmeans", "kmeans", "A_style"),
    ("C_open_play_kmeans_reduced", "kmeans", "R_shape"),
    ("D_open_play_gmm", "gmm", "A_style"),
)
DAY4_K_RANGE = tuple(range(2, 9))
