"""Day 3 pattern-discovery experiment, end to end.

    python scripts/process_season.py --all-teams      # possessions for all 380 matches (pipeline >= 2.6)
    python scripts/run_pattern_discovery.py [--k 5]

Reads only the per-match possession tables (about 35 MB in memory), plus the event
files of the few matches that hold representative possessions. Writes tables to
data/processed/clustering/ and figures to data/processed/visualizations/ (not in Git).
Every random step is seeded (``clustering.SPLIT_SEED``). Peak memory ~1.2 GB (silhouette
on a 10,000-possession sample).
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from footnol.analytics import cluster_interpretation as ci  # noqa: E402
from footnol.analytics import clustering as cl  # noqa: E402
from footnol.analytics.possessions import ordered_path  # noqa: E402
from footnol.data.loader import StatsBombLoader  # noqa: E402
from footnol.paths import CONFIG_DIR, PROCESSED_DIR, VISUALIZATION_DIR  # noqa: E402
from footnol.pipeline.season import PIPELINE_VERSION, SeasonStore  # noqa: E402
from footnol.visualization import clusters as vc  # noqa: E402
from footnol.visualization.pitch import save_figure  # noqa: E402

OUT = PROCESSED_DIR / "clustering"
CANDIDATES = ["start_x", "start_y", "n_passes", "n_completed_passes", "n_players", "duration_s", "n_events",
              "n_carries", "forward_distance", "lateral_distance", "net_progression_x", "width_y", "tempo",
              "passes_per_10s", "lateral_share", "carry_share", "mean_pass_length", "long_pass_share",
              "forward_pass_ratio", "central_share", "pass_completion_ratio"]
EVENT_COLS = ["match_id", "index", "period", "possession", "possession_team", "team", "event_type",
              "location_x", "location_y", "pass_outcome", "pass_end_x", "pass_end_y", "carry_end_x", "carry_end_y"]


def candidate_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["passes_per_10s"] = 10 * d["n_passes"] / d["duration_s"].clip(lower=1)
    d["lateral_share"] = d["lateral_distance"] / (d["forward_distance"] + d["lateral_distance"]).where(lambda s: s > 0)
    d["long_pass_share"] = d["n_long_passes"] / d["n_passes"]
    d["pass_completion_ratio"] = d["n_completed_passes"] / d["n_passes"]
    return d


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.integer | np.bool_):
        return obj.item()
    if isinstance(obj, np.floating | float):
        return None if not np.isfinite(obj) else round(float(obj), 4)
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="k used for interpretation (chosen from the k scan)")
    ap.add_argument("--alt-k", type=int, default=3, help="second candidate k, profiled for comparison")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    t0 = time.time()
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    cid, sid, team = cfg["competition_id"], cfg["season_id"], cfg["team"]
    meta = StatsBombLoader(allow_download=False).matches(cid, sid)
    store = SeasonStore(cid, sid)
    manifests = {int(p.stem): json.loads(p.read_text()) for p in (store.root / "manifests").glob("*.json")}
    if set(meta["match_id"]) - set(manifests):
        raise SystemExit("league incomplete: run scripts/process_season.py --all-teams")
    versions = {m["pipeline_version"] for m in manifests.values()}
    if versions != {PIPELINE_VERSION}:
        raise SystemExit(f"possession tables from pipeline {versions}, need {PIPELINE_VERSION}: rerun process_season")
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {"pipeline_version": PIPELINE_VERSION, "split_seed": cl.SPLIT_SEED, "test_share": cl.TEST_SHARE}

    # 1. data + audit -------------------------------------------------------------------------------
    poss = store.read_table("possessions").merge(
        meta[["match_id", "match_date"]].assign(match_date=lambda d: d["match_date"].astype(str)), on="match_id")
    summary["possessions_all"] = len(poss)
    summary["matches"] = int(poss["match_id"].nunique())
    summary["duplicate_possession_keys"] = int(poss.duplicated(["match_id", "possession"]).sum())
    goals_events = int(pd.read_csv(store.summary_path)["home_score"].sum() + pd.read_csv(store.summary_path)["away_score"].sum())
    summary["goal_reconciliation"] = {"possession_tables": int(poss["n_goals"].sum() + poss["n_opponent_goals"].sum()),
                                      "official_scores": goals_events}
    scoped, scope = cl.scope_possessions(cl.add_style_features(poss))
    summary["scope"] = scope
    tr_ids, te_ids = cl.match_split(scoped["match_id"])
    train, test = cl.split_by_match(scoped, tr_ids, te_ids)
    summary["split"] = {"train_matches": len(tr_ids), "test_matches": len(te_ids), "train_possessions": len(train),
                        "test_possessions": len(test),
                        "arsenal_train_matches": int(train.loc[train["team"] == team, "match_id"].nunique()),
                        "arsenal_test_matches": int(test.loc[test["team"] == team, "match_id"].nunique())}
    pd.Series(te_ids, name="match_id").to_csv(OUT / "test_matches.csv", index=False)

    cand = candidate_columns(train)
    summary["candidate_missing"] = {c: int(cand[c].isna().sum()) for c in CANDIDATES if cand[c].isna().any()}
    summary["candidate_quantiles"] = cand[CANDIDATES].quantile([0.0, 0.01, 0.5, 0.99, 1.0]).round(3).to_dict()
    rho = cand[CANDIDATES].corr(method="spearman")
    rho.round(3).to_csv(OUT / "candidate_spearman_train.csv")
    A = cl.FEATURE_SETS[cl.PRIMARY_FEATURE_SET]
    save_figure(vc.plot_correlation(rho, A, len(train)), VISUALIZATION_DIR / "clusters_feature_correlation.png")

    # 2. leakage probe -----------------------------------------------------------------------------
    leak = cl.leakage_probe(train, test, {**cl.FEATURE_SETS, "start_x_only": ["start_x"]})
    leak.to_csv(OUT / "leakage_probe.csv", index=False)

    # 3. K-Means k scan + null + stability -----------------------------------------------------------
    ev = cl.evaluate_kmeans(train, test, A, ks=range(2, 11))
    ev.to_csv(OUT / "kmeans_k_scan.csv", index=False)
    null = pd.DataFrame([cl.null_silhouette(train, A, k) for k in (2, 3, 4, 5, 6)])
    null.to_csv(OUT / "null_silhouette.csv", index=False)
    save_figure(vc.plot_k_selection(ev, args.k, null, len(train), len(test), cl.PRIMARY_FEATURE_SET),
                VISUALIZATION_DIR / "clusters_k_selection.png")
    robust = []
    for k in sorted({args.alt_k, args.k}):
        boot = cl.match_bootstrap_ari(train, test, A, k, n_boot=20)
        robust.append({"k": k, **cl.temporal_split_ari(scoped, A, k), "bootstrap_ari_mean": float(boot.mean()),
                       "bootstrap_ari_min": float(boot.min()), **cl.ward_vs_kmeans(train, A, k)})
    pd.DataFrame(robust).to_csv(OUT / "robustness.csv", index=False)
    pd.concat([cl.feature_set_agreement(train, test, k, cl.FEATURE_SETS) for k in sorted({args.alt_k, args.k})]
              ).to_csv(OUT / "feature_set_sensitivity.csv", index=False)
    set_metrics = pd.concat([cl.evaluate_kmeans(train, test, feats, ks=sorted({args.alt_k, args.k})).assign(feature_set=name)
                             for name, feats in cl.FEATURE_SETS.items() if name != cl.PRIMARY_FEATURE_SET])
    set_metrics.to_csv(OUT / "feature_set_kmeans_metrics.csv", index=False)
    open_play = scoped[scoped["play_pattern"].isin(["Regular Play", "From Counter", "From Keeper"])]
    op_tr, op_te = cl.split_by_match(open_play, tr_ids, te_ids)
    cl.evaluate_kmeans(op_tr, op_te, A, ks=sorted({args.alt_k, args.k})).assign(subset="open_play_only").to_csv(
        OUT / "open_play_only_metrics.csv", index=False)
    cl.dbscan_probe(train, A).to_csv(OUT / "dbscan_probe.csv", index=False)

    # 4. interpretation ----------------------------------------------------------------------------
    for k in sorted({args.alt_k, args.k}):
        pipe = cl.fit_kmeans(train, A, k, cl.SPLIT_SEED)
        mapping = cl.size_order(pipe.named_steps["kmeans"].labels_)
        l_tr = mapping[pipe.named_steps["kmeans"].labels_]
        l_te = mapping[pipe.predict(cl.design_matrix(test, A))]
        Xte = cl.transform(pipe, test, A)
        everyone = pd.concat([train, test], ignore_index=True)
        l_all = mapping[pipe.predict(cl.design_matrix(everyone, A))]
        prof_te, prof_tr = ci.cluster_profile(test, l_te), ci.cluster_profile(train, l_tr)
        prof_te.to_csv(OUT / f"k{k}_profile_test.csv")
        prof_tr.to_csv(OUT / f"k{k}_profile_train.csv")
        diffs = ci.standardized_differences(Xte, l_te, A)
        diffs.to_csv(OUT / f"k{k}_standardized_inputs_test.csv")
        ci.eta_squared(Xte, l_te, A).to_csv(OUT / f"k{k}_eta_squared_test.csv")
        ci.match_dispersion(everyone, l_all).to_csv(OUT / f"k{k}_match_dispersion.csv")
        ci.team_concentration(everyone, l_all).to_csv(OUT / f"k{k}_team_concentration.csv")
        tvl = ci.team_vs_league(everyone, l_all, team)
        tvl.to_csv(OUT / f"k{k}_{team.lower()}_vs_league.csv")
        pd.crosstab(l_all, everyone["play_pattern"], normalize="index").to_csv(OUT / f"k{k}_play_pattern.csv")
        team_shares = ci.shares_by_group(everyone, l_all, "team")
        team_shares.to_csv(OUT / f"k{k}_team_shares.csv")
        centers = pipe.named_steps["kmeans"].cluster_centers_[np.argsort(mapping)]
        reps = ci.representatives(Xte, l_te, centers, n=3)
        rep_rows = test.loc[np.concatenate(list(reps.values())),
                            ["match_id", "possession", "team", "period", "start_time", "play_pattern",
                             "n_passes", "duration_s", "start_x", "end_x", "outcome"]].assign(
            cluster=np.repeat(list(reps), [len(v) for v in reps.values()]) + 1)
        rep_rows.to_csv(OUT / f"k{k}_representatives.csv", index=False)
        if k != args.k:
            continue
        overall = {"share": 1 / k, "shot_rate": float(test["has_shot"].mean()),
                   "final_third_entry_rate": float((test["n_final_third_entries"] > 0).mean()),
                   "median_n_passes": float(test["n_passes"].median()), "start_x": float(test["start_x"].mean()),
                   "end_x": float(test["end_x"].mean())}
        overall.pop("share")
        save_figure(vc.plot_profile_heatmap(diffs, prof_te["share"], len(test)),
                    VISUALIZATION_DIR / "clusters_input_profile.png")
        save_figure(vc.plot_football_metrics(prof_te, overall, len(test)),
                    VISUALIZATION_DIR / "clusters_football_metrics.png")
        save_figure(vc.plot_location_density(test, l_te, f"Held-out matches, {len(test):,} possessions"),
                    VISUALIZATION_DIR / "clusters_start_end_locations.png")
        save_figure(vc.plot_team_vs_league(tvl, team), VISUALIZATION_DIR / f"clusters_{team.lower()}_vs_league.png")
        paths, captions = {}, {}
        for c, idx in reps.items():
            paths[c], captions[c] = [], []
            for i in idx:
                row = test.loc[i]
                events = pd.read_parquet(store.table_path("events", int(row["match_id"])), columns=EVENT_COLS)
                paths[c].append(ordered_path(events, int(row["possession"])))
                home_away = meta.loc[meta["match_id"] == row["match_id"], ["home_team", "away_team"]].iloc[0]
                captions[c].append(f"{row['team']} ({home_away['home_team']} v {home_away['away_team']}), "
                                   f"P{row['period']} {str(row['start_time'])[:5]}\n        {row['play_pattern']}, "
                                   f"{int(row['n_passes'])} passes, {row['duration_s']:.0f} s, ends: {row['outcome']}")
        save_figure(vc.plot_representative_paths(paths, captions),
                    VISUALIZATION_DIR / "clusters_representative_paths.png")

    summary["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "summary.json").write_text(json.dumps(jsonable(summary), indent=1))
    print(json.dumps(jsonable(summary), indent=1)[:3000])


if __name__ == "__main__":
    main()
