"""Day 4: open-play pattern discovery with a train / validation / test protocol.

    python scripts/process_season.py --all-teams          # possession tables, pipeline >= 2.7
    python scripts/run_open_play_discovery.py --stage select
    python scripts/run_open_play_discovery.py --stage test

``select`` reads training and validation matches only: classification counts, split, feature audit,
baselines, candidates B-D (protocol.DAY4_CANDIDATES), the pre-registered selection rule, validation
interpretation, and writes ``frozen_model.json``. ``test`` refuses to run without that file, refits the
frozen configuration on the training matches (deterministic), evaluates it once on the untouched test
matches and runs the Arsenal case study. Outputs: data/processed/open_play/ and
data/processed/visualizations/open_play_*.png (git-ignored).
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
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from footnol.analytics import cluster_interpretation as ci  # noqa: E402
from footnol.analytics import clustering as cl  # noqa: E402
from footnol.analytics import open_play as op  # noqa: E402
from footnol.analytics import protocol as P  # noqa: E402
from footnol.analytics.possessions import ordered_path  # noqa: E402
from footnol.data.loader import StatsBombLoader  # noqa: E402
from footnol.paths import CONFIG_DIR, PROCESSED_DIR, VISUALIZATION_DIR  # noqa: E402
from footnol.pipeline.season import PIPELINE_VERSION, SeasonStore  # noqa: E402
from footnol.visualization import clusters as vc  # noqa: E402
from footnol.visualization.pitch import save_figure  # noqa: E402

OUT = PROCESSED_DIR / "open_play"
FROZEN = OUT / "frozen_model.json"
TEST_RESULTS = OUT / "final_test_results.json"
EVENT_COLS = ["match_id", "index", "period", "possession", "possession_team", "team", "event_type",
              "location_x", "location_y", "pass_outcome", "pass_end_x", "pass_end_y", "carry_end_x", "carry_end_y"]
DAY3_REPORTED = {"silhouette_test": 0.194, "silhouette_null": 0.119, "seed_ari_mean": 0.969,
                 "bootstrap_ari_mean": 0.960, "open_play_seed_ari_min_k5": 0.291, "ward_vs_kmeans_ari": 0.380}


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


def load(cid: int, sid: int):
    """Possessions of all matches with context, the match table and the three-way split."""
    meta = StatsBombLoader(allow_download=False).matches(cid, sid)
    store = SeasonStore(cid, sid)
    manifests = {int(p.stem): json.loads(p.read_text()) for p in (store.root / "manifests").glob("*.json")}
    if set(meta["match_id"]) - set(manifests):
        raise SystemExit("league incomplete: run scripts/process_season.py --all-teams")
    versions = {m["pipeline_version"] for m in manifests.values()}
    if versions != {PIPELINE_VERSION}:
        raise SystemExit(f"possession tables from pipeline {versions}, need {PIPELINE_VERSION}")
    matches = meta[["match_id", "match_date", "home_team", "away_team"]].copy()
    poss = op.add_context(store.read_table("possessions"))
    poss = ci.add_match_context(poss, matches)
    assignment = P.three_way_match_split(matches)
    return store, meta, matches, poss, assignment


def open_play_scope(poss: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    o = poss[poss["analysis_group"] == "open_play"]
    scoped, rep = cl.scope_possessions(cl.add_style_features(o))
    return scoped, rep


def interpretation(df: pd.DataFrame, labels: np.ndarray, Xt: np.ndarray, features: list[str], tag: str) -> dict:
    """Profiles and driver checks for one labelled set of possessions."""
    prof = ci.cluster_profile(df, labels)
    prof.to_csv(OUT / f"{tag}_profile.csv")
    ci.standardized_differences(Xt, labels, features).to_csv(OUT / f"{tag}_standardized_inputs.csv")
    drivers = {
        "eta2_inputs": ci.eta_squared(Xt, labels, features).round(3).to_dict(),
        "eta2_start_x": float(ci.eta_squared(df[["start_x"]].to_numpy(float), labels, ["start_x"]).iloc[0]),
        "eta2_log_n_passes": float(ci.eta_squared(np.log1p(df[["n_passes"]].to_numpy(float)), labels,
                                                  ["n_passes"]).iloc[0]),
        "length_bins_ari": cl.length_slicing_ari(df, labels),
        "cramers_v_team": ci.cramers_v(labels, df["team"]),
        "cramers_v_match": ci.cramers_v(labels, df["match_id"]),
        "cramers_v_game_state": ci.cramers_v(labels, df["game_state"]),
        "cramers_v_home": ci.cramers_v(labels, df["is_home"]),
        "cramers_v_play_pattern": ci.cramers_v(labels, df["play_pattern"]),
        "cramers_v_start_event": ci.cramers_v(labels, df["start_event_type"]),
    }
    pd.crosstab(labels, df["play_pattern"], normalize="index").to_csv(OUT / f"{tag}_play_pattern.csv")
    pd.crosstab(labels, df["start_event_type"], normalize="index").to_csv(OUT / f"{tag}_start_event.csv")
    ci.team_concentration(df, labels).to_csv(OUT / f"{tag}_team_concentration.csv")
    ci.match_dispersion(df, labels, min_possessions=20).to_csv(OUT / f"{tag}_match_dispersion.csv")
    return drivers


def stage_select(cid: int, sid: int, team: str) -> None:
    t0 = time.time()
    store, meta, matches, poss, assignment = load(cid, sid)
    OUT.mkdir(parents=True, exist_ok=True)
    s: dict = {"pipeline_version": PIPELINE_VERSION, "split_seed": P.SPLIT_SEED}

    # 1. classification -----------------------------------------------------------------------------
    op.classification_summary(poss).to_csv(OUT / "classification_summary.csv", index=False)
    op.counts_by(poss, "team").to_csv(OUT / "counts_by_team.csv")
    op.counts_by(poss, "match_id").to_csv(OUT / "counts_by_match.csv")
    op.restart_continuation(poss).to_csv(OUT / "restart_continuation.csv")
    scoped, scope = open_play_scope(poss)
    s["retention"] = {"possessions_all": len(poss),
                      "open_play": int((poss["analysis_group"] == "open_play").sum()),
                      "restart_origin": int((poss["analysis_group"] == "restart_origin").sum()),
                      "excluded_other": int((poss["analysis_group"] == "excluded_other").sum()),
                      "origin_pattern_conflicts": int(poss["origin_pattern_conflict"].sum()),
                      "open_play_scope": scope}

    # 2. split ----------------------------------------------------------------------------------------
    assignment.to_csv(OUT / "match_split.csv", index=False)
    P.team_representation(assignment).to_csv(OUT / "split_team_representation.csv")
    sp = scoped.merge(assignment[["match_id", "split"]], on="match_id")
    allp = poss.merge(assignment[["match_id", "split"]], on="match_id")
    s["split"] = {name: {"matches": int((assignment["split"] == name).sum()),
                         "possessions_all": int((allp["split"] == name).sum()),
                         "open_play_scoped": int((sp["split"] == name).sum()),
                         f"{team}_matches": int(sp.loc[(sp["split"] == name) & (sp["team"] == team), "match_id"].nunique())}
                  for name in P.SPLITS}
    tr_rep = P.team_representation(assignment)
    s["split"]["team_matches_min_max"] = {c: [int(tr_rep[c].min()), int(tr_rep[c].max())] for c in P.SPLITS}
    del sp, allp

    # From here on: training and validation matches only.
    train, val = P.selection_data(scoped, assignment)
    s["selection_rows"] = {"train": len(train), "validation": len(val)}

    # 3. feature audit (training) and leakage probe (train -> validation) ------------------------------
    cand = cl.candidate_columns(train)
    rho = cand[cl.CANDIDATE_COLUMNS].corr(method="spearman")
    rho.round(3).to_csv(OUT / "open_play_spearman_train.csv")
    save_figure(vc.plot_correlation(rho, P.DAY4_FEATURE_SETS["A_style"], len(train)),
                VISUALIZATION_DIR / "open_play_feature_correlation.png")
    cl.leakage_probe(train, val, {**P.DAY4_FEATURE_SETS, "start_x_only": ["start_x"],
                                  "n_passes_only": ["n_passes"]}).to_csv(OUT / "leakage_probe_validation.csv", index=False)

    # 4. baseline A: Day 3 reproduced, and the Day 3 configuration under the Day 4 protocol -------------
    A = P.DAY4_FEATURE_SETS["A_style"]
    all_scoped, _ = cl.scope_possessions(cl.add_style_features(poss))
    d3_tr_ids, d3_te_ids = cl.match_split(all_scoped["match_id"])
    d3_tr, d3_te = cl.split_by_match(all_scoped, d3_tr_ids, d3_te_ids)
    d3 = cl.evaluate_kmeans(d3_tr, d3_te, A, ks=[5]).iloc[0].to_dict()
    d3["null_silhouette"] = cl.null_silhouette(d3_tr, A, 5)["silhouette_null_mean"]
    d3["bootstrap_ari_mean"] = float(cl.match_bootstrap_ari(d3_tr, d3_te, A, 5, n_boot=20).mean())
    s["baseline_A_day3_reproduced"] = {"reported": DAY3_REPORTED, "now": d3}
    a_tr, a_va = P.selection_data(all_scoped, assignment)
    del d3_tr, d3_te, all_scoped
    base_rows = [{"experiment": "A_all_possessions_day3_config", **P.evaluate_candidate(a_tr, a_va, "kmeans", A, k)}
                 for k in P.DAY4_K_RANGE]
    del a_tr, a_va
    pd.DataFrame(base_rows).to_csv(OUT / "baseline_A_validation.csv", index=False)

    # 5. candidates B-D on open play --------------------------------------------------------------------
    rows = []
    for exp, method, fs in P.DAY4_CANDIDATES:
        for k in P.DAY4_K_RANGE:
            rows.append({"experiment": exp, "feature_set": fs, **P.evaluate_candidate(
                train, val, method, P.DAY4_FEATURE_SETS[fs], k)})
            logging.warning("%s k=%d done (%.0f s)", exp, k, time.time() - t0)
    res = pd.DataFrame(rows)
    res["passed_gates"] = res.apply(P.passes_gates, axis=1)
    res.to_csv(OUT / "candidates_validation.csv", index=False)
    chosen = P.select_model(res)
    chosen["seed"] = P.SPLIT_SEED
    chosen["comparator"] = {"experiment": "A_all_possessions_day3_config", "method": "kmeans",
                            "feature_set": "A_style", "k": 5, "population": "all scoped possessions"}
    save_figure(vc.plot_candidate_scan(res, chosen, len(train), len(val)),
                VISUALIZATION_DIR / "open_play_model_selection.png")

    # 6. freeze before anything touches the test matches ---------------------------------------------
    frozen = P.freeze(FROZEN, chosen, assignment)
    s["frozen"] = {"config": chosen, "config_sha256": frozen["config_sha256"]}

    # 7. interpretation on validation matches -----------------------------------------------------------
    feats = P.DAY4_FEATURE_SETS[chosen["feature_set"]]
    k = int(chosen["k"])
    model = P.apply_frozen(chosen, train, feats)
    raw_tr = model.predict(cl.design_matrix(train, feats))
    mapping = cl.size_order(raw_tr)
    lab_va = mapping[model.predict(cl.design_matrix(val, feats))]
    Xva = model.named_steps["prep"].transform(cl.design_matrix(val, feats))
    s["validation_drivers"] = interpretation(val, lab_va, Xva, feats, "validation")
    s["train_shares"] = (np.bincount(mapping[raw_tr], minlength=k) / len(raw_tr)).round(4).tolist()
    prof = ci.cluster_profile(val, lab_va)
    diffs = ci.standardized_differences(Xva, lab_va, feats)
    overall = {"shot_rate": float(val["has_shot"].mean()),
               "final_third_entry_rate": float((val["n_final_third_entries"] > 0).mean()),
               "median_n_passes": float(val["n_passes"].median()), "start_x": float(val["start_x"].mean()),
               "end_x": float(val["end_x"].mean())}
    save_figure(vc.plot_profile_heatmap(diffs, prof["share"], len(val), "Validation"), VISUALIZATION_DIR / "open_play_input_profile.png")
    save_figure(vc.plot_football_metrics(prof, overall, len(val), "validation"), VISUALIZATION_DIR / "open_play_football_metrics.png")
    save_figure(vc.plot_location_density(val, lab_va, f"Validation matches, open play, {len(val):,} possessions"),
                VISUALIZATION_DIR / "open_play_start_end_locations.png")
    centers = np.array([Xva[lab_va == c].mean(axis=0) for c in range(k)])
    reps = ci.representatives(Xva, lab_va, centers, n=3)
    paths, captions, rep_rows = {}, {}, []
    for c, idx in reps.items():
        paths[c], captions[c] = [], []
        for i in idx:
            row = val.loc[i]
            events = pd.read_parquet(store.table_path("events", int(row["match_id"])), columns=EVENT_COLS)
            paths[c].append(ordered_path(events, int(row["possession"])))
            mt = meta.loc[meta["match_id"] == row["match_id"]].iloc[0]
            captions[c].append(f"{row['team']} ({mt['home_team']} v {mt['away_team']}), P{row['period']} "
                               f"{str(row['start_time'])[:5]}\n        {row['play_pattern']} / {row['start_event_type']}, "
                               f"{int(row['n_passes'])} passes, {row['duration_s']:.0f} s, ends: {row['outcome']}")
            rep_rows.append({"cluster": c + 1, **row[["match_id", "possession", "team", "period", "start_time",
                                                      "play_pattern", "start_event_type", "n_passes", "duration_s",
                                                      "start_x", "end_x", "outcome"]].to_dict()})
    pd.DataFrame(rep_rows).to_csv(OUT / "validation_representatives.csv", index=False)
    save_figure(vc.plot_representative_paths(paths, captions, "Validation"), VISUALIZATION_DIR / "open_play_representative_paths.png")

    s["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "selection_summary.json").write_text(json.dumps(jsonable(s), indent=1))
    print(json.dumps(jsonable({"frozen": s["frozen"], "runtime_s": s["runtime_s"]}), indent=1))


def evaluate_on(train: pd.DataFrame, test: pd.DataFrame, cfg: dict, feats: list[str]) -> dict:
    """The frozen configuration on the untouched test matches: same statistics as in selection,
    with test in the role validation had (models are fitted on training matches only, except the
    replication model, which is fitted on test by definition)."""
    out = P.evaluate_candidate(train, test, cfg["method"], feats, int(cfg["k"]), seed=int(cfg["seed"]))
    return {k.replace("_null_val", "_null").replace("_val", ""): v for k, v in out.items()}   # computed on test


def stage_test(cid: int, sid: int, team: str) -> None:
    t0 = time.time()
    store, meta, matches, poss, assignment = load(cid, sid)
    frozen = P.check_frozen(FROZEN, assignment)
    cfg = frozen["config"]
    scoped, _ = open_play_scope(poss)
    train, val = P.selection_data(scoped, assignment)
    test = P.take(scoped, assignment, "test")
    feats = P.DAY4_FEATURE_SETS[cfg["feature_set"]]
    k = int(cfg["k"])
    res = {"selected": evaluate_on(train, test, cfg, feats)}
    # pre-declared comparator: Day 3 configuration (all possessions, k = 5), same protocol
    all_scoped, _ = cl.scope_possessions(cl.add_style_features(poss))
    a_tr = P.take(all_scoped, assignment, "train")
    a_te = P.take(all_scoped, assignment, "test")
    comp = cfg["comparator"]
    res["comparator_day3_config_all_possessions"] = evaluate_on(
        a_tr, a_te, {"method": comp["method"], "k": comp["k"], "seed": cfg["seed"]}, P.DAY4_FEATURE_SETS["A_style"])
    del all_scoped, a_tr, a_te

    model = P.apply_frozen(cfg, train, feats)
    mapping = cl.size_order(model.predict(cl.design_matrix(train, feats)))
    lab_va = mapping[model.predict(cl.design_matrix(val, feats))]
    lab_te = mapping[model.predict(cl.design_matrix(test, feats))]
    sh_va, sh_te = (np.bincount(x, minlength=k) / len(x) for x in (lab_va, lab_te))
    res["shares_validation"], res["shares_test"] = sh_va.round(4).tolist(), sh_te.round(4).tolist()
    res["max_share_difference_validation_vs_test"] = float(np.abs(sh_va - sh_te).max())
    pv, pt = ci.cluster_profile(val, lab_va), ci.cluster_profile(test, lab_te)
    pt.to_csv(OUT / "test_profile.csv")
    res["max_profile_difference_validation_vs_test"] = {
        c: float((pv[c] - pt[c]).abs().max()) for c in ("start_x", "n_passes", "tempo", "shot_rate", "end_x")}
    Xte = model.named_steps["prep"].transform(cl.design_matrix(test, feats))
    res["test_drivers"] = interpretation(test, lab_te, Xte, feats, "test")
    res["label_agreement_val_model_vs_train_model_on_test"] = float(adjusted_rand_score(
        lab_te, P.make_model(cfg["method"], feats, k, int(cfg["seed"])).fit(cl.design_matrix(val, feats))
        .predict(cl.design_matrix(test, feats))))
    if k == 2:                                   # is the 2-way split two groups or a cut through one cloud?
        centers = model.named_steps["model"].cluster_centers_
        Xva = model.named_steps["prep"].transform(cl.design_matrix(val, feats))
        res["projection_validation"] = ci.two_cluster_projection(Xva, centers, seed=int(cfg["seed"]))
        res["projection_test"] = ci.two_cluster_projection(Xte, centers, seed=int(cfg["seed"]))
    P.record_test(TEST_RESULTS, frozen, jsonable(res))

    # Arsenal case study (all splits; descriptive, after the model was frozen and tested) -----------------
    everyone = pd.concat([train, val, test], ignore_index=True)
    lab = mapping[model.predict(cl.design_matrix(everyone, feats))]
    tvl = ci.team_vs_league(everyone, lab, team)
    tvl.to_csv(OUT / f"{team.lower()}_vs_league.csv")
    save_figure(vc.plot_team_vs_league(tvl, team, "Open-play possessions (all splits)"), VISUALIZATION_DIR / f"open_play_{team.lower()}_vs_league.png")
    for by in ("game_state", "is_home"):
        ci.shares_within(everyone, lab, team, by).to_csv(OUT / f"{team.lower()}_shares_by_{by}.csv")
    table = pd.read_csv(store.summary_path)
    pts = {}
    for _, r in table.iterrows():
        hs, as_ = r["home_score"], r["away_score"]
        pts[r["home_team"]] = pts.get(r["home_team"], 0) + (3 if hs > as_ else 1 if hs == as_ else 0)
        pts[r["away_team"]] = pts.get(r["away_team"], 0) + (3 if as_ > hs else 1 if hs == as_ else 0)
    top_half = set(pd.Series(pts).sort_values(ascending=False).index[:10])
    everyone["opponent_half"] = np.where(everyone["opponent"].isin(top_half), "top_10_opponent", "bottom_10_opponent")
    ci.shares_within(everyone, lab, team, "opponent_half").to_csv(OUT / f"{team.lower()}_shares_by_opponent_half.csv")
    per_match = pd.crosstab([everyone["team"], everyone["match_id"]], lab, normalize="index")
    disp = per_match.groupby(level=0).agg(["median", lambda x: x.quantile(0.1), lambda x: x.quantile(0.9)])
    disp.to_csv(OUT / "per_team_match_share_spread.csv")
    res_arsenal = {"team_vs_league": tvl.round(4).reset_index().to_dict("records"),
                   "cramers_v_team_all": ci.cramers_v(lab, everyone["team"]),
                   "possessions": int((everyone["team"] == team).sum())}
    (OUT / "arsenal_case_study.json").write_text(json.dumps(jsonable(res_arsenal), indent=1))
    print(json.dumps(jsonable({"test": res["selected"], "runtime_s": round(time.time() - t0, 1)}), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select", "test"], required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    (stage_select if args.stage == "select" else stage_test)(cfg["competition_id"], cfg["season_id"], cfg["team"])


if __name__ == "__main__":
    main()
