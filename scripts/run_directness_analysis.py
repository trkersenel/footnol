"""Day 5: open-play directness and team differences after match context.

    python scripts/process_season.py --all-teams                # possession tables, pipeline >= 2.8
    python scripts/run_directness_analysis.py --stage develop   # training + validation matches only
    python scripts/run_directness_analysis.py --stage test      # once; needs the frozen plan

Uses the Day 4 match split unchanged (protocol.three_way_match_split, seed 2026). ``develop`` never
reads test possessions for any statistic: component audit, PCA, composites and winsorisation are fitted
on training matches; the model, its intervals and the sensitivity variants run on training matches;
validation matches give the design check (replication of team effects). It then freezes the plan.
``test`` runs the pre-registered confirmatory analysis once on the test matches, then the full-season
descriptive analysis (labelled as such). Outputs: data/processed/directness/, figures
data/processed/visualizations/directness_*.png (git-ignored).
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

from footnol.analytics import clustering as cl  # noqa: E402
from footnol.analytics import context as cx  # noqa: E402
from footnol.analytics import directness as dr  # noqa: E402
from footnol.analytics import open_play as op  # noqa: E402
from footnol.analytics import protocol as P  # noqa: E402
from footnol.analytics import team_effects as te  # noqa: E402
from footnol.data.loader import StatsBombLoader  # noqa: E402
from footnol.paths import CONFIG_DIR, PROCESSED_DIR, VISUALIZATION_DIR  # noqa: E402
from footnol.pipeline.season import PIPELINE_VERSION, SeasonStore  # noqa: E402
from footnol.visualization import directness as vd  # noqa: E402
from footnol.visualization.clusters import plot_correlation  # noqa: E402
from footnol.visualization.pitch import save_figure  # noqa: E402

OUT = PROCESSED_DIR / "directness"
FROZEN = OUT / "frozen_model.json"
TEST_RESULTS = OUT / "final_test_results.json"
PRIMARY = dr.PRIMARY_OUTCOME
SENS_BOOT = 200
SPLIT_HALVES = 20


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.integer | np.bool_):
        return obj.item()
    if isinstance(obj, np.floating | float):
        return None if not np.isfinite(obj) else round(float(obj), 5)
    return obj


def load(cid: int, sid: int) -> dict:
    """Possessions with context (computed on the complete tables) and directness components, open-play
    scope, plus audit counts. Reads 6 event columns per match (dismissals, minute check)."""
    meta = StatsBombLoader(allow_download=False).matches(cid, sid)
    store = SeasonStore(cid, sid)
    manifests = {int(p.stem): json.loads(p.read_text()) for p in (store.root / "manifests").glob("*.json")}
    if set(meta["match_id"]) - set(manifests) or {m["pipeline_version"] for m in manifests.values()} != {PIPELINE_VERSION}:
        raise SystemExit(f"need all matches at pipeline {PIPELINE_VERSION}: rerun scripts/process_season.py --all-teams")
    ev_cols = ["match_id", "index", "period", "team", "card", "minute"]
    events = [pd.read_parquet(store.table_path("events", int(m)), columns=ev_cols) for m in sorted(meta["match_id"])]
    sent_off = pd.concat([cx.dismissals(e) for e in events], ignore_index=True)
    minutes = pd.concat([e[["match_id", "index", "minute"]] for e in events], ignore_index=True)
    del events
    poss = store.read_table("possessions")
    poss = cx.add_context(poss, meta, sent_off)                 # complete tables: restarts included
    poss = op.add_context(poss)
    chk = poss.merge(minutes.rename(columns={"index": "start_index", "minute": "sb_minute"}),
                     on=["match_id", "start_index"], how="left")
    minute_agree = float((np.floor(chk["match_minute"]) == chk["sb_minute"]).mean())
    scoped, scope = cl.scope_possessions(poss[poss["analysis_group"] == "open_play"])
    scoped = dr.add_directness(scoped)
    no_path = scoped[PRIMARY].isna()
    scoped = scoped[~no_path].reset_index(drop=True)
    scoped["start_third"] = pd.cut(scoped["start_x"], [-np.inf, 40, 80, np.inf],
                                   labels=["defensive", "middle", "attacking"]).astype(str)
    w = np.minimum((scoped["start_clock_s"] // 1800).astype(int), 1)
    scoped["minute_window_30"] = np.where(scoped["period"] == 1, np.array(["P1 0-30", "P1 30-45+"])[w],
                                          np.array(["P2 45-75", "P2 75-90+"])[w])
    assignment = P.three_way_match_split(meta[["match_id", "match_date", "home_team", "away_team"]])
    teams = sorted(set(meta["home_team"]) | set(meta["away_team"]))
    audit = {"possessions_all": len(poss), "open_play": int((poss["analysis_group"] == "open_play").sum()),
             "scope": scope, "excluded_zero_path_length": int(no_path.sum()), "analysed": len(scoped),
             "context_missing": int(cx.missingness(poss).sum()), "dismissals": len(sent_off),
             "dismissal_matches": int(sent_off["match_id"].nunique()),
             "possessions_with_player_imbalance": int((scoped["numbers"] != "even").sum()),
             "minute_agreement_with_statsbomb": minute_agree,
             "game_state_share": scoped["game_state"].value_counts(normalize=True).round(4).to_dict(),
             "numbers_count": scoped["numbers"].value_counts().to_dict()}
    return {"meta": meta, "store": store, "poss": poss, "scoped": scoped, "assignment": assignment,
            "teams": teams, "audit": audit}


def effects_with_ci(df, outcome, teams, n_boot=te.N_BOOT, **kw) -> tuple[pd.DataFrame, pd.Series, int]:
    eff, coef = te.fit(df, outcome, teams, **kw)
    boots, deficient = te.bootstrap_fit(df, outcome, teams, n_boot=n_boot, **kw)
    ci = te.interval(eff, boots[[f"effect[{t}]" for t in teams]].set_axis(teams, axis=1))
    coef_ci = te.interval(coef, boots[list(coef.index)])
    return ci, coef_ci, deficient


def split_half_reliability(df, outcome, teams, n: int = SPLIT_HALVES, seed: int = te.BOOT_SEED) -> dict:
    """Correlation of adjusted team effects between random halves of the matches (noise ceiling),
    and its Spearman-Brown projection to the full set."""
    ids = np.array(sorted(df["match_id"].unique()))
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n):
        half = set(rng.permutation(ids)[: len(ids) // 2])
        a, b = df[df["match_id"].isin(half)], df[~df["match_id"].isin(half)]
        try:
            rs.append(te.replication(te.fit(a, outcome, teams)[0], te.fit(b, outcome, teams)[0])["pearson"])
        except ValueError:
            continue
    r = float(np.mean(rs))
    return {"halves": len(rs), "r_half_mean": r, "r_half_min": float(np.min(rs)),
            "spearman_brown_full": 2 * r / (1 + r)}


def joint_replication(a_df, b_df, outcome, teams, n_boot=te.N_BOOT, seed=te.BOOT_SEED, **kw) -> dict:
    """Pearson r between team effects from two disjoint sets of matches, with an interval from
    resampling matches within each set independently."""
    ea, _ = te.fit(a_df, outcome, teams, **kw)
    eb, _ = te.fit(b_df, outcome, teams, **kw)
    ba, _ = te.bootstrap_fit(a_df, outcome, teams, n_boot=n_boot, seed=seed, **kw)
    bb, _ = te.bootstrap_fit(b_df, outcome, teams, n_boot=n_boot, seed=seed + 1, **kw)
    cols = [f"effect[{t}]" for t in teams]
    n = min(len(ba), len(bb))
    rs = [np.corrcoef(ba[cols].iloc[i], bb[cols].iloc[i])[0, 1] for i in range(n)]
    return {**te.replication(ea, eb), "pearson_lo": float(np.quantile(rs, 0.025)),
            "pearson_hi": float(np.quantile(rs, 0.975)), "boot": n}


def sensitivity(train, teams, team, primary_eff) -> pd.DataFrame:
    """The pre-registered variants (te.SENSITIVITY) on training matches; team effect in SD units."""
    variants = {
        "primary": (PRIMARY, train, {}),
        "secondary_vertical_speed": ("vertical_speed", train, {}),
        "secondary_forward_pass_ratio": ("forward_pass_ratio", train, {}),
        **{f"composite_{k}": (f"composite_{k}", train, {}) for k in dr.COMPOSITE_WEIGHTS},
        "start_third_adjusted": (PRIMARY, train, {"extra": {"start_third": "defensive"}}),
        "min_3_passes": (PRIMARY, train[train["n_passes"] >= 3], {}),
        "minute_windows_30": (PRIMARY, train, {"context": ("game_state", "is_home", "numbers"),
                                               "extra": {"minute_window_30": "P1 0-30"}}),
        "period_only": (PRIMARY, train, {"context": ("game_state", "is_home", "numbers"), "extra": {"period": 1}}),
        "no_opponent_term": (PRIMARY, train, {"opponent": False}),
    }
    assert set(variants) - {"primary"} == set(te.SENSITIVITY)
    rows = {}
    for name, (outcome, data, kw) in variants.items():
        ci, _, _ = effects_with_ci(data, outcome, teams, n_boot=SENS_BOOT, **kw)
        sd = data[outcome].std()
        rows[name] = {"outcome": outcome, "possessions": len(data), "effect": ci.loc[team, "estimate"],
                      "effect_sd": ci.loc[team, "estimate"] / sd, "lo_sd": ci.loc[team, "lo"] / sd,
                      "hi_sd": ci.loc[team, "hi"] / sd,
                      "r_with_primary": te.replication(ci["estimate"], primary_eff)["pearson"],
                      "team_rank_of_20": int(ci["estimate"].rank(ascending=False)[team])}
    return pd.DataFrame(rows).T


def stage_develop(cid: int, sid: int, team: str) -> None:
    t0 = time.time()
    d = load(cid, sid)
    OUT.mkdir(parents=True, exist_ok=True)
    scoped, assignment, teams = d["scoped"], d["assignment"], d["teams"]
    s = {"pipeline_version": PIPELINE_VERSION, "audit": d["audit"]}
    sp = scoped.merge(assignment[["match_id", "split"]], on="match_id")
    s["split"] = {k: {"matches": int((assignment["split"] == k).sum()), "possessions": int((sp["split"] == k).sum()),
                      f"{team}_matches": int(sp.loc[(sp["split"] == k) & (sp["team"] == team), "match_id"].nunique()),
                      f"{team}_possessions": int(((sp["split"] == k) & (sp["team"] == team)).sum())} for k in P.SPLITS}
    old = PROCESSED_DIR / "open_play" / "match_split.csv"
    if old.exists():
        prev = pd.read_csv(old)[["match_id", "split"]].sort_values("match_id").reset_index(drop=True)
        s["split_identical_to_day4"] = bool(prev.equals(assignment[["match_id", "split"]].sort_values("match_id")
                                                        .reset_index(drop=True)))
    del sp
    train, val = P.selection_data(scoped, assignment)            # test possessions dropped here

    # components, fitted pieces (training) -----------------------------------------------------------
    limits = dr.winsor_limits(train)
    train, val = dr.apply_winsor(train, limits), dr.apply_winsor(val, limits)
    comps = list(dr.COMPONENTS)
    rho = train[comps].corr(method="spearman")
    rho.round(3).to_csv(OUT / "components_spearman_train.csv")
    save_figure(plot_correlation(rho, [PRIMARY, *dr.SECONDARY_OUTCOMES], len(train)),
                VISUALIZATION_DIR / "directness_component_correlation.png")
    train[comps].describe(percentiles=[0.01, 0.5, 0.99]).T.round(3).to_csv(OUT / "components_distribution_train.csv")
    loadings, ratio = dr.pca_loadings(train)
    loadings.round(3).to_csv(OUT / "pca_loadings_train.csv")
    s["pca_explained_variance"] = ratio.round(4).tolist()
    composites = {k: dr.Composite(w).fit(train) for k, w in dr.COMPOSITE_WEIGHTS.items()}
    for k, c in composites.items():
        train[f"composite_{k}"], val[f"composite_{k}"] = c.transform(train), c.transform(val)
    pc1 = loadings["PC1"]
    z = (train[list(dr.PCA_COLUMNS)] - train[list(dr.PCA_COLUMNS)].mean()) / train[list(dr.PCA_COLUMNS)].std(ddof=0)
    train["pc1"] = z.to_numpy() @ pc1.to_numpy()
    s["score_agreement_train"] = train[[PRIMARY, "vertical_speed", "forward_pass_ratio", "composite_equal", "pc1",
                                        "log_passes", "start_x"]].corr(method="spearman").round(3).to_dict()
    s["primary_vs_outcomes_train_descriptive"] = {
        "spearman_has_shot": float(train[PRIMARY].corr(train["has_shot"].astype(float), method="spearman")),
        "spearman_reached_final_third": float(train[PRIMARY].corr(train["reached_attacking_third"].astype(float),
                                                                  method="spearman"))}

    # model on training matches ------------------------------------------------------------------------
    X, _ = te.design(train, teams)
    s["design"] = {"rows": int(X.shape[0]), "columns": int(X.shape[1]), "full_rank": te.design_rank_ok(X),
                   "condition_number": float(np.linalg.cond(X))}
    adj, coef_ci, deficient = effects_with_ci(train, PRIMARY, teams)
    raw, _, _ = effects_with_ci(train, PRIMARY, teams, context=(), opponent=False)
    adj.to_csv(OUT / "train_team_effects_adjusted.csv")
    raw.to_csv(OUT / "train_team_effects_raw.csv")
    coef_ci[~coef_ci.index.str.startswith(("team[", "opponent["))].to_csv(OUT / "train_context_coefficients.csv")
    sd = float(train[PRIMARY].std())
    s["train"] = {"possession_sd": sd, "bootstrap_deficient": deficient,
                  f"{team}_raw": raw.loc[team].to_dict(), f"{team}_adjusted": adj.loc[team].to_dict(),
                  "team_effect_sd_adjusted": float(adj["estimate"].std(ddof=1)),
                  "team_effect_range_adjusted": [float(adj["estimate"].min()), float(adj["estimate"].max())],
                  "icc_raw": te.icc_team(train, PRIMARY),
                  "icc_adjusted": te.icc_team(train.assign(_r=te.residualize_context(train, PRIMARY, teams)), "_r"),
                  "split_half": split_half_reliability(train, PRIMARY, teams)}

    # validation: design check -----------------------------------------------------------------------
    s["validation_replication"] = joint_replication(train, val, PRIMARY, teams)
    s["validation_design_full_rank"] = te.design_rank_ok(te.design(val, teams)[0])

    # sensitivity (training) ---------------------------------------------------------------------------
    sens = sensitivity(train, teams, team, adj["estimate"])
    sens.to_csv(OUT / "sensitivity_train.csv")
    save_figure(vd.plot_sensitivity(sens.astype({"effect_sd": float, "lo_sd": float, "hi_sd": float,
                                                 "r_with_primary": float}), team),
                VISUALIZATION_DIR / "directness_sensitivity.png")

    # freeze the confirmatory plan ----------------------------------------------------------------------
    cfg = {**te.CONFIRMATORY, "winsor_limits_vertical_speed": list(limits), "n_boot": te.N_BOOT,
           "boot_seed": te.BOOT_SEED, "context_terms": list(te.CONTEXT_TERMS), "team": team,
           "rank_fallback": "if the test-only design is rank deficient: drop the opponent term (declared before test)",
           "development_summary_sha256": P._digest(jsonable(s["train"]))}
    frozen = P.freeze(FROZEN, cfg, assignment)
    s["frozen_sha256"] = frozen["config_sha256"]
    s["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "develop_summary.json").write_text(json.dumps(jsonable(s), indent=1))
    print(json.dumps(jsonable({k: s[k] for k in ("audit", "train", "validation_replication", "runtime_s")}), indent=1)[:4000])


def stage_test(cid: int, sid: int, team: str) -> None:
    t0 = time.time()
    d = load(cid, sid)
    scoped, assignment, teams = d["scoped"], d["assignment"], d["teams"]
    frozen = P.check_frozen(FROZEN, assignment)
    cfg = frozen["config"]
    limits = tuple(cfg["winsor_limits_vertical_speed"])
    scoped = dr.apply_winsor(scoped, limits)
    train, _ = P.selection_data(scoped, assignment)
    test = P.take(scoped, assignment, "test")
    kw = {} if te.design_rank_ok(te.design(test, teams)[0]) else {"opponent": False}
    res = {"test_possessions": len(test), "test_matches": int(test["match_id"].nunique()),
           "rank_fallback_used": bool(kw)}
    res["replication_train_vs_test"] = joint_replication(train, test, PRIMARY, teams, **kw)
    adj_te, _, deficient = effects_with_ci(test, PRIMARY, teams, **kw)
    raw_te, _, _ = effects_with_ci(test, PRIMARY, teams, context=(), opponent=False)
    adj_te.to_csv(OUT / "test_team_effects_adjusted.csv")
    sd = float(test[PRIMARY].std())
    res[f"{team}_test"] = {"adjusted": adj_te.loc[team].to_dict(), "raw": raw_te.loc[team].to_dict(),
                           "possession_sd": sd, f"{team}_possessions": int((test["team"] == team).sum()),
                           "bootstrap_deficient": deficient}
    P.record_test(TEST_RESULTS, frozen, jsonable(res))

    # full season, descriptive (after the confirmatory test) -------------------------------------------
    full = scoped
    adj, coef_ci, _ = effects_with_ci(full, PRIMARY, teams)
    raw, _, _ = effects_with_ci(full, PRIMARY, teams, context=(), opponent=False)
    adj.to_csv(OUT / "season_team_effects_adjusted.csv")
    raw.to_csv(OUT / "season_team_effects_raw.csv")
    coef_ci[~coef_ci.index.str.startswith(("team[", "opponent["))].to_csv(OUT / "season_context_coefficients.csv")
    save_figure(vd.plot_team_effects(raw, adj, team, len(full), full["match_id"].nunique(), "path directness"),
                VISUALIZATION_DIR / "directness_team_effects.png")
    sec = {o: effects_with_ci(full, o, teams)[0] for o in dr.SECONDARY_OUTCOMES}
    for o, t in sec.items():
        t.to_csv(OUT / f"season_team_effects_{o}.csv")
    tm = full.groupby(["team", "match_id"])[PRIMARY].mean().rename("value").reset_index()
    save_figure(vd.plot_match_distribution(tm, team, "path directness"), VISUALIZATION_DIR / "directness_match_distribution.png")
    is_t = full["team"] == team

    def mean_ci(mask, n_boot: int = 1000):
        """Mean of the primary outcome with a match-bootstrap interval (ratio of resampled match sums)."""
        sub = full[mask]
        g = sub.groupby("match_id")[PRIMARY].agg(["sum", "count"])
        rng = np.random.default_rng(te.BOOT_SEED)
        draws = rng.integers(0, len(g), size=(n_boot, len(g)))
        ms = g["sum"].to_numpy()[draws].sum(axis=1) / g["count"].to_numpy()[draws].sum(axis=1)
        return sub[PRIMARY].mean(), np.quantile(ms, 0.025), np.quantile(ms, 0.975), int(mask.sum())

    rows = {}
    for col in ("game_state", "is_home", "minute_window", "numbers"):
        for lev in sorted(full[col].unique(), key=str):
            m = full[col] == lev
            if (is_t & m).sum() < 30:
                continue
            tm_, tl, th, tn = mean_ci(is_t & m)
            om, ol, oh, on = mean_ci(~is_t & m)
            rows[(col, str(lev))] = {"team_mean": tm_, "team_lo": tl, "team_hi": th, "team_n": tn,
                                     "others_mean": om, "others_lo": ol, "others_hi": oh, "others_n": on}
    br = pd.DataFrame(rows).T
    br.to_csv(OUT / f"season_{team.lower()}_by_context.csv")
    save_figure(vd.plot_context_breakdown(br, team, "path directness"), VISUALIZATION_DIR / f"directness_{team.lower()}_by_context.png")
    tmt = tm[tm["team"] == team]["value"]
    season = {"possessions": len(full), "matches": int(full["match_id"].nunique()),
              "possession_sd": float(full[PRIMARY].std()),
              f"{team}_raw": raw.loc[team].to_dict(), f"{team}_adjusted": adj.loc[team].to_dict(),
              f"{team}_rank_adjusted": int(adj["estimate"].rank(ascending=False)[team]),
              f"{team}_rank_raw": int(raw["estimate"].rank(ascending=False)[team]),
              f"{team}_match_means": {"median": float(tmt.median()), "p10": float(tmt.quantile(0.1)),
                                      "p90": float(tmt.quantile(0.9)), "n": int(len(tmt))},
              "team_match_mean_sd_within_team": float(tm.groupby("team")["value"].std().mean()),
              "team_effect_sd_adjusted": float(adj["estimate"].std(ddof=1)),
              "icc_raw": te.icc_team(full, PRIMARY),
              "icc_adjusted": te.icc_team(full.assign(_r=te.residualize_context(full, PRIMARY, teams)), "_r"),
              "secondary": {o: {f"{team}": t.loc[team].to_dict(),
                                "r_with_primary": te.replication(t["estimate"], adj["estimate"])["pearson"]}
                            for o, t in sec.items()}}
    (OUT / "season_descriptive.json").write_text(json.dumps(jsonable(season), indent=1))
    print(json.dumps(jsonable({"test": res, "season": season, "runtime_s": round(time.time() - t0, 1)}), indent=1)[:5000])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["develop", "test"], required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    (stage_develop if args.stage == "develop" else stage_test)(cfg["competition_id"], cfg["season_id"], cfg["team"])


if __name__ == "__main__":
    main()
