"""Day 6: how and where possession was regained, and what follows.

    python scripts/process_season.py --all-teams     # pipeline >= 2.9
    python scripts/run_regain_analysis.py

Steps: classify every possession (cached in data/processed/regains/regains.parquet, rebuilt when the
pipeline version changes), join pre-possession context and Day 5 outcomes, describe, compare the Day 5
baseline model with regain-extended models (fit on the Day 4 training matches, chosen on validation
matches), run the sensitivity checks of docs/DAY6_PLAN.md, evaluate the chosen form once on the re-used
Day 4 test matches, then the Arsenal case study. Outputs (git-ignored): data/processed/regains/, figures
data/processed/visualizations/regains_*.png.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from footnol.analytics import cluster_interpretation as ci  # noqa: E402
from footnol.analytics import context as cx  # noqa: E402
from footnol.analytics import directness as dr  # noqa: E402
from footnol.analytics import open_play as op  # noqa: E402
from footnol.analytics import protocol as P  # noqa: E402
from footnol.analytics import regain_analysis as ra  # noqa: E402
from footnol.analytics import regain_context as rc  # noqa: E402
from footnol.analytics import regains as rg  # noqa: E402
from footnol.analytics import team_effects as te  # noqa: E402
from footnol.analytics.clustering import scope_possessions  # noqa: E402
from footnol.data.loader import StatsBombLoader  # noqa: E402
from footnol.paths import CONFIG_DIR, PROCESSED_DIR, VISUALIZATION_DIR  # noqa: E402
from footnol.pipeline.season import PIPELINE_VERSION, SeasonStore  # noqa: E402
from footnol.visualization import regains as vr  # noqa: E402
from footnol.visualization.pitch import save_figure  # noqa: E402

OUT = PROCESSED_DIR / "regains"
DAY5_FROZEN = PROCESSED_DIR / "directness" / "frozen_model.json"
PRIMARY = "path_directness"
EXT = {"regain_type": ra.REFERENCE["regain_type"], "regain_third": ra.REFERENCE["regain_third"]}
SENS_OUTCOMES = ("vertical_speed", "forward_pass_ratio", "path_net_progression")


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


def classify_all(store: SeasonStore, match_ids) -> pd.DataFrame:
    path, stamp = OUT / "regains.parquet", OUT / "regains_version.json"
    key = {"pipeline": PIPELINE_VERSION, "rules_sha": hashlib.sha256(Path(rg.__file__).read_bytes()).hexdigest()}
    if path.exists() and stamp.exists() and json.loads(stamp.read_text()) == key:   # rebuilt if regains.py changes
        return pd.read_parquet(path)
    out = []
    for m in match_ids:
        ev = pd.read_parquet(store.table_path("events", int(m)), columns=rg.EVENT_COLUMNS_NEEDED)
        po = pd.read_parquet(store.table_path("possessions", int(m)))
        out.append(rg.classify_match(ev, po))
    r = pd.concat(out, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_parquet(path)
    stamp.write_text(json.dumps(key))
    return r


def build(cid: int, sid: int):
    meta = StatsBombLoader(allow_download=False).matches(cid, sid)
    store = SeasonStore(cid, sid)
    manifests = {int(p.stem): json.loads(p.read_text()) for p in (store.root / "manifests").glob("*.json")}
    if set(meta["match_id"]) - set(manifests) or {m["pipeline_version"] for m in manifests.values()} != {PIPELINE_VERSION}:
        raise SystemExit(f"need all matches at pipeline {PIPELINE_VERSION}: rerun scripts/process_season.py --all-teams")
    ids = sorted(meta["match_id"])
    sent_off = pd.concat([cx.dismissals(pd.read_parquet(store.table_path("events", int(m)),
                                                        columns=["match_id", "index", "period", "team", "card"]))
                          for m in ids], ignore_index=True)
    poss = store.read_table("possessions")
    poss = op.add_context(cx.add_context(poss, meta, sent_off))
    regains = classify_all(store, ids)
    full = rc.add_regain_context(poss, regains)
    full = dr.add_directness(full)
    limits = tuple(json.loads(DAY5_FROZEN.read_text())["config"]["winsor_limits_vertical_speed"])
    full = dr.apply_winsor(full, limits)                              # Day 5 frozen limits, not refitted
    full["entered_final_third"] = full["n_final_third_entries"] > 0
    full["has_shot"] = full["has_shot"].astype(bool)
    full["reached_attacking_third"] = full["reached_attacking_third"].astype(bool)
    assignment = P.three_way_match_split(meta[["match_id", "match_date", "home_team", "away_team"]])
    teams = sorted(set(meta["home_team"]) | set(meta["away_team"]))
    return meta, store, full, assignment, teams, limits


def main_sample(full: pd.DataFrame) -> pd.DataFrame:
    """Day 5's analysed open-play sample (open-play origin, >= 3 own events, >= 1 pass, path length > 0)."""
    s, _ = scope_possessions(full[full["analysis_group"] == "open_play"])
    return s[s[PRIMARY].notna()].reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    t0 = time.time()
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    team = cfg["team"]
    meta, store, full, assignment, teams, limits = build(cfg["competition_id"], cfg["season_id"])
    OUT.mkdir(parents=True, exist_ok=True)
    S: dict = {"pipeline_version": PIPELINE_VERSION, "winsor_limits_from_day5": list(limits)}

    # 1. dataset --------------------------------------------------------------------------------------
    full.drop(columns=["start_time", "end_time"], errors="ignore").to_parquet(OUT / "possession_context.parquet")
    op_all = full[full["analysis_group"] == "open_play"]
    S["counts"] = {"possessions": len(full), "all_by_type": full["regain_type"].value_counts().to_dict(),
                   "open_play": len(op_all), "open_play_by_type": op_all["regain_type"].value_counts().to_dict(),
                   "location_source_open_play": op_all["regain_location_source"].value_counts().to_dict(),
                   "missing_regain_location_open_play": int(op_all["regain_x"].isna().sum()),
                   "evidence_by_opponent_share": float(op_all["evidence_by_opponent"].astype(float).mean()),
                   "strict_vs_broad_changed": int((op_all["regain_type"] != op_all["regain_type_broad"]).sum())}
    pd.crosstab(op_all["regain_type"], op_all["regain_type_broad"]).to_csv(OUT / "strict_vs_broad.csv")
    pd.crosstab(op_all["regain_type"], op_all["evidence_event_type"].fillna("none")).to_csv(OUT / "type_by_evidence_event.csv")
    pd.crosstab(op_all["team"], op_all["regain_type"]).to_csv(OUT / "open_play_type_by_team.csv")
    df = main_sample(full)
    S["counts"]["main_sample"] = len(df)
    S["counts"]["main_by_type"] = df["regain_type"].value_counts().to_dict()
    S["counts"]["main_by_third"] = df["regain_third"].value_counts().to_dict()
    S["counts"]["main_type_by_third"] = pd.crosstab(df["regain_type"], df["regain_third"]).to_dict()
    S["counts"]["main_regain_third_equals_first_event_third"] = float((df["regain_third"] == df["first_event_third"]).mean())
    S["counts"]["main_regain_vs_first_event_gap_over_20yd"] = int(((df["first_event_x"] - df["regain_x"]).abs() > 20).sum())

    # 2. descriptive (full season, all 380 matches) -----------------------------------------------------
    by_type = ra.group_summary(df, "regain_type")
    by_type.to_csv(OUT / "summary_by_type.csv", index=False)
    by_third = ra.group_summary(df, "regain_third")
    by_third.to_csv(OUT / "summary_by_third.csv", index=False)
    ra.group_summary(df, "regain_zone").to_csv(OUT / "summary_by_zone.csv", index=False)
    for a, b in (("regain_type", "regain_third"), ("regain_type", "game_state"), ("regain_third", "game_state"),
                 ("regain_type", "is_home")):
        ra.group_summary(df, [a, b], n_boot=500).to_csv(OUT / f"summary_{a}_x_{b}.csv", index=False)
    S["cramers_v_type_third"] = ci.cramers_v(df["regain_type"], df["regain_third"])
    regain_like = op_all[op_all["regain_type"].isin(rg.REGAIN_LIKE) & op_all["regain_x"].notna()]
    save_figure(vr.plot_regain_heatmap(regain_like, "Where open-play possession was regained, all teams",
                                       f"{len(regain_like):,} open-play regains (same-team and unknown starts excluded), 380 matches"),
                VISUALIZATION_DIR / "regains_heatmap_league.png")
    rl_t = regain_like[regain_like["team"] == team]
    save_figure(vr.plot_regain_heatmap(rl_t, f"Where {team} regained open-play possession",
                                       f"{len(rl_t):,} {team} open-play regains, 38 matches"),
                VISUALIZATION_DIR / f"regains_heatmap_{team.lower()}.png")
    save_figure(vr.plot_directness_by_type(by_type, float(df[PRIMARY].mean()),
                                           f"Analysis sample: {len(df):,} open-play possessions, 380 matches"),
                VISUALIZATION_DIR / "regains_directness_by_type.png")
    zone_tab = df.assign(third=df["regain_third"], channel=df["regain_zone"].str.split("/").str[1])
    pv = zone_tab.pivot_table(index="third", columns="channel", values=PRIMARY, aggfunc="mean").reindex(
        index=list(rc.THIRDS)[::-1], columns=list(rc.CHANNELS))
    pn = zone_tab.pivot_table(index="third", columns="channel", values=PRIMARY, aggfunc="size").reindex_like(pv).fillna(0)
    save_figure(vr.plot_zone_grid(pv, PRIMARY, pn, "Path directness by regain zone",
                                  f"Analysis sample, {len(df):,} possessions · rows = third of the regain (attacking at "
                                  "the top), columns = channel (left/right from the regaining team's view)",
                                  "mean path directness"), VISUALIZATION_DIR / "regains_directness_by_zone.png")
    tv = df.pivot_table(index="regain_type", columns="regain_third", values=PRIMARY, aggfunc="mean")[list(rc.THIRDS)]
    tn = df.pivot_table(index="regain_type", columns="regain_third", values=PRIMARY, aggfunc="size")[list(rc.THIRDS)].fillna(0)
    save_figure(vr.plot_zone_grid(tv, PRIMARY, tn, "Regain type x regain third: path directness",
                                  f"Analysis sample, {len(df):,} possessions · raw cell means", "mean path directness"),
                VISUALIZATION_DIR / "regains_type_by_zone.png")

    # 3. models: train -> validation (selection) ----------------------------------------------------------
    train, val = P.selection_data(df, assignment)
    test = P.take(df, assignment, "test")
    S["split"] = {k: {"matches": int(d["match_id"].nunique()), "possessions": len(d)}
                  for k, d in (("train", train), ("validation", val), ("test", test))}
    variants = {"+ regain type": {"regain_type": EXT["regain_type"]},
                "+ regain third": {"regain_third": EXT["regain_third"]},
                "+ type + third": EXT}
    comp = {name: ra.compare_models(train, val, PRIMARY, teams, extra) for name, extra in variants.items()}
    cells = ra.interaction_cells(train)
    cells.to_csv(OUT / "interaction_cells_train.csv")
    S["interaction_supported"] = ra.interaction_supported(train)
    if S["interaction_supported"]:
        for d in (train, val, test, df):
            d["type_x_third"] = d["regain_type"] + "|" + d["regain_third"]
        inter = {"type_x_third": f"{EXT['regain_type']}|{EXT['regain_third']}"}
        comp["+ type x third (interaction)"] = ra.compare_models(train, val, PRIMARY, teams, inter)
    compv = pd.DataFrame(comp).T
    compv.to_csv(OUT / "model_comparison_validation.csv")
    use_inter = bool(S["interaction_supported"] and comp["+ type x third (interaction)"]["extended_mse_held"]
                     < comp["+ type + third"]["extended_mse_held"])
    chosen = {"type_x_third": f"{EXT['regain_type']}|{EXT['regain_third']}"} if use_inter else EXT
    S["chosen_form"] = {"interaction": use_inter, "terms": chosen}
    save_figure(vr.plot_model_comparison(compv, "Does regain context improve out-of-sample prediction of path directness?",
                                         f"Fitted on {len(train):,} possessions from {train['match_id'].nunique()} training "
                                         f"matches, scored on {len(val):,} from {val['match_id'].nunique()} validation matches"),
                VISUALIZATION_DIR / "regains_model_comparison.png")
    eff = ra.term_effects(train, PRIMARY, teams, EXT)
    eff.to_csv(OUT / "term_effects_train.csv", index=False)
    S["term_effects_bootstrap_deficient"] = eff.attrs["bootstrap_deficient"]
    _, coef_ctx = te.fit(train, PRIMARY, teams, extra=EXT)
    _, coef_base = te.fit(train, PRIMARY, teams)
    ctx_cols = [c for c in coef_base.index if c.startswith(("game_state", "minute_window", "is_home", "numbers"))]
    pd.DataFrame({"baseline": coef_base[ctx_cols], "extended": coef_ctx[ctx_cols]}).to_csv(OUT / "context_coefficients_base_vs_ext.csv")
    base_eff, _ = te.fit(train, PRIMARY, teams)
    ext_eff, _ = te.fit(train, PRIMARY, teams, extra=EXT)
    S["team_effects_base_vs_ext"] = {"r": te.replication(base_eff, ext_eff)["pearson"],
                                     "sd_base": float(base_eff.std()), "sd_ext": float(ext_eff.std()),
                                     f"{team}_base": float(base_eff[team]), f"{team}_ext": float(ext_eff[team])}

    # 4. sensitivity (train -> validation) ----------------------------------------------------------------
    sens = {}
    def add(name, tr, va, extra=EXT, outcome=PRIMARY):
        r = ra.compare_models(tr, va, outcome, teams, extra, n_boot=300)
        sens[name] = {k: r[k] for k in ("baseline_r2_held", "extended_r2_held", "r2_gain_held", "r2_gain_held_lo",
                                        "r2_gain_held_hi", "held_possessions")}
    add("primary", train, val)
    bt, bv = (d.assign(regain_type=d["regain_type_broad"]) for d in (train, val))
    add("broad regain definition", bt, bv)
    keep = lambda d: d[~d["regain_type"].isin(["same_team", "unknown"])]  # noqa: E731
    add("exclude same-team and unknown starts", keep(train), keep(val))
    add("zones in quarters (30/60/90)", train, val, {"regain_type": EXT["regain_type"], "regain_quarter": "q1"})
    add("zones in halves", train, val, {"regain_type": EXT["regain_type"], "regain_half": "own_half"})
    for col, name in (("first_event_third", "third of the first own event"),
                      ("prev_end_third", "third where the previous possession ended")):
        ok_tr, ok_va = train[train[col].notna()], val[val[col].notna()]
        add(f"zone = {name}", ok_tr, ok_va, {"regain_type": EXT["regain_type"], col: "defensive"})
    for th in ("defensive", "attacking"):
        add(f"{th}-third regains only (type)", train[train["regain_third"] == th], val[val["regain_third"] == th],
            {"regain_type": EXT["regain_type"]})
    rs = full[full["analysis_group"] == "restart_origin"]
    rs, _ = scope_possessions(rs)
    rs = rs[rs[PRIMARY].notna() & rs["regain_third"].notna()]
    rtr, rva = P.selection_data(pd.concat([df, rs], ignore_index=True), assignment)
    add("restart possessions added as a category", rtr, rva)
    small = [t for t, n in train["regain_type"].value_counts().items() if n < 300]
    add(f"minimum group 300 (drops {small or 'nothing'})", train[~train["regain_type"].isin(small)],
        val[~val["regain_type"].isin(small)])
    for o in SENS_OUTCOMES:
        add(f"outcome: {o}", train, val, outcome=o)
    heavy = df.groupby("match_id").size().sort_values(ascending=False)
    drop = set(heavy.index[: int(round(0.1 * len(heavy)))])
    add("drop the 10% of matches with most possessions", train[~train["match_id"].isin(drop)],
        val[~val["match_id"].isin(drop)])
    pd.DataFrame(sens).T.to_csv(OUT / "sensitivity_validation.csv")
    loto = ra.leave_one_team_out(train, PRIMARY, teams, EXT, "regain_third")
    loto.to_csv(OUT / "leave_one_team_out_train.csv")
    S["leave_one_team_out_range"] = {c: [float(loto[c].min()), float(loto[c].max())] for c in loto.columns}
    for o in SENS_OUTCOMES + ("duration_s", "n_passes", "progression_per_pass"):
        ra.term_effects(train, o, teams, EXT, n_boot=300).to_csv(OUT / f"term_effects_train_{o}.csv", index=False)

    # 5. re-used held-out set (Day 4 test matches; third use), chosen form, once ------------------------
    S["reused_test"] = {"history": "Day 4 clustering evaluation and Day 5 directness confirmation used these 76 matches",
                        "baseline_vs_chosen": ra.compare_models(train, test, PRIMARY, teams, chosen)}

    # 6. Arsenal (full season, descriptive) ----------------------------------------------------------------
    codes = {t: i for i, t in enumerate(sorted(df["regain_type"].unique()))}
    tvl = ci.team_vs_league(df, df["regain_type"].map(codes).to_numpy(), team)
    tvl.index = [vr.TYPE_LABELS[t] for t in sorted(codes)]
    thirds = {t: i for i, t in enumerate(rc.THIRDS)}
    tvl3 = ci.team_vs_league(df, df["regain_third"].map(thirds).to_numpy(), team)
    tvl3.index = [f"regained in {t} third" for t in rc.THIRDS]
    prof = pd.concat([tvl, tvl3]).rename(columns={f"{team}_share": "team_share", f"{team}_lo": "team_lo",
                                                   f"{team}_hi": "team_hi"})
    prof.to_csv(OUT / f"{team.lower()}_profile_vs_league.csv")
    ts = df[df["team"] == team]
    save_figure(vr.plot_profile_vs_league(prof, team, len(ts), ts["match_id"].nunique()),
                VISUALIZATION_DIR / f"regains_{team.lower()}_vs_league.png")
    ra.group_summary(ts, "regain_third").to_csv(OUT / f"{team.lower()}_by_third.csv", index=False)
    ra.group_summary(ts, ["regain_third", "game_state"], n_boot=500).to_csv(OUT / f"{team.lower()}_third_x_game_state.csv", index=False)
    ra.group_summary(ts, "regain_type").to_csv(OUT / f"{team.lower()}_by_type.csv", index=False)
    # no opponent dummies: 19 levels on 38 matches leave < 10% of bootstrap resamples full rank
    terms = {"regain_type": EXT["regain_type"], "regain_third": EXT["regain_third"], "game_state": "level",
             "minute_window": "P1 0-15", "is_home": False}
    ra.subset_effects(ts, PRIMARY, terms).to_csv(OUT / f"{team.lower()}_effects.csv")
    tm = df.groupby(["team", "match_id"]).agg(value=("regain_third", lambda s: float((s == "attacking").mean())),
                                              directness=(PRIMARY, "mean")).reset_index()
    tm.to_csv(OUT / "team_match_regain_variation.csv", index=False)
    save_figure(vr.plot_match_variation(tm, team, "share of open-play possessions regained in the attacking third",
                                        "Match-to-match variation in high regains"),
                VISUALIZATION_DIR / "regains_match_variation.png")
    S["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "summary.json").write_text(json.dumps(jsonable(S), indent=1))
    print(json.dumps(jsonable(S), indent=1)[:6000])


if __name__ == "__main__":
    main()
