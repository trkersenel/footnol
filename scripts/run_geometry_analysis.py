"""Day 7: does regain location carry information beyond the geometry of where a possession starts?

    python scripts/run_regain_analysis.py        # Day 6 table (input), pipeline 2.9
    python scripts/run_geometry_analysis.py      # analysis + figures
    python scripts/run_geometry_analysis.py --figures-only

Protocol (docs/DAY7_PLAN.md): every fit (spline knots, levels, coefficients) on the Day 4 training
matches; every choice on the validation matches; the historical test matches (Days 4-6) scored once
with the chosen specification, labelled re-used; season-level descriptions use all 380 matches and
decide nothing. Day 5 / Day 6 outputs are hashed before and after the run and must be unchanged.
Outputs (git-ignored): data/processed/geometry/, figures data/processed/visualizations/geometry_*.png.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from footnol.analytics import geometry as geo  # noqa: E402
from footnol.analytics import geometry_analysis as ga  # noqa: E402
from footnol.analytics import protocol as P  # noqa: E402
from footnol.analytics import regains as rg  # noqa: E402
from footnol.analytics.clustering import scope_possessions  # noqa: E402
from footnol.data.loader import StatsBombLoader  # noqa: E402
from footnol.paths import CONFIG_DIR, PROCESSED_DIR  # noqa: E402
from footnol.pipeline.season import PIPELINE_VERSION  # noqa: E402

OUT = PROCESSED_DIR / "geometry"
PROTECTED = (PROCESSED_DIR / "directness", PROCESSED_DIR / "regains")
DAY6_TABLE = PROCESSED_DIR / "regains" / "possession_context.parquet"
DAY6_KEY = PROCESSED_DIR / "regains" / "regains_version.json"
DAY5_SEASON = PROCESSED_DIR / "directness" / "season_team_effects_adjusted.csv"
PRIMARY = "path_directness"
ALT_OUTCOMES = ("straightness", "forward_share", "backward_share", "path_net_progression", "vertical_speed",
                "available_space_use")
OUTCOMES = (PRIMARY, *ALT_OUTCOMES)
TYPES = ("goalkeeper", "interception", "tackle_duel", "opponent_error", "same_team")
SENS_GEOMETRIES = ("G", "G_x_only", "G_3knots", "G_4knots", "G_7knots", "G_interaction", "G_bins5", "G_bins10",
                   "G_regain_xy", "G_polar")
N_TEAM_BOOT = 2000


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.integer | np.bool_):
        return obj.item()
    if isinstance(obj, np.floating | float):
        return None if not np.isfinite(obj) else round(float(obj), 6)
    return obj


def load(cfg: dict):
    key = {"pipeline": PIPELINE_VERSION, "rules_sha": hashlib.sha256(Path(rg.__file__).read_bytes()).hexdigest()}
    if not DAY6_TABLE.exists() or not DAY6_KEY.exists() or json.loads(DAY6_KEY.read_text()) != key:
        raise SystemExit("Day 6 possession table missing or built with other rules: run scripts/run_regain_analysis.py")
    full = geo.add_geometry_outcomes(pd.read_parquet(DAY6_TABLE))
    meta = StatsBombLoader(allow_download=False).matches(cfg["competition_id"], cfg["season_id"])
    assignment = P.three_way_match_split(meta[["match_id", "match_date", "home_team", "away_team"]])
    teams = sorted(set(meta["home_team"]) | set(meta["away_team"]))
    df, _ = scope_possessions(full[full["analysis_group"] == "open_play"])
    df = df[df[PRIMARY].notna()].reset_index(drop=True)
    df["start_cell"] = geo.location_cell(df, 5.0)
    return full, df, assignment, teams


def outfield(d: pd.DataFrame) -> pd.DataFrame:
    """Outfield regains only: goalkeeper possessions and same-team continuations removed."""
    return d[~d["regain_type"].isin(["goalkeeper", "same_team"])]


def audit(df: pd.DataFrame, train: pd.DataFrame) -> dict:
    a = {"possessions": len(df), "matches": df["match_id"].nunique(), "teams": df["team"].nunique(),
         "pitch_check": geo.pitch_check(df, ("start_x", "start_y", "end_x", "end_y", "regain_x", "regain_y")),
         "max_abs_fwd_minus_bwd_minus_net": float((df["forward_distance"] - df["backward_distance"]
                                                   - df["path_net_progression"]).abs().max()),
         "max_abs_net_minus_end_minus_start": float((df["path_net_progression"] - (df["end_x"] - df["start_x"])).abs().max()),
         "start_equals_first_event": bool(np.allclose(df["start_x"], df["first_event_x"])
                                          and np.allclose(df["start_y"], df["first_event_y"])),
         "short_paths_under_1yd": int(df["short_path"].sum()), "zero_paths": int((df["path_length"] <= 0).sum()),
         "corr_regain_x_start_x": float(np.corrcoef(df["regain_x"], df["start_x"])[0, 1]),
         "regain_third_equals_start_third": float((df["regain_third"] == df["first_event_third"]).mean()),
         "goalkeeper_start_x_median": float(df.loc[df["regain_type"] == "goalkeeper", "start_x"].median()),
         "shots_start_x_median_attacking_third": float(df.loc[df["has_shot"], "end_x"].median()),
         "directness_above_bound": int((df[PRIMARY] > (120 - df["start_x"]) / df["path_length"] + 1e-9).sum())}
    rows = []
    for o in OUTCOMES:
        v = train[o].astype(float)
        rows.append({"outcome": o, "definition": geo.OUTCOME_DEFINITIONS[o], "missing": int(v.isna().sum()),
                     "mean": v.mean(), "sd": v.std(), **{f"q{int(q * 100):02d}": v.quantile(q) for q in (0.01, 0.25, 0.5, 0.75, 0.99)},
                     "spearman_start_x": float(v.corr(train["start_x"], method="spearman")),
                     "spearman_primary": float(v.corr(train[PRIMARY], method="spearman"))})
    pd.DataFrame(rows).to_csv(OUT / "outcome_distributions_train.csv", index=False)
    train[list(OUTCOMES)].corr(method="spearman").to_csv(OUT / "outcome_spearman_train.csv")
    return a


def compute(cfg: dict) -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    geo.assert_outside(OUT, PROTECTED)
    before = geo.hash_tree(PROTECTED)
    full, df, assignment, teams = load(cfg)
    team = cfg["team"]
    train, val = P.selection_data(df, assignment)
    test = P.take(df, assignment, "test")
    S: dict = {"pipeline_version": PIPELINE_VERSION, "protected_files_hashed": len(before)}
    S["split"] = {k: {"matches": int(d["match_id"].nunique()), "possessions": len(d)}
                  for k, d in (("train", train), ("validation", val), ("test_reused", test))}
    S["audit"] = audit(df, train)
    df.drop(columns=["start_time", "end_time"], errors="ignore").to_parquet(OUT / "analysis_table.parquet")
    pd.DataFrame({"match_id": sorted(train["match_id"].unique())}).to_csv(OUT / "train_match_ids.csv", index=False)

    # 1. geometry representation: G vs G + x*y interaction, validation only ----------------------------
    gm, gp = ga.evaluate(train, val, PRIMARY, {"B": ga.Spec(geometry="G"), "B_int": ga.Spec(geometry="G_interaction")},
                         [("B_int", "B")], teams)
    use_int = ga.adopt_interaction(gm, gp, "B", "B_int")
    geom = "G_interaction" if use_int else "G"
    S["geometry_choice"] = {"chosen": geom, "B_r2_held": gm.loc["B", "r2_held"], "B_int_r2_held": gm.loc["B_int", "r2_held"],
                            "gain": gp.iloc[0].to_dict()}

    # 2. nested models, primary outcome ---------------------------------------------------------------
    specs = ga.nested_specs(geom)
    models, pairs = ga.evaluate(train, val, PRIMARY, specs, ga.PAIRS, teams)
    models.to_csv(OUT / "models_validation.csv")
    pairs.to_csv(OUT / "model_gains_validation.csv", index=False)
    S["reproduction"] = {"A_r2_train": models.loc["A", "r2_train"], "A_r2_held": models.loc["A", "r2_held"],
                         "A+T3_r2_held": models.loc["A+T3", "r2_held"],
                         "day6_reported": {"A_r2_train": 0.0152, "A_r2_held": 0.0038, "A+T3_r2_held": 0.0919}}
    coef = {}
    for name in ("A+T3", "B", "D", "E", "E+third"):
        point, draws, deficient, _ = ga.fit_bootstrap(train, PRIMARY, specs[name], teams)
        tab = ga.coefficient_table(point, draws, ["regain_type[", "regain_third[", "game_state[", "minute_window[",
                                                  "is_home[", "numbers[", "rcs(", "cell["])
        tab.assign(model=name, deficient=deficient).to_csv(OUT / f"coefficients_train_{name}.csv")
        coef[name] = tab
        if name == "B":
            grid = pd.DataFrame({"start_x": np.linspace(1, 119, 119), "start_y": 40.0})
            d = ga.Design(specs["B"], teams).fit(train)
            Xg, names = d.transform(grid)
            curves = draws[names].to_numpy() @ Xg.T
            pd.DataFrame({"start_x": grid["start_x"], "fit": Xg @ point[names].to_numpy(),
                          "lo": np.quantile(curves, 0.025, axis=0), "hi": np.quantile(curves, 0.975, axis=0)}
                         ).to_csv(OUT / "geometry_curve_train.csv", index=False)
    third = pd.DataFrame({"day6_A+T3": coef["A+T3"].loc[["regain_third[attacking]", "regain_third[middle]"], "estimate"],
                          "with_geometry_E+third": coef["E+third"].loc[["regain_third[attacking]", "regain_third[middle]"], "estimate"]})
    third["share_remaining"] = third["with_geometry_E+third"] / third["day6_A+T3"]
    third.to_csv(OUT / "q1_third_coefficients.csv")
    gains = pairs.set_index(["model", "reference"])
    S["q1"] = {"third_coefficients": third.to_dict(), "third_gain_over_A": gains.loc[("A+T3", "A"), "r2_gain_held"],
               "third_gain_after_geometry": gains.loc[("E+third", "E")].to_dict(),
               "geometry_gain_over_A": gains.loc[("A+G", "A")].to_dict()}

    # 3. historical test matches: once, chosen specification, labelled re-used ---------------------------
    tm, tp = ga.evaluate(train, test, PRIMARY, {k: specs[k] for k in ("A", "A+T3", "A+G", "E", "E+third")},
                         [("A+G", "A"), ("E", "A+G"), ("E+third", "E"), ("A+T3", "A")], teams)
    tm.to_csv(OUT / "models_test_reused.csv")
    tp.to_csv(OUT / "model_gains_test_reused.csv", index=False)
    S["test_reused"] = {"label": "Day 4 test matches, used on Days 4, 5 and 6: fourth use, not a confirmation",
                        "r2_held": tm["r2_held"].to_dict(), "gains": tp.to_dict("records")}

    # 4. alternative outcomes -------------------------------------------------------------------------
    alt_specs = {k: specs[k] for k in ("intercept", "A", "A+T3", "B", "D", "A+G", "E")}
    alt_pairs = [("B", "intercept"), ("A+T3", "A"), ("A+G", "A"), ("D", "B"), ("E", "A+G")]
    rows, typ, team_rows = [], [], []
    for o in OUTCOMES:
        m_, p_ = ga.evaluate(train, val, o, alt_specs, alt_pairs, teams, n_boot=500)
        for r in p_.to_dict("records"):
            rows.append({"outcome": o, **r, "subset": "analysis sample", "r2_held_model": m_.loc[r["model"], "r2_held"]})
        point, draws, _, _ = ga.fit_bootstrap(train, o, specs["E"], teams, n_boot=500)
        t = ga.coefficient_table(point, draws, ["regain_type["])
        sd = train[o].std()
        typ += [{"outcome": o, "term": k, **v, "estimate_sd_units": v["estimate"] / sd} for k, v in t.iterrows()]
        m_, p_ = ga.evaluate(outfield(train), outfield(val), o, {k: specs[k] for k in ("B", "D", "A+G", "E")},
                             [("D", "B"), ("E", "A+G")], teams, n_boot=500)
        for r in p_.to_dict("records"):
            rows.append({"outcome": o, **r, "subset": "outfield regains only", "r2_held_model": m_.loc[r["model"], "r2_held"]})
        point, draws, _, _ = ga.fit_bootstrap(df, o, specs["A+G"], teams, n_boot=500)
        tt = ga.team_table(point, draws, teams, df)
        team_rows.append({"outcome": o, "sd_effects": float(tt["estimate"].std(ddof=0)),
                          "sd_effects_in_outcome_sd": float(tt["estimate"].std(ddof=0) / df[o].std()),
                          "intervals_excluding_zero": int(((tt["lo"] > 0) | (tt["hi"] < 0)).sum()),
                          "bonferroni_excluding_zero": int(((tt["lo_bonferroni"] > 0) | (tt["hi_bonferroni"] < 0)).sum()),
                          "spearman_with_primary_ranking": np.nan if o == PRIMARY else None,
                          f"{team}_estimate": float(tt.loc[team, "estimate"]), f"{team}_lo": float(tt.loc[team, "lo"]),
                          f"{team}_hi": float(tt.loc[team, "hi"]), f"{team}_rank": int(tt.loc[team, "rank"]),
                          "_effects": tt["estimate"]})
    prim = next(r["_effects"] for r in team_rows if r["outcome"] == PRIMARY)
    for r in team_rows:
        r["spearman_with_primary_ranking"] = float(r.pop("_effects").rank().corr(prim.rank()))
    pd.DataFrame(team_rows).to_csv(OUT / "alt_outcomes_team_effects_season.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "alt_outcomes_gains_validation.csv", index=False)
    pd.DataFrame(typ).to_csv(OUT / "alt_outcomes_type_after_geometry_train.csv", index=False)

    # 5. matched-location comparison (season, descriptive) ----------------------------------------------
    cells = {"x5_channel": df["start_cell"], "x10_channel": geo.location_cell(df, 10.0),
             "x5": geo.location_cell(df, 5.0, with_channel=False), "x2.5": geo.location_cell(df, 2.5, with_channel=False)}
    mrows = []
    for cname, cell in cells.items():
        d_ = df.assign(cell=cell)
        for min_n in ((10, 20, 50) if cname == "x5_channel" else (ga.MIN_CELL,)):
            for o in (OUTCOMES if (cname == "x5_channel" and min_n == ga.MIN_CELL) else (PRIMARY,)):
                for lev in TYPES:
                    r = ga.matched_difference(d_, "regain_type", lev, ga.REGAIN_REF, "cell", o, min_n=min_n)
                    mrows.append({"cells": cname, "outcome": o, **r})
    pd.DataFrame(mrows).to_csv(OUT / "matched_differences_season.csv", index=False)

    # 6. teams (season, descriptive; includes the re-used test matches) --------------------------------
    team_specs = {"raw": ga.Spec(team=True), "A": specs["A"], "A+G": specs["A+G"], "E": specs["E"]}
    tables, firsts = {}, {}
    for name, sp in team_specs.items():
        point, draws, deficient, _ = ga.fit_bootstrap(df, PRIMARY, sp, teams, n_boot=N_TEAM_BOOT)
        tab = ga.team_table(point, draws, teams, df).assign(deficient=deficient)
        tab.to_csv(OUT / f"team_effects_season_{name}.csv")
        tables[name] = tab
        firsts[name] = draws.iloc[:1000]
    day5 = pd.read_csv(DAY5_SEASON, index_col=0)
    eA = tables["A"]["estimate"]
    lo1k = firsts["A"][[f"effect[{t}]" for t in teams]].quantile(0.025).set_axis(teams)
    S["day5_reproduction"] = {"max_abs_estimate_diff": float((eA - day5["estimate"].reindex(teams)).abs().max()),
                              "max_abs_lo_diff_first_1000": float((lo1k - day5["lo"].reindex(teams)).abs().max())}
    rk = {k: v["estimate"].rank() for k, v in tables.items()}
    S["teams"] = {"sd": {k: float(v["estimate"].std(ddof=0)) for k, v in tables.items()},
                  "spearman": {f"{a}_vs_{b}": float(rk[a].corr(rk[b])) for a, b in (("raw", "A"), ("A", "A+G"),
                                                                                    ("raw", "A+G"), ("A+G", "E"))},
                  "intervals_excluding_zero": {k: int(((v["lo"] > 0) | (v["hi"] < 0)).sum()) for k, v in tables.items()},
                  "bonferroni_excluding_zero": {k: int(((v["lo_bonferroni"] > 0) | (v["hi_bonferroni"] < 0)).sum())
                                                for k, v in tables.items()},
                  team: {k: v.loc[team].to_dict() for k, v in tables.items()}}
    rep = {}
    for name in ("A", "A+G"):
        eff = {}
        for part, d_ in (("train", train), ("validation", val)):
            dd = ga.Design(specs[name], teams).fit(d_)
            X, names = dd.transform(d_)
            b, *_ = np.linalg.lstsq(X, d_[PRIMARY].to_numpy(float), rcond=None)
            t_ = pd.Series(b, index=names)[[f"team[{t}]" for t in teams[:-1]]].to_numpy()
            eff[part] = pd.Series(np.append(t_, -t_.sum()), index=teams)
        rep[name] = {"pearson": float(eff["train"].corr(eff["validation"])),
                     "spearman": float(eff["train"].rank().corr(eff["validation"].rank()))}
    S["teams"]["replication_train_vs_validation"] = rep

    # 7. sensitivity (validation) ---------------------------------------------------------------------
    srows = []
    for g in SENS_GEOMETRIES:
        sp = ga.nested_specs(g)
        m_, p_ = ga.evaluate(train, val, PRIMARY, {k: sp[k] for k in ("A", "B", "D", "A+G", "E", "E+third")},
                             [("A+G", "A"), ("D", "B"), ("E", "A+G"), ("E+third", "E")], teams, n_boot=500)
        for r in p_.to_dict("records"):
            srows.append({"variant": f"geometry {g}", **r, "condition_number": m_.loc[r["model"], "condition_number"],
                          "r2_held_model": m_.loc[r["model"], "r2_held"]})
    subsets = {"without goalkeeper": lambda d: d[d["regain_type"] != "goalkeeper"],
               "without same-team continuations": lambda d: d[d["regain_type"] != "same_team"],
               "outfield regains only": outfield,
               "defensive-third starts only": lambda d: d[d["start_x"] < 40],
               "middle-third starts only": lambda d: d[(d["start_x"] >= 40) & (d["start_x"] < 80)]}
    for name, f in subsets.items():
        tr_, va_ = f(train), f(val)
        sp = {k: specs[k] for k in ("A", "B", "D", "A+G", "E", "E+third")}
        m_, p_ = ga.evaluate(tr_, va_, PRIMARY, sp, [("A+G", "A"), ("D", "B"), ("E", "A+G"), ("E+third", "E")], teams, n_boot=500)
        for r in p_.to_dict("records"):
            srows.append({"variant": name, **r, "r2_held_model": m_.loc[r["model"], "r2_held"],
                          "held_possessions": len(va_)})
    # all in-scope possessions, restarts included, with the start type (regain type or restart origin)
    allp, _ = scope_possessions(full[full["analysis_group"].isin(["open_play", "restart_origin"])])
    allp = allp[allp[PRIMARY].notna()].copy()
    allp["start_type"] = np.where(allp["analysis_group"] == "open_play", allp["regain_type"], "restart:" + allp["origin"])
    tr_counts = P.take(allp, assignment, "train")["start_type"].value_counts()
    rare = [k for k, v in tr_counts.items() if v < 30 and k.startswith("restart:")]
    allp.loc[allp["start_type"].isin(rare), "start_type"] = "restart:other"     # sparse levels pooled
    atr, ava = P.selection_data(allp, assignment)
    sp_all = {"A": specs["A"], "A+G": specs["A+G"],
              "E_start_type": ga.Spec(team=True, opponent=True, context=True, categorical=(("start_type", ga.REGAIN_REF),), geometry=geom)}
    m_, p_ = ga.evaluate(atr, ava, PRIMARY, sp_all, [("A+G", "A"), ("E_start_type", "A+G")], teams, n_boot=500)
    for r in p_.to_dict("records"):
        srows.append({"variant": "open play + restarts (start type incl. restart origin)", **r,
                      "r2_held_model": m_.loc[r["model"], "r2_held"], "held_possessions": len(ava)})
    S["restart_sample"] = {"train": len(atr), "validation": len(ava),
                           "start_types": allp["start_type"].value_counts().to_dict()}
    pd.DataFrame(srows).to_csv(OUT / "sensitivity_validation.csv", index=False)
    loto = ga.leave_one_team_out(train, PRIMARY, specs["E"], teams, "regain_type[")
    loto.to_csv(OUT / "leave_one_team_out_train.csv")
    S["loto_range"] = {c: [float(loto[c].min()), float(loto[c].max())] for c in loto.columns}

    # 8. descriptive season profiles for figures --------------------------------------------------------
    ga.binned_profile(df, "start_x", PRIMARY, 5.0).to_csv(OUT / "profile_start_x_season.csv", index=False)
    for who, d_ in ((team, df[df["team"] == team]), ("others", df[df["team"] != team])):
        ga.binned_profile(d_, "start_x", PRIMARY, 10.0).assign(group=who).to_csv(
            OUT / f"profile_start_x_10_{'team' if who == team else 'others'}.csv", index=False)
    xb, yb = geo.x_bin(df["start_x"], 10.0), np.floor(df["start_y"].clip(upper=79.999) / 10) * 10
    df.assign(xb=xb, yb=yb).groupby(["xb", "yb"])[PRIMARY].agg(["mean", "size"]).reset_index().to_csv(
        OUT / "directness_map_season.csv", index=False)
    raw = df.groupby("regain_type")[PRIMARY].mean()
    pd.DataFrame({"raw_difference": raw - raw[ga.REGAIN_REF], "possessions": df["regain_type"].value_counts()}).to_csv(
        OUT / "type_raw_differences_season.csv")

    S["runtime_s"] = round(time.time() - t0, 1)
    after = geo.hash_tree(PROTECTED)
    geo.assert_unchanged(before, after)
    S["protected_unchanged"] = True
    (OUT / "summary.json").write_text(json.dumps(jsonable(S), indent=1))
    print(json.dumps(jsonable({k: S[k] for k in ("split", "geometry_choice", "reproduction", "q1", "day5_reproduction",
                                                  "runtime_s")}), indent=1))


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    if not args.figures_only:
        compute(cfg)
    from footnol.visualization import geometry as vg  # imported late: figures read the saved outputs only
    vg.make_all(OUT, cfg["team"])


if __name__ == "__main__":
    main()
