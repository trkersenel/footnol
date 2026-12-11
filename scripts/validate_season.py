"""Cross-check processed season metrics against an independent parser (mplsoccer.Sbopen).

    python scripts/validate_season.py              # Arsenal's matches (default team)
    python scripts/validate_season.py --limit 5

For every match, mplsoccer downloads and parses the StatsBomb events itself
(no FOOTNOL code involved). We compare, per team, regular/extra-time values of:
pass attempts, completed passes (no outcome), shots and summed StatsBomb xG.
Writes data/processed/reports/validation_mplsoccer.csv and exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings

import pandas as pd
from mplsoccer import Sbopen

from footnol.data.loader import StatsBombLoader
from footnol.paths import CONFIG_DIR, REPORTS_DIR
from footnol.pipeline.season import SeasonStore


def mplsoccer_team_stats(parser: Sbopen, match_id: int) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ev = parser.event(match_id)[0]
    ev = ev[ev["period"] < 5]
    passes = ev[ev["type_name"] == "Pass"]
    shots = ev[ev["type_name"] == "Shot"]
    return pd.DataFrame({
        "passes": passes.groupby("team_name").size(),
        "passes_completed": passes[passes["outcome_name"].isna()].groupby("team_name").size(),
        "shots": shots.groupby("team_name").size(),
        "xg": shots.groupby("team_name")["shot_statsbomb_xg"].sum(),
    }).fillna(0)


def main() -> None:
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default=cfg["team"])
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    loader = StatsBombLoader(allow_download=False)
    store = SeasonStore(cfg["competition_id"], cfg["season_id"])
    ids = loader.team_matches(args.team, cfg["competition_id"], cfg["season_id"])["match_id"].tolist()[: args.limit]
    ours = store.read_table("team_match", ids).set_index(["match_id", "team"])
    parser = Sbopen()
    rows = []
    for mid in ids:
        ref = mplsoccer_team_stats(parser, mid)
        for team, r in ref.iterrows():
            o = ours.loc[(mid, team)]
            rows.append({"match_id": mid, "team": team,
                         **{f"{k}_mplsoccer": r[k] for k in ("passes", "passes_completed", "shots", "xg")},
                         **{f"{k}_footnol": o[k] for k in ("passes", "passes_completed", "shots", "xg")}})
    df = pd.DataFrame(rows)
    for k in ("passes", "passes_completed", "shots"):
        df[f"{k}_match"] = df[f"{k}_mplsoccer"].astype(int) == df[f"{k}_footnol"].astype(int)
    df["xg_match"] = (df["xg_mplsoccer"] - df["xg_footnol"]).abs() < 0.01  # footnol stores xG rounded to 2 dp
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORTS_DIR / "validation_mplsoccer.csv", index=False)
    checks = [c for c in df.columns if c.endswith("_match")]
    print(f"{len(ids)} matches, {len(df)} team-match rows")
    print({c: f"{int(df[c].sum())}/{len(df)}" for c in checks})
    if not df[checks].all().all():
        print(df[~df[checks].all(axis=1)].to_string())
        raise SystemExit("mismatches found")


if __name__ == "__main__":
    main()
