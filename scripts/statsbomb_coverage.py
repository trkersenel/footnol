"""Explore StatsBomb Open Data coverage and write a report.

Downloads only metadata (competitions.json + every matches/<cid>/<sid>.json,
about 7 MB) plus the Day 1 matches listed in config/day1_matches.json.

    python scripts/statsbomb_coverage.py                 # coverage + schema report
    python scripts/statsbomb_coverage.py --verify-files  # also check that every match
                                                         # has events/lineups files (git, no data download)

Outputs (git-ignored): data/processed/reports/statsbomb_coverage.md and CSVs.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from footnol.data.loader import StatsBombLoader, normalize_matches, validate_events
from footnol.paths import CONFIG_DIR, REPORTS_DIR

logger = logging.getLogger("statsbomb_coverage")
REPO_URL = "https://github.com/hudl/open-data.git"


def all_matches(loader: StatsBombLoader, competitions: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for row in competitions.itertuples():
        m = normalize_matches(loader.matches_raw(row.competition_id, row.season_id))
        m["gender"] = row.competition_gender
        m["has_360_season"] = row.has_360
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def repo_file_listing() -> set[str]:
    """List every file path in the open-data repo without downloading data blobs."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1", "--quiet",
                        REPO_URL, tmp], check=True)
        out = subprocess.run(["git", "-C", tmp, "ls-tree", "-r", "--name-only", "HEAD"],
                             check=True, capture_output=True, text=True).stdout
    return set(out.split())


def team_season_counts(matches: pd.DataFrame) -> pd.DataFrame:
    long = pd.concat([
        matches[["competition", "season", "gender", "match_id"]].assign(team=matches["home_team"]),
        matches[["competition", "season", "gender", "match_id"]].assign(team=matches["away_team"]),
    ])
    return (long.groupby(["team", "competition", "season", "gender"]).size().rename("matches")
            .reset_index().sort_values(["matches", "team"], ascending=[False, True]))


def schema_summary(raw_events: list[dict]) -> tuple[pd.Series, pd.Series, dict[str, list[str]]]:
    top_keys = pd.Series(collections.Counter(k for e in raw_events for k in e)).sort_values(ascending=False)
    types = pd.Series(collections.Counter(e["type"]["name"] for e in raw_events)).sort_values(ascending=False)
    outcomes: dict[str, set] = collections.defaultdict(set)
    for e in raw_events:
        for k, v in e.items():
            if isinstance(v, dict) and isinstance(v.get("outcome"), dict):
                outcomes[e["type"]["name"]].add(v["outcome"]["name"])
    return top_keys, types, {k: sorted(v) for k, v in outcomes.items()}


def md_table(df: pd.DataFrame | pd.Series, index: bool = True) -> str:
    """Minimal Markdown table writer (avoids the optional `tabulate` dependency)."""
    df = df.to_frame() if isinstance(df, pd.Series) else df
    if index:
        df = df.reset_index()
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team", default="Arsenal")
    parser.add_argument("--verify-files", action="store_true", help="check events/lineups exist for every match")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    loader = StatsBombLoader()
    comps = loader.competitions()
    matches = all_matches(loader, comps)
    counts = team_season_counts(matches)
    team_rows = counts[counts["team"].str.contains(args.team, case=False, regex=False)]

    lines = [f"# StatsBomb Open Data coverage (generated)\n",
             f"- Competition-seasons: **{len(comps)}** ({comps['competition_name'].nunique()} competitions)",
             f"- Matches with metadata: **{len(matches)}**",
             f"- Seasons with 360 data: **{int(comps['has_360'].sum())}**",
             f"- Latest match date: **{matches['match_date'].max().date()}**\n"]

    if args.verify_files:
        files = repo_file_listing()
        ids = set(matches["match_id"])
        ev = {int(Path(f).stem) for f in files if f.startswith("data/events/")}
        lu = {int(Path(f).stem) for f in files if f.startswith("data/lineups/")}
        t360 = {int(Path(f).stem) for f in files if f.startswith("data/three-sixty/")}
        matches["has_events"] = matches["match_id"].isin(ev)
        matches["has_lineups"] = matches["match_id"].isin(lu)
        matches["has_360_file"] = matches["match_id"].isin(t360)
        lines += ["## File availability (verified against the repo tree)\n",
                  f"- Matches with events file: {int(matches['has_events'].sum())} / {len(matches)}",
                  f"- Matches with lineups file: {int(matches['has_lineups'].sum())} / {len(matches)}",
                  f"- Matches with 360 file: {int(matches['has_360_file'].sum())}",
                  f"- Event files with no match metadata (orphans): {len(ev - ids)}\n"]

    lines += [f"## Competitions and seasons\n", md_table(
        comps[["competition_id", "season_id", "competition_name", "season_name", "competition_gender", "has_360"]],
        index=False), ""]
    lines += [f"## Coverage for '{args.team}'\n", md_table(team_rows, index=False), ""]
    lines += ["## Teams with the most matches (top 20 team-seasons)\n", md_table(counts.head(20), index=False), ""]

    missing = (matches.isna().mean() * 100).round(1).rename("% missing")
    lines += ["## Match-metadata completeness (all matches)\n", md_table(missing[missing > 0]), ""]

    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    for m in cfg["matches"]:
        raw = loader.events_raw(m["match_id"])
        events = loader.events(m["match_id"])
        lineups = loader.lineups(m["match_id"])
        report = validate_events(events, lineups, log=False)
        top_keys, types, outcomes = schema_summary(raw)
        lines += [f"## Match {m['match_id']}: {m['label']}\n",
                  f"- Events: {len(raw)}; validation errors: {report.errors or 'none'}; warnings: {report.warnings or 'none'}",
                  f"- Lineup rows: {len(lineups)} ({lineups.groupby('team').size().to_dict()})\n"]
        if m["role"] == "primary demo match":  # full schema detail only once
            lines += ["### Top-level event keys (count of events containing the key)\n",
                      md_table(top_keys.rename("events")), "",
                      "### Event types\n", md_table(types.rename("events")), "",
                      "### Outcome values by event type\n",
                      "\n".join(f"- **{k}**: {', '.join(v)}" for k, v in sorted(outcomes.items())), "",
                      "### Missing fields by event type\n",
                      "_For Pass and Ball Receipt*, a missing outcome means **success**._\n",
                      md_table(report.missing_by_type), ""]

    out = REPORTS_DIR / "statsbomb_coverage.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    counts.to_csv(REPORTS_DIR / "team_season_counts.csv", index=False)
    matches.to_csv(REPORTS_DIR / "all_matches.csv", index=False)
    logger.info("Wrote %s", out)
    print("\n".join(lines[:12]))
    print(team_rows.to_string(index=False))


if __name__ == "__main__":
    main()
