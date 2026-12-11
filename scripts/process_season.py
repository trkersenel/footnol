"""Process a StatsBomb competition-season match by match (idempotent, resumable).

    python scripts/process_season.py                      # Arsenal, PL 2015/16 (38 matches)
    python scripts/process_season.py --all-teams          # whole league (380 matches, ~1.2 GB raw)
    python scripts/process_season.py --force              # rebuild even if up to date

Re-running is safe: completed matches are skipped, failed or missing ones retried.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

from footnol.data.loader import StatsBombLoader
from footnol.paths import CONFIG_DIR
from footnol.pipeline.season import SeasonStore, check_coverage, run_season


def main() -> None:
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--competition", type=int, default=cfg["competition_id"])
    parser.add_argument("--season", type=int, default=cfg["season_id"])
    parser.add_argument("--team", default=cfg["team"])
    parser.add_argument("--all-teams", action="store_true", help="process every match of the season")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="process only the first N matches (testing)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("footnol.data.download").setLevel(logging.WARNING)

    team = None if args.all_teams else args.team
    loader = StatsBombLoader()
    start = time.time()
    summary = run_season(args.competition, args.season, team=team, force=args.force, loader=loader, limit=args.limit)

    meta = loader.matches(args.competition, args.season)
    if team is not None:
        meta = meta[(meta["home_team"] == team) | (meta["away_team"] == team)]
    if args.limit is not None:
        meta = meta.head(args.limit)
    coverage = check_coverage(summary, meta["match_id"])
    print(summary["status"].value_counts().to_string())
    print(json.dumps(coverage, indent=1, default=str))
    print(f"store: {SeasonStore(args.competition, args.season).root}  ({time.time() - start:.0f} s)")
    if not coverage["complete"]:
        raise SystemExit("coverage incomplete: see 'missing' / 'failed' above")


if __name__ == "__main__":
    main()
