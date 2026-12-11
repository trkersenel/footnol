"""Build the reusable possession feature dataset (all processed matches of the season).

    python scripts/process_season.py --all-teams
    python scripts/build_features.py

Writes (git-ignored):
    data/processed/features/possession_features_<cid>_<sid>.parquet   one row per possession
    data/processed/features/possession_features_<cid>_<sid>.json      column groups + provenance
    data/processed/features/redundant_pairs_<team>.csv                |Spearman rho| >= 0.8
Deterministic: rows sorted by match, possession; no randomness involved.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from footnol.analytics import features as F
from footnol.data.loader import StatsBombLoader
from footnol.paths import CONFIG_DIR, PROCESSED_DIR
from footnol.pipeline.season import PIPELINE_VERSION, SeasonStore


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = json.loads((CONFIG_DIR / "day1_matches.json").read_text())
    cid, sid, team = cfg["competition_id"], cfg["season_id"], cfg["team"]
    meta = StatsBombLoader(allow_download=False).matches(cid, sid)
    store = SeasonStore(cid, sid)
    table = F.build_feature_table(store.read_table("possessions")).sort_values(["match_id", "possession"])
    out_dir = PROCESSED_DIR / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"possession_features_{cid}_{sid}"
    table.to_parquet(out_dir / f"{stem}.parquet", index=False)
    team_rows = table[table["team"] == team]
    F.redundant_pairs(team_rows).to_csv(out_dir / f"redundant_pairs_{team.lower()}.csv", index=False)
    meta_doc = {
        "feature_set_version": F.FEATURE_SET_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": f"StatsBomb Open Data, competition {cid}, season {sid}",
        "matches": int(table["match_id"].nunique()), "matches_in_metadata": len(meta),
        "rows": len(table), f"rows_{team}": len(team_rows),
        "id_columns": F.ID_COLUMNS, "numerical_features": F.NUMERICAL_FEATURES,
        "categorical_features": F.CATEGORICAL_FEATURES, "outcome_adjacent": F.OUTCOME_ADJACENT,
        "labels": F.LABEL_COLUMNS, "log_features": F.LOG_FEATURES,
        "missing_values": {c: int(table[c].isna().sum()) for c in F.NUMERICAL_FEATURES if table[c].isna().any()},
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(meta_doc, indent=1), encoding="utf-8")
    print(json.dumps(meta_doc, indent=1))


if __name__ == "__main__":
    main()
