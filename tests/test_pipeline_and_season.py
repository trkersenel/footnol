"""Season pipeline (idempotency, failure handling) and season analytics."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from footnol.analytics import season as se
from footnol.data.loader import StatsBombLoader
from footnol.pipeline.season import SeasonStore, check_coverage, run_season


@pytest.fixture
def setup(statsbomb_cache, tmp_path):
    loader = StatsBombLoader(cache_dir=statsbomb_cache, allow_download=False)
    store = SeasonStore(99, 1, base_dir=tmp_path / "processed")
    return loader, store, statsbomb_cache


def test_pipeline_processes_and_is_idempotent(setup):
    loader, store, _ = setup
    first = run_season(99, 1, loader=loader, store=store)
    assert first["status"].tolist() == ["processed"]
    row = first.iloc[0]
    assert (row.n_passes, row.n_completed_passes, row.n_shots) == (5, 4, 3)   # shootout excluded
    assert row.total_xg == pytest.approx(0.55)
    mtime = store.table_path("team_match", 1).stat().st_mtime_ns

    second = run_season(99, 1, loader=loader, store=store)
    assert second["status"].tolist() == ["skipped_up_to_date"]
    assert store.table_path("team_match", 1).stat().st_mtime_ns == mtime     # untouched
    summary = pd.read_csv(store.summary_path)
    assert len(summary) == 1 and summary["match_id"].is_unique             # no duplicates
    assert check_coverage(second, [1])["complete"]


def test_pipeline_rebuilds_when_output_missing_or_forced(setup):
    loader, store, _ = setup
    run_season(99, 1, loader=loader, store=store)
    store.table_path("possessions", 1).unlink()                            # simulate an interrupted run
    assert run_season(99, 1, loader=loader, store=store)["status"].tolist() == ["processed"]
    assert run_season(99, 1, loader=loader, store=store, force=True)["status"].tolist() == ["processed"]


def test_pipeline_marks_score_mismatch_as_failed(setup):
    loader, store, cache = setup
    path = cache / "matches" / "99" / "1.json"
    meta = json.loads(path.read_text())
    meta[0]["home_score"] = 2                                              # events say 1-1
    path.write_text(json.dumps(meta))
    out = run_season(99, 1, loader=loader, store=store)
    assert out["status"].tolist() == ["failed"]
    assert "goal mismatch" in out["error"].iloc[0]
    assert not store.manifest_path(1).exists()                             # never marked complete
    cov = check_coverage(out, [1])
    assert not cov["complete"] and cov["missing"] == [1]


def test_unknown_team_raises(setup):
    loader, store, _ = setup
    with pytest.raises(ValueError, match="no matches"):
        run_season(99, 1, team="Nobody FC", loader=loader, store=store)


# ------------------------------------------------------------------ season analytics
@pytest.fixture
def two_matches():
    tm = pd.DataFrame({
        "match_id": [1, 1, 2, 2], "team": ["A", "B", "A", "C"],
        "goals": [2, 1, 0, 0], "passes": [100, 50, 80, 120], "passes_completed": [90, 40, 60, 100],
        "shots": [10, 5, 4, 8], "shots_on_target": [5, 2, 1, 3], "xg": [1.5, 0.5, 0.3, 1.1],
        "npxg": [1.5, 0.5, 0.3, 1.1], "possession_pass_share": [66.7, 33.3, 40.0, 60.0],
        "possession_time_share": [60.0, 40.0, 45.0, 55.0],
    })
    meta = pd.DataFrame({"match_id": [1, 2], "match_date": ["2000-01-01", "2000-01-08"],
                         "home_team": ["A", "C"], "away_team": ["B", "A"],
                         "home_score": [2, 0], "away_score": [1, 0]})
    return tm, meta


def test_results_and_league_table(two_matches):
    tm, meta = two_matches
    res = se.team_match_results(tm, meta)
    a = res[res["team"] == "A"].set_index("match_id")
    assert a.loc[1, "result"] == "W" and a.loc[2, "result"] == "D"
    assert a.loc[2, "venue"] == "away" and a.loc[1, "opp_xg"] == 0.5
    t = se.league_table(res)
    assert t.loc["A", "points"] == 4 and t.loc["A", "goals_against"] == 1
    assert t.loc["A", "pass_completion_pct"] == pytest.approx(100 * 150 / 180)   # season ratio, not mean of %
    assert t.loc["A", "xg_against_per_match"] == pytest.approx((0.5 + 1.1) / 2)
    assert t.loc["A", "avg_possession_pass_share"] == pytest.approx((66.7 + 40.0) / 2)


def test_results_reject_goal_mismatch(two_matches):
    tm, meta = two_matches
    meta = meta.assign(home_score=[3, 0])
    with pytest.raises(ValueError, match="official score"):
        se.team_match_results(tm, meta)


def test_league_percentiles_direction(two_matches):
    tm, meta = two_matches
    t = se.league_table(se.team_match_results(tm, meta))
    p = se.league_percentiles(t, "A", ["xg_per_match", "goals_against_per_match"]).set_index("metric")
    # xG per match: A (1.5 + 0.3) / 2 = 0.9, B 0.5, C 1.1 -> A ranks 2nd, better than 1 of 2 others
    assert p.loc["xg_per_match", "rank"] == 2
    assert p.loc["xg_per_match", "percentile"] == 50.0
    # goals against per match: A 0.5, B 2.0, C 0.0 -> lower is better, A 2nd
    assert p.loc["goals_against_per_match", "rank"] == 2
    assert p.loc["goals_against_per_match", "direction"] == "lower is better"


def test_player_per90_and_missing_minutes():
    pm = pd.DataFrame({
        "team": ["A"] * 4, "player_id": [1, 1, 2, 3], "player": ["P1", "P1", "P2", "P3"],
        "main_position": ["CF"] * 4, "minutes": [90.0, 45.0, 0.0, np.nan],
        "goals": [1, 1, 0, 1], "assists": [0, 1, 0, 0], "shots": [3, 1, 0, 2], "shots_on_target": [2, 1, 0, 1],
        "xg": [0.6, 0.3, 0.0, 0.4], "passes": [20, 10, 0, 5], "passes_completed": [15, 9, 0, 4],
        "key_passes": [1, 0, 0, 0], "chances_created": [1, 1, 0, 0],
    })
    ps = se.player_season_summary(pm, "A", min_minutes=100).set_index("player")
    assert ps.loc["P1", "appearances"] == 2 and ps.loc["P1", "minutes"] == 135
    assert ps.loc["P1", "goals_per90"] == pytest.approx(2 / 135 * 90)
    assert ps.loc["P1", "meets_min_minutes"]
    assert np.isnan(ps.loc["P2", "goals_per90"])                     # 0 minutes -> NaN, not 0
    assert np.isnan(ps.loc["P3", "goals_per90"])                     # unknown minutes -> NaN
    assert ps.loc["P3", "matches_minutes_unknown"] == 1
    assert np.isnan(ps.loc["P2", "pass_completion_pct"])             # 0 passes -> NaN


def test_possession_profile_uses_current_possession_columns(raw_events):
    from footnol.analytics.possessions import extract_possessions
    from footnol.data.loader import normalize_events

    poss = extract_possessions(normalize_events(raw_events, match_id=1))
    prof = se.possession_profile(poss)
    assert set(prof.index) == {"Home FC", "Away FC"}
    assert prof.loc["Home FC", "possessions"] == 2
    assert prof.loc["Home FC", "share_ending_in_shot"] == 50.0           # possession 3 of 1 and 3
    # possession 1 completes a pass ending at x = 80, which belongs to the attacking third
    assert prof.loc["Home FC", "share_reaching_attacking_third"] == 100.0
