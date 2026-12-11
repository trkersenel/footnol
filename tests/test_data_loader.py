"""Tests for footnol.data.loader: JSON loading, missing fields, filtering, validation."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from footnol.data.loader import (
    EVENT_COLUMNS,
    DataLoadError,
    DataNotAvailableError,
    StatsBombLoader,
    detail_key,
    filter_events,
    get_nested,
    normalize_events,
    normalize_lineups,
    read_json,
    starting_lineups,
    timestamp_to_seconds,
    validate_events,
)


# ----------------------------------------------------------------- JSON loading
def test_read_json_valid(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('[{"a": 1}]', encoding="utf-8")
    assert read_json(path) == [{"a": 1}]


def test_read_json_missing_file_raises_not_available(tmp_path):
    with pytest.raises(DataNotAvailableError):
        read_json(tmp_path / "nope.json")


def test_read_json_corrupt_file_raises_load_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('[{"a": 1', encoding="utf-8")
    with pytest.raises(DataLoadError, match="Invalid JSON"):
        read_json(path)


def test_loader_reads_from_cache_without_network(statsbomb_cache):
    loader = StatsBombLoader(cache_dir=statsbomb_cache, allow_download=False)
    assert len(loader.competitions()) == 1
    matches = loader.matches(99, 1)
    assert matches.loc[0, "home_team"] == "Home FC"
    assert len(loader.events_raw(1)) == 19
    assert len(loader.lineups(1)) == 6


def test_loader_refuses_download_when_disabled(statsbomb_cache):
    loader = StatsBombLoader(cache_dir=statsbomb_cache, allow_download=False)
    with pytest.raises(DataNotAvailableError, match="downloads are disabled"):
        loader.events(424242)


def test_team_matches_filters_on_exact_name(statsbomb_cache):
    loader = StatsBombLoader(cache_dir=statsbomb_cache, allow_download=False)
    assert len(loader.team_matches("Home FC", 99, 1)) == 1
    assert loader.team_matches("Home", 99, 1).empty  # no fuzzy matching


# ------------------------------------------------------------- helpers
def test_get_nested_handles_missing_keys_and_lists():
    e = {"pass": {"outcome": {"name": "Incomplete"}}, "lst": [{"a": 1}], "none": None}
    assert get_nested(e, "pass", "outcome", "name") == "Incomplete"
    assert get_nested(e, "shot", "outcome", "name") is None
    assert get_nested(e, "lst", 0, "a") == 1
    assert get_nested(e, "lst", 5, "a", default="d") == "d"
    assert get_nested(e, "none", "x", default=0) == 0


def test_timestamp_to_seconds():
    assert timestamp_to_seconds("00:01:02.500") == pytest.approx(62.5)
    assert pd.isna(timestamp_to_seconds(None))
    assert pd.isna(timestamp_to_seconds("garbage"))


@pytest.mark.parametrize(
    ("event_type", "key"),
    [("Pass", "pass"), ("Ball Receipt*", "ball_receipt"), ("Goal Keeper", "goalkeeper"),
     ("50/50", "50_50"), ("Foul Committed", "foul_committed")],
)
def test_detail_key(event_type, key):
    assert detail_key(event_type) == key


# ------------------------------------------------------- missing-field handling
def test_normalize_events_has_full_schema(raw_events):
    df = normalize_events(raw_events, match_id=1)
    assert list(df.columns) == EVENT_COLUMNS
    assert len(df) == len(raw_events)
    assert (df["match_id"] == 1).all()


def test_events_without_player_or_location_are_kept(raw_events):
    df = normalize_events(raw_events, match_id=1)
    half_start = df[df["event_type"] == "Half Start"]
    assert len(half_start) == 2
    assert half_start["player"].isna().all()
    assert half_start["location_x"].isna().all()


def test_completed_pass_has_no_outcome_and_flags_default_false(raw_events):
    df = normalize_events(raw_events, match_id=1)
    first_pass = df[df["event_id"] == "e4"].iloc[0]
    assert pd.isna(first_pass["pass_outcome"])          # absent key -> NaN, not ""
    assert first_pass["under_pressure"] is False or first_pass["under_pressure"] == False  # noqa: E712
    assert df["pass_goal_assist"].dtype == bool
    assert df.loc[df["event_id"] == "e7", "pass_goal_assist"].item() is True


def test_two_and_three_dimensional_end_locations(raw_events):
    df = normalize_events(raw_events, match_id=1).set_index("event_id")
    assert df.loc["e8", "shot_end_z"] == 1.0
    assert pd.isna(df.loc["e15", "shot_end_z"])          # [x, y] only
    assert pd.isna(df.loc["e19", "shot_end_x"])          # no end_location at all


def test_card_substitution_and_tactics_fields(raw_events):
    df = normalize_events(raw_events, match_id=1).set_index("event_id")
    assert df.loc["e17", "card"] == "Red Card"
    assert df.loc["e16", "substitution_replacement"] == "Home Sub"
    assert df.loc["e1", "tactics_formation"] == 433
    xi = starting_lineups(df.reset_index())
    assert xi.groupby("team").size().to_dict() == {"Away FC": 2, "Home FC": 3}


def test_include_raw_preserves_original_json(raw_events):
    df = normalize_events(raw_events, match_id=1, include_raw=True)
    row = df[df["event_id"] == "e8"].iloc[0]
    assert row["raw"]["shot"]["statsbomb_xg"] == 0.4


def test_malformed_events_are_skipped_and_logged(raw_events, caplog):
    broken = raw_events + [{"id": "x"}, "not-a-dict"]
    df = normalize_events(broken, match_id=1)
    assert len(df) == len(raw_events)
    assert "skipped 2 malformed events" in caplog.text


def test_normalize_events_rejects_non_list():
    with pytest.raises(DataLoadError):
        normalize_events({"not": "a list"})


def test_lineups_started_and_missing_positions(raw_lineups):
    df = normalize_lineups(raw_lineups, match_id=1)
    assert df.set_index("player_name").loc["Home Sub", "started"] == False  # noqa: E712
    no_positions = [{"team_id": 1, "team_name": "T", "lineup": [{"player_id": 1, "player_name": "P"}]}]
    old = normalize_lineups(no_positions)
    assert pd.isna(old.loc[0, "started"])                # unknown, not False


# ------------------------------------------------------------- filtering
def test_filter_events_by_type_team_player_period(raw_events):
    df = normalize_events(raw_events, match_id=1)
    assert len(filter_events(df, event_type="Pass")) == 5          # e4, e5, e6, e7, e9
    assert len(filter_events(df, event_type="Pass", team="Home FC")) == 4
    assert len(filter_events(df, event_type=["Pass", "Shot"], player="Home Striker")) == 4
    assert len(filter_events(df, event_type="Shot", period=[1, 2])) == 3
    assert filter_events(df, require_location=True)["location_x"].notna().all()


# ------------------------------------------------------------- validation
def test_validate_events_passes_on_clean_data(raw_events, raw_lineups):
    df = normalize_events(raw_events, match_id=1)
    report = validate_events(df, normalize_lineups(raw_lineups))
    assert report.ok
    assert report.warnings == []
    assert report.missing_by_type.loc["Half Start", "missing_player"] == 2


def test_validate_events_flags_duplicates_and_out_of_bounds(raw_events):
    df = normalize_events(raw_events, match_id=1)
    df.loc[0, "event_id"] = df.loc[1, "event_id"]
    df.loc[df["event_id"] == "e4", "location_x"] = 130.0
    report = validate_events(df, log=False)
    assert not report.ok
    assert any("duplicate" in e for e in report.errors)
    assert any("outside the 120x80 pitch" in w for w in report.warnings)


def test_validate_events_empty():
    report = validate_events(pd.DataFrame(columns=EVENT_COLUMNS), log=False)
    assert report.errors == ["no events"]


# ------------------------------------------------------------- real data (optional)
@pytest.mark.integration
def test_real_match_if_cached():
    """Runs only when match 3754171 is already cached (python scripts/day1_analysis.py)."""
    loader = StatsBombLoader(allow_download=False)
    if not loader.is_cached("events/3754171.json"):
        pytest.skip("real StatsBomb match not cached")
    events = loader.events(3754171)
    report = validate_events(events, loader.lineups(3754171), log=False)
    assert report.ok
    assert set(events["team"].dropna()) == {"Arsenal", "Manchester United"}
    assert json.loads(loader.path_for("events/3754171.json").read_text())[0]["type"]["name"] == "Starting XI"
