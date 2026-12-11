# Day 1 engineering report

**Date:** 2026-12-11 · **Repo:** <https://github.com/trkersenel/footnol> (`main`)

**Verification run:** fresh `git clone` from GitHub into an empty folder, then a new Python 3.11.15
environment from the pinned requirements, then every test, script and notebook run with no cached data.

## 1. Completed tasks (Definition of Done)

| Deliverable | Status | Evidence |
|---|---|---|
| Clean repository structure | ✅ | brief's layout + justified additions (README, "Repository structure") |
| Working Python environment | ✅ cloud · ✅ Mac tests pass · ⏳ Mac venv | clean Python 3.11 env passes everything; on the M1 the tests passed (61 + 1 skipped), but in the global Python 3.13 by accident; the 3.11 `.venv` setup is now in the README |
| `requirements.txt` | ✅ | exact pins; `requirements-dev.txt` for pytest + Jupyter |
| StatsBomb exploration report | ✅ | `docs/DATASET_EXPLORATION.md` + generated `statsbomb_coverage.md` |
| Competition, season, team, matches identified | ✅ | Arsenal · Premier League 2015/16 (`2/27`) · 3 matches in `config/day1_matches.json` |
| Reusable JSON loader | ✅ | `footnol.data.loader` (cache, schema, raw access, validation, logging) |
| Basic team statistics | ✅ | `team_match_summary`; goals reconcile with official scores |
| Basic player statistics | ✅ | `player_match_summary`, `aggregate_player_summaries`, event-derived minutes |
| Pass map | ✅ | 3 team maps + Özil; all StatsBomb figures carry the StatsBomb logo |
| Shot map | ✅ | 3 matches, xG-sized markers |
| Player event-location heatmap | ✅ | Özil, labelled as event locations |
| Passing network | ✅ | Arsenal vs Manchester United (beyond the minimum) |
| Initial unit tests | ✅ | 63 tests; GitHub Actions CI on Ubuntu + macOS (Apple Silicon), Python 3.11 |
| README, data dictionary, architecture, data README | ✅ | `README.md`, `docs/`, `data/README.md` |
| Tracking exploration report | ✅ | `docs/TRACKING_EXPLORATION.md` + tracking heatmap |
| Limitations and next steps | ✅ | this file + dataset report, section 10 |

## 2. Dataset findings

* StatsBomb Open Data has 80 competition-seasons and 3,961 matches; all have events and lineups,
  426 have 360 data, and 274 event files have no match metadata.
* **Arsenal:** complete men's Premier League 2003/04 (Arsenal games only) and **2015/16 (full league)**,
  plus 79 WSL matches. No Arsenal 360 data. **No Arsenal data from 2025 or later**: the newest Arsenal
  match is 2024-05-18 (WSL), and other free 2025/26 sources are aggregates or shot-only.
* **Orientation (verified):** every event is in the acting team's frame, attacking left to right, and
  y = 0 is that team's left.
* **Data-quality issue found:** lineup position spells are wrong after red cards (match 3754217), so
  minutes are derived from events.
* **Metrica:** 25 Hz, normalised 0-1 coordinates, teams switch ends at half-time, and events are
  synchronised with tracking (median 0.39 m from the tracked ball).

## 3. Generated visualisations (`data/processed/visualizations/`)

`pass_map_arsenal_{3754171,3754217,3754305}.png`, `pass_map_ozil_3754171.png`,
`shot_map_arsenal_{3754171,3754217,3754305}.png`, `event_heatmap_ozil_3754171.png`,
`passing_network_arsenal_3754171.png`, `tracking_heatmap_metrica_game1_home_7.png`.
All were checked visually; five downscaled copies are committed in `docs/images/`.

## 4. Test results

* Fresh clone, no data: **61 passed, 1 skipped** (the real-data integration test skips when nothing is cached).
* After running the scripts: **62 passed** (~2.4 s) at the time of the report; a 63rd test (logo) was added afterwards, so the current Day 1 total is **63**.
* Additional checks: goals = official score (3/3 matches); pass, completed-pass, shot and xG totals
  identical to `mplsoccer.Sbopen` (3/3); both notebooks execute; `git status` clean after a full run.

## 5. Problems encountered and how they were solved

| Problem | Resolution |
|---|---|
| The Mac's environment could not be inspected (no connected folder; the device shell is a Linux VM, not macOS) | Built and verified in a clean Python 3.11 env; resolved the pinned deps for `aarch64-apple-darwin` (wheels only); documented Mac setup |
| The session could not create a GitHub repo (API host blocked, CLI token invalid) | You created the empty repo; pushes go over git |
| Commits were authored as "Claude" | All commits rewritten with you as author (Claude as committer + co-author); one force-push pinned to the expected remote commit; file contents verified unchanged |
| Lineup spells inconsistent after red cards | Minutes from Starting XI, substitution and card events; documented |
| Figure layout collisions found when inspecting the PNGs (arrow over title, legend over footer, overlapping labels) | Fixed header/pitch/bottom bands; numbered goals and shirt numbers with keys |
| `mplsoccer` `draw()` ignores later `subplots_adjust` | Create axes at exact figure coordinates, then `pitch.draw(ax=...)` |
| `pandas.to_markdown` needs the `tabulate` package | Small Markdown writer instead of a new dependency |
| Notebook figures rendered twice | Removed the trailing `fig` expression (inline backend already displays it) |
| First Mac run: `uv` missing, zsh ran inline `# ...` as commands, pip installed into the global Python 3.13 (upgrading pandas, which breaks `fastf1`) | README setup rewritten (plain venv, `python -m pip`, no inline comments); global pandas to be restored to 2.3.3 |
| Team pass map PNGs were 1.2 MB (comet lines) | Plain lines + end dots (~1.0 MB; ~170 KB for a single player) |

## 6. Remaining tasks / known gaps

* Finish the Python 3.11 `.venv` setup on the M1 and run the scripts there.
* Only 3 of Arsenal's 38 matches are processed; no season-level or per-90 statistics yet.
* Possession estimates differ by up to ~4 points between methods; no ball-in-play model yet.
* Metrica: games 2 and 3 not explored; the cause of the 39% missing ball positions is unverified.

## 7. Recommended Day 2 plan

1. **Confirm the Mac setup** (README "Installation"); fix anything platform-specific.
2. **Season ingestion:** all 38 Arsenal matches, then the 380-match league baseline, processed match by
   match (8 GB RAM) into Parquet (would add `pyarrow`, justified at that point). Event JSON is ~3 MB
   per match, so the full season is roughly 1 GB raw; download in stages.
3. **Team & Player Intelligence v1:** season totals, per-90 metrics with a documented minutes basis, and
   percentiles against the league.
4. **Possession-sequence table** (start zone, passes, progression, duration, outcome) as the base for
   the Tactical Playbook. First unsupervised step: cluster build-up sequences and inspect them on the pitch.
5. **Engineering:** keep CI green; add a lint step (ruff).
6. **Research check:** compare SoccerNet's game list with PL 2015/16 to see whether any Arsenal match
   exists in both (the precondition for event-video linking).
