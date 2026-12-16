"""Copy a few showcase figures into docs/images/ (committed) at a reduced width.

    python scripts/export_docs_images.py

Generated outputs stay git-ignored in data/processed/; only these small,
deliberately chosen copies are committed so the README and docs render on GitHub.
Run scripts/day1_analysis.py, scripts/metrica_exploration.py, scripts/possession_analysis.py
scripts/run_pattern_discovery.py scripts/run_open_play_discovery.py, scripts/run_directness_analysis.py and
scripts/run_regain_analysis.py and scripts/run_geometry_analysis.py first.
"""

from __future__ import annotations

from PIL import Image

from footnol.paths import PROJECT_ROOT, VISUALIZATION_DIR

SHOWCASE = [
    "shot_map_arsenal_3754171.png",
    "passing_network_arsenal_3754171.png",
    "pass_map_ozil_3754171.png",
    "event_heatmap_ozil_3754171.png",
    "tracking_heatmap_metrica_game1_home_7.png",
    "league_percentiles_arsenal_2_27.png",
    "possession_start_zones_arsenal.png",
    "possession_progression_arsenal.png",
    "clusters_k_selection.png",
    "clusters_football_metrics.png",
    "clusters_representative_paths.png",
    "clusters_arsenal_vs_league.png",
    "open_play_model_selection.png",
    "open_play_football_metrics.png",
    "open_play_representative_paths.png",
    "directness_team_effects.png",
    "directness_arsenal_by_context.png",
    "directness_sensitivity.png",
    "regains_heatmap_league.png",
    "regains_heatmap_arsenal.png",
    "regains_directness_by_type.png",
    "regains_directness_by_zone.png",
    "regains_type_by_zone.png",
    "regains_arsenal_vs_league.png",
    "regains_match_variation.png",
    "regains_model_comparison.png",
    "geometry_start_vs_directness.png",
    "geometry_directness_map.png",
    "geometry_type_raw_vs_adjusted.png",
    "geometry_model_comparison.png",
    "geometry_team_effects.png",
    "geometry_arsenal_vs_league.png",
    "geometry_matched_types.png",
    "geometry_outcome_distributions.png",
]
MAX_WIDTH = 1100


def main() -> None:
    out_dir = PROJECT_ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SHOWCASE:
        src = VISUALIZATION_DIR / name
        if not src.exists():
            raise FileNotFoundError(f"{src} missing: run the analysis scripts first")
        img = Image.open(src).convert("RGB")
        if img.width > MAX_WIDTH:
            img = img.resize((MAX_WIDTH, round(img.height * MAX_WIDTH / img.width)), Image.LANCZOS)
        img.save(out_dir / name)
        print(f"{name}: {img.width}x{img.height}, {(out_dir / name).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
