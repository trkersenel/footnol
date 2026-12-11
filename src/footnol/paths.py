"""Project paths, resolved once so scripts, notebooks and tests agree.

Set ``FOOTNOL_DATA_DIR`` to keep data outside the repository (e.g. on an
external drive); otherwise ``<repo>/data`` is used.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/footnol/paths.py -> parents[2] is the repository root (editable install).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("FOOTNOL_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
STATSBOMB_RAW_DIR = RAW_DIR / "statsbomb"
METRICA_RAW_DIR = RAW_DIR / "metrica"
PROCESSED_DIR = DATA_DIR / "processed"
VISUALIZATION_DIR = PROCESSED_DIR / "visualizations"
METRICS_DIR = PROCESSED_DIR / "metrics"
REPORTS_DIR = PROCESSED_DIR / "reports"
CONFIG_DIR = PROJECT_ROOT / "config"
