"""Data access: StatsBomb event data (``loader``) and Metrica tracking data (``metrica``)."""

from footnol.data.loader import (
    DataLoadError,
    DataNotAvailableError,
    StatsBombLoader,
    filter_events,
    normalize_events,
    normalize_lineups,
    starting_lineups,
    validate_events,
)

__all__ = [
    "DataLoadError",
    "DataNotAvailableError",
    "StatsBombLoader",
    "filter_events",
    "normalize_events",
    "normalize_lineups",
    "starting_lineups",
    "validate_events",
]
