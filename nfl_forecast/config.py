"""Paths and constants shared across the project."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("NFL_DATA", ROOT / "data"))
FORECAST_DIR = ROOT / "forecasts"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"
OVERRIDES_FILE = ROOT / "overrides.json"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"

FIRST_PBP_SEASON = 2015  # first season of play-by-play used
FIRST_RATED_SEASON = 2016  # first season that gets ratings (needs a season of history)
FIRST_INJURY_SEASON = 2018  # first season with reliable snap counts and injury reports

# Teams that moved. Everything is stored under the current code.
MOVED_TEAMS = {"SD": "LAC", "OAK": "LV", "STL": "LA"}
