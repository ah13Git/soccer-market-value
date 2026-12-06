"""Project-wide settings. Every path is relative to the repository root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# RAW_DIR can be overridden (only used by the smoke test in tests/)
RAW_DIR = Path(os.environ.get("RAW_DIR", ROOT / "data" / "raw"))
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

SEED = 42

# Official public snapshot of transfermarkt-datasets (CC0, frozen at 6 July 2026).
# No account or API key is needed.
BASE_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
TABLES = ["players", "player_valuations", "appearances", "competitions"]

# A "season" runs 1 July -> 30 June and is named by its starting year (2025 = 2025/26).
FIRST_SEASON = 2014      # appearance data starts in 2012, so we need a 12-month look-back
TEST_SEASON = 2025       # newest complete season in the snapshot -> held-out test set
VAL_SEASON = 2024        # used only to pick hyperparameters

# Quick mode: smaller data and grids so the whole run takes a few minutes.
QUICK_LEAGUES = ["GB1", "ES1", "IT1", "L1", "FR1"]   # big-5 leagues
QUICK_FIRST_SEASON = 2019

BIG5_NAMES = {"GB1": "Premier League", "ES1": "LaLiga", "IT1": "Serie A",
              "L1": "Bundesliga", "FR1": "Ligue 1"}
BIG5 = set(BIG5_NAMES)

# Bargain lists only include players with a real sample of minutes.
MIN_MINUTES_FOR_LISTS = 900
