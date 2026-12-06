"""Helpers shared by the EDA, training and evaluation scripts."""
import matplotlib.pyplot as plt
import pandas as pd

from config import PROCESSED_DIR, RESULTS_DIR, TEST_SEASON, VAL_SEASON

CATEGORICAL = ["position", "sub_position", "foot", "league", "citizenship"]
NUMERIC = [
    "age", "height_in_cm", "big5_league",
    "apps_12m", "minutes_played_12m", "goals_12m", "assists_12m",
    "yellow_cards_12m", "red_cards_12m", "intl_minutes_12m",
    "goals_p90_12m", "assists_p90_12m", "minutes_per_app_12m",
    "apps_prev12m", "minutes_played_prev12m", "goals_prev12m", "assists_prev12m",
    "minutes_played_career", "goals_career", "apps_career", "minutes_trend",
]
TARGET = "log_value"

# Feature groups for the feature comparison (src/ablation.py).
# "Profile" = who the player is and where he plays; "stats" = what he did on the pitch.
PROFILE_NUMERIC = ["age", "height_in_cm", "big5_league"]
STATS_NUMERIC = [c for c in NUMERIC if c not in PROFILE_NUMERIC]


def load_table(quick=False):
    name = "model_table_quick.csv.gz" if quick else "model_table.csv.gz"
    return pd.read_csv(PROCESSED_DIR / name)


def split(df):
    """Time-based split: train on old seasons, tune on VAL_SEASON, test on TEST_SEASON."""
    train = df[df["season"] < VAL_SEASON]
    val = df[df["season"] == VAL_SEASON]
    test = df[df["season"] == TEST_SEASON]
    return train, val, test


def out_dir(quick=False):
    """results/ for the full run, results/quick/ for the quick run."""
    d = RESULTS_DIR / "quick" if quick else RESULTS_DIR
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def save_fig(fig, name, quick=False):
    fig.tight_layout()
    fig.savefig(out_dir(quick) / "figures" / name, dpi=150)
    plt.close(fig)
