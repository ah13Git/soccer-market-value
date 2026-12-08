"""Turn the raw tables into one modeling table.

One row = one player in one season (July-June), using the player's LAST
market valuation of that season as the target. Every performance feature is
computed only from appearances strictly BEFORE that valuation date, so the
model never sees the future (no leakage).

The player's league is also derived from his own appearances (the domestic
league where he played the most minutes in the 12 months before the
valuation). We do NOT use the dataset's `player_club_domestic_competition_id`:
when a valuation has no earlier transfer on record, that column falls back to
the player's CURRENT club, so e.g. a current Premier League player's old
academy valuations are labelled "GB1". Rows with no appearances in the
previous 12 months are dropped (no performance data to judge them on).

Output: data/processed/model_table.csv.gz
"""
import argparse

import numpy as np
import pandas as pd

from config import (BIG5, FIRST_SEASON, PROCESSED_DIR, QUICK_FIRST_SEASON,
                    QUICK_LEAGUES, RAW_DIR, TEST_SEASON)

STAT_COLS = ["minutes_played", "goals", "assists", "yellow_cards", "red_cards"]
KEY_SCALE = 10**6  # player index * KEY_SCALE + day number -> one sortable key


def season_of(dates):
    return np.where(dates.dt.month >= 7, dates.dt.year, dates.dt.year - 1)


def load_raw():
    read = lambda name: pd.read_csv(RAW_DIR / f"{name}.csv.gz", low_memory=False)
    players = read("players")
    vals = read("player_valuations")
    apps = read("appearances")
    comps = read("competitions")
    for df in (vals, apps):
        df["date"] = pd.to_datetime(df["date"])
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    return players, vals, apps, comps


def valuation_rows(vals, quick):
    v = vals[vals["market_value_in_eur"] > 0].copy()
    v["season"] = season_of(v["date"])
    first = QUICK_FIRST_SEASON if quick else FIRST_SEASON
    v = v[(v["season"] >= first) & (v["season"] <= TEST_SEASON)]
    # keep the last valuation of each player in each season
    v = v.sort_values(["player_id", "date"]).groupby(["player_id", "season"], as_index=False).tail(1)
    return v[["player_id", "season", "date", "market_value_in_eur"]].reset_index(drop=True)


def window_sums(apps, rows, start_days, end_days, cols):
    """Sum `cols` over each row's player's appearances with start <= date < end.

    Vectorised: all appearances are sorted by (player, day) and cumulatively
    summed; a window sum is then the difference of two cumulative values found
    with a binary search.
    """
    keys = apps["_key"].to_numpy()
    base = rows["_pidx"].to_numpy() * KEY_SCALE
    hi = np.searchsorted(keys, base + end_days, side="left")
    lo = np.searchsorted(keys, base + start_days, side="left")
    out = {}
    for c in cols:
        cum = np.concatenate([[0], np.cumsum(apps[c].to_numpy(dtype=float))])
        out[c] = cum[hi] - cum[lo]
    return pd.DataFrame(out, index=rows.index)


def performance_features(apps, comps, rows):
    intl = set(comps.loc[comps["type"] == "international_cup", "competition_id"])
    domestic = sorted(comps.loc[comps["type"] == "domestic_league", "competition_id"])
    apps = apps[apps["player_id"].isin(rows["player_id"].unique())].copy()
    apps["apps"] = 1
    apps["intl_minutes"] = np.where(apps["competition_id"].isin(intl), apps["minutes_played"], 0)
    cols = STAT_COLS + ["apps", "intl_minutes"]
    apps[cols] = apps[cols].fillna(0)

    pidx = {p: i for i, p in enumerate(rows["player_id"].unique())}
    apps["_pidx"] = apps["player_id"].map(pidx)
    day = lambda d: (d - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    apps["_key"] = apps["_pidx"].to_numpy() * KEY_SCALE + day(apps["date"])
    apps = apps.sort_values("_key").reset_index(drop=True)

    rows = rows.copy()
    rows["_pidx"] = rows["player_id"].map(pidx)
    d = day(rows["date"])

    last12 = window_sums(apps, rows, d - 365, d, cols).add_suffix("_12m")
    prev12 = window_sums(apps, rows, d - 730, d - 365, ["minutes_played", "goals", "assists", "apps"]).add_suffix("_prev12m")
    career = window_sums(apps, rows, d * 0, d, ["minutes_played", "goals", "apps"]).add_suffix("_career")
    feats = pd.concat([last12, prev12, career], axis=1)

    # league = domestic league with the most minutes in the previous 12 months
    for lg in domestic:
        apps[f"_min_{lg}"] = np.where(apps["competition_id"] == lg, apps["minutes_played"], 0)
    league_min = window_sums(apps, rows, d - 365, d, [f"_min_{lg}" for lg in domestic])
    league_min.columns = domestic
    feats["league"] = np.where(league_min.sum(axis=1) > 0, league_min.idxmax(axis=1), "Other")

    m90 = feats["minutes_played_12m"] / 90
    feats["goals_p90_12m"] = np.where(m90 >= 5, feats["goals_12m"] / m90.clip(lower=1e-9), 0)
    feats["assists_p90_12m"] = np.where(m90 >= 5, feats["assists_12m"] / m90.clip(lower=1e-9), 0)
    feats["minutes_per_app_12m"] = feats["minutes_played_12m"] / feats["apps_12m"].clip(lower=1)
    feats["minutes_trend"] = feats["minutes_played_12m"] - feats["minutes_played_prev12m"]
    return feats


def profile_features(players, rows):
    keep = ["player_id", "name", "date_of_birth", "position", "sub_position", "foot",
            "height_in_cm", "country_of_citizenship"]
    p = players[[c for c in keep if c in players.columns]]
    out = rows.merge(p, on="player_id", how="left")
    out["age"] = (out["date"] - out["date_of_birth"]).dt.days / 365.25
    top_countries = out["country_of_citizenship"].value_counts().index[:30]
    out["citizenship"] = out["country_of_citizenship"].where(
        out["country_of_citizenship"].isin(top_countries), "Other")
    out["big5_league"] = out["league"].isin(BIG5).astype(int)
    return out.drop(columns=["date_of_birth", "country_of_citizenship"])


def main(quick=False):
    players, vals, apps, comps = load_raw()
    rows = valuation_rows(vals, quick)
    feats = performance_features(apps, comps, rows)
    table = pd.concat([rows, feats], axis=1)
    table = table[table["apps_12m"] > 0]
    if quick:
        table = table[table["league"].isin(QUICK_LEAGUES)]
    table = profile_features(players, table)
    table = table[table["age"].between(15, 45)]
    table["log_value"] = np.log(table["market_value_in_eur"])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    name = "model_table_quick.csv.gz" if quick else "model_table.csv.gz"
    table.sort_values(["season", "player_id"]).to_csv(PROCESSED_DIR / name, index=False)
    print(f"  {len(table):,} player-seasons, {table['player_id'].nunique():,} players "
          f"-> data/processed/{name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
