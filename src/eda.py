"""Data understanding: summary table and a few figures saved to results/."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_table, out_dir, save_fig


def main(quick=False):
    df = load_table(quick)

    summary = pd.DataFrame({
        "rows (player-seasons)": [len(df)],
        "players": [df["player_id"].nunique()],
        "seasons": [f"{df['season'].min()}-{df['season'].max()}"],
        "leagues": [df["league"].nunique()],
        "median value (EUR)": [df["market_value_in_eur"].median()],
        "mean value (EUR)": [round(df["market_value_in_eur"].mean())],
        "max value (EUR)": [df["market_value_in_eur"].max()],
        "share with 0 minutes in last 12m": [round((df["minutes_played_12m"] == 0).mean(), 3)],
    }).T.rename(columns={0: "value"})
    summary.to_csv(out_dir(quick) / "eda_summary.csv")
    print(summary.to_string())

    # 1. target distribution: raw vs log
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].hist(df["market_value_in_eur"] / 1e6, bins=60, color="#4C72B0")
    ax[0].set(title="Market value (EUR m)", xlabel="EUR millions", ylabel="player-seasons")
    ax[1].hist(df["log_value"], bins=60, color="#4C72B0")
    ax[1].set(title="log(market value)", xlabel="log EUR")
    save_fig(fig, "eda_value_distribution.png", quick)

    # 2. median value by age and position
    fig, ax = plt.subplots(figsize=(7, 4))
    d = df[df["age"].between(17, 37)].assign(age_int=lambda x: x["age"].astype(int))
    for pos, g in d.groupby("position"):
        m = g.groupby("age_int")["market_value_in_eur"].median() / 1e6
        ax.plot(m.index, m.values, marker="o", ms=3, label=pos)
    ax.set(title="Median market value by age", xlabel="age", ylabel="EUR millions")
    ax.legend(frameon=False)
    save_fig(fig, "eda_value_by_age_position.png", quick)

    # 3. median value by league (top 12 leagues by row count)
    top = df["league"].value_counts().index[:12]
    m = (df[df["league"].isin(top)].groupby("league")["market_value_in_eur"].median() / 1e6).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(m.index, m.values, color="#4C72B0")
    ax.set(title="Median market value by league", xlabel="EUR millions")
    save_fig(fig, "eda_value_by_league.png", quick)

    # 4. playing time vs value
    fig, ax = plt.subplots(figsize=(6, 4))
    s = df.sample(min(len(df), 5000), random_state=0)
    ax.scatter(s["minutes_played_12m"], s["log_value"], s=4, alpha=0.3, color="#4C72B0")
    ax.set(title="Minutes in previous 12 months vs log value", xlabel="minutes", ylabel="log EUR")
    save_fig(fig, "eda_minutes_vs_value.png", quick)

    corr = df.select_dtypes(np.number).corr()["log_value"].drop(["log_value", "market_value_in_eur"])
    corr.sort_values(ascending=False).round(3).to_csv(out_dir(quick) / "eda_correlations.csv", header=["corr_with_log_value"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
