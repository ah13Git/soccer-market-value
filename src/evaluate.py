"""Analyse the results: figures, SHAP explanations and the bargain lists.

Writes to results/: figures/*.png, shap_importance.csv,
error_by_position.csv, error_by_league.csv, error_by_value_band.csv,
top10_undervalued.csv, top10_overvalued.csv and the same lists by big-5 league
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from common import CATEGORICAL, NUMERIC, load_table, out_dir, save_fig, split
from config import BIG5_NAMES, MIN_MINUTES_FOR_LISTS, SEED

BEST = "pred_XGBoost"
LIST_COLS = ["name", "age", "position", "league", "minutes_played_12m",
             "market_value_in_eur", "predicted_value_eur", "ratio_pred_to_actual"]


def model_comparison(metrics, quick):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].barh(metrics["model"], metrics["RMSE (log)"], color="#4C72B0")
    ax[0].set(title="Test RMSE on log value (lower is better)")
    ax[1].barh(metrics["model"], metrics["MAE (EUR)"] / 1e6, color="#4C72B0")
    ax[1].set(title="Test MAE (EUR millions)")
    ax[1].set_yticklabels([])
    save_fig(fig, "model_comparison.png", quick)


def predicted_vs_actual(preds, quick):
    fig, ax = plt.subplots(figsize=(5, 5))
    a, p = np.log10(preds["market_value_in_eur"]), np.log10(preds[BEST])
    ax.scatter(a, p, s=3, alpha=0.25, color="#4C72B0")
    lims = [min(a.min(), p.min()), max(a.max(), p.max())]
    ax.plot(lims, lims, color="black", lw=1)
    ax.set(title="XGBoost on the test season", xlabel="actual value (log10 EUR)",
           ylabel="predicted value (log10 EUR)")
    save_fig(fig, "predicted_vs_actual.png", quick)


VALUE_BANDS = [0, 1e6, 5e6, 20e6, 50e6, np.inf]
VALUE_LABELS = ["< EUR 1M", "EUR 1-5M", "EUR 5-20M", "EUR 20-50M", "> EUR 50M"]


def error_table(d, by):
    """Per-group error of the best model. median_pred_to_actual > 1 means it over-predicts."""
    return d.groupby(by, observed=True).agg(
        players=("player_id", "count"),
        median_abs_pct_error=("abs_pct_error", "median"),
        median_pred_to_actual=("ratio", "median"),
        mean_abs_log_error=("abs_log_error", "mean"),
    ).round(3)


def error_by_group(preds, quick):
    d = preds.assign(
        ratio=preds[BEST] / preds["market_value_in_eur"],
        abs_log_error=np.abs(np.log(preds[BEST]) - np.log(preds["market_value_in_eur"])),
        league_name=preds["league"].map(BIG5_NAMES).fillna(preds["league"]),
        value_band=pd.cut(preds["market_value_in_eur"], VALUE_BANDS, labels=VALUE_LABELS, right=False),
    )
    d["abs_pct_error"] = (d["ratio"] - 1).abs() * 100
    by_pos = error_table(d, "position")
    by_league = error_table(d, "league_name").sort_values("median_abs_pct_error")
    by_value = error_table(d, "value_band")
    by_pos.to_csv(out_dir(quick) / "error_by_position.csv")
    by_league.to_csv(out_dir(quick) / "error_by_league.csv")
    by_value.to_csv(out_dir(quick) / "error_by_value_band.csv")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].barh(by_league.index, by_league["median_abs_pct_error"], color="#4C72B0")
    ax[0].set(title="Typical error by league", xlabel="median absolute % error")
    ax[0].invert_yaxis()
    colors = ["#C44E52" if r < 1 else "#55A868" for r in by_value["median_pred_to_actual"]]
    ax[1].bar(by_value.index.astype(str), (by_value["median_pred_to_actual"] - 1) * 100, color=colors)
    ax[1].axhline(0, color="black", lw=1)
    ax[1].set(title="Bias by actual value (+ over-predicts, - under-predicts)",
              ylabel="median % difference, predicted vs actual")
    ax[1].tick_params(axis="x", rotation=20)
    save_fig(fig, "error_by_league_and_value.png", quick)
    print("  Error by value band:")
    print(by_value.to_string())


def shap_analysis(test, quick):
    pipe = pd.read_pickle(out_dir(quick) / "xgb_pipeline.pkl")
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    sample = test.sample(min(len(test), 500 if quick else 2000), random_state=SEED)
    X = pd.DataFrame(prep.transform(sample[NUMERIC + CATEGORICAL]),
                     columns=[c.split("__", 1)[1] for c in prep.get_feature_names_out()])
    values = shap.TreeExplainer(model).shap_values(X)

    imp = pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)
    imp.round(4).to_csv(out_dir(quick) / "shap_importance.csv", header=["mean_abs_shap"])

    shap.summary_plot(values, X, max_display=15, show=False, rng=np.random.default_rng(SEED))
    fig = plt.gcf()
    fig.set_size_inches(8, 6)
    save_fig(fig, "shap_summary.png", quick)


def bargain_lists(preds, quick):
    d = preds[(preds["minutes_played_12m"] >= MIN_MINUTES_FOR_LISTS)
              & (preds["market_value_in_eur"] >= 1_000_000)].copy()
    d["predicted_value_eur"] = d[BEST].round(-3)
    d["ratio_pred_to_actual"] = (d[BEST] / d["market_value_in_eur"]).round(2)
    d["age"] = d["age"].round(1)
    d.nlargest(10, "ratio_pred_to_actual")[LIST_COLS].to_csv(out_dir(quick) / "top10_undervalued.csv", index=False)
    d.nsmallest(10, "ratio_pred_to_actual")[LIST_COLS].to_csv(out_dir(quick) / "top10_overvalued.csv", index=False)

    # the same lists inside each big-5 league (one file each, with a league column)
    for kind, pick in (("undervalued", "nlargest"), ("overvalued", "nsmallest")):
        per_league = []
        for code, league_name in BIG5_NAMES.items():
            g = getattr(d[d["league"] == code], pick)(10, "ratio_pred_to_actual")[LIST_COLS]
            per_league.append(g.assign(league=league_name, rank=range(1, len(g) + 1)))
        (pd.concat(per_league)[["league", "rank"] + [c for c in LIST_COLS if c != "league"]]
         .to_csv(out_dir(quick) / f"top10_{kind}_by_league.csv", index=False))

    print("  Top 5 undervalued (model value / market value):")
    print(d.nlargest(5, "ratio_pred_to_actual")[["name", "market_value_in_eur", "predicted_value_eur",
                                                 "ratio_pred_to_actual"]].to_string(index=False))


def main(quick=False):
    metrics = pd.read_csv(out_dir(quick) / "metrics.csv")
    preds = pd.read_csv(out_dir(quick) / "test_predictions.csv.gz")
    _, _, test = split(load_table(quick))

    model_comparison(metrics, quick)
    predicted_vs_actual(preds, quick)
    error_by_group(preds, quick)
    shap_analysis(test, quick)
    bargain_lists(preds, quick)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
