"""Feature comparison: how much do match stats explain on their own?

Retrains XGBoost (with the hyperparameters chosen in train.py) on three feature sets:
  - profile only: age, height, position, sub-position, foot, citizenship, league
  - stats only:   the match-performance features (last 12 months, previous 12 months, career)
  - profile + stats: every feature (the main model; should match metrics.csv)

Writes results/ablation.csv and results/figures/ablation.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.pipeline import Pipeline

from common import CATEGORICAL, NUMERIC, PROFILE_NUMERIC, STATS_NUMERIC, TARGET, load_table, out_dir, save_fig, split
from train import metrics, preprocessor, xgb_model

FEATURE_SETS = {
    "Profile only": (PROFILE_NUMERIC, CATEGORICAL),
    "Stats only": (STATS_NUMERIC, []),
    "Profile + stats": (NUMERIC, CATEGORICAL),
}


def main(quick=False):
    df = load_table(quick)
    train, val, test = split(df)
    trainval = pd.concat([train, val])
    params = json.loads((out_dir(quick) / "best_params.json").read_text())["XGBoost"]

    rows = []
    for name, (num, cat) in FEATURE_SETS.items():
        pipe = Pipeline([("prep", preprocessor(False, num, cat)), ("model", xgb_model(params, quick))])
        pipe.fit(trainval[num + cat], trainval[TARGET])
        pred = pipe.predict(test[num + cat])
        rows.append({"feature set": name, "n features": len(num) + len(cat),
                     **metrics(test[TARGET].to_numpy(), pred)})
        print(f"  {name:16s} test RMSE(log) {rows[-1]['RMSE (log)']:.3f}  R2 {rows[-1]['R2 (log)']:.3f}")

    out = pd.DataFrame(rows).round(4)
    out["MAE (EUR)"] = out["MAE (EUR)"].round(0)
    out["Median abs error (EUR)"] = out["Median abs error (EUR)"].round(0)
    out.to_csv(out_dir(quick) / "ablation.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 2.8))
    bars = ax.barh(out["feature set"], out["R2 (log)"], color=["#9DB4D6", "#9DB4D6", "#4C72B0"])
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in out["R2 (log)"]], padding=3)
    ax.set(title="XGBoost R² on the test season, by feature set", xlim=(0, 1))
    ax.invert_yaxis()
    save_fig(fig, "ablation.png", quick)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
