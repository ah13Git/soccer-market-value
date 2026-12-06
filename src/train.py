"""Train and compare models on log(market value).

1. Tune each model on the validation season (VAL_SEASON).
2. Refit the chosen setting on train + validation.
3. Score once on the held-out newest season (TEST_SEASON).

Writes results/metrics.csv, results/best_params.json,
results/test_predictions.csv.gz and results/xgb_model.json.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from common import CATEGORICAL, NUMERIC, TARGET, load_table, out_dir, split
from config import SEED

FEATURES = NUMERIC + CATEGORICAL


def preprocessor(scale, numeric=NUMERIC, categorical=CATEGORICAL):
    num = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num.append(("scale", StandardScaler()))
    parts = [("num", Pipeline(num), numeric)]
    if categorical:
        cat = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False),
        )
        parts.append(("cat", cat, categorical))
    return ColumnTransformer(parts)


def xgb_model(params, quick):
    return XGBRegressor(
        n_estimators=300 if quick else 600, max_depth=params["max_depth"], learning_rate=params["learning_rate"],
        subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=SEED, n_jobs=4)


def candidates(quick):
    """(model name, list of (params, pipeline-builder)) to try on the validation season."""
    n_trees = 100 if quick else 200
    xgb_grid = ([{"max_depth": 6, "learning_rate": 0.1}] if quick else
                [{"max_depth": d, "learning_rate": lr} for d in (4, 6, 8) for lr in (0.05, 0.1)])
    return {
        "Median baseline": [({}, lambda p: DummyRegressor(strategy="median"))],
        "Linear regression (Ridge)": [
            ({"alpha": a}, lambda p: Pipeline([("prep", preprocessor(True)), ("model", Ridge(alpha=p["alpha"]))]))
            for a in (0.1, 1.0, 10.0, 100.0)],
        "Random forest": [
            ({"min_samples_leaf": m}, lambda p: Pipeline([("prep", preprocessor(False)), ("model", RandomForestRegressor(
                n_estimators=n_trees, min_samples_leaf=p["min_samples_leaf"], max_features=0.5,
                n_jobs=-1, random_state=SEED))]))
            for m in ((5,) if quick else (5, 10))],
        "XGBoost": [
            (g, lambda p: Pipeline([("prep", preprocessor(False)), ("model", xgb_model(p, quick))]))
            for g in xgb_grid],
    }


def metrics(y_log, pred_log):
    y_eur, p_eur = np.exp(y_log), np.exp(pred_log)
    return {
        "RMSE (log)": mean_squared_error(y_log, pred_log) ** 0.5,
        "R2 (log)": r2_score(y_log, pred_log),
        "MAE (EUR)": mean_absolute_error(y_eur, p_eur),
        "Median abs error (EUR)": float(np.median(np.abs(y_eur - p_eur))),
    }


def main(quick=False):
    np.random.seed(SEED)
    df = load_table(quick)
    train, val, test = split(df)
    trainval = pd.concat([train, val])
    print(f"  train {len(train):,} | val {len(val):,} | test {len(test):,} rows")

    rows, best_params, preds = [], {}, test[["player_id", "name", "season", "position", "league",
                                             "age", "minutes_played_12m", "market_value_in_eur"]].copy()
    for name, options in candidates(quick).items():
        scored = []
        for params, build in options:
            model = build(params).fit(train[FEATURES], train[TARGET])
            rmse = mean_squared_error(val[TARGET], model.predict(val[FEATURES])) ** 0.5
            scored.append((rmse, params, build))
        rmse_val, params, build = min(scored, key=lambda t: t[0])
        best_params[name] = params

        final = build(params).fit(trainval[FEATURES], trainval[TARGET])
        pred = final.predict(test[FEATURES])
        preds[f"pred_{name}"] = np.exp(pred)
        rows.append({"model": name, "val RMSE (log)": rmse_val, **metrics(test[TARGET].to_numpy(), pred)})
        print(f"  {name:28s} test RMSE(log) {rows[-1]['RMSE (log)']:.3f}  R2 {rows[-1]['R2 (log)']:.3f}")
        if name == "XGBoost":
            final.named_steps["model"].save_model(out_dir(quick) / "xgb_model.json")
            pd.to_pickle(final, out_dir(quick) / "xgb_pipeline.pkl")

    out = pd.DataFrame(rows).round(4)
    out["MAE (EUR)"] = out["MAE (EUR)"].round(0)
    out["Median abs error (EUR)"] = out["Median abs error (EUR)"].round(0)
    out.to_csv(out_dir(quick) / "metrics.csv", index=False)
    (out_dir(quick) / "best_params.json").write_text(json.dumps(best_params, indent=2))
    preds.to_csv(out_dir(quick) / "test_predictions.csv.gz", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
