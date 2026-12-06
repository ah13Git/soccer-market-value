# What's a Soccer Player Really Worth?
Predicting Transfermarkt market value with machine learning. This is Project 2 for the Data Mining and Machine Learning course.

**Team:** Yeison Nunez, Ayman Hasan

## Problem
A player's price is a judgment call. Clubs often overpay, and bargains are hard to spot. We train a model that predicts a player's market value from age, position, league and recent match performance. Then we compare that "fair" value with the real market value to find players who look **undervalued** or **overvalued**.

## Dataset
| | |
|---|---|
| Source | [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) (also on [Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores)), built from [Transfermarkt](https://www.transfermarkt.com) |
| Version | Official frozen snapshot with data up to 6 July 2026. `data/checksums.txt` pins the exact files |
| Tables used | `players`, `player_valuations`, `appearances`, `competitions` |
| Size | 50,000+ players, 1.89M+ appearances, plus historical market valuations. See `results/eda_summary.csv` for the modeling table |
| License | CC0 1.0 (public domain) |

`run_all.py` downloads the data automatically from the project's public file host. **No account or API key is needed**, so the repository holds no secrets. We don't commit the raw files because they are large.

## Approach
1. **Modeling table.** We build one row per player per season (July to June). The target is the player's last market valuation of that season, as `log(EUR)`.
2. **Features without leakage.** Every performance feature uses only appearances *before* the valuation date:
   - the last 12 months: apps, minutes, goals, assists, cards, minutes in European competitions, and per-90 rates
   - the 12 months before that, and the change in minutes between the two periods
   - career totals
   - profile: age, position, sub-position, foot, height, citizenship, and league
   - **League comes from the player's own matches**: the domestic league where he played the most minutes in the previous 12 months. We don't use the dataset's league column, because when a valuation has no earlier transfer on record, it falls back to the player's *current* club. In our first run, that put thousands of academy-age valuations with zero minutes into "big-5" seasons from 2019 to 2022, and the median baseline scored R² −1.0 on the test season.
   - Player-seasons with no appearances in the previous 12 months are left out, since there's no performance data to judge them on.
3. **Time-based split.** We train on seasons 2014/15 to 2023/24, tune hyperparameters on **2024/25**, and test on **2025/26**, the newest season.
4. **Models.** We compare a median baseline, linear regression (Ridge), a random forest and XGBoost. Each is tuned on the validation season, refit on train plus validation, and scored once on the test season.
5. **Analysis.** We use SHAP feature importance, look at error by position, league and price range, and list the top 10 undervalued and overvalued players. Those lists include only players in the test season with at least 900 minutes and at least €1M market value, ranked by the ratio of predicted value to actual value.

6. **Feature comparison.** We retrain XGBoost on profile features only (age, height, position, foot, citizenship, league), on match stats only, and on both. This measures how much the stats add.

All random seeds are fixed (`SEED = 42` in `src/config.py`), and all paths are relative.

## Results (test season 2025/26)
Test set: 8,968 player-seasons across 14 domestic leagues, plus an "Other" group for players who only played cup or European games. Models were trained on 70,523 player-seasons from 2014/15 to 2023/24 and tuned on 2024/25.

| Model | RMSE (log) | R² (log) | MAE (EUR) | Median abs. error (EUR) |
|---|---|---|---|---|
| Median baseline | 1.652 | −0.04 | 4,688,869 | 825,000 |
| Linear regression (Ridge) | 0.998 | 0.62 | 3,301,953 | 562,747 |
| Random forest | 0.851 | 0.72 | 2,435,108 | 466,748 |
| **XGBoost** | **0.803** | **0.75** | **2,190,322** | 473,800 |

Quick mode (big-5 leagues, 2019 onward; test set 2,710 player-seasons): XGBoost R² 0.83, RMSE (log) 0.596. Full numbers are in `results/quick/metrics.csv`.

### Key findings
- **XGBoost wins.** It explains 75% of the variation in log value and cuts the average euro error by more than half compared with the baseline.
- **Stats and profile work together.** Profile alone gives R² 0.46 and stats alone 0.43, but both together give 0.75 (`results/ablation.csv`).
- **Playing time matters more than goals.** League, age, appearances and minutes in European competitions drive predictions the most (`results/shap_importance.csv`).
- **The market prices the future; the model prices the past.** "Undervalued" players are mostly around 30, and "overvalued" players are mostly 19–24. The model also under-predicts the 2025/26 season overall, which is consistent with a rising market. See `report/report.md`.

The undervalued and overvalued lists are in `results/top10_undervalued.csv` and `results/top10_overvalued.csv` (all leagues). Separate top 10s for each big-5 league (Premier League, LaLiga, Serie A, Bundesliga, Ligue 1) are in `results/top10_undervalued_by_league.csv` and `results/top10_overvalued_by_league.csv`. The figures are in `results/figures/`.

## How to reproduce (from a fresh clone)
```bash
git clone <this-repo-url>
cd soccer-market-value
python -m venv .venv               # Python 3.14 (see requirements.txt)
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py --quick          # reduced run, a few minutes -> results/quick/
python run_all.py                  # full run -> results/
```
`run_all.py` is the single entry point. It runs these six steps in order. Each step is also a script you can run by itself from the repo root (for example, `python src/train.py --quick`).

| Step | Script | Output |
|---|---|---|
| 1. Download data | `src/download_data.py` | `data/raw/*.csv.gz`, verified against `data/checksums.txt` |
| 2. Build features | `src/build_features.py` | `data/processed/model_table.csv.gz` |
| 3. Data understanding | `src/eda.py` | `eda_summary.csv`, `eda_correlations.csv`, `figures/eda_*.png` |
| 4. Train and compare models | `src/train.py` | `metrics.csv`, `best_params.json`, `test_predictions.csv.gz`, `xgb_model.json` |
| 5. Analyse results | `src/evaluate.py` | `figures/*.png`, `shap_importance.csv`, `error_by_position.csv`, `error_by_league.csv`, `error_by_value_band.csv`, `top10_*.csv` (overall and by big-5 league) |
| 6. Feature comparison | `src/ablation.py` | `ablation.csv`, `figures/ablation.png` |

**Quick mode** (`--quick`) uses the big-5 leagues, seasons from 2019 on, and smaller hyperparameter grids. It writes to `results/quick/` and never overwrites the full results.

**Runtime** (Windows laptop, Python 3.14.3): about 5 minutes for the full run and under 1 minute for quick mode, not counting the download of about 57 MB.

`tests/make_fake_data.py` generates small fake tables with the real column names. You can use them to check that the code runs without downloading anything. Never report numbers from fake data.

## Repository layout
```
run_all.py          single entry point
src/                pipeline code (config, download, features, EDA, training, evaluation)
tests/              fake-data generator for a smoke test
data/checksums.txt  SHA-256 of the raw files we used
results/            saved metrics, predictions, figures, small model file (full and quick)
report/             written report (4 pages max)
slides/             final presentation
ai_log/             prompts given to the AI coding agent and what we kept or fixed
```
