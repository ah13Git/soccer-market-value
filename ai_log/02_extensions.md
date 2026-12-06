# Session 2: Extensions after the first full run (2026-12-06)
**Agent:** Claude (Opus 5.5)  **Driver:** Ayman Hasan

## Prompts
1. "Does this look right?" (pasted the full-run output)
2. "Do you think we can have an exclusive top 10 under/overvalued for each top 5 leagues only? I think that'd be cool to isolate it."
3. "So how can I format this project? What more could I add?"
4. "Do 1 and 2." This picked two of the agent's suggestions: (1) a feature comparison and (2) error by league and by price range.

## What the agent produced
- **Sanity check of the full run.** The baseline R² was about 0, the models ranked as expected, the runtime was about 5 minutes, and XGBoost was only slightly worse on the test season than on validation. The agent pointed out that most "undervalued" players are around 30, likely because the model doesn't know age-related contract effects.
- **Per-league bargain lists** (`evaluate.py`): `top10_undervalued_by_league.csv` and `top10_overvalued_by_league.csv` for the big-5 leagues.
- **Error breakdown** (`evaluate.py`): `error_by_league.csv` and `error_by_value_band.csv`, plus the figure `error_by_league_and_value.png`. These show the median % error and whether the model over- or under-predicts in each group.
- **Feature comparison** (new `src/ablation.py`, step 6 of `run_all.py`): XGBoost retrained on profile-only, stats-only, and profile + stats features, with the hyperparameters chosen in `train.py`. Writes `ablation.csv` and `figures/ablation.png`.
- **Check:** the "profile + stats" model reproduces the main XGBoost score exactly, which confirms the comparison is consistent with `metrics.csv`. The agent tested everything on fake data before we ran it on the real data.

## What we kept / fixed by hand
TODO
