# What's a Soccer Player Really Worth? Project report
Yeison Nunez, Ayman Hasan. Data Mining and Machine Learning, Project 2.

## 1. Problem and data
Clubs spend millions on transfers, and a player's price is largely a judgment call. We asked two questions. **Can a player's profile and recent match performance predict his Transfermarkt market value? And if so, which players look under- or overpriced compared with the model?**

We used the open transfermarkt-datasets snapshot (CC0, data up to 6 July 2026). It has four tables: players, market valuations, match appearances and competitions. We built one row per player per season (July to June). The target is the player's last valuation in that season. After cleaning, the table has **86,331 player-seasons covering 25,104 players**, from 2014/15 to 2025/26, across 14 domestic leagues.

**What the data shows.**
- Market value is extremely skewed. The median is €1M, the mean is €4.4M and the maximum is €200M, so we model log(value).
- Values are rounded to steps like €500k and €1M, which gives the log histogram its spiky shape.
- Value rises until about age 25–28 and then falls, for every position. Goalkeepers are valued lowest at every age.
- League matters enormously. The median Premier League player is worth about €9M, compared with €2.5–3.5M in the other big-5 leagues and under €1M elsewhere.

## 2. Method
**Features (26 inputs).**
- **Profile:** age, height, position, sub-position, preferred foot, citizenship and league.
- **Stats from the 12 months before the valuation date:** appearances, minutes, goals, assists, cards, minutes in European competitions, and per-90 rates.
- **Stats from the 12 months before that,** plus the change in minutes between the two periods.
- **Career totals.**

Every stat uses only matches played *before* the valuation date, so the model never sees the future.

**A data problem we found and fixed.** In our first run, the median baseline scored R² = −1.0 on the test season, which is impossible for a sensible split. A per-season check showed that 2019–2022 had twice as many "big-5" rows as later seasons, and about 60% of them had zero minutes. We traced this to the dataset's own code. When a valuation has no earlier transfer on record, the league column falls back to the player's *current* club. So academy-age valuations of today's big-5 players were labelled as Premier League or LaLiga. We now derive the league from the player's own appearances (the domestic league where he played the most minutes in the previous 12 months), and we drop player-seasons with no appearances. After the fix, the baseline scores R² ≈ 0, as it should.

**Split and models.** We use a time-based split: train on 2014/15 to 2023/24 (70,523 rows), tune on 2024/25 (6,840), and test once on 2025/26 (8,968). This mimics valuing players in a season the model has never seen. We compared four models:
- a median baseline
- Ridge regression
- a random forest
- XGBoost

Each model's hyperparameters were chosen on the validation season, then the model was refit on training plus validation. All seeds are fixed, and the full pipeline runs in about 5 minutes with `python run_all.py`.

## 3. Results
| Model (test season 2025/26) | RMSE (log) | R² (log) | MAE (€) | Median abs. error (€) |
|---|---|---|---|---|
| Median baseline | 1.652 | −0.04 | 4.69M | 825k |
| Ridge regression | 0.998 | 0.62 | 3.30M | 563k |
| Random forest | 0.851 | 0.72 | 2.44M | 467k |
| **XGBoost** | **0.803** | **0.75** | **2.19M** | 474k |

XGBoost is the best model. It explains 75% of the variation in log value and cuts the average euro error by more than half compared with the baseline. The random forest is about as good on a *typical* player (median error €467k vs €474k), but XGBoost makes fewer large mistakes. Restricted to the big-5 leagues (our quick configuration), XGBoost reaches R² = 0.83.

**What drives value.** Here is what the SHAP analysis of the XGBoost model shows:

![SHAP summary](../results/figures/shap_summary.png)

- **Context matters first.** Playing in a big-5 league adds the most, and age has the second-largest effect: older players are strongly penalised.
- **After that comes playing time,** both recent and over a career: appearances, minutes, and minutes in European competitions.
- **Goals and assists matter less than playing time.** Being trusted to play is a stronger price signal than scoring.

**Stats vs profile.** We retrained XGBoost on each group of features alone:

| Feature set | R², all leagues | R², big-5 only |
|---|---|---|
| Profile only | 0.46 | 0.39 |
| Stats only | 0.43 | 0.56 |
| Profile + stats | **0.75** | **0.83** |

Neither group is enough alone, but together they explain far more than either one. Stats only mean something in context: 3,000 minutes in Denmark is worth much less than 3,000 minutes in England. Within the big-5 leagues, where context varies less, stats alone already beat profile alone.

**Where the model struggles.**

![Error by league and value](../results/figures/error_by_league_and_value.png)

- **By league:** the typical error is 33–46% in most leagues, but it rises above 50% in Denmark and Scotland. For the "Other" group (players with no recent minutes in one of the 14 leagues), it reaches 62%.
- **By price:** the model *over*-predicts players worth under €1M by about 22%. It *under*-predicts every higher price range, by 29–44%.

  Part of this is the usual pull toward the average. But the under-prediction also covers the middle price ranges, and the model did better on the 2024/25 validation season than on 2025/26 (RMSE 0.75 vs 0.80). That suggests the market moved up in the newest season: the same stats were worth more than in the past. Training only on older seasons can't fully capture that rise.

**Bargains and overpriced players.** We flagged players whose predicted value differs most from their market value. We included only players with at least 900 minutes and at least €1M market value, and we also produced a top 10 for each big-5 league.

- **"Undervalued" players are mostly 29 to 37 years old,** and regular starters. Examples: Pašalić (31, Serie A, €6M vs €25.6M predicted), Berenguer (31, LaLiga), Bensebaini (31, Bundesliga) and Aubameyang (37, Ligue 1).
- **"Overvalued" players are mostly 19 to 24.** Examples: Jacquet (20, Ligue 1, €55M vs €4.9M predicted), Mainoo and Wharton (both €70M vs about €22M predicted, Premier League) and Ouédraogo (20, Bundesliga).

The pattern is consistent: **the market prices future potential and resale value, but the model prices past output.** A young player's price includes years of expected improvement. A 31-year-old's price is discounted for decline and a short contract, and our model can't see contract length.

Some cases expose missing features rather than mispricing. Several Scottish Premiership players appear as "overvalued", probably because a few clubs there pay far above the league average, and the model knows the league but not the club. And goalkeepers like Montipò top the undervalued list because goals and assists say little about keepers.

## 4. What worked and what did not
**What worked:**
- leakage-free features built with a fast cumulative-sum approach
- the time-based split
- tree models over linear ones
- checking the baseline, which is how we found the league bug

**What did not work, or limits our results:**
- No contract length, injury history, club strength or "hype" signals such as youth national-team caps. The bargain lists are therefore better read as "who the stats disagree with" than as buy recommendations.
- Goalkeepers and defenders are described poorly by goals and assists.
- A single test season can be affected by market-wide price changes.

**Next steps:**
- a historical club-strength feature, such as the club's league position or squad value at the time
- clean sheets for goalkeepers
- separate models by position
- adding the player's previous market value, to measure how much of the price is "market memory"

## 5. Working with an AI coding agent
We used Claude as a coding agent throughout (see `ai_log/`). It produced the full pipeline quickly:
- data download
- feature building
- the four models
- SHAP analysis
- a quick mode for grading
- the README and report scaffolding

It also tested everything on fake data with the real column names, because it couldn't download the data itself.

The most valuable lesson was that **code that runs is not code that is right.** The first real run finished without errors and gave good-looking scores. The league bug only surfaced because the baseline result was suspicious and we checked the data season by season. The fix came from reading the dataset's own source code, not from the error messages.

We also hit environment problems the agent couldn't foresee:
- The file host rejected Python's default downloader (HTTP 403).
- Windows refused to overwrite a results file that was open in Excel.

Each took a short back-and-forth to diagnose. We found the agent most useful when we gave it the exact output and asked focused questions, and least reliable when assumptions about the data went unchecked.

*TODO (Yeison and Ayman): add one or two sentences in your own words on what you would do differently next time.*
