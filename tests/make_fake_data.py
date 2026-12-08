"""Generate small FAKE tables with the same columns as the real dataset.

Used only to smoke-test the pipeline without downloading anything:

    python tests/make_fake_data.py /tmp/fake_raw
    RAW_DIR=/tmp/fake_raw python run_all.py --skip-download --quick

Numbers produced from fake data are meaningless; never report them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

N = 3000
leagues = ["GB1", "ES1", "IT1", "L1", "FR1", "NL1", "PO1", "TR1", "BRA1", "MLS1"]
strength = dict(zip(leagues, [3, 2.5, 2.2, 2.2, 2, 1.2, 1.2, 1, 0.8, 0.5]))
positions = {"Attack": ["Centre-Forward", "Left Winger"], "Midfield": ["Central Midfield", "Attacking Midfield"],
             "Defender": ["Centre-Back", "Right-Back"], "Goalkeeper": ["Goalkeeper"]}
pos = rng.choice(list(positions), N, p=[0.25, 0.35, 0.3, 0.1])
players = pd.DataFrame({
    "player_id": np.arange(1, N + 1),
    "name": [f"Player {i}" for i in range(1, N + 1)],
    "date_of_birth": pd.to_datetime("1985-01-01") + pd.to_timedelta(rng.integers(0, 6500, N), "D"),
    "position": pos,
    "sub_position": [rng.choice(positions[p]) for p in pos],
    "foot": rng.choice(["right", "left", "both", None], N, p=[0.65, 0.25, 0.05, 0.05]),
    "height_in_cm": rng.normal(182, 6, N).round(),
    "country_of_citizenship": rng.choice(["Spain", "France", "Brazil", "England", "Germany", "Italy", "Argentina"], N),
})
league = rng.choice(leagues, N)
talent = rng.normal(0, 1, N)

apps, vals, aid = [], [], 0
competitions = leagues + ["CL", "EL"]
for i in range(N):
    for g, date in enumerate(pd.date_range("2012-08-01", "2026-06-30", freq="10D")):
        age = (date - players.date_of_birth[i]).days / 365.25
        if age < 17 or age > 37 or rng.random() > 0.55 + 0.1 * talent[i]:
            continue
        aid += 1
        mins = int(rng.integers(10, 91))
        comp = league[i] if rng.random() > 0.1 else rng.choice(["CL", "EL"])
        attack = {"Attack": 0.45, "Midfield": 0.2, "Defender": 0.05, "Goalkeeper": 0}[pos[i]]
        apps.append((f"{aid}_{i}", aid, i + 1, 100, 100, date, f"Player {i + 1}", comp,
                     int(rng.random() < 0.12), int(rng.random() < 0.01),
                     rng.poisson(attack * mins / 90 * np.exp(0.3 * talent[i])), rng.poisson(0.1 * mins / 90), mins))
    for date in pd.date_range("2012-12-15", "2026-06-15", freq="6MS"):
        age = (date - players.date_of_birth[i]).days / 365.25
        if 17 <= age <= 37:
            logv = 13 + strength[league[i]] + talent[i] - 0.03 * (age - 26) ** 2 + rng.normal(0, 0.4)
            vals.append((i + 1, date, round(np.exp(logv), -4), "Club", 100, league[i]))

pd.DataFrame(apps, columns=["appearance_id", "game_id", "player_id", "player_club_id", "player_current_club_id",
                            "date", "player_name", "competition_id", "yellow_cards", "red_cards", "goals",
                            "assists", "minutes_played"]).to_csv(out / "appearances.csv.gz", index=False)
pd.DataFrame(vals, columns=["player_id", "date", "market_value_in_eur", "current_club_name", "current_club_id",
                            "player_club_domestic_competition_id"]).to_csv(out / "player_valuations.csv.gz", index=False)
players.to_csv(out / "players.csv.gz", index=False)
pd.DataFrame({"competition_id": competitions,
              "type": ["domestic_league"] * len(leagues) + ["international_cup"] * 2}
             ).to_csv(out / "competitions.csv.gz", index=False)
print(f"fake data written to {out}")
