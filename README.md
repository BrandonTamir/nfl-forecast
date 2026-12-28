# NFL model v2.2

    pip install pandas numpy pyarrow scikit-learn scipy lightgbm numba
    python run_week.py

numba is optional. It makes the simulator about 30 times faster.
The first run downloads about 300 MB of free public data. After that it only refreshes this season.
It picks the next unplayed week and writes:

- `out/board.html`: the board, with the combo builder
- `matchups/NYG_at_DET.json` and so on: one file per game for the simulator
- `out/*_games.csv` and `out/*_players.csv`: every number

## Pricing bets (this is your draft 4, upgraded)

    python CLAUDENFLdraft5.py matchups/NYG_at_DET.json --sheet
    python CLAUDENFLdraft5.py matchups/NYG_at_DET.json --combo "DET ML; Gibbs TD; Goff 250+ pass" --payout 4.2
    python CLAUDENFLdraft5.py matchups/NYG_at_DET.json --save preds.json
    python CLAUDENFLdraft5.py --grade preds.json --result result.json
    python CLAUDENFLdraft5.py --summary

Legs, odds, combos, availability, --grade and the ledger work the way they did in draft 4, and your old matchup files still run.
You no longer type in team stats. Add Polymarket legs to the matchup file if you want them priced and graded.
Keep using --save and --grade: that ledger is the only way to find out whether the prop numbers beat the market.

## Before you trust a run
Open `overrides.json` and fix late news for that week. The data files lag behind it.

    {"2026-17": {"qb": {"PIT": "Will Howard"}, "out": ["Player Name"], "in": [],
      "wind": {"CHI": 18}, "lines": {"JAX": [7.5, 46.5, -393, 311]}}}

`lines` is keyed by home team: [home spread, total, home moneyline, away moneyline]. A positive spread means the home team is favored.
`out` works for any position, so add linemen and defenders too once the inactives are posted (about 90 minutes before kickoff). `wind` is in mph, keyed by home team.
In a matchup file, set a questionable player's `p_play` to 1 or 0 once you know. The starting value is how often such players really played from 2021 to 2026.

## How it works
| File | Job |
|---|---|
| build_games.py, ratings.py, extra.py | Team, quarterback and injury ratings from play-by-play |
| players.py, players2.py, yards.py | Player averages, then the chance of clearing any number |
| scores.py | Margin and total to a full grid of final scores |
| matchups.py | Writes the matchup files |
| engine5.py | Draft 4's play-by-play engine, rewritten for speed. With the new options off it gives the same results as draft 4 |
| tune5.py | Adjusts the engine until its averages match the projections |
| CLAUDENFLdraft5.py, combo_data.py | Pricing, combos, grading, and the data behind the combo builder |
| season_test.py, make_calib.py, make_track.py, backtest.py | The tests, in that order |
| run_week.py, make_board.py | The weekly run and the page |

## What the tests say
- 2026 through the Dec 27 afternoon games: 161 of 236 winners. Draft 4 with its stats filled in automatically: 149. Sportsbook: 161.
- 2025 and 2026 together (507 decided games): 339, draft 4 316, sportsbook 338.
- Two-leg combos, 724 games from 2024 to 2026: the simulator said 23.0%, 23.7% hit, and multiplying the legs would have said 20.2%.
- Draft 4's own projections add nothing on top of the sportsbook line, so only its simulator was kept.

## A trap to avoid
Never let the model see who ended up playing. A version that did looked much better in testing, and much of that gain was fake.

## Known limits
- It doesn't beat the closing line. Against the spread it is 104-126 this season. Treat gaps as things to look into, not as bets.
- Over/unders are the weakest part. Don't use the model's total on its own.
- Player and combo chances haven't been tested against real prices, because no free history of those exists.
- Injuries count by how much a player usually plays, not by how good he is.
