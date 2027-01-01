# NFL Forecast

[![Tests](https://github.com/BrandonTamir/nfl-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/BrandonTamir/nfl-forecast/actions/workflows/tests.yml)
[![Live forecasts](https://github.com/BrandonTamir/nfl-forecast/actions/workflows/forecast.yml/badge.svg)](https://github.com/BrandonTamir/nfl-forecast/actions/workflows/forecast.yml)

**[See the live results page](https://brandontamir.github.io/nfl-forecast/)** · [How it works](docs/HOW_IT_WORKS.md) · [Changelog](CHANGELOG.md) · [All versions](versions)

Predicts every NFL game from public play-by-play data, then **logs each forecast before kickoff and grades it in public**.

The hard part of a project like this isn't getting a good-looking number. It's knowing whether to believe it. So the work here went into three things: a backtest that can't see the future, tests that check it can't, and a live record that updates itself every morning of the season.

## Results

Every season below was predicted by a model that had only seen earlier seasons (1,932 games, 2020 through December 27, 2026).

| | Winners picked | Brier score | Average miss on the margin |
|---|---|---|---|
| Always pick the home team | 53.6% | | |
| Simple ratings, this season only | 60.8% | 0.2293 | 10.28 points |
| Public QB-adjusted Elo | 64.2% | 0.2210 | 10.08 points |
| **This model** | **66.1%** | **0.2141** | **9.87 points** |
| Sportsbook closing line | 66.8% | 0.2093 | 9.71 points |

**It does not beat the sportsbook.** The closing line is closer by 0.17 points a game (95% interval: 0.08 to 0.26). It is the toughest public benchmark there is, and getting within a fifth of a point of it is the result. This season the two are tied at 162 of 237, but the larger sample says that is partly luck.

<p>
<img src="docs/accuracy.svg" width="49%" alt="Share of winners picked by five methods">
<img src="docs/reliability.svg" width="49%" alt="The model's stated chances against how often the home team won">
</p>

*Brier score is the mean squared error of the win probability: 0 is perfect, 0.25 is a coin flip.*

## Live record

<!-- live-record:start -->
| Since 2026-12-28 | Record | Brier score | Margin error |
|---|---|---|---|
| This model | 2-0 | 0.0616 | 2.36 |
| Closing line | 2-0 | 0.0469 | 1.75 |

Updated 2027-01-01.
<!-- live-record:end -->

Each morning a GitHub Actions job forecasts the coming games and adds any that start within 30 hours to [`forecasts/log.csv`](forecasts/log.csv). Rows are only ever added, and the last one before kickoff is the one that counts. The graded games are in [`forecasts/graded.csv`](forecasts/graded.csv).

## From first draft to now

| Version | What improved | Winners picked |
|---|---|---|
| Draft 1, October 15 | First play-by-play simulator | 62.8% |
| Draft 2, October 19 | Questionable players, quarterback scrambles | 62.4% |
| Draft 3, October 20 | Good and bad days, clock management, overtime | 62.4% |
| Draft 4, October 20 | Third downs and possession | 62.8% |
| **2.2, December 27** | **Ratings learned from past seasons, walk-forward testing** | **67.4%** |
| 2.3, December 28 | Live record, automated tests, readable code | same forecasts |

All versions ran on the same 524 games from 2025 and 2026. Three rounds of making the simulator more realistic didn't improve its picks. Better ratings of the teams going in did. The [changelog](CHANGELOG.md) has the full story.

## How it works

1. **Condense.** Twelve seasons of play-by-play become one row per team per game: expected points added (EPA) per play, success rate, special teams and so on. Plays after the game is decided count about a third.
2. **Rate.** Ridge regression solves for every team's offense and defense at once, so each performance is judged against the opponent it came against. Recent games count more.
3. **Adjust.** Quarterbacks are rated separately, so a backup starting changes the forecast right away. Injured regulars, rest, wind and cold are added too.
4. **Predict.** A second ridge regression turns about 20 of those numbers into a margin and a total.
5. **Convert.** NFL margins pile up on 3 and 7, so a bell curve gives poor odds. The margin and total become a probability for every possible final score, weighted by how often each one really happens.

There are also player projections (gradient boosting) and a play-by-play simulator tuned to match them, which shows how results move together, such as a quarterback and his receiver. Those two are not part of the live record yet.

[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) goes through the math and the reasoning.

## Keeping it honest

- **The future is off limits, and a test enforces it.** [`tests/test_no_leakage.py`](tests/test_no_leakage.py) replaces every later result, stat and betting line with nonsense and checks that no forecast moves.
- **A better number was thrown out.** Judging injuries by who actually played scored higher in testing, because it had seen the game. The model uses only the injury report and roster.
- **The baselines are strong.** Beating a coin flip means little. Every result is shown next to public Elo and the closing line.

## Limits

- The backtest flatters the model a little. It uses the quarterback who really started and the weather that was recorded, and settings such as how fast old games fade were chosen with some of the same seasons in view. The live record has none of those advantages.
- Betting lines from *past* weeks are an input. This week's line is not.
- Totals are its weakest part: off by 10.45 points a game, against 10.32 for the line.
- Injuries count by how much a player usually plays, not by how good he is.

## Run it

Needs Python 3.11 or newer. The first run downloads about 300 MB.

```
git clone https://github.com/BrandonTamir/nfl-forecast.git
cd nfl-forecast
pip install -e ".[dev,charts]"

python -m nfl_forecast forecast            # next week's games
python -m nfl_forecast backtest            # rebuild the table and charts above
python -m nfl_forecast players             # player projections
python -m nfl_forecast simulate NYG DET    # play one game out 20,000 times
pytest                                     # no download needed
```

Late news the data doesn't have yet, such as a surprise starter, goes in `overrides.json` under the season and week, for example `"2026-17"`.

## Layout

| Path | What it does |
|---|---|
| `nfl_forecast/data.py` | Downloads and condenses play-by-play |
| `nfl_forecast/ratings.py` | Team and quarterback ratings |
| `nfl_forecast/context.py` | Injuries and weather |
| `nfl_forecast/model.py`, `scores.py` | Margin and total, then win probability |
| `nfl_forecast/forecast.py`, `live.py` | Weekly forecasts, the log and the grading |
| `nfl_forecast/backtest.py` | The walk-forward test and the baselines |
| `nfl_forecast/players.py`, `simulator/` | Player projections and the simulator |
| `versions/` | Every earlier version, exactly as it was |
| `scripts/compare_versions.py` | Runs every old version on the same games |

## What's next

- Put player projections on the live record too.
- Rate injured players by how good they are, not only by how much they play.
- Work on totals, the weakest part.

## Credits

Data from [nflverse](https://github.com/nflverse) and Elo ratings from [nfeloqb](https://github.com/greerreNFL/nfeloqb). Built with Claude as a coding partner. This is a student project, not betting advice. [MIT License](LICENSE).
