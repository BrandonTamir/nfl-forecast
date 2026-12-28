# Changelog

Every version of this project, what improved, and what that was worth. Each one has a tag, so the code can be read exactly as it was: see [Releases](https://github.com/BrandonTamir/nfl-forecast/releases).

## All versions on the same games

| Version | 2026 | What it added | Winners picked | Brier score | Margin error |
|---|---|---|---|---|---|
| Draft 1 | Oct 15 | First play-by-play simulator | 327 of 521 (62.8%) | 0.2256 | 10.07 |
| Draft 2 | Oct 19 | Questionable players, quarterback scrambles | 325 of 521 (62.4%) | 0.2240 | 10.01 |
| Draft 3 | Oct 20 | Good and bad days, clock, overtime, grading | 325 of 521 (62.4%) | 0.2244 | 10.02 |
| Draft 4 | Oct 20 | Third downs and possession | 327 of 521 (62.8%) | 0.2235 | 10.06 |
| **2.2 and 2.3** | Dec 27 and 28 | Ratings learned from past seasons, then tests and a live record | 351 of 521 (67.4%) | 0.2103 | 9.66 |
| *Sportsbook closing line* |  | For comparison | 349 of 521 (67.0%) | 0.2094 | 9.49 |

The October drafts were filled in by hand, one matchup at a time. To compare them fairly, [`scripts/compare_versions.py`](scripts/compare_versions.py) fills in the same inputs for all of them automatically, using only what was known before each week, plus who started at quarterback. "Margin error" is the average miss on the final margin, in points.

**What this shows:** drafts 2 to 4 made the simulated games more realistic, but they didn't make better picks. More detail in the simulation was never the missing piece. The jump came in 2.2, from better ratings of the teams and quarterbacks going in. Without running every version on the same games, that would have been easy to miss.

The sample is every 2025 and 2026 game through December 27, 2026. On these two seasons the current model edges the closing line on winners. On the full seven seasons it does not, and the [README](README.md#results) uses that larger sample.

---

## [2.3.0](https://github.com/BrandonTamir/nfl-forecast/releases/tag/v2.3.0) · December 28, 2026

**From a script to a project that others can check.** The forecasts are the same as in 2.2. What changed is how they are built, tested and published.

Improved
- Every forecast is logged before kickoff and graded afterward, in public. A scheduled job does it each morning of the season.
- 36 automated tests. The main one rewrites every later result, stat and betting line, then checks that no forecast moves. Nine bugs were planted on purpose to make sure the tests catch them.
- The code is a proper package. The dense 2.2 scripts were rewritten to be readable, and all 38 model inputs were checked against the old version on 3,033 games.
- One command rebuilds the whole backtest, now with a confidence interval on the gap to the closing line.
- A new results page, and a write-up of the method in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

Fixed
- Player projections crashed for a week whose rosters weren't posted yet.
- The weekly run failed at the start of a season, before that season's files exist.
- A team with no starting quarterback listed was treated as starting an unknown. It now falls back to whoever played last.
- In the backtest, the model's win chance borrowed this week's posted total. It now uses its own.

Removed
- The tools for pricing bets. They are still in the 2.2 release.

## [2.2](https://github.com/BrandonTamir/nfl-forecast/releases/tag/v2.2) · December 27, 2026

**A new model, tested before it was trusted.** The simulator's own predictions were replaced by ratings learned from twelve seasons of play-by-play.

Improved
- Team ratings adjust for the opponent, count recent games more, and carry over from last season. The drafts used this season's averages, without adjusting for who they came against.
- Quarterbacks are rated separately, so a backup starting moves the forecast.
- A walk-forward backtest: each season is predicted by a model that has only seen earlier ones.
- Win chances come from real score patterns, with extra weight on common margins such as 3 and 7.
- Player projections from gradient boosting, replacing numbers typed in by hand.
- Nothing is typed in any more. One command downloads the data and builds the whole week.
- The simulator is about 30 times faster, and is tuned until its averages match the projections.

Learned
- Judging injuries by who really played made the backtest look much better, because it had seen the game. That version was thrown out.

Versions 2.0 and 2.1 were steps on the way here and weren't saved separately. 2.0 had the ratings and quarterbacks. 2.1 added injured starters, recorded weather and past betting lines corrected for the quarterback. On the 520 decided games of 2025 and 2026 played by the afternoon of December 27, 2.0 picked 344 winners and 2.1 picked 350.

## [Draft 4](https://github.com/BrandonTamir/nfl-forecast/releases/tag/draft-4) · October 20, 2026

**Third downs and possession.**

Improved
- Third-down rates for both teams now shape a drive, so a team that keeps the ball gets its share of the plays.
- Defenders and kickers can be listed as questionable, not only skill players.
- Tied games can be graded as half a win.
- The report shows plays and third-down rate for each team.

## [Draft 3](https://github.com/BrandonTamir/nfl-forecast/releases/tag/draft-3) · October 20, 2026

**Made the spread of results realistic, and started keeping score.**

Improved
- Teams have good and bad days. Before this, simulated games were too alike: the typical swing in the margin was 11.9 points, and it became 13.7. Real games are around 13.
- Scoring no longer runs low. Two average teams went from 21.6 points each to 22.8.
- End-of-game situations: timeouts, the two-minute warning, kneel-downs, two-point tries, onside kicks and last-second field goals.
- Overtime follows the current rules. Far fewer overtime games end tied: 15%, down from 32%.
- Predictions can be saved before a game and graded against the real box score, in a running ledger.

Fixed
- Interceptions were lowering the simulated completion rate below the number that was put in.

## [Draft 2](https://github.com/BrandonTamir/nfl-forecast/releases/tag/draft-2) · October 19, 2026

**Handled uncertainty about who plays.**

Improved
- Each questionable player gets a chance of playing. Every simulated game draws who is in, and the report shows the forecast both ways.
- Quarterback scrambles are simulated.
- Interception rates are pulled much harder toward average, because over a few games they are mostly noise.
- Forecasts are blended with the betting market after its built-in cut is removed.
- League averages can be updated without touching the code.

## [Draft 1](https://github.com/BrandonTamir/nfl-forecast/releases/tag/draft-1) · October 15, 2026

**The first working version.** A simulator that plays an NFL game snap by snap, thousands of times.

- Down, distance, field position, clock, play calls, sacks, turnovers, penalties, fourth-down decisions, field goals, punts and overtime.
- A team's offense is combined with the opponent's defense, relative to league average.
- Small samples are pulled toward average.
- Results are counted on the same simulated games, so it knows which outcomes tend to happen together.

Its first real test was Week 6, predicted before the games: **6 of 14 winners**, with a Brier score of 0.273. Guessing 50% every time scores 0.250. Fourteen games is a small sample, but it was a fair warning.

---

*The October drafts and 2.2 were saved as files when they were written and added to this repository on December 28, 2026. Their commit dates are the dates of those files.*
