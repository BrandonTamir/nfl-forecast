# NFL Matchup Simulator

A play-by-play Monte Carlo model for any NFL game. You describe the two teams in a JSON file, and it simulates the game tens of thousands of times. It reports win probability, the score and total, player projections, and the model's probability for every bet ("leg") and parlay you list, alongside the market price.

## Setup (Windows PowerShell or WSL)

```
pip install numpy
python nfl_sim.py --calibrate              # sanity check: two average teams should score ~21-22 each
python nfl_sim.py matchup_template.json    # runs the blank template
```

## Workflow for a new game

1. **Copy** `matchup_template.json` and give it a name, for example `chi_atl_wk7.json`.
2. **Fill in the teams.** `home` is the home team. Use real team and player names; player names must match exactly in the legs.
3. **Add the legs** you're considering, with the Polymarket price as a decimal (57% → `0.57`). A Polymarket "250+" means `"side": "over", "line": 249.5`.
4. **Run it:** `python nfl_sim.py chi_atl_wk7.json --sims 30000`
5. **Build the combo** in Polymarket and copy its payout (for example `2.34`) into `combos`. Run it again to see the break-even point and the model's expected value per $1.

## Where to get each number

| Input | Where | How |
|---|---|---|
| QB `comp`, `ypa`, `int_rate`, `sack_rate` | ESPN team page → Stats → Passing | CMP/ATT, YDS/ATT, INT/ATT, SACK/(ATT+SACK). Set `n` = ATT. |
| `ypc_rush` | ESPN → Rushing | Yards ÷ carries, counting only the backs who are playing. Set `n` = their carries. |
| `pass_rate`, `pace` | TeamRankings or Sharp Football | Pass play %. For `pace`, use about 1.05–1.10 if the team is bottom-10 in plays per game. |
| Defense `comp_allowed`, `ypa_allowed`, `sack_rate`, `int_rate`, `ypc_allowed` | TeamRankings or Pro-Football-Reference (opponent stats) | Same formulas, using opponent numbers. |
| `receivers` | ESPN → Receiving | TGTS, REC/TGTS, YDS/REC. Remove injured players. |
| `rushers` | ESPN → Rushing | Each player's share of the carries. Use `"QB"` for the quarterback. |
| `kicker_shift` | Kicking stats | +0.3 for an elite kicker, −0.3 for a shaky one. |
| `adjust` | Injury report | A star CB out is roughly `{"comp_allowed": 0.02, "ypa_allowed": 0.35}`. |
| `game.weather` | Forecast | Use 0.95–0.97 `ypa_mult` and a 2–5 `fg_dist_penalty` for wind of 15+ mph or rain. |
| `game.fg_range_bonus` | Stadium | About 3 in Denver. |

**Regression:** fill in `n` (the sample size) and the model pulls small samples toward league average. Leave `n` at 0 to use your number as-is. You can also set a `prior`, such as the QB's career completion %.

## Leg types

| `type` | Fields | Example |
|---|---|---|
| `moneyline` | `team` (`home`/`away`), optional `"period": "1h"` | Home to win |
| `spread` | `team`, `line` from that team's view (−2.5 favored, +6.5 underdog) | Away +6.5 |
| `total` | `side` (`over`/`under`), `line` | Under 44.5 |
| `team_total` | `team`, `side`, `line` | Away under 23.5 |
| `player` | `player`, `stat`, `side`, `line` | QB over 224.5 `pass_yds` |

Player stats: `pass_att`, `cmp`, `pass_yds`, `pass_td`, `int`, `sacked`, `rush_att`, `rush_yds`, `rush_td`, `targets`, `rec`, `rec_yds`, `rec_td`, `long_rec`, `any_td`.

## Reading the output

- **edge** is the model's probability minus the market's. Small edges of 1–3% are noise.
- **combo joint probability** comes from the same simulated games, so it accounts for legs that move together. Compare it to break-even (1 ÷ payout).

## Limits

- **Output quality depends on the inputs.** Early-season stats are noisy and injury adjustments are judgment calls.
- **Not backtested.** It hasn't been checked against past results, so it isn't proven to beat the market. When it strongly disagrees with the market, check your inputs first.
- **Not modeled:** special-teams and return touchdowns, two-point tries, coaching tendencies beyond pass rate and pace, and in-game injuries.
- **Ties come out more often than in real games** (about 1–2% vs. about 0.3%). A tie counts as a loss on moneylines.
