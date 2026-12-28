# Earlier versions

The code exactly as it was, kept for comparison. The current version is in [`nfl_forecast/`](../nfl_forecast). What each version improved, and what that was worth, is in the [changelog](../CHANGELOG.md).

| Folder | Date | Run it |
|---|---|---|
| [`draft-1`](draft-1) | October 15, 2026 | `python nfl_sim.py --calibrate` |
| [`draft-2`](draft-2) | October 19, 2026 | `python nfl_sim.py examples/WAS_at_SF_week6.json` |
| [`draft-3`](draft-3) | October 20, 2026 | `python nfl_sim.py examples/WAS_at_SF_week6.json` |
| [`draft-4`](draft-4) | October 20, 2026 | `python nfl_sim.py examples/NE_at_CHI_week7.json` |
| [`v2.2`](v2.2) | December 27, 2026 | `python run_week.py` (see its README) |

The drafts need only `numpy`. Run each command from inside its folder. These versions were also used to price bets, which the current one leaves out.
