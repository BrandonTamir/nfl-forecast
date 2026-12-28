import datetime as dt

import numpy as np
import pandas as pd

from nfl_forecast import cli, context, forecast

UTC = dt.UTC


def test_kickoffs_handle_daylight_saving_time():
    games = pd.DataFrame({"gameday": ["2026-10-18", "2026-12-28"], "gametime": ["13:00", "20:15"]})
    assert [f"{t:%m-%d %H:%M}" for t in forecast.kickoff_times(games)] == ["10-18 17:00", "12-29 01:15"]


def test_next_week_skips_games_already_started(league):
    games = league.games
    games.loc[(games.season == 2017) & (games.week >= 9), "home_score"] = np.nan
    first = forecast.kickoff_times(games[(games.season == 2017) & (games.week == 9)]).min()
    assert forecast.next_week(games, first - pd.Timedelta(hours=1)) == (2017, 9)
    assert forecast.next_week(games, first + pd.Timedelta(hours=1)) == (2017, 10)
    assert forecast.next_week(games, first + pd.Timedelta(days=60)) is None


def test_unlisted_starter_falls_back_to_last_weeks_quarterback(league):
    games = league.games
    this_week = (games.season == 2017) & (games.week == 10)
    games.loc[this_week, ["home_qb_id", "home_qb_name"]] = None
    filled = forecast.fill_missing_starters(games, league.qb_games, 2017, 10)[this_week]
    last = league.qb_games.query("season == 2017 and week == 9").set_index("posteam").id
    assert (filled.home_qb_id == filled.home_team.map(last)).all()


def test_january_belongs_to_last_season():
    assert cli.current_season(dt.date(2027, 1, 10)) == 2026
    assert cli.current_season(dt.date(2026, 9, 10)) == 2026


def test_missing_regular_is_noticed_then_becomes_normal(monkeypatch):
    """Losing a starter matters most in the first game without him. After that the ratings catch up."""
    weeks = range(1, 7)
    games = pd.DataFrame(
        {
            "game_id": [f"g{w}" for w in weeks],
            "season": 2025,
            "week": weeks,
            "home_team": "BUF",
            "away_team": "KC",
        }
    )
    tackle_plays = {f"g{w}": {"tackle": (0.95, "line")} for w in (1, 2, 3)}
    monkeypatch.setattr(context, "_snap_shares", lambda season: {"BUF": tackle_plays})
    out = {("g4", "BUF"), ("g5", "BUF"), ("g6", "BUF")}
    monkeypatch.setattr(
        context,
        "_availability",
        lambda *_: {
            (g, t): ({"tackle"} if (g, t) in out else set(), None, None)
            for g in games.game_id
            for t in ("BUF", "KC")
        },
    )
    missing = context.missing_starters(games, 2025).set_index(["team", "game_id"]).line.BUF
    assert missing.g3 == 0 and missing.g4 == 0.95
    assert missing.g4 > missing.g5 > missing.g6 > 0


def test_players_can_be_projected_before_the_roster_is_posted():
    from nfl_forecast.players import carry_forward

    roster = pd.DataFrame({"week": [15, 16, 16], "gsis_id": ["a", "a", "b"], "status": ["ACT", "ACT", "INA"]})
    ahead = carry_forward(roster, 17)
    assert ahead[ahead.week == 17].status.tolist() == ["ACT", "ACT"]
    assert carry_forward(roster, 16) is roster
