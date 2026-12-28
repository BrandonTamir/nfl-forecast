"""The most important tests here: a forecast must not depend on anything that happens later."""

import numpy as np
import pandas as pd
import pytest

from nfl_forecast import context, players
from nfl_forecast.forecast import forecast_games
from nfl_forecast.ratings import build_ratings

SEASON, WEEK = 2017, 6


def rewrite_the_future(tables, season, week):
    """Replace every result, statistic and betting line from this week on with nonsense."""

    def later(table):
        return (table.season > season) | ((table.season == season) & (table.week >= week))

    games = tables.games
    games.loc[later(games), ["home_score", "away_score", "total"]] = [99.0, 0.0, 99.0]
    games.loc[later(games), ["result", "spread_line", "total_line"]] = [99.0, -30.0, 80.0]
    for table in (tables.team_games, tables.qb_games):
        numbers = table.columns.difference(["season", "week"]).intersection(
            table.select_dtypes("number").columns
        )
        table[numbers] = table[numbers].astype(float)
        table.loc[later(table), numbers] = 1000.0
    return tables


def week_of(features):
    rows = features[(features.season == SEASON) & (features.week == WEEK)].set_index("game_id").sort_index()
    ratings = [
        c for c in rows if c.endswith(("_diff", "_sum", "_home", "_away")) or c in ("qb_home", "qb_away")
    ]
    return rows[ratings]


def test_ratings_ignore_this_week_and_later(league):
    before = week_of(build_ratings(league))
    after = week_of(build_ratings(rewrite_the_future(league, SEASON, WEEK)))
    assert len(before) == 4 and len(before.columns) > 20
    pd.testing.assert_frame_equal(before, after)


def test_ratings_do_use_last_week(league):
    """Guards the test above: if the past stopped mattering too, it would pass for the wrong reason."""
    before = week_of(build_ratings(league))
    after = week_of(build_ratings(rewrite_the_future(league, SEASON, WEEK - 1)))
    assert not np.allclose(before.epa_diff, after.epa_diff)


@pytest.fixture
def quiet_context(monkeypatch):
    """Context columns without the injury and weather files."""

    def add(features):
        out = features.assign(windy=0.0, cold=0.0, dome=0)
        for group in context.GROUPS:
            out[f"missing_{group}_diff"] = 0.0
        return out

    return add


def test_model_forecast_ignores_this_weeks_line_and_result(league, quiet_context):
    columns = ["model_margin", "model_total", "model_home_win"]
    before = forecast_games(quiet_context(build_ratings(league)), SEASON, WEEK).set_index("game_id")[columns]
    changed = rewrite_the_future(league, SEASON, WEEK)
    after = forecast_games(quiet_context(build_ratings(changed)), SEASON, WEEK).set_index("game_id")[columns]
    pd.testing.assert_frame_equal(before, after)


def test_player_averages_leave_out_the_current_game():
    history = pd.Series([10.0, 20.0, 30.0])
    changed = pd.Series([10.0, 20.0, 9999.0])
    past = players._past_average(history, half_life=3)
    assert np.isnan(past[0]) and past[1] == 10
    assert past[2] == players._past_average(changed, half_life=3)[2]
