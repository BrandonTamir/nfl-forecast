import numpy as np
import pytest

from nfl_forecast.simulator import average_matchup, simulate_matchup

SIMS = 6000


@pytest.fixture(scope="module")
def games():
    return simulate_matchup(average_matchup(), sims=SIMS, seed=3)


def test_equal_teams_split_evenly(games):
    assert games.home_win_probability() == pytest.approx(0.5, abs=0.03)


def test_scores_look_like_the_nfl(games):
    points = np.r_[games.get("home", "pts"), games.get("away", "pts")]
    assert 20 < points.mean() < 26
    margin = np.abs(games.get("home", "pts") - games.get("away", "pts"))
    assert (margin == 3).mean() > 2 * (margin == 5).mean()  # field goals make 3 the most common margin


def test_the_box_score_adds_up(games):
    caught = sum(games.get(name, "rec_yds") for name in games.names)
    thrown = games.get("Home QB", "pass_yds") + games.get("Away QB", "pass_yds")
    assert np.array_equal(caught, thrown)
    catches = sum(games.get(name, "rec") for name in games.names)
    assert np.array_equal(catches, games.get("Home QB", "cmp") + games.get("Away QB", "cmp"))


def test_same_seed_same_games(games):
    again = simulate_matchup(average_matchup(), sims=SIMS, seed=3)
    assert np.array_equal(games.get("home", "pts"), again.get("home", "pts"))


def test_teammates_move_together(games):
    """A quarterback's big day is his receiver's too. Projections alone can't show that."""
    together = np.corrcoef(games.get("Home QB", "pass_yds"), games.get("Home WR1", "rec_yds"))[0, 1]
    apart = np.corrcoef(games.get("Home QB", "pass_yds"), games.get("Away RB1", "rush_yds"))[0, 1]
    assert together > 0.3 > abs(apart)
