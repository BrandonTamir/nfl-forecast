import numpy as np
import pytest

from nfl_forecast.ratings import Decay, build_ratings, fit_offense_defense, fit_strength, week_clock


def test_offense_and_defense_are_separated():
    """Teams with known strengths come back in the right order, even though opponents differ."""
    rng = np.random.default_rng(1)
    offense, defense = np.array([0.3, 0.1, -0.1, -0.3]), np.array([-0.2, 0.2, 0.1, -0.1])
    o = rng.integers(0, 4, 600)
    d = (o + rng.integers(1, 4, 600)) % 4
    y = offense[o] - defense[d] + rng.normal(0, 0.05, 600)
    found_offense, found_defense = fit_offense_defense(o, d, np.zeros(600), y, np.ones(600), 0.1, 4)
    assert found_offense - found_offense.mean() == pytest.approx(offense, abs=0.03)
    assert found_defense - found_defense.mean() == pytest.approx(defense, abs=0.03)


def test_shrinkage_pulls_small_samples_to_average():
    one_blowout = (np.array([0]), np.array([1]), np.array([0]), np.array([30.0]), np.ones(1))
    loose, _ = fit_strength(*one_blowout, 0.1, 2)
    tight, _ = fit_strength(*one_blowout, 10.0, 2)
    assert loose[0] > tight[0] > 0


def test_an_offseason_ages_games():
    decay = Decay(half_life=9, offseason=8)
    week_1_this_year = week_clock(2026, 1, decay.offseason)
    assert week_1_this_year - week_clock(2025, 18, decay.offseason) > 1 + decay.offseason


def test_better_teams_rate_higher(league):
    last_week = build_ratings(league).query("season == 2017 and week == 10")
    assert np.corrcoef(last_week.epa_diff, last_week.spread_line)[0, 1] > 0.7


def test_a_backup_quarterback_lowers_the_rating(league):
    usual = build_ratings(league).query("season == 2017 and week == 10").set_index("home_team")
    team = usual.epa_diff.idxmax()
    swapped = build_ratings(league, starters={(2017, 10, team): "never-played"})
    swapped = swapped.query("season == 2017 and week == 10").set_index("home_team")
    assert swapped.qb_change_home[team] < usual.qb_change_home[team]
    assert swapped.line_qb_diff[team] < usual.line_qb_diff[team]
    others = usual.index.drop(team)
    assert swapped.qb_change_home[others].equals(usual.qb_change_home[others])
