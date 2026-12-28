"""The game model: ridge regression from ratings to a point margin and a total."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

MARGIN_FEATURES = [
    # team strength, from efficiency, points and past betting lines
    "epa_diff", "pass_epa_diff", "success_diff", "early_down_diff", "points_diff", "special_teams_diff",
    "line_diff", "line_qb_diff",
    # quarterbacks
    "qb_diff", "qb_change_diff", "qb_change_recent_diff",
    # public pre-game Elo
    "elo_diff", "elo_qb_diff",
    # schedule
    "home_field", "rest_diff", "bye_diff", "short_week_diff",
    # regulars who are out
    "missing_line_diff", "missing_skill_diff", "missing_front_diff", "missing_secondary_diff",
]  # fmt: skip

TOTAL_FEATURES = [
    "epa_sum", "pass_epa_sum", "success_sum", "points_sum", "line_sum", "line_qb_sum", "plays_sum",
    "qb_change_sum", "qb_change_recent_sum", "windy", "cold", "dome", "playoff",
]  # fmt: skip

RIDGE_ALPHA = 100
MARKET_WEIGHT = 0.90  # in the blended forecast, how much to trust the betting line over the model


def fit_predict(train, test, features, result, line):
    """Fit on `train`, predict `test`.

    The target is halfway between what happened and what the line expected. One game's score is very
    noisy, so the line works as a steadier teacher. It is only used for games already played.
    """
    train = train[train[features].notna().all(axis=1)]
    mean, sd = train[features].mean(), train[features].std() + 1e-9
    target = 0.5 * train[result] + 0.5 * train[line]
    model = Ridge(alpha=RIDGE_ALPHA).fit((train[features] - mean) / sd, target)
    return pd.Series(model.predict((test[features].fillna(mean) - mean) / sd), index=test.index)


def implied_probability(moneyline):
    """American odds to probability, bookmaker's cut still included."""
    m = np.asarray(moneyline, dtype=float)
    with np.errstate(divide="ignore"):  # both branches are computed, and the unused one can divide by zero
        return np.where(m < 0, -m / (-m + 100), 100 / (m + 100))


def market_probability(home_moneyline, away_moneyline):
    """Home win chance according to the odds, with the bookmaker's cut removed."""
    home, away = implied_probability(home_moneyline), implied_probability(away_moneyline)
    return home / (home + away)


def blend(model, moneyline, spread_implied):
    """Mostly the market, nudged by the model, averaged on the log-odds scale."""

    def log_odds(p):
        return np.log(p / (1 - p))

    market = (log_odds(moneyline) + log_odds(spread_implied)) / 2
    return 1 / (1 + np.exp(-(MARKET_WEIGHT * market + (1 - MARKET_WEIGHT) * log_odds(model))))
