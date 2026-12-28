"""Turn an expected margin and total into a probability for every possible final score.

NFL margins bunch at 3 and 7, so a plain bell curve gives poor odds near those numbers. This starts
from a bell curve and reweights it until scores and margins show up as often as they really do.
"""

import numpy as np

SIZE = 76  # scores 0..75
HOME, AWAY = np.arange(SIZE)[:, None], np.arange(SIZE)[None, :]
MARGIN, TOTAL = HOME - AWAY, HOME + AWAY


def _bell(margin, total, shape):
    return np.exp(
        -((MARGIN - margin) ** 2) / (2 * shape["margin_sd"] ** 2)
        - (TOTAL - total) ** 2 / (2 * shape["total_sd"] ** 2)
    )


def _score_weights(shape):
    by_score, by_margin = np.array(shape["score_weight"]), np.array(shape["margin_weight"])
    return by_score[:, None] * by_score[None, :] * by_margin[np.abs(MARGIN)]


def fit_shape(games, iterations=40):
    """Learn how far results land from the line, and how common each score and margin is."""
    g = games[games.home_score.notna() & games.spread_line.notna() & games.total_line.notna()]
    shape = {
        "margin_sd": float((g.result - g.spread_line).std()),
        "total_sd": float((g.total - g.total_line).std()),
    }
    home = g.home_score.astype(int).values.clip(0, SIZE - 1)
    away = g.away_score.astype(int).values.clip(0, SIZE - 1)
    score_freq = np.bincount(np.r_[home, away], minlength=SIZE).astype(float) + 0.3
    score_freq /= score_freq.sum()
    margin_freq = np.bincount(np.abs(home - away), minlength=SIZE).astype(float) + 0.3
    margin_freq /= margin_freq.sum()

    sample = g.sample(min(400, len(g)), random_state=1)
    bells = [_bell(m, t, shape) for m, t in zip(sample.spread_line, sample.total_line, strict=True)]
    shape["score_weight"], shape["margin_weight"] = np.ones(SIZE), np.ones(SIZE)

    def average_grid():
        weights = _score_weights(shape)
        grid = np.zeros((SIZE, SIZE))
        for bell in bells:
            z = bell * weights
            grid += z / z.sum()
        return grid / len(bells)

    for _ in range(iterations):
        grid = average_grid()
        predicted = (grid.sum(1) + grid.sum(0)) / 2
        shape["score_weight"] = shape["score_weight"] * (score_freq / predicted) ** 0.6
        shape["score_weight"] /= np.exp(np.log(shape["score_weight"][10:35]).mean())
        predicted = np.bincount(np.abs(MARGIN).ravel(), average_grid().ravel(), minlength=SIZE)
        shape["margin_weight"] = shape["margin_weight"] * (margin_freq / predicted) ** 0.6
    return shape


def score_grid(margin, total, shape):
    """Probability of every final score, with the grid's own averages matching `margin` and `total`."""
    weights = _score_weights(shape)
    m, t = margin, total
    for _ in range(12):  # nudge the center until the averages come out right
        grid = _bell(m, t, shape) * weights
        grid /= grid.sum()
        m += margin - (grid * MARGIN).sum()
        t += total - (grid * TOTAL).sum()
    return grid


def home_win_probability(margin, total, shape):
    """A tie counts as half a win."""
    grid = score_grid(margin, total, shape)
    return float(grid[MARGIN > 0].sum() + grid[MARGIN == 0].sum() / 2)
