import numpy as np
import pandas as pd
import pytest

from nfl_forecast import model, scores


def test_grid_is_a_probability_with_the_right_average(shape):
    grid = scores.score_grid(4.5, 44.0, shape)
    assert grid.sum() == pytest.approx(1)
    assert (grid >= 0).all()
    assert (grid * scores.MARGIN).sum() == pytest.approx(4.5, abs=0.05)
    assert (grid * scores.TOTAL).sum() == pytest.approx(44.0, abs=0.05)


def test_win_probability_is_symmetric_and_increasing(shape):
    chances = [scores.home_win_probability(m, 44, shape) for m in (-7, -3, 0, 3, 7)]
    assert chances == sorted(chances)
    assert chances[2] == pytest.approx(0.5, abs=1e-6)
    assert chances[0] + chances[4] == pytest.approx(1, abs=1e-6)


def test_moneyline_conversion():
    assert model.implied_probability(-150) == pytest.approx(0.6)
    assert model.implied_probability(150) == pytest.approx(0.4)
    assert model.market_probability(-110, -110) == pytest.approx(0.5)  # the bookmaker's cut is gone
    assert model.market_probability(-200, 170) == pytest.approx(0.6429, abs=1e-4)
    assert np.isnan(model.market_probability(np.nan, np.nan))


def test_blend_leans_on_the_market():
    assert 0.60 < model.blend(0.80, 0.60, 0.60) < 0.65
    assert model.blend(0.7, 0.7, 0.7) == pytest.approx(0.7)


def test_fit_predict_learns_the_signal():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"strength": rng.normal(size=2000), "noise": rng.normal(size=2000)})
    x["line"] = 6 * x.strength
    x["result"] = x.line + rng.normal(0, 13, 2000)
    predicted = model.fit_predict(x[:1500], x[1500:], ["strength", "noise"], "result", "line")
    assert np.corrcoef(predicted, x.line[1500:])[0, 1] > 0.98
    assert predicted.index.equals(x.index[1500:])
