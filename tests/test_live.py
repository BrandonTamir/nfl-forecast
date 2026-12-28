import datetime as dt

import numpy as np
import pandas as pd
import pytest

from nfl_forecast import live, site

UTC = dt.UTC
KICKOFF = pd.Timestamp("2026-12-29T01:15:00Z")


def forecast(home_win=0.7, kickoff=KICKOFF, game_id="2026_16_NYG_DET"):
    row = dict.fromkeys(live.LOG_COLUMNS, 0.0)
    row.update(
        game_id=game_id,
        kickoff_utc=kickoff,
        away_team="NYG",
        home_team="DET",
        away_qb_name="A",
        home_qb_name="B",
    )
    row.update(model_home_win=home_win, model_margin=5.0, spread_line=3.5)
    return pd.DataFrame([row])


def before(hours):
    return (KICKOFF - pd.Timedelta(hours=hours)).to_pydatetime()


def final(home, away):
    game = dict(
        game_id="2026_16_NYG_DET", home_score=home, away_score=away, result=home - away,
        spread_line=4.5, home_moneyline=-200.0, away_moneyline=170.0,
    )  # fmt: skip
    return pd.DataFrame([game])


def test_games_are_logged_only_close_to_kickoff(tmp_path):
    log = tmp_path / "log.csv"
    assert live.append_forecasts(forecast(), before(hours=72), log) == 0
    assert not log.exists()
    assert live.append_forecasts(forecast(), before(hours=10), log) == 1


def test_nothing_is_logged_after_kickoff(tmp_path):
    assert live.append_forecasts(forecast(), before(hours=0), tmp_path / "log.csv") == 0
    assert live.append_forecasts(forecast(), before(hours=-1), tmp_path / "log.csv") == 0


def test_the_log_only_grows(tmp_path):
    log = tmp_path / "log.csv"
    live.append_forecasts(forecast(0.70), before(hours=20), log)
    first = log.read_text()
    live.append_forecasts(forecast(0.60), before(hours=2), log)
    assert log.read_text().startswith(first)
    assert len(live.read_log(log)) == 2


def test_last_forecast_before_kickoff_counts(tmp_path):
    log = tmp_path / "log.csv"
    live.append_forecasts(forecast(0.70), before(hours=20), log)
    live.append_forecasts(forecast(0.60), before(hours=2), log)
    assert live.official(live.read_log(log)).model_home_win.tolist() == [0.60]


def test_rows_stamped_after_kickoff_are_ignored(tmp_path):
    log = tmp_path / "log.csv"
    live.append_forecasts(forecast(0.60), before(hours=2), log)
    rows = live.read_log(log)
    cheat = rows.assign(logged_at_utc=KICKOFF + pd.Timedelta(hours=3), model_home_win=0.99)
    assert live.official(pd.concat([rows, cheat])).model_home_win.tolist() == [0.60]


@pytest.mark.parametrize("score, record", [((27, 20), (1, 0)), ((20, 27), (0, 1)), ((20, 20), (0, 0))])
def test_grading(tmp_path, score, record):
    log = tmp_path / "log.csv"
    live.append_forecasts(forecast(0.7), before(hours=2), log)
    summary = live.summarize(live.grade(live.read_log(log), final(*score)))
    assert (summary["model"]["right"], summary["model"]["wrong"]) == record
    assert summary["model"]["margin_error"] == abs(5.0 - (score[0] - score[1]))
    assert summary["since"] == "2026-12-28"  # the date in the US, not in UTC
    assert summary["closing_line"]["margin_error"] == abs(4.5 - (score[0] - score[1]))


def test_unfinished_games_are_not_graded(tmp_path):
    log = tmp_path / "log.csv"
    live.append_forecasts(forecast(), before(hours=2), log)
    graded = live.grade(live.read_log(log), final(np.nan, np.nan))
    assert graded.empty and live.summarize(graded) == {"games": 0}


def test_brier_score():
    assert live.brier(pd.Series([1.0, 0.0]), pd.Series([1.0, 0.0])) == 0
    assert live.brier(pd.Series([0.5, 0.5]), pd.Series([1.0, 0.0])) == 0.25


def test_readme_block_is_replaced_not_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(site, "UPCOMING_FILE", tmp_path / "upcoming.csv")
    monkeypatch.setattr(site, "DOCS_DIR", tmp_path / "docs")
    readme = tmp_path / "README.md"
    readme.write_text(f"top\n{site.START}\nold\n{site.END}\nbottom\n")
    empty = live.grade(live.read_log(tmp_path / "none.csv"), final(27, 20))
    for _ in range(2):
        site.publish(None, empty, dt.datetime(2026, 12, 28, tzinfo=UTC), root=tmp_path)
    text = readme.read_text()
    assert text.count(site.START) == 1 and "old" not in text
    assert text.startswith("top\n") and text.endswith("bottom\n")
    page = (tmp_path / "docs" / "index.html").read_text()
    assert "{{" not in page and "<p>. " not in page and "No games on the schedule" in page
