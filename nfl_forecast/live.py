"""The public record: log forecasts before kickoff, grade them afterwards.

The log is append-only. A game's official forecast is the last one logged before it kicked off, and
anything stamped at or after kickoff is ignored. Each update is pushed as its own commit by a scheduled
GitHub job, so a changed or backdated row would show up in the history.
"""

import datetime as dt

import numpy as np
import pandas as pd

from . import __version__
from .config import FORECAST_DIR
from .forecast import EASTERN
from .model import market_probability

LOG_FILE = FORECAST_DIR / "log.csv"
GRADED_FILE = FORECAST_DIR / "graded.csv"
UPCOMING_FILE = FORECAST_DIR / "upcoming.csv"
LOG_WINDOW = dt.timedelta(hours=30)  # log a game once it is this close, so late news is included

LOG_COLUMNS = [
    "logged_at_utc", "model_version", "game_id", "kickoff_utc", "away_team", "home_team", "away_qb_name",
    "home_qb_name", "spread_line", "total_line", "model_margin", "model_total", "model_home_win",
    "market_home_win", "blend_home_win",
]  # fmt: skip


def write_csv(table, path, append=False):
    """Round the numbers, write times as plain UTC, and keep line endings the same on every system."""
    out = table.copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.DatetimeTZDtype):
            out[column] = out[column].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].round(4)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not (append and path.exists())
    out.to_csv(path, mode="w" if new else "a", header=new, index=False, lineterminator="\n")


def read_log(path=LOG_FILE):
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.read_csv(path)
    for column in ("logged_at_utc", "kickoff_utc"):
        log[column] = pd.to_datetime(log[column], utc=True)
    return log


def append_forecasts(forecasts, now, path=LOG_FILE, window=LOG_WINDOW):
    """Add games that start within `window` and have not kicked off. Existing rows are never changed."""
    due = forecasts[(forecasts.kickoff_utc > now) & (forecasts.kickoff_utc <= now + window)].copy()
    if due.empty:
        return 0
    due["logged_at_utc"], due["model_version"] = pd.Timestamp(now), __version__
    write_csv(due[LOG_COLUMNS], path, append=True)
    return len(due)


def official(log):
    """The last forecast logged before each kickoff."""
    valid = log[log.logged_at_utc < log.kickoff_utc]
    return valid.sort_values("logged_at_utc").drop_duplicates("game_id", keep="last")


def grade(log, games):
    """Official forecasts next to final scores and the closing line."""
    columns = [
        "game_id",
        "home_score",
        "away_score",
        "result",
        "spread_line",
        "home_moneyline",
        "away_moneyline",
    ]
    final = games.loc[games.home_score.notna(), columns].rename(columns={"spread_line": "closing_line"})
    graded = official(log).merge(final, on="game_id").sort_values(["kickoff_utc", "game_id"])
    graded["closing_home_win"] = market_probability(graded.home_moneyline, graded.away_moneyline)
    graded["home_won"] = np.select([graded.result > 0, graded.result < 0], [1.0, 0.0], 0.5)
    return graded.drop(columns=["home_moneyline", "away_moneyline"]).reset_index(drop=True)


def picks_record(probability, home_won):
    """(right, wrong). Ties and exact coin flips count as neither."""
    decided = (home_won != 0.5) & probability.notna() & (probability != 0.5)
    right = (probability > 0.5) == (home_won == 1)
    return int((right & decided).sum()), int((~right & decided).sum())


def brier(probability, home_won):
    """Mean squared error of the win probability. 0 is perfect, 0.25 is a coin flip."""
    return float(((probability - home_won) ** 2).mean())


def summarize(graded):
    """Model against closing line, on the same games."""
    if graded.empty:
        return {"games": 0}
    both = graded[graded.closing_home_win.notna() & graded.closing_line.notna()]
    out = {"games": len(graded), "since": f"{graded.kickoff_utc.min().tz_convert(EASTERN):%Y-%m-%d}"}
    for name, win, margin in (
        ("model", "model_home_win", "model_margin"),
        ("closing_line", "closing_home_win", "closing_line"),
    ):
        right, wrong = picks_record(both[win], both.home_won)
        out[name] = {
            "right": right,
            "wrong": wrong,
            "brier": round(brier(both[win], both.home_won), 4),
            "margin_error": round(float((both[margin] - both.result).abs().mean()), 2),
        }
    return out
