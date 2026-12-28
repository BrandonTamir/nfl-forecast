"""Forecast one week of games."""

import datetime as dt
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import context, data, model, ratings, scores
from .config import DATA_DIR, OVERRIDES_FILE

EASTERN = ZoneInfo("America/New_York")
UTC = dt.UTC


def kickoff_times(games):
    """Kickoffs as UTC timestamps. The schedule file lists them in US Eastern time."""
    local = pd.to_datetime(games.gameday + " " + games.gametime.fillna("13:00"))
    return local.dt.tz_localize(EASTERN).dt.tz_convert(UTC)


def next_week(games, now=None):
    """(season, week) of the next game that has not kicked off, or None in the offseason."""
    now = now or dt.datetime.now(UTC)
    ahead = games[games.home_score.isna() & (kickoff_times(games) > now)]
    if ahead.empty:
        return None
    first = ahead.sort_values(["season", "week"]).iloc[0]
    return int(first.season), int(first.week)


# ---------------------------------------------------------------- late news
def load_overrides(season, week):
    """Late news typed in by hand: starting QBs, players ruled out, wind. See overrides.json."""
    if not OVERRIDES_FILE.exists():
        return {}
    return json.loads(OVERRIDES_FILE.read_text(encoding="utf-8")).get(f"{season}-{week}", {})


def find_player(roster, name, team=None):
    match = roster[roster.full_name.str.lower() == name.lower()]
    if team is not None and (match.team == team).any():
        match = match[match.team == team]
    if match.empty:
        raise SystemExit(f"overrides.json: no player named {name!r} on a {roster.season.iloc[0]} roster")
    return match.sort_values("week").gsis_id.iloc[-1]


def fill_missing_starters(games, qb_games, season, week):
    """If the schedule does not list a starter yet, assume whoever led the team in dropbacks last time out."""
    games = games.copy()
    past = qb_games[(qb_games.season < season) | ((qb_games.season == season) & (qb_games.week < week))]
    leaders = past.sort_values(["season", "week", "dropbacks"]).drop_duplicates("posteam", keep="last")
    leaders = leaders.set_index("posteam")
    this_week = (games.season == season) & (games.week == week)
    for side in ("home", "away"):
        gap = this_week & games[f"{side}_qb_id"].isna()
        games.loc[gap, f"{side}_qb_id"] = games.loc[gap, f"{side}_team"].map(leaders.id)
        games.loc[gap, f"{side}_qb_name"] = games.loc[gap, f"{side}_team"].map(leaders.name)
    return games


# ---------------------------------------------------------------- the forecast
def build_features(season, week, overrides=None, tables=None):
    """Every rating and context column, for every game up to and including this week."""
    overrides = overrides or {}
    tables = tables or data.load_tables(season)
    tables.games = fill_missing_starters(tables.games, tables.qb_games, season, week)
    games = tables.games
    rosters = data.available_years(season - 1, season, "roster_weekly")
    roster = pd.read_parquet(DATA_DIR / f"roster_weekly_{rosters[-1]}.parquet")

    starters = {}
    for team, name in overrides.get("qb", {}).items():
        starters[season, week, team] = find_player(roster, name, team)
        this_week = (games.season == season) & (games.week == week)
        for side in ("home", "away"):
            games.loc[this_week & (games[f"{side}_team"] == team), f"{side}_qb_name"] = name
    late_out = {find_player(roster, name) for name in overrides.get("out", [])}
    slate = games[(games.season == season) & (games.week == week)].set_index("home_team").game_id
    wind = {slate[team]: mph for team, mph in overrides.get("wind", {}).items() if team in slate.index}

    features = ratings.build_ratings(tables, starters)
    missing = context.missing_starters(games, season, late_out=(season, week, late_out))
    return context.add_context(features, missing, context.recorded_weather(season), wind)


def forecast_games(features, season, week):
    """Model, market and blended forecasts for one week."""
    order = features.season * 100 + features.week
    known = features.result.notna() & features.spread_line.notna()
    history = features[(order < season * 100 + week) & known]
    slate = features[(features.season == season) & (features.week == week)]

    out = slate[
        ["game_id", "season", "week", "away_team", "home_team", "away_qb_name", "home_qb_name"]
    ].copy()
    out["kickoff_utc"] = kickoff_times(slate)
    out["spread_line"], out["total_line"] = slate.spread_line, slate.total_line
    out["model_margin"] = model.fit_predict(history, slate, model.MARGIN_FEATURES, "result", "spread_line")
    out["model_total"] = model.fit_predict(history, slate, model.TOTAL_FEATURES, "total", "total_line")

    shape = scores.fit_shape(history)
    out["model_home_win"] = [
        scores.home_win_probability(m, t, shape)
        for m, t in zip(out.model_margin, out.model_total, strict=True)
    ]
    out["market_home_win"] = model.market_probability(slate.home_moneyline, slate.away_moneyline)
    from_spread = np.array(
        [
            scores.home_win_probability(m, t, shape) if m == m and t == t else np.nan
            for m, t in zip(slate.spread_line, slate.total_line, strict=True)
        ]
    )
    blended = model.blend(out.model_home_win, out.market_home_win, from_spread)
    out["blend_home_win"] = blended.fillna(out.model_home_win)  # no line posted yet: the model stands alone
    return out.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
