"""Walk-forward backtest: every season is predicted by a model fit only on earlier seasons."""

import json

import numpy as np
import pandas as pd

from . import context, data, model, ratings, scores
from .config import RESULTS_DIR
from .live import brier, picks_record, write_csv

FIRST_TEST_SEASON = 2020
NAMES = {
    "home": "Always pick the home team",
    "simple": "Simple ratings (this season's EPA only)",
    "elo": "Public QB-adjusted Elo",
    "model": "This model",
    "line": "Sportsbook closing line",
}


def simple_ratings(features, team_games, points_per_epa=60.0, shrink=10.0):
    """A baseline: this season's average EPA per play, shrunk toward average, plus two points for home field."""
    margin = pd.Series(0.0, index=features.index)
    for (season, week), slate in features.groupby(["season", "week"]):
        past = team_games[(team_games.season == season) & (team_games.week < week)]
        if past.empty:
            continue
        average = past.epa.mean()

        def strength(column, past=past, average=average):
            grouped = past.groupby(column).epa.agg(["sum", "size"])
            return points_per_epa * (grouped["sum"] - average * grouped["size"]) / (grouped["size"] + shrink)

        offense, allowed = strength("posteam"), strength("defteam")
        home = slate.home_team.map(offense).fillna(0) + slate.away_team.map(allowed).fillna(0)
        away = slate.away_team.map(offense).fillna(0) + slate.home_team.map(allowed).fillna(0)
        margin[slate.index] = home - away
    return margin + 2 * features.home_field


def predict_seasons(features, seasons):
    """Add walk-forward margin, total and win probability columns."""
    f = features.copy()
    known = f.result.notna() & f.spread_line.notna()
    for season in seasons:
        train, test = f[(f.season < season) & known], f[f.season == season]
        f.loc[test.index, "model_margin"] = model.fit_predict(
            train, test, model.MARGIN_FEATURES, "result", "spread_line"
        )
        f.loc[test.index, "model_total"] = model.fit_predict(
            train, test, model.TOTAL_FEATURES, "total", "total_line"
        )
        shape = scores.fit_shape(train)
        totals = f.loc[test.index, "model_total"]
        for name in ("model", "simple", "elo"):
            margins = f.loc[test.index, f"{name}_margin"]
            f.loc[test.index, f"{name}_win"] = [
                scores.home_win_probability(m, t, shape) if m == m else np.nan
                for m, t in zip(margins, totals, strict=True)
            ]
    return f


def score(games, name):
    if name == "home":
        right, wrong = picks_record(pd.Series(1.0, index=games.index), games.home_won)
        return {"name": NAMES[name], "right": right, "wrong": wrong, "accuracy": right / (right + wrong)}
    # the side is picked by the predicted margin, so that every system is judged the same way
    right, wrong = picks_record((games[f"{name}_margin"] > 0).astype(float), games.home_won)
    return {
        "name": NAMES[name],
        "right": right,
        "wrong": wrong,
        "accuracy": right / (right + wrong),
        "brier": brier(games[f"{name}_win"], games.home_won),
        "margin_error": float((games[f"{name}_margin"] - games.result).abs().mean()),
    }


def compare(games, metric, draws=10_000, seed=0):
    """Average gap between model and line per game, with a 95% bootstrap interval. Positive: the line is better."""
    if metric == "margin_error":
        gap = (games.model_margin - games.result).abs() - (games.line_margin - games.result).abs()
    else:
        gap = (games.model_win - games.home_won) ** 2 - (games.line_win - games.home_won) ** 2
    values = gap.values
    samples = np.random.default_rng(seed).choice(values, size=(draws, len(values))).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"gap": float(values.mean()), "low": float(low), "high": float(high)}


def reliability(games, name, edges=(0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1)):
    """When it says 70%, does it happen 70% of the time?"""
    decided = games[games.home_won != 0.5]
    bins = pd.cut(decided[f"{name}_win"], edges, include_lowest=True)
    grouped = decided.groupby(bins, observed=True)
    return [
        {"said": float(g[f"{name}_win"].mean()), "happened": float(g.home_won.mean()), "games": len(g)}
        for _, g in grouped
    ]


def run(last_season):
    tables = data.load_tables(last_season)
    features = ratings.build_ratings(tables)
    # the season in progress is judged like a Sunday-morning forecast, before the inactives list is posted
    missing = context.missing_starters(tables.games, last_season, before_inactives=(last_season,))
    features = context.add_context(features, missing, context.recorded_weather(last_season))
    features["simple_margin"] = simple_ratings(features, tables.team_games)
    features["elo_margin"] = features.elo_diff + 1.6 * features.home_field

    seasons = range(FIRST_TEST_SEASON, last_season + 1)
    games = predict_seasons(features, seasons)
    games["line_margin"] = games.spread_line
    games["line_win"] = model.market_probability(games.home_moneyline, games.away_moneyline)
    games["home_won"] = np.select([games.result > 0, games.result < 0], [1.0, 0.0], 0.5)
    needed = ["result", "model_margin", "elo_margin", "line_margin", "line_win"]
    games = games[games.season.isin(seasons) & games[needed].notna().all(axis=1)]

    summary = {
        "seasons": [FIRST_TEST_SEASON, last_season],
        "through": str(games.gameday.max()),
        "games": len(games),
        "overall": [score(games, name) for name in NAMES],
        "by_season": {int(s): [score(g, n) for n in ("model", "line")] for s, g in games.groupby("season")},
        "total_error": {
            "model": float((games.model_total - games.total).abs().mean()),
            "line": float((games.total_line - games.total).abs().mean()),
        },
        "model_vs_line": {metric: compare(games, metric) for metric in ("margin_error", "brier")},
        "reliability": reliability(games, "model"),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "backtest.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    columns = ["game_id", "away_team", "home_team", "away_score", "home_score", "home_won"]
    columns += [f"{n}_margin" for n in ("simple", "elo", "model", "line")]
    columns += [f"{n}_win" for n in ("simple", "elo", "model", "line")]
    write_csv(games[columns], RESULTS_DIR / "backtest_games.csv")
    return summary


def print_summary(summary):
    print(f"{summary['games']:,} games, {summary['seasons'][0]} through {summary['through']}\n")
    print(f"{'':42}{'picks':>12}{'accuracy':>10}{'Brier':>9}{'margin error':>14}")
    for row in summary["overall"]:
        extra = f"{row['brier']:9.4f}{row['margin_error']:14.2f}" if "brier" in row else ""
        print(f"{row['name']:42}{row['right']:>7}-{row['wrong']}{row['accuracy']:10.1%}{extra}")
    gap = summary["model_vs_line"]["margin_error"]
    print(
        f"\nThe line is closer by {gap['gap']:.2f} points a game (95% interval {gap['low']:.2f} to {gap['high']:.2f})"
    )
