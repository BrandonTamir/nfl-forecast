"""Command line: python -m nfl_forecast <command>"""

import argparse
import datetime as dt

import pandas as pd

from . import __version__, data, forecast, live, site
from .config import ROOT

OUTPUT_DIR = ROOT / "output"


def current_season(today=None):
    """Seasons are named for the year they start in. January and February belong to the year before."""
    today = today or dt.date.today()
    return today.year if today.month >= 3 else today.year - 1


def pick_week(args, games):
    if args.week:
        return args.season, args.week
    upcoming = forecast.next_week(games)
    if upcoming is None:
        raise SystemExit("No games left on the schedule. Pass --week to look at a past week.")
    return upcoming


def make_forecasts(args):
    """Returns (features, forecasts, tables) for the chosen week, or for the next one."""
    tables = data.load_tables(args.season)
    season, week = pick_week(args, tables.games)
    features = forecast.build_features(season, week, forecast.load_overrides(season, week), tables)
    return features, forecast.forecast_games(features, season, week), tables


def show(forecasts):
    print(f"\n{'':15}{'model':>18}{'market':>9}{'margin':>9}{'line':>7}{'total':>8}")
    for g in forecasts.itertuples():
        side, chance = (
            (g.home_team, g.model_home_win)
            if g.model_home_win >= 0.5
            else (g.away_team, 1 - g.model_home_win)
        )
        market = g.market_home_win if side == g.home_team else 1 - g.market_home_win
        numbers = [
            f"{market:9.0%}",
            f"{g.model_margin:+9.1f}",
            f"{g.spread_line:+7.1f}",
            f"{g.model_total:8.1f}",
        ]
        cells = "".join(cell.replace("nan%", "   -").replace("+nan", "   -") for cell in numbers)
        print(f"{g.away_team:>4} at {g.home_team:<7}{side:>12} {chance:5.0%}{cells}")
    print("\nMargin and line are from the home team's side: +3 means the home team by 3.")


# ---------------------------------------------------------------- commands
def cmd_forecast(args):
    if not args.no_download:
        data.download(args.season)
    show(make_forecasts(args)[1])


def cmd_update(args):
    """What the scheduled job runs: forecast, log what is about to start, grade what has finished."""
    if not args.no_download:
        data.download(args.season)
    now = dt.datetime.now(dt.UTC)
    games = data.load_schedule()
    upcoming = forecast.next_week(games, now)
    if upcoming is None:
        print("No games left on the schedule. Grading only.")
        forecasts = None
    else:
        args.season, args.week = upcoming
        _, forecasts, _ = make_forecasts(args)
        forecasts = forecasts[forecasts.kickoff_utc > now].reset_index(drop=True)
        show(forecasts)
        print(f"\nLogged {live.append_forecasts(forecasts, now)} forecasts")
    graded = live.grade(live.read_log(), games)
    if forecasts is None and live.GRADED_FILE.exists() and len(pd.read_csv(live.GRADED_FILE)) == len(graded):
        print("Nothing new to publish")
        return
    live.write_csv(graded, live.GRADED_FILE)
    site.publish(forecasts, graded, now)
    print(f"Graded {len(graded)} games in total")


def cmd_backtest(args):
    from . import backtest

    if not args.no_download:
        data.download(args.season)
    summary = backtest.run(args.season)
    backtest.print_summary(summary)
    try:
        from . import charts
    except ImportError:
        print('\nInstall the "charts" extra to redraw the figure.')
    else:
        charts.draw_all(summary)


def cmd_players(args):
    from . import players

    if not args.no_download:
        data.download(args.season)
    features, forecasts, _ = make_forecasts(args)
    season, week = int(forecasts.season.iloc[0]), int(forecasts.week.iloc[0])
    table = players.readable(players.project_players(features, forecasts, season, week))
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"players_{season}_week{week}.csv"
    table.to_csv(path, index=False)
    print(table.sort_values("touchdown_chance", ascending=False).head(15).to_string(index=False))
    print(f"\nAll {len(table)} players are in {path.relative_to(ROOT)}")


def cmd_simulate(args):
    import numpy as np

    from . import players
    from .simulator import simulate_game
    from .simulator.matchup import SeasonStats

    if not args.no_download:
        data.download(args.season)
    features, forecasts, _ = make_forecasts(args)
    match = forecasts[(forecasts.home_team == args.home) & (forecasts.away_team == args.away)]
    if match.empty:
        raise SystemExit(f"{args.away} at {args.home} is not on this week's schedule")
    game = match.iloc[0]
    projections = players.project_players(features, forecasts, int(game.season), int(game.week))
    schedule = features.set_index("game_id").loc[game.game_id]
    result = simulate_game(
        game,
        projections,
        SeasonStats(int(game.season), int(game.week)),
        neutral=schedule.location == "Neutral",
        playoff=schedule.game_type != "REG",
        sims=args.sims,
    )
    if result is None:
        raise SystemExit("No quarterback projection for one of the teams")
    home, away = result.get("home", "pts"), result.get("away", "pts")
    print(f"\n{args.sims:,} simulated games")
    print(
        f"  {args.home} wins {result.home_win_probability():.0%}, average score {home.mean():.1f} to {away.mean():.1f}"
    )
    low, high = np.percentile(home - away, [10, 90])
    print(f"  80% of the time {args.home}'s margin is between {low:+.0f} and {high:+.0f}")
    print(f"\n  {'':26}{'any TD':>8}{'avg rec':>9}{'avg rush':>10}{'avg pass':>10}")
    rows = [
        (n, *(result.get(n, s) for s in ("any_td", "rec_yds", "rush_yds", "pass_yds"))) for n in result.names
    ]
    for name, td, rec, rush, passing in sorted(
        rows, key=lambda r: -(r[2].mean() + r[3].mean() + r[4].mean())
    ):
        if not name.endswith(" other"):
            print(
                f"  {name:26}{(td > 0).mean():8.0%}{rec.mean():9.0f}{rush.mean():10.0f}{passing.mean():10.0f}"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m nfl_forecast", description="NFL game forecasts")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name, function, text, week=True):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(run=function, week=None)
        sub.add_argument("--season", type=int, default=current_season())
        sub.add_argument("--no-download", action="store_true", help="use the data already in data/")
        if week:
            sub.add_argument("--week", type=int, help="default: the next week with games left")
        return sub

    add("forecast", cmd_forecast, "Forecast one week of games")
    add("players", cmd_players, "Project players for one week")
    simulate = add("simulate", cmd_simulate, "Simulate one game play by play")
    simulate.add_argument("away", type=str.upper, help="for example NYG")
    simulate.add_argument("home", type=str.upper, help="for example DET")
    simulate.add_argument("--sims", type=int, default=20_000)
    add("backtest", cmd_backtest, "Test the model on past seasons", week=False)
    add("update", cmd_update, "Forecast, log and grade: what the scheduled job runs", week=False)
    args = parser.parse_args(argv)
    args.run(args)
