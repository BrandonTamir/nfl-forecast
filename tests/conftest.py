"""A small made-up league, so the tests need no downloads."""

import numpy as np
import pandas as pd
import pytest

from nfl_forecast.data import Tables

TEAMS = ["ARI", "BUF", "CHI", "DAL", "GB", "KC", "PHI", "SF"]
SEASONS = (2015, 2016, 2017)
WEEKS = 10


def make_league(seed=0):
    rng = np.random.default_rng(seed)
    strength = dict(zip(TEAMS, np.linspace(-6, 6, len(TEAMS)), strict=True))
    games, team_games, qb_games = [], [], []
    for season in SEASONS:
        for week in range(1, WEEKS + 1):
            order = rng.permutation(TEAMS)
            day = pd.Timestamp(season, 9, 6) + pd.Timedelta(weeks=week)
            for home, away in zip(order[::2], order[1::2], strict=True):
                margin = int(round(strength[home] - strength[away] + 2 + rng.normal(0, 10)))
                total = max(abs(margin) + 6, int(rng.normal(45, 9)))
                total += (total - margin) % 2
                game_id = f"{season}_{week:02d}_{away}_{home}"
                starter = {t: f"{'backup' if rng.random() < 0.25 else 'qb'}-{t}" for t in (home, away)}
                games.append(
                    dict(
                        game_id=game_id, season=season, week=week, game_type="REG", gameday=f"{day:%Y-%m-%d}",
                        gametime="13:00", home_team=home, away_team=away, location="Home", roof="outdoors",
                        home_score=(total + margin) / 2, away_score=(total - margin) / 2,
                        result=float(margin), total=float(total),
                        spread_line=round(2 * (strength[home] - strength[away] + 2)) / 2, total_line=45.5,
                        home_moneyline=-120.0, away_moneyline=100.0, home_rest=7, away_rest=7,
                        home_qb_id=starter[home], away_qb_id=starter[away],
                        home_qb_name=f"{home} Passer", away_qb_name=f"{away} Passer", temp=60.0, wind=5.0,
                    )
                )  # fmt: skip
                for team, other in ((home, away), (away, home)):
                    epa = (strength[team] - strength[other]) / 60 + rng.normal(0, 0.1)
                    keys = dict(game_id=game_id, season=season, week=week, posteam=team, defteam=other)
                    team_games.append(
                        dict(
                            **keys, epa=epa, success=0.45 + epa / 3, pass_epa=epa + rng.normal(0, 0.05),
                            early_down=epa, plays=int(rng.normal(62, 6)), special_teams=rng.normal(0, 2),
                        )
                    )  # fmt: skip
                    qb_games.append(dict(**keys, id=starter[team], name=team, dropbacks=35, epa=35 * epa))
    games = pd.DataFrame(games)
    elo = pd.DataFrame(
        dict(
            season=games.season, date=games.gameday, team1=games.home_team, team2=games.away_team,
            qbelo1_pre=1500.0, qbelo2_pre=1490.0, qb1_adj=5.0, qb2_adj=0.0,
        )
    )  # fmt: skip
    return Tables(games, pd.DataFrame(team_games), pd.DataFrame(qb_games), elo)


@pytest.fixture
def league():
    return make_league()


@pytest.fixture(scope="session")
def shape():
    from nfl_forecast.scores import fit_shape

    return fit_shape(make_league().games)
