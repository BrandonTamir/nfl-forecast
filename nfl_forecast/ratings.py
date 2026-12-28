"""Walk-forward team and quarterback ratings.

Every number for a game is computed from games in EARLIER weeks only. `tests/test_no_leakage.py`
enforces that by rewriting the future and checking that no rating moves.

The core idea is ridge regression on past games: solve for one offense and one defense strength per
team at the same time, so each performance is judged against the opponent it came against. Recent
games count more (exponential decay), and the ridge penalty pulls teams with little data to average.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FIRST_PBP_SEASON, FIRST_RATED_SEASON, MOVED_TEAMS

EFFICIENCY_STATS = ("epa", "pass_epa", "success", "early_down")
SEASON_WEEKS = 22  # weeks per season on the decay clock, playoffs included


@dataclass(frozen=True)
class Decay:
    """How fast old games fade, how much extra an offseason ages them, and how hard to shrink."""

    half_life: float  # in weeks
    offseason: float  # extra weeks of aging between seasons
    ridge: float = 0.0


@dataclass(frozen=True)
class RatingConfig:
    efficiency: Decay = Decay(9.0, 8.0, 3.0)
    points: Decay = Decay(9.0, 8.0, 3.0)
    line: Decay = Decay(3.5, 5.0, 0.35)
    line_qb: Decay = Decay(5.0, 6.0, 0.35)
    line_qb_total_half_life: float = 6.0
    quarterback: Decay = Decay(22.0, 6.0)
    qb_prior: float = -0.09  # an unknown QB is assumed to be this many EPA per dropback below average
    qb_prior_dropbacks: float = 260.0  # how many dropbacks of evidence that assumption is worth
    qb_points: float = 30.0  # points of spread per EPA-per-dropback gap between quarterbacks
    qb_points_total: float = 15.0
    seasons_back: int = 3
    qb_seasons_back: int = 5


# ---------------------------------------------------------------- regression helpers
def week_clock(season, week, offseason):
    """Put every week on one continuous clock so that games can be aged across seasons."""
    return (season - FIRST_PBP_SEASON) * (SEASON_WEEKS + offseason) + week


def decay_weights(rows, season, week, decay):
    now = week_clock(season, week, decay.offseason)
    age = now - week_clock(rows.season.values, rows.week.values, decay.offseason)
    return 0.5 ** (age / decay.half_life)


def _solve(design, target, weights, penalty):
    weighted = design * weights[:, None]
    return np.linalg.solve(weighted.T @ design + np.diag(penalty), weighted.T @ target)


def fit_offense_defense(offense, defense, home, y, weights, ridge, n_teams):
    """y = average + offense[o] - defense[d] + edge * home. Returns (offense, defense); higher is better."""
    rows = np.arange(len(y))
    design = np.zeros((len(y), 2 * n_teams + 2))
    design[rows, offense] = 1
    design[rows, n_teams + defense] = -1
    design[:, 2 * n_teams] = home
    design[:, 2 * n_teams + 1] = 1
    penalty = np.r_[np.full(2 * n_teams, float(ridge)), 4.0, 1e-6]
    b = _solve(design, y, weights, penalty)
    return b[:n_teams], b[n_teams : 2 * n_teams]


def fit_strength(home, away, home_field, y, weights, ridge, n_teams):
    """y = strength[home] - strength[away] + edge * home_field. Returns (strength, edge)."""
    rows = np.arange(len(y))
    design = np.zeros((len(y), n_teams + 1))
    design[rows, home] = 1
    design[rows, away] -= 1
    design[:, n_teams] = home_field
    b = _solve(design, y, weights, np.r_[np.full(n_teams, float(ridge)), 1e-3])
    return b[:n_teams], b[n_teams]


def fit_scoring(home, away, y, weights, ridge, n_teams):
    """y = average + pace[home] + pace[away]. Returns (pace, average)."""
    rows = np.arange(len(y))
    design = np.zeros((len(y), n_teams + 1))
    design[rows, home] = 1
    design[rows, away] += 1
    design[:, n_teams] = 1
    b = _solve(design, y, weights, np.r_[np.full(n_teams, float(ridge)), 0.0])
    return b[:n_teams], b[n_teams]


# ---------------------------------------------------------------- quarterbacks
def rate_quarterbacks(past, season, week, league_epa, cfg):
    """Decayed EPA per dropback versus last season's league average, shrunk toward a below-average prior."""
    weights = decay_weights(past, season, week, cfg.quarterback)
    baseline = league_epa[season - 1] if season - 1 in league_epa.index else league_epa.iloc[0]
    totals = (
        pd.DataFrame(
            {
                "id": past.id.values,
                "epa": (past.epa.values - baseline * past.dropbacks.values) * weights,
                "dropbacks": past.dropbacks.values * weights,
            }
        )
        .groupby("id")
        .sum()
    )
    return (totals.epa + cfg.qb_prior * cfg.qb_prior_dropbacks) / (totals.dropbacks + cfg.qb_prior_dropbacks)


def usual_quarterback(recent, qb_rating, season, week, decay, prior):
    """Average QB rating behind each team's recent games: what the team's other ratings already reflect."""
    frame = pd.DataFrame(
        {
            "team": recent.posteam.values,
            "rating": recent.id.map(qb_rating).fillna(prior).values,
            "weight": recent.dropbacks.values * decay_weights(recent, season, week, decay),
        }
    )
    frame["product"] = frame.rating * frame.weight
    sums = frame.groupby("team")[["product", "weight"]].sum()
    return sums["product"] / sums.weight


# ---------------------------------------------------------------- one week
def rate_week(season, week, games, team_games, qb_games, league_epa, n_teams, cfg):
    """Ratings for every game in one week, using only earlier weeks."""

    def before(table, seasons_back):
        recent = (table.season < season) & (table.season >= season - seasons_back)
        return table[recent | ((table.season == season) & (table.week < week))]

    slate = games[(games.season == season) & (games.week == week)]
    h, a = slate.home_idx.values, slate.away_idx.values
    out = slate[["game_id", "season", "week"]].copy()

    # Efficiency per play, adjusted for opponent
    past = before(team_games, cfg.seasons_back)
    decay = cfg.efficiency
    recency = decay_weights(past, season, week, decay)
    o, d, home = past.offense_idx.values, past.defense_idx.values, past.home.values
    for stat in EFFICIENCY_STATS:
        y = past[stat].fillna(past[stat].mean()).values
        off, dfn = fit_offense_defense(
            o, d, home, y, recency * (past.plays.values / 62), decay.ridge, n_teams
        )
        out[f"{stat}_diff"] = (off[h] + dfn[h]) - (off[a] + dfn[a])
        out[f"{stat}_sum"] = off[h] - dfn[h] + off[a] - dfn[a]
    off, dfn = fit_offense_defense(o, d, home, past.plays.values.astype(float), recency, decay.ridge, n_teams)
    out["plays_sum"] = off[h] - dfn[h] + off[a] - dfn[a]
    off, dfn = fit_offense_defense(o, d, home, past.special_teams.values, recency, decay.ridge * 3, n_teams)
    out["special_teams_diff"] = (off + dfn)[h] - (off + dfn)[a]

    # Points scored and allowed
    played = before(games[games.home_score.notna()], cfg.seasons_back)
    weights = decay_weights(played, season, week, cfg.points)
    ph, pa, field = played.home_idx.values, played.away_idx.values, played.home_field.values
    margin = played.result.clip(-24, 24).values.astype(float)
    strength, _ = fit_strength(ph, pa, field, margin, weights, cfg.points.ridge, n_teams)
    out["points_diff"] = strength[h] - strength[a]
    points = np.r_[played.home_score.values, played.away_score.values].astype(float)
    off, dfn = fit_offense_defense(
        np.r_[ph, pa],
        np.r_[pa, ph],
        np.r_[field, -field],
        points,
        np.r_[weights, weights],
        cfg.points.ridge,
        n_teams,
    )
    out["points_sum"] = off[h] - dfn[h] + off[a] - dfn[a]

    # What sportsbooks thought of each team in PAST weeks (never this week's line)
    lined = played[played.spread_line.notna()]
    lh, la, field = lined.home_idx.values, lined.away_idx.values, lined.home_field.values
    weights = decay_weights(lined, season, week, cfg.line)
    strength, edge = fit_strength(
        lh, la, field, lined.spread_line.values.astype(float), weights, cfg.line.ridge, n_teams
    )
    out["line_diff"] = strength[h] - strength[a] + edge * slate.home_field.values
    pace, average = fit_scoring(lh, la, lined.total_line.values, weights, cfg.line.ridge * 2, n_teams)
    out["line_sum"] = pace[h] + pace[a] + average

    # Quarterbacks: this week's starter against the QBs behind the team's recent games
    rating = rate_quarterbacks(before(qb_games, cfg.qb_seasons_back), season, week, league_epa, cfg)
    recent = qb_games[
        ((qb_games.season == season) & (qb_games.week < week)) | (qb_games.season == season - 1)
    ]
    long_run = usual_quarterback(recent, rating, season, week, cfg.efficiency, cfg.qb_prior)
    short_run = usual_quarterback(recent, rating, season, week, cfg.line, cfg.qb_prior)
    qb_home = slate.home_qb_id.map(rating).fillna(cfg.qb_prior).values
    qb_away = slate.away_qb_id.map(rating).fillna(cfg.qb_prior).values
    out["qb_home"], out["qb_away"], out["qb_diff"] = qb_home, qb_away, qb_home - qb_away
    for name, usual in (("qb_change", long_run), ("qb_change_recent", short_run)):
        out[f"{name}_home"] = qb_home - slate.home_team.map(usual).values
        out[f"{name}_away"] = qb_away - slate.away_team.map(usual).values
        out[f"{name}_diff"] = out[f"{name}_home"] - out[f"{name}_away"]
        out[f"{name}_sum"] = out[f"{name}_home"] + out[f"{name}_away"]

    # Past lines again, with each past QB's effect removed and this week's QBs put back in
    then_home = lined.home_qb_id.map(rating).fillna(cfg.qb_prior).values
    then_away = lined.away_qb_id.map(rating).fillna(cfg.qb_prior).values
    weights = decay_weights(lined, season, week, cfg.line_qb)
    y = lined.spread_line.values - cfg.qb_points * (then_home - then_away)
    strength, edge = fit_strength(lh, la, field, y, weights, cfg.line_qb.ridge, n_teams)
    out["line_qb_diff"] = (
        strength[h] - strength[a] + edge * slate.home_field.values + cfg.qb_points * (qb_home - qb_away)
    )
    weights = decay_weights(lined, season, week, Decay(cfg.line_qb_total_half_life, cfg.line_qb.offseason))
    y = lined.total_line.values - cfg.qb_points_total * (then_home + then_away)
    pace, average = fit_scoring(lh, la, y, weights, cfg.line_qb.ridge * 2, n_teams)
    out["line_qb_sum"] = pace[h] + pace[a] + average + cfg.qb_points_total * (qb_home + qb_away)
    return out


# ---------------------------------------------------------------- all weeks
def add_schedule_features(features):
    f = features
    f["rest_diff"] = (f.home_rest.clip(4, 14) - f.away_rest.clip(4, 14)).clip(-7, 7)
    f["bye_diff"] = (f.home_rest >= 13).astype(int) - (f.away_rest >= 13).astype(int)
    f["short_week_diff"] = (f.home_rest <= 5).astype(int) - (f.away_rest <= 5).astype(int)
    f["playoff"] = (f.game_type != "REG").astype(int)
    return f


def add_public_elo(features, elo):
    """Pre-game ratings from the public nfeloqb project (a continuation of FiveThirtyEight's QB Elo)."""
    renamed = {**MOVED_TEAMS, "WSH": "WAS", "LAR": "LA"}
    elo = elo[elo.season >= FIRST_RATED_SEASON]
    one, two = elo.team1.replace(renamed), elo.team2.replace(renamed)
    base = (elo.qbelo1_pre - elo.qbelo2_pre) / 25
    qb = (elo.qb1_adj - elo.qb2_adj) / 25
    listed = pd.DataFrame(
        {"gameday": elo.date, "home_team": one, "away_team": two, "elo_diff": base, "elo_qb_diff": qb}
    )
    flipped = pd.DataFrame(
        {"gameday": elo.date, "home_team": two, "away_team": one, "elo_diff": -base, "elo_qb_diff": -qb}
    )
    return features.merge(pd.concat([listed, flipped]), on=["gameday", "home_team", "away_team"], how="left")


def build_ratings(tables, starters=None, first_season=FIRST_RATED_SEASON, cfg=None):
    """One row per game with every rating the model uses.

    starters: optional {(season, week, team): quarterback id} to replace the listed starter.
    """
    cfg = cfg or RatingConfig()
    games, team_games, qb_games = tables.games.copy(), tables.team_games, tables.qb_games
    for (season, week, team), qb in (starters or {}).items():
        this_week = (games.season == season) & (games.week == week)
        games.loc[this_week & (games.home_team == team), "home_qb_id"] = qb
        games.loc[this_week & (games.away_team == team), "away_qb_id"] = qb

    teams = sorted(set(games.home_team) | set(games.away_team))
    index = {team: i for i, team in enumerate(teams)}
    games["home_idx"], games["away_idx"] = games.home_team.map(index), games.away_team.map(index)
    games["home_field"] = (games.location != "Neutral").astype(int)

    venue = games.set_index("game_id")[["home_team", "location"]]
    team_games = team_games[team_games.game_id.isin(venue.index)].copy()
    at_home = team_games.posteam == team_games.game_id.map(venue.home_team)
    neutral = team_games.game_id.map(venue.location) == "Neutral"
    team_games["home"] = np.where(neutral, 0, np.where(at_home, 1, -1))
    team_games["offense_idx"] = team_games.posteam.map(index)
    team_games["defense_idx"] = team_games.defteam.map(index)

    by_season = qb_games.groupby("season")[["epa", "dropbacks"]].sum()
    league_epa = by_season.epa / by_season.dropbacks

    weeks = games[["season", "week"]].drop_duplicates().sort_values(["season", "week"])
    rows = [
        rate_week(season, week, games, team_games, qb_games, league_epa, len(teams), cfg)
        for season, week in weeks.itertuples(index=False)
        if season >= first_season
    ]
    schedule = games.drop(columns=["season", "week", "home_idx", "away_idx"])
    features = pd.concat(rows).merge(schedule, on="game_id")
    return add_public_elo(add_schedule_features(features), tables.qb_elo)
