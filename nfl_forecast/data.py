"""Download public data and boil play-by-play down to one row per team (and per quarterback) per game."""

import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATA_DIR, FIRST_INJURY_SEASON, FIRST_PBP_SEASON, MOVED_TEAMS

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
SCHEDULE_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
QB_ELO_URL = "https://raw.githubusercontent.com/greerreNFL/nfeloqb/main/qb_elos.csv"

PBP_COLUMNS = [
    "game_id", "season", "week", "posteam", "defteam", "epa", "success", "pass", "rush", "qb_dropback", "wp",
    "special", "qb_kneel", "qb_spike", "two_point_attempt", "down", "cpoe", "id", "name",
]  # fmt: skip

GAME_KEYS = ["game_id", "season", "week", "posteam", "defteam"]

EPA_CAP = 4.5  # turnovers and huge plays are capped, because they repeat poorly
SPECIAL_TEAMS_EPA_CAP = 4.0
GARBAGE_TIME_WEIGHT = 0.35  # plays when the game is already decided count about a third


@dataclass
class Tables:
    """Everything the ratings need. Tests build small synthetic versions of these."""

    games: pd.DataFrame  # schedule, scores, betting lines, starting quarterbacks
    team_games: pd.DataFrame  # one row per offense per game
    qb_games: pd.DataFrame  # one row per quarterback per game
    qb_elo: pd.DataFrame  # public pre-game Elo ratings


# ---------------------------------------------------------------- download
def _fetch(url, path, refresh):
    if path.exists() and not refresh:
        return
    print("  downloading", path.name)
    partial = path.with_suffix(path.suffix + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
    except urllib.error.HTTPError as error:
        if error.code != 404 or not refresh:
            raise
        print("    not published yet, carrying on without it")  # normal before a season's first games
        return
    partial.replace(path)


def available_years(first, last, *names):
    """Seasons whose files have been downloaded. A new season's files appear one by one in September."""
    return [
        y
        for y in range(first, last + 1)
        if all((DATA_DIR / f"{name}_{y}.parquet").exists() for name in names)
    ]


def download(season):
    """Fetch anything missing. Files for the current season are always refreshed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _fetch(SCHEDULE_URL, DATA_DIR / "games.csv", refresh=True)
    _fetch(QB_ELO_URL, DATA_DIR / "qb_elos.csv", refresh=True)
    _fetch(f"{NFLVERSE}/players/players.parquet", DATA_DIR / "players.parquet", refresh=True)
    for year in range(FIRST_PBP_SEASON, season + 1):
        _fetch(
            f"{NFLVERSE}/pbp/play_by_play_{year}.parquet", DATA_DIR / f"pbp_{year}.parquet", year == season
        )
    for year in range(FIRST_INJURY_SEASON, season + 1):
        for folder, name in (
            ("snap_counts", "snap_counts"),
            ("injuries", "injuries"),
            ("weekly_rosters", "roster_weekly"),
        ):
            _fetch(
                f"{NFLVERSE}/{folder}/{name}_{year}.parquet",
                DATA_DIR / f"{name}_{year}.parquet",
                year == season,
            )


# ---------------------------------------------------------------- condense play-by-play
def condense_team_games(plays):
    """Efficiency of every offense in every game, with garbage time down-weighted."""
    keep = (
        ((plays["pass"] == 1) | (plays["rush"] == 1))
        & plays.epa.notna()
        & (plays.qb_kneel != 1)
        & (plays.qb_spike != 1)
        & (plays.two_point_attempt != 1)
    )
    q = plays[keep].copy()
    q["weight"] = np.where((q.wp > 0.04) & (q.wp < 0.96), 1.0, GARBAGE_TIME_WEIGHT)
    q["epa_capped"] = q.epa.clip(-EPA_CAP, EPA_CAP)

    def weighted_mean(rows, column):
        grouped = rows.assign(x=rows[column] * rows.weight).groupby(GAME_KEYS)
        return grouped.x.sum() / grouped.weight.sum()

    out = pd.DataFrame(
        {
            "epa": weighted_mean(q, "epa_capped"),
            "success": weighted_mean(q, "success"),
            "pass_epa": weighted_mean(q[q["pass"] == 1], "epa_capped"),
            "early_down": weighted_mean(q[q.down <= 2], "epa_capped"),
        }
    )
    out["plays"] = q.groupby(GAME_KEYS).size()
    special = plays[(plays.special == 1) & plays.epa.notna()]
    special = special.assign(e=special.epa.clip(-SPECIAL_TEAMS_EPA_CAP, SPECIAL_TEAMS_EPA_CAP))
    out["special_teams"] = special.groupby(GAME_KEYS).e.sum()
    out["special_teams"] = out.special_teams.fillna(0)
    return out.reset_index()


def condense_qb_games(plays):
    """Dropbacks and capped EPA for every quarterback in every game."""
    keep = (
        (plays.qb_dropback == 1)
        & plays.epa.notna()
        & plays.id.notna()
        & (plays.qb_spike != 1)
        & (plays.two_point_attempt != 1)
    )
    q = plays[keep].copy()
    q["epa_capped"] = q.epa.clip(-EPA_CAP, EPA_CAP)
    grouped = q.groupby([*GAME_KEYS, "id"])
    return grouped.agg(
        name=("name", "first"), dropbacks=("epa_capped", "size"), epa=("epa_capped", "sum")
    ).reset_index()


# ---------------------------------------------------------------- load
def load_schedule():
    games = pd.read_csv(DATA_DIR / "games.csv", low_memory=False)
    games = games[games.season >= FIRST_PBP_SEASON].copy()
    for side in ("home_team", "away_team"):
        games[side] = games[side].replace(MOVED_TEAMS)
    return games


def load_tables(season):
    """Read the downloaded files and condense play-by-play for every season up to `season`."""
    team_games, qb_games = [], []
    for year in available_years(FIRST_PBP_SEASON, season, "pbp"):
        plays = pd.read_parquet(DATA_DIR / f"pbp_{year}.parquet", columns=PBP_COLUMNS)
        team_games.append(condense_team_games(plays))
        qb_games.append(condense_qb_games(plays))
    team_games, qb_games = pd.concat(team_games), pd.concat(qb_games)
    for table in (team_games, qb_games):
        for column in ("posteam", "defteam"):
            table[column] = table[column].replace(MOVED_TEAMS)
    return Tables(
        load_schedule(), team_games, qb_games, pd.read_csv(DATA_DIR / "qb_elos.csv", low_memory=False)
    )
