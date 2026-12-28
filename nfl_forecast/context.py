"""What else is known before kickoff: which starters are out, and the weather.

Who is out comes only from the injury report, the roster and the 90-minute inactives list. It never
uses who ended up taking snaps. A version that did tested better, but only because it had seen the game.
"""

import re

import numpy as np
import pandas as pd

from .config import DATA_DIR, FIRST_INJURY_SEASON, FIRST_PBP_SEASON, MOVED_TEAMS
from .data import available_years

GROUPS = {
    "line": ["T", "G", "C", "OL", "OT", "OG"],
    "skill": ["WR", "TE", "RB", "HB", "FB"],
    "front": ["DE", "DT", "NT", "DL", "LB", "OLB", "ILB", "MLB", "EDGE"],
    "secondary": ["CB", "S", "SS", "FS", "DB"],
}
GROUP_OF = {position: group for group, positions in GROUPS.items() for position in positions}

REGULAR_SHARE = 0.40  # a player counts as a regular at 40% of his unit's snaps
MAX_GAMES_UNSEEN = 9  # stop counting a player as missing after this many games away
FULL_ROSTER = 30  # ignore roster lists shorter than this: they are incomplete
INDOOR_TEAMS = ["ATL", "DAL", "HOU", "IND", "ARI"]  # retractable roofs, usually closed when unlisted


# ---------------------------------------------------------------- injuries
def _availability(games, last_season, late_out):
    """(game, team) -> (ruled out, on the roster, active on game day), as sets of player ids."""
    players = pd.read_parquet(DATA_DIR / "players.parquet")
    pfr_id = players[players.pfr_id.notna()].drop_duplicates("gsis_id").set_index("gsis_id").pfr_id
    status = {}
    for year in available_years(FIRST_INJURY_SEASON, last_season, "injuries", "roster_weekly"):
        injuries = pd.read_parquet(DATA_DIR / f"injuries_{year}.parquet")
        roster = pd.read_parquet(DATA_DIR / f"roster_weekly_{year}.parquet")
        injuries["player"] = injuries.gsis_id.map(pfr_id)
        roster["player"] = roster.gsis_id.map(pfr_id).fillna(roster.pfr_id)
        for table in (injuries, roster):
            table["team"] = table.team.replace(MOVED_TEAMS)

        def by_team_week(rows):
            return {key: set(group.player.dropna()) for key, group in rows.groupby(["team", "week"])}

        ruled_out = by_team_week(injuries[injuries.report_status.isin(["Out", "Doubtful"])])
        rostered = by_team_week(roster[roster.status.isin(["ACT", "INA"])])
        active = by_team_week(roster[roster.status == "ACT"])
        for game in games[games.season == year].itertuples():
            for team in (game.home_team, game.away_team):
                key = (team, game.week)
                out = set(ruled_out.get(key, ()))
                if late_out and late_out[:2] == (year, game.week):
                    out |= {pfr_id.get(player) for player in late_out[2]}
                status[game.game_id, team] = (out, rostered.get(key), active.get(key))
    return status


def _snap_shares(last_season):
    """team -> game -> {player: (share of snaps, position group)}"""
    columns = ["game_id", "team", "pfr_player_id", "position", "offense_pct", "defense_pct"]
    years = available_years(FIRST_INJURY_SEASON, last_season, "snap_counts")
    snaps = pd.concat(
        [pd.read_parquet(DATA_DIR / f"snap_counts_{y}.parquet", columns=columns) for y in years]
    )
    snaps["team"] = snaps.team.replace(MOVED_TEAMS)
    snaps["group"] = snaps.position.map(GROUP_OF)
    snaps = snaps[snaps.group.notna() & snaps.pfr_player_id.notna()]
    offense = snaps.group.isin(["line", "skill"])
    snaps["share"] = np.where(offense, snaps.offense_pct, snaps.defense_pct).astype(float)
    snaps = snaps[snaps.share > 0]
    return {
        team: {
            game: dict(zip(g.pfr_player_id, zip(g.share, g.group, strict=True), strict=True))
            for game, g in rows.groupby("game_id")
        }
        for team, rows in snaps.groupby("team")
    }


def missing_starters(games, last_season, before_inactives=(), late_out=None):
    """Snaps lost to absent regulars, compared with what each team has recently been missing.

    before_inactives: seasons judged on the injury report alone, as if forecasting on Sunday morning.
    late_out: optional (season, week, player ids) for news that is not on the report yet.
    """
    status = _availability(games, last_season, late_out)
    snaps = _snap_shares(last_season)
    sides = [
        games[["game_id", "season", "week", side]].rename(columns={side: "team"})
        for side in ("home_team", "away_team")
    ]
    schedule = pd.concat(sides)
    schedule = schedule[schedule.season >= FIRST_INJURY_SEASON].sort_values(["season", "week"])

    rows = []
    for team, team_schedule in schedule.groupby("team"):
        current = None
        for i, game in enumerate(team_schedule.itertuples()):
            if game.season != current:  # rosters turn over, so start fresh each season
                current, usage, last_seen, group_of = game.season, {}, {}, {}
                history = {group: [] for group in GROUPS}
            ruled_out, rostered, active = status.get((game.game_id, team), (set(), None, None))

            def absent(player, listed, ruled_out=ruled_out):
                complete = listed is not None and len(listed) > FULL_ROSTER
                return player in ruled_out or (complete and player not in listed)

            row = {"game_id": game.game_id, "team": team}
            for group in GROUPS:
                known = final = 0.0  # known at forecast time / known once inactives are posted
                for player, share in usage.items():
                    if (
                        group_of[player] != group
                        or share < REGULAR_SHARE
                        or i - last_seen[player] > MAX_GAMES_UNSEEN
                    ):
                        continue
                    final += share * absent(player, active)
                    known += share * absent(player, rostered if game.season in before_inactives else active)
                past = history[group]
                if past:
                    weight = 0.5 ** (np.arange(len(past))[::-1] / 6)
                    row[group] = known - float((np.array(past) * weight).sum() / weight.sum())
                else:
                    row[group] = 0.0
                past.append(final)
            rows.append(row)

            for player, (share, group) in snaps.get(team, {}).get(game.game_id, {}).items():
                usage[player] = 0.6 * usage[player] + 0.4 * share if player in usage else share
                last_seen[player], group_of[player] = i, group
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- weather
def recorded_weather(last_season):
    """Wind and temperature from the game notes in the play-by-play."""
    frames = []
    for year in available_years(FIRST_PBP_SEASON, last_season, "pbp"):
        notes = pd.read_parquet(DATA_DIR / f"pbp_{year}.parquet", columns=["game_id", "weather"])
        notes = notes.drop_duplicates("game_id")
        wind = notes.weather.str.extract(r"(\d+)\s*mph", flags=re.I)[0]
        temperature = notes.weather.str.extract(r"Temp:?\s*(-?\d+)", flags=re.I)[0]
        notes["wind"] = pd.to_numeric(wind, errors="coerce")
        notes["temperature"] = pd.to_numeric(temperature, errors="coerce")
        frames.append(notes[["game_id", "wind", "temperature"]])
    return pd.concat(frames).set_index("game_id")


def add_context(features, missing, weather, wind_forecast=None):
    """Attach the missing-starter and weather columns. wind_forecast: optional {game_id: mph}."""
    f = features.copy()
    missing = missing.set_index(["game_id", "team"])
    for group in GROUPS:
        lookup = missing[group]
        home = pd.Series(
            [lookup.get(key, 0.0) for key in zip(f.game_id, f.home_team, strict=True)], index=f.index
        )
        away = pd.Series(
            [lookup.get(key, 0.0) for key in zip(f.game_id, f.away_team, strict=True)], index=f.index
        )
        f[f"missing_{group}_diff"] = (home - away).clip(-3, 3)

    indoors = f.roof.isin(["dome", "closed"]) | (f.roof.isna() & f.home_team.isin(INDOOR_TEAMS))
    f["dome"] = indoors.astype(int)
    wind = f.game_id.map(weather.wind)
    wind = wind.where(wind < 45).fillna(f.wind)
    if wind_forecast:
        wind = wind.fillna(f.game_id.map(wind_forecast))
    f["windy"] = np.where(indoors, 0, (wind.fillna(7) - 8).clip(0, 20))
    temperature = f.game_id.map(weather.temperature).fillna(f.temp).fillna(60)
    f["cold"] = np.where(indoors, 0, (40 - temperature).clip(0, 40))
    return f
