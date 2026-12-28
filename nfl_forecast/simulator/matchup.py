"""Set up a matchup for the simulator from season stats and projections, then run it."""

import copy
import math

import numpy as np
import pandas as pd

from ..config import DATA_DIR, MOVED_TEAMS
from ..data import available_years
from . import engine, tuning

# League averages, used for the engine's sanity check and as fallbacks
LEAGUE = dict(
    comp=0.655, ypa=7.0, sack=0.068, intr=0.022, ypc_rush=4.3, pass_rate=0.57, fum_run=0.006, third_down=0.393
)  # fmt: skip
HOME_EDGE = 0.03  # home offenses gain about 3% more per play
THIRD_DOWN_SCALE = 1.6  # calibrated so that a third-down target moves the simulated rate by the same amount
QB_RUN_YARDS = 2.5
FORM_SD, TEAM_SD = 0.09, 0.065  # day-to-day swings when there are no projections to tune to
REGRESSION = dict(comp=150, ypa=150, sack=150, intr=400, ypc=100, third_down=250)  # shrinkage, in plays

PBP_COLUMNS = [
    "week", "posteam", "defteam", "play_type", "pass_attempt", "complete_pass", "sack", "interception",
    "passing_yards", "rushing_yards", "rush_attempt", "qb_scramble", "qb_kneel", "qb_spike", "qb_dropback",
    "two_point_attempt", "down", "third_down_converted", "passer_player_id", "rusher_player_id",
]  # fmt: skip


# ---------------------------------------------------------------- season stats
def _plays(season):
    p = pd.read_parquet(DATA_DIR / f"pbp_{season}.parquet", columns=PBP_COLUMNS)
    keep = p.posteam.notna() & p.play_type.isin(["pass", "run"])
    p = p[keep & (p.two_point_attempt != 1) & (p.qb_kneel != 1) & (p.qb_spike != 1)]
    return p.assign(posteam=p.posteam.replace(MOVED_TEAMS), defteam=p.defteam.replace(MOVED_TEAMS))


def _team_totals(p, by):
    throws, runs, third = p[(p.pass_attempt == 1) & (p.sack != 1)], p[p.rush_attempt == 1], p[p.down == 3]
    totals = {
        "att": throws.groupby(by).size(),
        "cmp": throws.groupby(by).complete_pass.sum(),
        "yds": throws.groupby(by).passing_yards.sum(),
        "int": throws.groupby(by).interception.sum(),
        "sacks": p[p.sack == 1].groupby(by).size(),
        "carries": runs.groupby(by).size(),
        "rush_yds": runs.groupby(by).rushing_yards.sum(),
        "dropbacks": p[p.qb_dropback == 1].groupby(by).size(),
        "plays": p.groupby(by).size(),
        "third": third.groupby(by).size(),
        "converted": third.groupby(by).third_down_converted.sum(),
    }
    out = pd.DataFrame(totals).fillna(0)
    out["att_or_sack"] = out.att + out.sacks
    return out


def _qb_totals(p):
    q = p[p.qb_dropback == 1].copy()
    q["id"] = q.passer_player_id.fillna(q.rusher_player_id)
    throws, scrambles = q[(q.pass_attempt == 1) & (q.sack != 1)], q[q.qb_scramble == 1]
    designed = p[(p.rush_attempt == 1) & (p.qb_scramble != 1)].groupby("rusher_player_id").rushing_yards
    totals = {
        "att": throws.groupby("id").size(),
        "cmp": throws.groupby("id").complete_pass.sum(),
        "yds": throws.groupby("id").passing_yards.sum(),
        "int": throws.groupby("id").interception.sum(),
        "sacks": q.groupby("id").sack.sum(),
        "dropbacks": q.groupby("id").size(),
        "scrambles": q.groupby("id").qb_scramble.sum(),
        "scramble_yds": scrambles.groupby("id").rushing_yards.sum(),
    }
    runs = pd.DataFrame({"runs": designed.size(), "run_yds": designed.sum()})
    out = pd.DataFrame(totals).join(runs).fillna(0)
    out["att_or_sack"] = out.att + out.sacks
    return out


def _shrink(value, n, prior, k):
    """Pull a rate toward a prior as if the prior were k extra plays."""
    return (value * n + prior * k) / (n + k) if n > 0 else prior


class SeasonStats:
    """Team and quarterback rates so far this season, with last season as the quarterback's prior."""

    def __init__(self, season, week):
        last = _plays(season - 1)
        now = _plays(season) if available_years(season, season, "pbp") else last.iloc[:0]
        now = now[now.week < week]
        everyone = _team_totals((now if now.week.nunique() >= 2 else last).assign(all=1), "all").iloc[0]
        self.league = {
            "comp": everyone.cmp / everyone.att,
            "ypa": everyone.yds / everyone.att,
            "sack": everyone.sacks / everyone.att_or_sack,
            "intr": everyone["int"] / everyone.att,
            "ypc_rush": everyone.rush_yds / everyone.carries,
            "third_down": everyone.converted / everyone.third,
            "pass_rate": everyone.dropbacks / everyone.plays,
            "fum_run": LEAGUE["fum_run"],
        }
        self.offense, self.defense = _team_totals(now, "posteam"), _team_totals(now, "defteam")
        self.qb_now, self.qb_last = _qb_totals(now), _qb_totals(last)

    def quarterback(self, qb_id):
        empty = pd.Series(0.0, index=self.qb_last.columns)
        now = self.qb_now.loc[qb_id] if qb_id in self.qb_now.index else empty
        last = self.qb_last.loc[qb_id] if qb_id in self.qb_last.index else empty
        return now, last


# ---------------------------------------------------------------- one offense against one defense
def _log5(offense, defense, league):
    """Combine two rates relative to the league average, on the odds scale."""
    odds = (offense / (1 - offense)) * (defense / (1 - defense)) / (league / (1 - league))
    return odds / (1 + odds)


def _rate(totals, team, top, bottom, league, k):
    if team not in totals.index or totals.loc[team, bottom] == 0:
        return league
    row = totals.loc[team]
    return _shrink(row[top] / row[bottom], row[bottom], league, k)


def _offense(stats, team, opponent, qb_id, targets, home_edge):
    lg, k = stats.league, REGRESSION
    now, last = stats.quarterback(qb_id)

    def qb_rate(top, bottom, league, weight):
        prior = (last[top] + league * 150) / (last[bottom] + 150)
        return _shrink(now[top] / now[bottom], now[bottom], prior, weight) if now[bottom] > 0 else prior

    def allowed(top, bottom, league, weight):
        return _rate(stats.defense, opponent, top, bottom, league, weight)

    comp = _log5(
        qb_rate("cmp", "att", lg["comp"], k["comp"]), allowed("cmp", "att", lg["comp"], k["comp"]), lg["comp"]
    )
    ypa = qb_rate("yds", "att", lg["ypa"], k["ypa"]) * allowed("yds", "att", lg["ypa"], k["ypa"]) / lg["ypa"]
    sack = _log5(
        qb_rate("sacks", "att_or_sack", lg["sack"], k["sack"]),
        allowed("sacks", "att_or_sack", lg["sack"], k["sack"]),
        lg["sack"],
    )
    interception = _log5(
        qb_rate("int", "att", lg["intr"], k["intr"]), allowed("int", "att", lg["intr"], k["intr"]), lg["intr"]
    )
    run_offense = _rate(stats.offense, team, "rush_yds", "carries", lg["ypc_rush"], k["ypc"])
    run_defense = allowed("rush_yds", "carries", lg["ypc_rush"], k["ypc"])
    third = _log5(
        _rate(stats.offense, team, "converted", "third", lg["third_down"], k["third_down"]),
        allowed("converted", "third", lg["third_down"], k["third_down"]),
        lg["third_down"],
    )
    if team in stats.offense.index:
        season = stats.offense.loc[team]
        pass_rate = (season.dropbacks + lg["pass_rate"] * 150) / (season.plays + 150)
    else:
        pass_rate = lg["pass_rate"]

    # designed quarterback runs, as a share of the team's carries
    both = now + last
    games = max(1.0, both.dropbacks / 33)
    qb_carries = min(8.0, both.runs / games) if both.runs > 0 else 1.2
    backs = [p for p in targets["players"] if p["ruy"] > 1.5]
    back_carries = sum(p["ruy"] / p["ypc"] for p in backs) or 20.0
    qb_share = qb_carries / (back_carries + qb_carries)
    run_scale = (run_defense / lg["ypc_rush"]) * (1 + home_edge)
    return dict(
        name=team,
        qb=targets["qb"],
        comp=comp,
        sack=sack * (1 - home_edge),
        intr=interception,
        ypa=ypa * (1 + home_edge),
        ypc=run_offense * run_defense / lg["ypc_rush"] * (1 + home_edge),
        pass_rate=pass_rate,
        fum_run=lg["fum_run"],
        pace=1.0,
        kick=0.0,
        scramble=(both.scrambles + 4.5) / (both.dropbacks + 100),
        scr_mean=(both.scramble_yds + 97.5) / (both.scrambles + 15) * run_scale,
        qb_run=(both.run_yds + 45) / (both.runs + 15) * run_scale,
        dz3=THIRD_DOWN_SCALE * (_log_odds(third) - _log_odds(lg["third_down"])),
        rx=[],
        rush=[("QB", qb_share, 1.0)],
    )


def _log_odds(p):
    return math.log(p / (1 - p))


# ---------------------------------------------------------------- running it
class SimulatedGames:
    """Results of every simulated game. `games.get("home", "pts")` or `games.get("Jared Goff", "pass_yds")`."""

    TEAM_STATS = dict(
        pts=0, pts_1h=1, yds=2, turnovers=3, plays=4, third_att=5, third_conv=6, fg=7, ot=8, def_td=9
    )

    def __init__(self, players, teams, index):
        self._players, self._teams, self._index = players, teams, index

    def __len__(self):
        return len(self._teams)

    @property
    def names(self):
        return list(self._index)

    def get(self, who, stat):
        if who in ("home", "away"):
            return self._teams[:, 0 if who == "home" else 1, self.TEAM_STATS[stat]].astype(float)
        i = self._index[who]
        if stat == "any_td":
            return (self._players[:, i, engine.RUSH_TD] + self._players[:, i, engine.REC_TD]).astype(float)
        return self._players[:, i, engine.PSTAT[stat]].astype(float)

    def home_win_probability(self):
        margin = self.get("home", "pts") - self.get("away", "pts")
        return float((margin > 0).mean() + (margin == 0).mean() / 2)


def simulate_matchup(matchup, targets=None, sims=20_000, seed=1, playoff=False):
    """matchup: {"home": offense, "away": offense}. With targets, the engine is tuned to them first."""
    matchup, game = copy.deepcopy(matchup), {"playoff": playoff}
    if targets:
        rounds, size = (12, 4000) if engine.FAST else (6, 700)
        matchup, index = tuning.tune(matchup, targets, game, n=size, iters=rounds)
        swings = (tuning.FORM, tuning.TEAM, tuning.UTGT, tuning.UCAR, True)
    else:
        index, swings = tuning.name_index(matchup), (FORM_SD, TEAM_SD, 0.0, 0.0, False)
    players, teams = engine.simulate(matchup, index, sims, seed * 1000, game, *swings)
    return SimulatedGames(players, teams, index)


def projection_targets(projections, game, side):
    """What the simulator should average for one team: score, passing yards and each player's numbers."""
    team = projections[(projections.game_id == game.game_id) & (projections.posteam == game[f"{side}_team"])]
    qb = team[team.pos == "QB"]
    if qb.empty:
        return None
    qb = qb.iloc[0]

    def number(value, default=0.0):
        return default if value != value else round(float(value), 3)

    margin = game.spread_line + 0.10 * (game.model_margin - game.spread_line)
    margin = game.model_margin if margin != margin else margin
    total = game.model_total if game.total_line != game.total_line else game.total_line
    others = team[team.pos != "QB"].sort_values("p_recy", ascending=False)
    return {
        "qb": qb.player,
        "qb_id": qb.pid,
        "pts": round((total + (margin if side == "home" else -margin)) / 2, 2),
        "pay": number(qb.p_pay),
        "qb_ruy": number(qb.p_ruy),
        "qb_atd": number(qb.p_atd),
        "players": [
            dict(
                name=p.player,
                rec=number(p.p_rec),
                recy=number(p.p_recy),
                ruy=number(p.p_ruy),
                atd=number(p.p_atd),
                ctch=number(min(0.92, max(0.45, p.ctch))),
                ypc=number(p.ypc, 4.2),
            )
            for p in others.itertuples()
        ],
    }


def simulate_game(game, projections, stats, neutral=False, playoff=False, sims=20_000, seed=1):
    """Simulate one forecast game. Players listed as questionable are assumed to play."""
    targets = {side: projection_targets(projections, game, side) for side in ("home", "away")}
    if not all(targets.values()):
        return None
    edge = 0.0 if neutral else HOME_EDGE
    home, away = targets["home"], targets["away"]
    matchup = {
        "home": _offense(stats, game.home_team, game.away_team, home["qb_id"], home, edge),
        "away": _offense(stats, game.away_team, game.home_team, away["qb_id"], away, -edge),
    }
    return simulate_matchup(matchup, targets, sims, seed, playoff)


def average_matchup():
    """Two identical league-average teams on a neutral field, for checking the engine."""

    def team(name):
        catch = LEAGUE["comp"] / (1 - LEAGUE["intr"])
        yards = LEAGUE["ypa"] / LEAGUE["comp"]
        receivers = [("WR1", 8, 0.66, 13), ("WR2", 6, 0.63, 12.5), ("TE1", 5, 0.72, 10), ("RB1", 4, 0.80, 7)]
        receivers.append(("other", 9, 0.64, 11))
        shares = np.array([r[1] for r in receivers]) / sum(r[1] for r in receivers)
        caught = sum(s * r[2] for s, r in zip(shares, receivers, strict=True))
        gained = sum(s * r[2] * r[3] for s, r in zip(shares, receivers, strict=True)) / caught
        return dict(
            name=name, qb=f"{name} QB", comp=LEAGUE["comp"], ypa=LEAGUE["ypa"], sack=LEAGUE["sack"],
            intr=LEAGUE["intr"], ypc=LEAGUE["ypc_rush"], pass_rate=LEAGUE["pass_rate"], fum_run=LEAGUE["fum_run"],
            pace=1.0, kick=0.0, scramble=0.0, scr_mean=6.0, qb_run=QB_RUN_YARDS, dz3=0.0,
            rx=[
                (f"{name} {r[0]}", s, min(0.95, catch * r[2] / caught), yards * r[3] / gained)
                for s, r in zip(shares, receivers, strict=True)
            ],
            rush=[(f"{name} RB1", 0.65, 1.0), (f"{name} RB2", 0.25, 1.0), ("QB", 0.10, 1.0)],
        )  # fmt: skip

    return {"home": team("Home"), "away": team("Away")}
