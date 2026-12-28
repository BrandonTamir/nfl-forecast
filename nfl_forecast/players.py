"""Player projections: yards, catches and touchdown chances for quarterbacks, backs and receivers.

One gradient-boosted model per stat (LightGBM). Each row is one player in one game, described only by
what happened in earlier games. Who is active comes from the roster and the injury report, never from
who ended up playing.

Short column names used below
    tgt rec recy       targets, catches, receiving yards
    car ruy            carries, rushing yards
    att cmp pay patd   passes, completions, passing yards, passing touchdowns
    tdw                rushing plus receiving touchdowns
    trz tgl tez        targets in the red zone, inside the 10, in the end zone
    crz cgl            carries in the red zone, inside the 5
    s_*                share of the team's total
    f_* l_*            fast and slow moving average of past games
    nf_* nl_*          the same, as a share of what today's active players usually get
    tm_* op_*          recent team volume / volume allowed by the opponent
    p_*                prediction (p_atd = chance of at least one touchdown)
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import DATA_DIR, FIRST_INJURY_SEASON, MOVED_TEAMS
from .data import available_years
from .player_odds import PlayerOdds

TARGETS = ("recy", "rec", "ruy", "pay", "patd", "atd")
FIRST_TRAINING_SEASON = 2019
SEEDS = (1, 2, 3)  # average a few fits to steady the numbers
KEYS = ["game_id", "season", "week", "posteam", "defteam"]
POSITIONS = {"QB": "QB", "RB": "RB", "FB": "RB", "HB": "RB", "WR": "WR", "TE": "TE"}

PBP_COLUMNS = [
    *KEYS, "pass_attempt", "complete_pass", "sack", "rusher_player_id", "receiver_player_id", "passer_player_id",
    "receiving_yards", "rushing_yards", "passing_yards", "pass_touchdown", "rush_touchdown", "air_yards",
    "yardline_100", "two_point_attempt", "qb_kneel", "interception", "play_type",
]  # fmt: skip

SHARE_STATS = ["tgt", "car", "ay", "trz", "crz", "cgl", "tgl", "tez"]
HISTORY_STATS = [
    "tgt", "rec", "recy", "car", "ruy", "s_tgt", "s_car", "s_ay", "s_trz", "s_crz", "s_cgl", "s_tgl", "s_tez",
    "snap", "tdw", "att", "pay", "patd", "int_", "cmp",
]  # fmt: skip

_CONTEXT = ["home", "spr", "tot", "imp", "qbr", "wind", "dome", "posn", "exp", "stale", "f_snap", "l_snap"]
_ROLE = ["draft", "yrs", "rk_p", "npos", "qch"]
_RECEIVING = [
    *_CONTEXT, "f_tgt", "l_tgt", "f_recy", "l_recy", "f_s_tgt", "l_s_tgt", "nf_s_tgt", "nl_s_tgt", "f_s_ay",
    "l_s_ay", "ypt", "ctch", "rk_t", "act_f_s_tgt", "act_l_s_tgt", "tm_att", "op_att", "op_pay", "opp_pos",
    "f_rec", "l_rec", *_ROLE,
]  # fmt: skip
_PASSING = [
    "home", "spr", "tot", "imp", "qbr", "oqbr", "wind", "dome", "exp", "f_att", "l_att", "f_pay", "l_pay",
    "l_patd", "l_cmp", "tm_att", "op_att", "op_pay", "tm_pay", "act_f_s_tgt", *_ROLE,
]  # fmt: skip
FEATURES = {
    "recy": _RECEIVING,
    "rec": _RECEIVING,
    "pay": _PASSING,
    "patd": _PASSING,
    "ruy": [
        *_CONTEXT, "f_car", "l_car", "f_ruy", "l_ruy", "f_s_car", "l_s_car", "nf_s_car", "nl_s_car", "ypc",
        "rk_c", "act_f_s_car", "act_l_s_car", "tm_car", "op_car", "op_ruy", "isqb", *_ROLE,
    ],
    "atd": [
        *_CONTEXT, "nf_s_tgt", "nl_s_tgt", "nf_s_car", "nl_s_car", "nf_s_crz", "nl_s_crz", "nf_s_cgl",
        "nl_s_cgl", "nf_s_trz", "nl_s_trz", "nf_s_tez", "nl_s_tez", "nl_s_tgl", "l_tdw", "f_tdw", "isqb",
        "rk_t", "rk_c", *_ROLE, "opt_pos",
    ],
}  # fmt: skip


# ---------------------------------------------------------------- what happened in past games
def box_scores(last_season):
    """Every player's production in every game. Returns (table, stat columns)."""
    seasons = []
    for year in available_years(FIRST_INJURY_SEASON, last_season, "pbp"):
        p = pd.read_parquet(DATA_DIR / f"pbp_{year}.parquet", columns=PBP_COLUMNS)
        p = p[(p.two_point_attempt != 1) & p.posteam.notna() & p.play_type.isin(["pass", "run", "qb_kneel"])]
        p["red_zone"] = (p.yardline_100 <= 20).astype(float)
        p["inside_10"] = (p.yardline_100 <= 10).astype(float)
        p["inside_5"] = (p.yardline_100 <= 5).astype(float)
        p["end_zone"] = (p.air_yards >= p.yardline_100).astype(float)
        p["real_carry"] = (p.qb_kneel != 1).astype(float)
        throws = p[(p.pass_attempt == 1) & (p.sack != 1)]

        receiving = throws.groupby([*KEYS, "receiver_player_id"]).agg(
            tgt=("pass_attempt", "sum"),
            rec=("complete_pass", "sum"),
            recy=("receiving_yards", "sum"),
            ay=("air_yards", "sum"),
            trz=("red_zone", "sum"),
            tgl=("inside_10", "sum"),
            tez=("end_zone", "sum"),
            rectd=("pass_touchdown", "sum"),
        )
        rushing = p.groupby([*KEYS, "rusher_player_id"]).agg(
            car=("real_carry", "sum"),
            ruy=("rushing_yards", "sum"),
            crz=("red_zone", "sum"),
            cgl=("inside_5", "sum"),
            rutd=("rush_touchdown", "sum"),
        )
        passing = throws.groupby([*KEYS, "passer_player_id"]).agg(
            att=("pass_attempt", "sum"),
            cmp=("complete_pass", "sum"),
            pay=("passing_yards", "sum"),
            patd=("pass_touchdown", "sum"),
            int_=("interception", "sum"),
        )
        merged = None
        for table in (receiving, rushing, passing):
            table = table.reset_index().rename(columns={table.index.names[-1]: "pid"})
            merged = table if merged is None else merged.merge(table, on=[*KEYS, "pid"], how="outer")
        seasons.append(merged)
    box = pd.concat(seasons)
    stats = [column for column in box.columns if column not in (*KEYS, "pid")]
    box[stats] = box[stats].fillna(0)
    for side in ("posteam", "defteam"):
        box[side] = box[side].replace(MOVED_TEAMS)
    return box, stats


def snap_shares(last_season):
    players = pd.read_parquet(DATA_DIR / "players.parquet")
    to_gsis = players[players.pfr_id.notna()].drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    seasons = []
    for year in available_years(FIRST_INJURY_SEASON, last_season, "snap_counts"):
        s = pd.read_parquet(DATA_DIR / f"snap_counts_{year}.parquet")
        seasons.append(s[(s.offense_snaps > 0) & s.position.isin(list(POSITIONS))])
    snaps = pd.concat(seasons)
    snaps["pid"] = snaps.pfr_player_id.map(to_gsis)
    snaps = snaps[snaps.pid.notna()].drop_duplicates(["game_id", "pid"])
    return snaps.rename(columns={"offense_pct": "snap"})[["game_id", "pid", "snap"]]


def carry_forward(roster, week):
    """If this week's roster is not posted yet, start from the latest one, with last week's inactives back."""
    if roster.empty or (roster.week == week).any():
        return roster
    latest = roster[roster.week == roster.week[roster.week < week].max()]
    return pd.concat([roster, latest.assign(week=week, status=latest.status.replace("INA", "ACT"))])


def active_players(last_season, week):
    """Everyone rostered each week, and whether he was available (`live`)."""
    columns = [
        "season", "week", "team", "position", "status", "full_name", "gsis_id", "draft_number", "entry_year",
    ]  # fmt: skip
    seasons = []
    for year in available_years(FIRST_INJURY_SEASON, last_season, "roster_weekly", "injuries"):
        roster = pd.read_parquet(DATA_DIR / f"roster_weekly_{year}.parquet", columns=columns)
        report = pd.read_parquet(
            DATA_DIR / f"injuries_{year}.parquet", columns=["week", "gsis_id", "report_status"]
        )
        if year == last_season:
            roster = carry_forward(roster, week)
        roster["pos"] = roster.position.map(POSITIONS)
        roster = roster[roster.pos.notna() & roster.gsis_id.notna()]
        report = report[report.report_status.isin(["Out", "Doubtful"])]
        ruled_out = set(zip(report.week, report.gsis_id, strict=True))
        out = np.array([key in ruled_out for key in zip(roster.week, roster.gsis_id, strict=True)])
        roster["live"] = (roster.status == "ACT") & ~out
        seasons.append(roster)
    roster = pd.concat(seasons).drop_duplicates(["season", "week", "gsis_id"])
    roster["posteam"] = roster.team.replace(MOVED_TEAMS)
    return roster.rename(columns={"gsis_id": "pid", "full_name": "player"})


def player_games(box, games, last_season, week, late_news=None):
    """One row per player per game: everyone available, plus unlisted call-ups (kept only as history).

    late_news: optional (season, week, names out, names in), names in lower case.
    """
    roster = active_players(last_season, week)
    if late_news:
        season, week, out, back = late_news
        this_week, name = (roster.season == season) & (roster.week == week), roster.player.str.lower()
        roster.loc[this_week & name.isin(out), "live"] = False
        roster.loc[this_week & name.isin(back), "live"] = True

    schedule = games.reset_index()[["game_id", "season", "week", "home_team", "away_team"]]
    sides = pd.concat(
        [
            schedule.rename(columns={"home_team": "posteam", "away_team": "defteam"}),
            schedule.rename(columns={"away_team": "posteam", "home_team": "defteam"}),
        ]
    )
    about = ["pid", "pos", "player", "draft_number", "entry_year"]
    listed = roster[roster.live].merge(sides, on=["season", "week", "posteam"])[[*KEYS, *about]]
    listed["live"] = True

    produced = box.merge(snap_shares(last_season), on=["game_id", "pid"], how="outer")
    produced = produced[produced.game_id.isin(games.index)]
    produced["season"] = produced.game_id.str[:4].astype(int)
    produced["week"] = produced.game_id.map(games.week)
    team_of = roster.set_index(["season", "week", "pid"]).posteam
    keys = zip(produced.season, produced.week, produced.pid, strict=True)
    produced["posteam"] = produced.posteam.fillna(
        pd.Series([team_of.get(k) for k in keys], index=produced.index)
    )
    produced = produced[produced.posteam.notna()]

    table = listed.merge(
        produced.drop(columns=["season", "week", "posteam", "defteam"]).assign(played=True),
        on=["game_id", "pid"],
        how="left",
    )
    extra = produced.merge(listed[["game_id", "pid"]], on=["game_id", "pid"], how="left", indicator=True)
    extra = extra[extra._merge == "left_only"].drop(columns="_merge")
    latest = roster.drop_duplicates("pid", keep="last").set_index("pid")
    for column in about[1:]:
        extra[column] = extra.pid.map(latest[column])
    extra["live"], extra["played"] = False, True
    opponent = sides.set_index(["game_id", "posteam"]).defteam
    extra["defteam"] = [opponent.get(k) for k in zip(extra.game_id, extra.posteam, strict=True)]
    table = pd.concat([table, extra[extra.pos.notna() & extra.defteam.notna()]])
    table["played"] = table.played.eq(True)
    return table.drop_duplicates(["game_id", "pid"]).reset_index(drop=True)


# ---------------------------------------------------------------- features
def _past_average(values, half_life):
    """Decayed average of earlier rows only: shift(1) is what keeps today's game out of it."""
    return values.ewm(halflife=half_life, ignore_na=True).mean().shift(1)


def add_features(table, stats, games):
    u = table.copy()
    u.loc[u.played, stats] = u.loc[u.played, stats].fillna(0)
    u.loc[~u.played, [*stats, "snap"]] = np.nan
    u["order"] = u.season * 100 + u.week
    u = u.sort_values(["order", "game_id", "posteam", "pid"]).reset_index(drop=True)

    # each player's own history
    team_total = u.groupby(["game_id", "posteam"])[SHARE_STATS].transform("sum")
    for stat in SHARE_STATS:
        total = team_total[stat]
        share = np.where(total > 0, u[stat] / total.replace(0, np.nan), 0)
        u[f"s_{stat}"] = np.where(u.played, share, np.nan)
    u["tdw"] = u.rectd + u.rutd
    by_player = u.groupby("pid", sort=False)
    for half_life, prefix in ((3, "f"), (12, "l")):
        averages = by_player[HISTORY_STATS].transform(lambda s, h=half_life: _past_average(s, h))
        u = pd.concat([u, averages.add_prefix(f"{prefix}_")], axis=1)
    by_player = u.groupby("pid", sort=False)
    u["played_int"] = u.played.astype(int)
    u["exp"] = by_player.played_int.cumsum() - u.played_int  # games of experience in the data
    recent = by_player[["tgt", "recy", "car", "ruy", "rec"]].transform(
        lambda s: s.fillna(0).shift(1).rolling(24, min_periods=1).sum()
    )
    u["ypt"] = (recent.recy + 7.3 * 25) / (recent.tgt + 25)
    u["ypc"] = (recent.ruy + 4.2 * 50) / (recent.car + 50)
    u["ctch"] = (recent.rec + 0.66 * 25) / (recent.tgt + 25)
    u["last_played"] = u.order.where(u.played)
    last = u.groupby("pid", sort=False).last_played.transform(lambda s: s.ffill().shift(1))
    u["stale"] = (u.order - last).clip(0, 120).fillna(130)
    u["draft"], u["yrs"] = u.draft_number.fillna(270), u.season - u.entry_year

    # who is worth projecting: regulars, high draft picks early on, and the starting quarterback
    at_home = u.game_id.map(games.home_team) == u.posteam
    starter = np.where(at_home, u.game_id.map(games.home_qb_id), u.game_id.map(games.away_qb_id))
    u["isqb"] = (u.pid == starter).astype(int)
    u["use"] = u.live & ((u.f_snap.fillna(0) >= 0.12) | ((u.exp <= 2) & (u.draft <= 130)))
    u.loc[u.pos == "QB", "use"] = False
    u.loc[u.isqb == 1, "use"] = True

    # role among the players who are active today
    active = u.use.astype(float)
    side = [u.game_id, u.posteam]
    for stat in ("s_tgt", "s_car", "s_crz", "s_cgl", "s_trz", "s_tez", "s_tgl"):
        for prefix in ("f", "l"):
            column = f"{prefix}_{stat}"
            total = (u[column].fillna(0) * active).groupby(side).transform("sum")
            u[f"n{column}"] = u[column].fillna(0) / total.clip(lower=0.35)
            if stat in ("s_tgt", "s_car"):
                u[f"act_{column}"] = total

    def rank(column, groups):
        return (u[column].fillna(0) * active).groupby(groups).rank(ascending=False, method="min")

    u["rk_t"], u["rk_c"] = rank("f_s_tgt", side), rank("f_s_car", side)
    u["rk_p"] = rank("f_snap", [*side, u.pos])
    u["npos"] = active.groupby([*side, u.pos]).transform("sum")

    # recent volume of the team and of the opponent's defense
    volume = (
        u[u.played]
        .groupby(["game_id", "posteam"])[["att", "pay", "car", "ruy"]]
        .sum(min_count=1)
        .reset_index()
    )
    team = u[["game_id", "posteam", "defteam", "order"]].drop_duplicates(["game_id", "posteam"])
    team = team.merge(volume, on=["game_id", "posteam"], how="left").sort_values("order")

    def recent_average(column, by, half_life):
        return team.groupby(by)[column].transform(lambda s: _past_average(s, half_life))

    for stat in ("att", "car", "pay", "ruy"):
        team[f"tm_{stat}"] = recent_average(stat, "posteam", 5)
        team[f"op_{stat}"] = recent_average(stat, "defteam", 6)
    for pos in ("RB", "WR", "TE"):
        group = u[u.played & (u.pos == pos)].groupby(["game_id", "posteam"])
        allowed = group.agg(yards=("recy", "sum"), touchdowns=("tdw", "sum")).reset_index()
        team = team.merge(allowed, on=["game_id", "posteam"], how="left")
        team[f"opp_{pos}"] = recent_average("yards", "defteam", 8)
        team[f"opt_{pos}"] = recent_average("touchdowns", "defteam", 8)
        team = team.drop(columns=["yards", "touchdowns"])
    keep = [c for c in team.columns if c.startswith(("tm_", "op_", "opp_", "opt_"))]
    u = u.merge(team[["game_id", "posteam", *keep]], on=["game_id", "posteam"], how="left")
    position = [u.pos == "RB", u.pos == "WR", u.pos == "TE"]
    for column in ("opp", "opt"):
        u[f"{column}_pos"] = np.select(position, [u[f"{column}_{p}"] for p in ("RB", "WR", "TE")], np.nan)

    # the game itself
    at_home = u.game_id.map(games.home_team) == u.posteam

    def own(home, away):
        return np.where(at_home, u.game_id.map(games[home]), u.game_id.map(games[away]))

    spread = u.game_id.map(games.spread_line)
    u["home"] = at_home.astype(int)
    u["spr"] = np.where(at_home, spread, -spread)
    u["tot"] = u.game_id.map(games.total_line)
    u["imp"] = u.tot / 2 + u.spr / 2  # points this team is expected to score
    u["qbr"], u["oqbr"] = own("qb_home", "qb_away"), own("qb_away", "qb_home")
    u["qch"] = own("qb_change_recent_home", "qb_change_recent_away")
    u["wind"], u["dome"] = u.game_id.map(games.windy), u.game_id.map(games.dome)
    u["posn"] = u.pos.map({"QB": 0, "RB": 1, "WR": 2, "TE": 3})
    u["atd"] = np.where(u.played, (u.tdw > 0).astype(float), np.nan)
    return u


# ---------------------------------------------------------------- models
def make_model(target, seed):
    common = dict(
        subsample=0.8, subsample_freq=1, reg_lambda=10, verbose=-1, n_jobs=2, random_state=seed,
        learning_rate=0.03, colsample_bytree=0.6, n_estimators=350, num_leaves=15, min_child_samples=120,
    )  # fmt: skip
    if target in ("pay", "patd"):
        return lgb.LGBMRegressor(**{**common, "n_estimators": 160, "num_leaves": 7, "min_child_samples": 60})
    if target in ("recy", "rec"):
        settings = {**common, "n_estimators": 600, "learning_rate": 0.015}
        return lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.2, **settings)
    small = {
        **common,
        "n_estimators": 220,
        "num_leaves": 8,
        "min_child_samples": 200,
        "colsample_bytree": 0.4,
    }
    if target == "ruy":
        return lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.2, **small)
    return lgb.LGBMClassifier(**small)


def eligible(u, target):
    starting_qb = u.isqb == 1
    if target in ("pay", "patd"):
        return starting_qb & (u.pos == "QB")
    if target in ("recy", "rec"):
        return u.pos.isin(["RB", "WR", "TE"])
    if target == "ruy":
        return (u.pos == "RB") | ((u.pos == "QB") & starting_qb)
    return u.pos.isin(["RB", "WR", "TE"]) | starting_qb


def predict_week(u, season, week, targets=TARGETS, seeds=SEEDS):
    """Train on everything before this week, predict this week."""
    now = season * 100 + week
    for target in targets:
        usable = eligible(u, target) & u.use & u.tot.notna()
        past = (u.order < now) & (u.season >= FIRST_TRAINING_SEASON) & u.played & u[target].notna()
        train, test = u[usable & past], u.index[usable & (u.order == now)]
        total = 0
        for seed in seeds:
            fitted = make_model(target, seed).fit(train[FEATURES[target]], train[target].clip(lower=0))
            rows = u.loc[test, FEATURES[target]]
            total = total + (
                fitted.predict_proba(rows)[:, 1] if target == "atd" else fitted.predict(rows).clip(0)
            )
        u.loc[test, f"p_{target}"] = total / len(seeds)
    return u[(u.order == now) & u.use]


def project_players(features, forecasts, season, week, late_news=None):
    """Projections for every active skill player this week, given the game forecasts."""
    games = features.set_index("game_id")
    order = games.season * 100 + games.week
    games = games[(games.season >= FIRST_INJURY_SEASON) & (order <= season * 100 + week)].copy()
    # score projections come from the blended forecast: 90% line, 10% model, or the model if there is no line
    f = forecasts.set_index("game_id")
    margin = (f.spread_line + 0.10 * (f.model_margin - f.spread_line)).fillna(f.model_margin)
    games.loc[f.index, "spread_line"] = margin
    games.loc[f.index, "total_line"] = f.total_line.fillna(f.model_total)

    box, stats = box_scores(season)
    box = box[box.season * 100 + box.week < season * 100 + week]
    table = player_games(box, games, season, week, late_news)
    table.loc[(table.season == season) & (table.week == week), "played"] = False
    return predict_week(add_features(table, stats, games), season, week)


def readable(projections):
    """The projections as a plain table, with the chance of reaching common marks."""
    odds = PlayerOdds.load()
    p = projections
    out = p[["game_id", "posteam", "player", "pos"]].rename(columns={"posteam": "team"})
    names = {
        "pay": "pass_yards",
        "patd": "pass_tds",
        "recy": "rec_yards",
        "rec": "catches",
        "ruy": "rush_yards",
    }
    for short, name in names.items():
        out[name] = p[f"p_{short}"].round(1)
    out["touchdown_chance"] = p.p_atd.round(3)
    for name, stat, mark in (
        ("pass_250", "pay", 250),
        ("rec_50", "recy", 50),
        ("rush_50", "ruy", 50),
    ):
        out[f"{name}_chance"] = [
            round(odds.at_least(stat, mean, mark, pos), 3) if mean == mean else np.nan
            for mean, pos in zip(p[f"p_{stat}"], p.pos, strict=True)
        ]
    return out.sort_values(["game_id", "team", "pos", "rec_yards"], ascending=[True, True, True, False])
