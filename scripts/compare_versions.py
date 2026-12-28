"""Run every October draft on the same past games, so the changelog can show what each one gained.

    python scripts/compare_versions.py --seasons 2025 2026

The drafts were filled in by hand, one matchup at a time. Here the same inputs are filled in
automatically from each team's stats before that week, so the only thing that differs is the code.
Each draft is read straight from its Git tag.
"""

import argparse
import json
import subprocess
import sys
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from nfl_forecast import data
from nfl_forecast.config import RESULTS_DIR, ROOT
from nfl_forecast.simulator.matchup import SeasonStats

DRAFTS = {"draft-1": "Draft 1", "draft-2": "Draft 2", "draft-3": "Draft 3", "draft-4": "Draft 4"}
RECEIVERS = [
    ("WR1", 8, 0.66, 13),
    ("WR2", 6, 0.63, 12.5),
    ("TE1", 5, 0.72, 10),
    ("RB1", 4, 0.80, 7),
    ("other", 9, 0.64, 11),
]


def load_draft(tag):
    source = subprocess.run(
        ["git", "show", f"{tag}:nfl_sim.py"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    module = types.ModuleType(tag.replace("-", "_"))
    exec(compile(source.stdout, tag, "exec"), module.__dict__)
    return module


def team_block(stats, team, qb_id):
    """One team in the matchup format that the drafts read. Keys a draft doesn't know are ignored."""
    league = stats.league
    now, last = stats.quarterback(qb_id)

    def qb(top, bottom, average):
        prior = (last[top] + average * 150) / (last[bottom] + 150)
        value = now[top] / now[bottom] if now[bottom] else prior
        return {"value": float(value), "n": int(now[bottom]), "prior": float(prior)}

    def rate(table, top, bottom, average):
        if team not in table.index or not table.loc[team, bottom]:
            return {"value": float(average), "n": 0}
        return {
            "value": float(table.loc[team, top] / table.loc[team, bottom]),
            "n": int(table.loc[team, bottom]),
        }

    offense, defense, both = stats.offense, stats.defense, now + last
    pass_rate = league["pass_rate"]
    if team in offense.index:
        season = offense.loc[team]
        pass_rate = (season.dropbacks + pass_rate * 150) / (season.plays + 150)
    return {
        "name": team,
        "offense": {
            "qb": f"{team} QB",
            "comp": qb("cmp", "att", league["comp"]),
            "ypa": qb("yds", "att", league["ypa"]),
            "sack_rate": qb("sacks", "att_or_sack", league["sack"]),
            "int_rate": qb("int", "att", league["intr"]),
            "ypc_rush": rate(offense, "rush_yds", "carries", league["ypc_rush"]),
            "pass_rate": float(pass_rate),
            "third_down": rate(offense, "converted", "third", league["third_down"]),
            "scramble_rate": float((both.scrambles + 4.5) / (both.dropbacks + 100)),
            "scramble_ypc": float((both.scramble_yds + 97.5) / (both.scrambles + 15)),
        },
        "defense": {
            "comp_allowed": rate(defense, "cmp", "att", league["comp"]),
            "ypa_allowed": rate(defense, "yds", "att", league["ypa"]),
            "sack_rate": rate(defense, "sacks", "att_or_sack", league["sack"]),
            "int_rate": rate(defense, "int", "att", league["intr"]),
            "ypc_allowed": rate(defense, "rush_yds", "carries", league["ypc_rush"]),
            "third_down_allowed": rate(defense, "converted", "third", league["third_down"]),
        },
        "receivers": [
            {"name": f"{team} {n}", "targets": t, "catch_rate": c, "ypr": y} for n, t, c, y in RECEIVERS
        ],
        "rushers": [
            {"name": f"{team} RB1", "share": 0.65},
            {"name": f"{team} RB2", "share": 0.25},
            {"name": "QB", "share": 0.10},
        ],
    }


def matchups(season):
    games = data.load_schedule()
    games = games[(games.season == season) & games.result.notna() & games.spread_line.notna()]
    for week, slate in games.groupby("week"):
        stats = SeasonStats(season, week)
        for g in slate.itertuples():
            yield (
                g.game_id,
                {
                    "league": {k: float(v) for k, v in stats.league.items()},
                    "game": {
                        "home_field": 0.0 if g.location == "Neutral" else 0.03,
                        "playoff": g.game_type != "REG",
                    },
                    "home": team_block(stats, g.home_team, g.home_qb_id),
                    "away": team_block(stats, g.away_team, g.away_qb_id),
                },
            )


def play(job):
    tag, configs, sims = job
    draft, rows = load_draft(tag), []
    for game_id, config in configs:
        known = {
            k: v for k, v in config["league"].items() if k in draft.LEAGUE
        }  # third downs came with draft 4
        games, _ = draft.run({**config, "league": known}, sims, 1)
        home, away = draft.arr(games, "home|pts"), draft.arr(games, "away|pts")
        win = float((home > away).mean() + (home == away).mean() / 2)
        rows.append((game_id, tag, win, float((home - away).mean()), float((home + away).mean())))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seasons", type=int, nargs="+", default=[2025, 2026])
    parser.add_argument("--sims", type=int, default=2000, help="simulated games per matchup")
    args = parser.parse_args()
    configs = [m for season in args.seasons for m in matchups(season)]
    print(f"{len(configs)} games, {args.sims:,} simulations each, {len(DRAFTS)} drafts", flush=True)
    jobs = [(tag, configs[i : i + 40], args.sims) for tag in DRAFTS for i in range(0, len(configs), 40)]
    rows = []
    with ProcessPoolExecutor() as pool:
        for done, part in enumerate(pool.map(play, jobs), 1):
            rows += part
            print(f"  {done}/{len(jobs)}", end="\r", file=sys.stderr, flush=True)
    drafts = pd.DataFrame(rows, columns=["game_id", "version", "win", "margin", "total"])

    final = pd.read_csv(RESULTS_DIR / "backtest_games.csv").set_index("game_id")
    final["total"] = final.home_score + final.away_score
    summary = []

    def add(name, win, margin, total=None):
        table = pd.DataFrame({"win": win, "margin": margin}).join(
            final[["home_won", "home_score", "away_score"]], how="inner"
        )
        decided = table[table.home_won != 0.5]
        result = table.home_score - table.away_score
        summary.append(
            {
                "version": name,
                "games": len(table),
                "right": int(((decided.margin > 0) == (decided.home_won == 1)).sum()),
                "decided": len(decided),
                "brier": round(float(((table.win - table.home_won) ** 2).mean()), 4),
                "margin_error": round(float((table.margin - result).abs().mean()), 2),
                "average_total": None if total is None else round(float(total.mean()), 1),
            }
        )

    for tag, name in DRAFTS.items():
        d = drafts[drafts.version == tag].set_index("game_id")
        add(name, d.win, d.margin, d.total)
    same = final.loc[final.index.intersection(drafts.game_id.unique())]
    add("Current model", same.model_win, same.model_margin)
    add("Sportsbook closing line", same.line_win, same.line_margin)
    out = {
        "seasons": args.seasons,
        "sims": args.sims,
        "actual_average_total": round(float(same.total.mean()), 1),
        "versions": summary,
    }
    (RESULTS_DIR / "versions.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))
    print("Actual average total:", np.round(same.total.mean(), 1))


if __name__ == "__main__":
    main()
