"""Publish the results: the web page in docs/ and the live-record block in the README."""

import html
import json
import os

import pandas as pd

from .config import ASSETS_DIR, DOCS_DIR, RESULTS_DIR, ROOT
from .forecast import EASTERN
from .live import UPCOMING_FILE, summarize, write_csv

START, END = "<!-- live-record:start -->", "<!-- live-record:end -->"
RECENT_GAMES = 20


def _clock(moment):
    local = moment.astimezone(EASTERN)
    return f"{local:%a, %b} {local.day}, {local.hour % 12 or 12}:{local:%M} {local:%p} ET"


def _pick(home, away, home_chance):
    """(team, its chance)"""
    return (home, home_chance) if home_chance >= 0.5 else (away, 1 - home_chance)


def _line(home, away, margin):
    if margin != margin:
        return "–"
    if abs(margin) < 0.05:
        return "Even"
    return f"{home if margin > 0 else away} by {abs(margin):.1f}"


def _table(headers, rows, classes=""):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table class="{classes}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def upcoming_table(forecasts):
    if forecasts is None or forecasts.empty:
        return "<p>No games on the schedule right now.</p>"
    rows = []
    for g in forecasts.itertuples():
        team, chance = _pick(g.home_team, g.away_team, g.model_home_win)
        market = g.market_home_win if team == g.home_team else 1 - g.market_home_win
        rows.append(
            [
                _clock(g.kickoff_utc),
                f"<b>{g.away_team} at {g.home_team}</b><small>{html.escape(str(g.away_qb_name))}, {html.escape(str(g.home_qb_name))}</small>",
                f"<b>{team} {chance:.0%}</b>",
                _line(g.home_team, g.away_team, g.model_margin),
                "–" if market != market else f"{team} {market:.0%}",
                _line(g.home_team, g.away_team, g.spread_line),
            ]
        )
    return _table(["Kickoff", "Game", "Model pick", "Model margin", "Market chance", "Betting line"], rows)


def graded_table(graded):
    if graded.empty:
        return "<p>No forecast has been graded yet. Finished games show up here the morning after.</p>"
    rows = []
    for g in graded.sort_values("kickoff_utc", ascending=False).head(RECENT_GAMES).itertuples():
        team, chance = _pick(g.home_team, g.away_team, g.model_home_win)
        winner = g.home_team if g.result > 0 else g.away_team
        verdict = "Tie" if g.result == 0 else ("Right" if team == winner else "Wrong")
        rows.append(
            [
                _clock(g.kickoff_utc),
                f"<b>{g.away_team} {g.away_score:.0f}, {g.home_team} {g.home_score:.0f}</b>",
                f"{team} {chance:.0%}",
                verdict,
                _clock(g.logged_at_utc),
            ]
        )
    return _table(["Kickoff", "Final", "Model pick", "Result", "Forecast logged"], rows)


def record_text(record):
    if not record["games"] or "model" not in record:
        return "0 – 0", "The live record starts with the first graded game."
    model, line = record["model"], record["closing_line"]
    detail = (
        f"Brier score {model['brier']:.3f}, against {line['brier']:.3f} for the closing line, "
        f"which went {line['right']} – {line['wrong']} on the same games. Lower is better."
    )
    return f"{model['right']} – {model['wrong']}", detail


def readme_block(record, now):
    if not record["games"] or "model" not in record:
        text = "The live log has started. The record shows up here once the first logged game is final."
    else:
        model, line = record["model"], record["closing_line"]
        text = (
            f"| Since {record['since']} | Record | Brier score | Margin error |\n|---|---|---|---|\n"
            f"| This model | {model['right']}-{model['wrong']} | {model['brier']:.4f} | {model['margin_error']} |\n"
            f"| Closing line | {line['right']}-{line['wrong']} | {line['brier']:.4f} | {line['margin_error']} |"
        )
    return f"{START}\n{text}\n\nUpdated {now:%Y-%m-%d}.\n{END}"


def publish(forecasts, graded, now, root=ROOT):
    if forecasts is not None:
        write_csv(forecasts, UPCOMING_FILE)
    record = summarize(graded)
    backtest = json.loads((RESULTS_DIR / "backtest.json").read_text(encoding="utf-8"))
    by_name = {row["name"]: row for row in backtest["overall"]}
    big, detail = record_text(record)
    repo = os.environ.get("GITHUB_REPOSITORY")
    week = ""
    if forecasts is not None and not forecasts.empty:
        week = (
            f'<p class="muted">{forecasts.season.iloc[0]} season, week {forecasts.week.iloc[0]}. These can still move '
            "with injury news. The last forecast logged before kickoff is the one that counts.</p>\n"
        )
    values = {
        "RECORD": big,
        "RECORD_DETAIL": detail,
        "WEEK": week,
        "UPCOMING": upcoming_table(forecasts),
        "GRADED": graded_table(graded),
        "BACKTEST_GAMES": f"{backtest['games']:,}",
        "FIRST_SEASON": str(backtest["seasons"][0]),
        "MODEL_ACCURACY": f"{by_name['This model']['accuracy']:.1%}",
        "LINE_ACCURACY": f"{by_name['Sportsbook closing line']['accuracy']:.1%}",
        "UPDATED": _clock(pd.Timestamp(now)),
        "SOURCE": f'<a href="https://github.com/{repo}">Code and full log on GitHub</a>' if repo else "",
    }
    page = (ASSETS_DIR / "page.html").read_text(encoding="utf-8")
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", value)
    DOCS_DIR.mkdir(exist_ok=True)
    (DOCS_DIR / "index.html").write_text(page, encoding="utf-8", newline="\n")

    readme = root / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        if START in text and END in text:
            before, rest = text.split(START, 1)
            after = rest.split(END, 1)[1]
            readme.write_text(before + readme_block(record, now) + after, encoding="utf-8", newline="\n")
