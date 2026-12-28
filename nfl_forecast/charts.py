"""The two backtest figures in the README and on the results page."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from .config import DOCS_DIR

INK, MUTED, GRID, ACCENT, GRAY = "#191919", "#666666", "#e4e4e4", "#257de0", "#a3a3a3"
SIZE = (5.8, 4.6)


def _figure(title):
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "svg.fonttype": "path", "svg.hashsalt": "nfl-forecast"}
    )
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=MUTED, pad=7)
    ax.set_axisbelow(True)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=12.5, weight="bold")
    return fig, ax


def _save(fig, path):
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, facecolor="white", metadata={"Date": None})
    plt.close(fig)


def draw_accuracy(summary, path=DOCS_DIR / "accuracy.svg"):
    fig, ax = _figure(f"Winners picked, {summary['games']:,} games")
    rows = summary["overall"][::-1]
    for y, row in enumerate(rows):
        ours = row["name"] == "This model"
        value = 100 * row["accuracy"]
        ax.plot(value, y, "o", ms=11, color=ACCENT if ours else GRAY)
        label = ax.text(
            value + 0.8, y, f"{value:.1f}%", va="center", color=INK, weight="bold" if ours else "normal"
        )
        label.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_yticks(
        range(len(rows)),
        [row["name"].replace(" (", "\n(").replace("Sportsbook ", "Sportsbook\n") for row in rows],
    )
    for label in ax.get_yticklabels():
        label.set_color(INK)
    ax.set(xlim=(50, 71), ylim=(-0.6, len(rows) - 0.4))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.grid(axis="y", color=GRID)
    _save(fig, path)


def draw_reliability(summary, path=DOCS_DIR / "reliability.svg"):
    fig, ax = _figure("Stated chance against what happened")
    ax.plot([0, 100], [0, 100], color=GRAY, lw=1.2, ls=(0, (4, 3)))
    ax.text(93, 87, "perfect", color=MUTED, rotation=45, ha="center", va="center", fontsize=10)
    points = summary["reliability"]
    said, happened = [100 * p["said"] for p in points], [100 * p["happened"] for p in points]
    ax.plot(said, happened, "o-", color=ACCENT, ms=8, lw=2, mec="white", mew=1.5)
    ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(25))
        axis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.set_xlabel("Home win chance the model gave", color=MUTED, labelpad=8)
    ax.set_ylabel("How often the home team won", color=MUTED, labelpad=8)
    ax.grid(color=GRID)
    _save(fig, path)


def draw_all(summary):
    draw_accuracy(summary)
    draw_reliability(summary)
