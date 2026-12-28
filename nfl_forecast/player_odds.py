"""Turn a projected average (say, 62 receiving yards) into the chance of reaching any number.

It looks up what really happened to players with similar projections. The history file holds
projections made season by season from earlier seasons only.
"""

import numpy as np
import pandas as pd

from .config import ASSETS_DIR

NEIGHBORS = 1500


class PlayerOdds:
    def __init__(self, history):
        self.tables = {}
        for stat in ("recy", "rec", "ruy", "pay", "patd"):
            projected = history[f"p_{stat}"]
            rows = history[projected.notna() & history[stat].notna() & (projected > 0.05)]
            groups = {"ALL": rows}
            if stat == "ruy":  # quarterbacks run very differently from backs
                groups = {"QB": rows[rows.pos == "QB"], "RB": rows[rows.pos != "QB"]}
            for name, group in groups.items():
                group = group.sort_values(f"p_{stat}")
                self.tables[stat, name] = (group[f"p_{stat}"].values, group[stat].values.astype(float))

    @classmethod
    def load(cls):
        return cls(pd.read_parquet(ASSETS_DIR / "player_calibration.parquet"))

    def at_least(self, stat, mean, mark, pos="RB"):
        group = ("QB" if pos == "QB" else "RB") if stat == "ruy" else "ALL"
        projected, actual = self.tables[stat, group]
        k = min(NEIGHBORS, len(projected) // 3)
        start = max(0, min(np.searchsorted(projected, mean) - k // 2, len(projected) - k))
        results = actual[start : start + k]
        if stat not in ("rec", "patd"):  # yards can be rescaled to the exact projection; counts can't
            results = results * (mean / projected[start : start + k])
        return float((results >= mark).mean())
