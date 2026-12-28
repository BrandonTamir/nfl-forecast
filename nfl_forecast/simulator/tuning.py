"""Tune the simulator until its averages match the projections.

The projections are good at averages but say nothing about how players' results move together. The
simulator is the reverse. So each game is simulated in rounds, and after each round the inputs are
nudged until the average score, yards, catches and touchdown chances come out as projected.
"""

import math

from . import engine as e

FORM, TEAM, UTGT, UCAR = 0.075, 0.050, 0.35, 0.40


def name_index(M):
    L = []
    for s in ("home", "away"):
        for n in [M[s]["qb"]] + [r[0] for r in M[s]["rx"]] + [r[0] for r in M[s]["rush"] if r[0] != "QB"]:
            if n not in L:
                L.append(n)
    return {n: i for i, n in enumerate(L)}


def seed_players(T, tg):
    """replace the receivers and rushers of one prepared offense with the projected ones"""
    rec = [p for p in tg["players"] if p.get("recy", 0) > 0.8 and p.get("rec", 0) > 0.1]
    tot = sum(p["recy"] for p in rec)
    oth = tg["pay"] / 0.95 - tot
    if oth > 4:
        rec = rec + [dict(name=T["name"] + " other", rec=oth / 10.5, recy=oth, atd=None)]
    cr = lambda p: min(0.92, max(0.45, p.get("ctch") or 0.66))
    T["rx"] = [(p["name"], p["rec"] / cr(p), cr(p), max(3.0, p["recy"] / p["rec"] - 0.5)) for p in rec]
    s = sum(r[1] for r in T["rx"])
    T["rx"] = [(a, b / s, c, d) for a, b, c, d in T["rx"]]
    ru = [p for p in tg["players"] if p.get("ruy", 0) > 1.5]
    old = {r[0]: r for r in T["rush"]}
    qs = old.get("QB", ("QB", 0.08, 1.0))[1]
    if ru:
        s = sum(p["ruy"] / (p.get("ypc") or 4.2) for p in ru)
        T["rush"] = [
            (
                p["name"],
                (1 - qs) * p["ruy"] / (p.get("ypc") or 4.2) / s,
                min(1.3, max(0.75, (p.get("ypc") or 4.2) / 4.3)),
            )
            for p in ru
        ] + [("QB", qs, 1.0)]
    T["rz"] = {}
    T["off_shift"] = 0.0
    T["fin"] = -0.3
    return T


def tune(M, targets, game, iters=12, n=4000, seed=11, form=FORM, team=TEAM, utgt=UTGT, ucar=UCAR):
    """targets: {'home':{'pts','pay','qb_ruy','qb_atd','players':[{'name','rec','recy','ruy','atd','ctch','ypc'}]},'away':...}"""
    for s in ("home", "away"):
        seed_players(M[s], targets[s])
    N = name_index(M)
    lam = lambda p: -math.log(1 - min(0.95, max(0.004, p)))
    for it in range(iters):
        last = it >= iters - 4
        P, TT = e.simulate(M, N, n * 3 if last else n, seed + it, game, form, team, utgt, ucar, True)
        step = 1.0 if it < 3 else (0.45 if last else 0.7)
        for o, s in enumerate(("home", "away")):
            T, tg = M[s], targets[s]
            by = {p["name"]: p for p in tg["players"]}
            q = N[T["qb"]]
            mean = lambda i, j: float(P[:, i, j].mean())
            err = tg["pts"] - float(TT[:, o, 0].mean())
            T["fin"] = min(0.9, max(-1.6, T.get("fin", -0.3) + step * err * 0.075))
            trec = sum((by[r[0]]["rec"] if r[0] in by else r[1]) for r in T["rx"] if r[0] in by)
            srec = sum(mean(N[r[0]], 10) for r in T["rx"] if r[0] in by)
            T["pass_rate"] = min(
                0.76, max(0.34, T["pass_rate"] * (max(0.5, trec) / max(0.5, srec)) ** (0.45 * step))
            )
            oth = tg["pay"] / 0.95 - sum(p.get("recy", 0) for p in tg["players"])
            rx = []
            for nm, sh, c, y in T["rx"]:
                i = N[nm]
                p = by.get(nm)
                tr, ty = (p["rec"], p["recy"]) if p else (max(0.3, oth / 10.5), max(3.0, oth))
                a = max(0.05, mean(i, 10))
                b = max(0.3, mean(i, 11))
                rx.append(
                    (
                        nm,
                        sh * min(2.0, max(0.5, (tr / a))) ** step,
                        c,
                        min(26.0, max(2.0, y * min(1.5, max(0.67, (ty / b) / (tr / a))) ** step)),
                    )
                )
                if p and p.get("atd") is not None:
                    k = float(((P[:, i, 8] + P[:, i, 12]) > 0).mean())
                    f = min(1.8, max(0.55, lam(p["atd"]) / lam(k))) ** (0.8 * step)
                    T["rz"][("rx", nm)] = min(6, max(0.12, T["rz"].get(("rx", nm), 1.0) * f))
                    T["rz"][("ru", nm)] = min(6, max(0.12, T["rz"].get(("ru", nm), 1.0) * f))
            t = sum(r[1] for r in rx)
            T["rx"] = [(a, b / t, c, d) for a, b, c, d in rx]
            ru = []
            sr = sum(max(0.3, mean(N[r[0]], 7)) for r in T["rush"] if r[0] != "QB" and r[0] in by)
            tr = sum(by[r[0]]["ruy"] for r in T["rush"] if r[0] != "QB" and r[0] in by)
            if tr > 0:
                T["ypc"] = min(6.2, max(2.8, T["ypc"] * min(1.25, max(0.8, tr / sr)) ** (0.7 * step)))
            for nm, sh, m in T["rush"]:
                if nm != "QB" and nm in by:
                    sh = (
                        sh
                        * min(1.6, max(0.6, (by[nm]["ruy"] / tr) / (max(0.3, mean(N[nm], 7)) / sr))) ** step
                    )
                ru.append((nm, sh, m))
            t = sum(r[1] for r in ru)
            T["rush"] = [(a, b / t, c) for a, b, c in ru]
            f = min(1.5, max(0.6, (tg["qb_ruy"] + 3) / (mean(q, 7) + 3))) ** step
            T["scramble"] = min(0.2, max(0.005, T["scramble"] * f))
            T["qb_run"] = max(0.8, T["qb_run"] * f**0.5)
            if tg.get("qb_atd") is not None:
                k = float((P[:, q, 8] > 0).mean())
                T["rz"][("ru", "QB")] = min(
                    8,
                    max(
                        0.1,
                        T["rz"].get(("ru", "QB"), 1.0)
                        * min(1.8, max(0.55, lam(tg["qb_atd"]) / lam(k))) ** (0.8 * step),
                    ),
                )
    return M, N
