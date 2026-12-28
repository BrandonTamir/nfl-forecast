"""Play-by-play simulator: plays a matchup out snap by snap, thousands of times.

Each simulated game tracks down, distance, field position, clock, timeouts and score, and makes the
usual decisions: run or pass, go for it, kick, punt, kneel, hurry up. That gives what a formula can't:
how results move together (a quarterback's big day is also his receiver's).

The hot loop is plain numeric Python compiled by numba, about 30 times faster than without it.
If numba is missing it still runs, just slowly.

Randomness on top of the plays: every offense has better and worse days (`form`, `team`), and each
player's share of targets and carries swings from game to game (`utgt`, `ucar`).
"""

import math

import numpy as np

try:
    from numba import njit

    FAST = True
except Exception:
    FAST = False

    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)


# player stats
(
    PASS_ATT,
    CMP,
    PASS_YDS,
    PASS_TD,
    INT,
    SACKED,
    RUSH_ATT,
    RUSH_YDS,
    RUSH_TD,
    TGT,
    REC,
    REC_YDS,
    REC_TD,
    LONG_REC,
    SCR,
) = range(15)
PSTAT = dict(
    pass_att=0,
    cmp=1,
    pass_yds=2,
    pass_td=3,
    int=4,
    sacked=5,
    rush_att=6,
    rush_yds=7,
    rush_td=8,
    targets=9,
    rec=10,
    rec_yds=11,
    rec_td=12,
    long_rec=13,
    scrambles=14,
)
PTS, PTS1H, YDS, TURN, PLAYS, A3, C3, FG, OT, DEFTD = range(10)  # team stats
SACK, INTR, YPC, PRATE, FUM, PACE, SCRAM, SCRM, QBRUN, KICK, DZ3, FIN = range(12)  # team parameters
STICKS = 0.55


@njit(cache=True)
def _shift(p, dz):
    return p if dz == 0 else 1 / (1 + math.exp(-(math.log(p / (1 - p)) + dz)))


@njit(cache=True)
def _pick(w, n):
    s = 0.0
    for i in range(n):
        s += w[i]
    r = np.random.random() * s
    a = 0.0
    for i in range(n):
        a += w[i]
        if r <= a:
            return i
    return n - 1


@njit(cache=True)
def _run_gain(mean):
    g = np.random.gamma(1.6, max(0.05, (mean + 2.4) / 1.6)) - 3
    if np.random.random() < 0.05:
        g += np.random.exponential(12.0)
    return int(round(g))


@njit(cache=True)
def _clock(clock, half_end, play, between, stopped):
    before = clock
    clock -= play if stopped else play + between
    tw = half_end + 120
    if before > tw and clock < tw:
        clock = min(tw, before - play)
    return clock


@njit(cache=True)
def _kneel(t, kneels, tos):
    for _ in range(kneels):
        before = t
        t -= 2
        if t <= 0:
            return True
        if tos > 0:
            tos -= 1
            continue
        t -= 40
        if before > 120 and t < 120:
            t = min(120, before - 2)
        if t <= 0:
            return True
    return False


@njit(cache=True)
def _kickoff(k, score, clock, half_end, ot):
    r = 1 - k
    b = score[r] - score[k]
    if half_end == 0 and not ot and 0 < b <= 16 and clock < 180:
        if np.random.random() < 0.08:
            return k, 48
        return r, 55
    return r, 32


@njit(cache=True)
def _drive(
    off,
    yl,
    clock,
    half_end,
    score,
    tos,
    ot,
    tp,
    qb,
    rxs,
    rxc,
    rxy,
    rxr,
    rxi,
    nrx,
    rus,
    rum,
    rur,
    rui,
    nru,
    maxfg,
    fgpen,
    P,
    T,
):
    d_ = 1 - off
    t = tp[off]
    q = qb[off]
    sh = half_end == 0
    down = 1
    togo = 10
    w = np.empty(24)
    while clock > half_end:
        tl = clock - half_end
        diff = score[off] - score[d_]
        need = -diff
        late = sh and clock < 900
        if sh:
            hurry = (diff < 0 and (tl < 240 or (need > 8 and tl < 480) or (need > 16 and late))) or (
                diff == 0 and tl < 120
            )
        else:
            hurry = tl < 120
        milk = sh and diff > 0 and tl < 420
        fgd = 117 - yl
        inr = fgd <= maxfg
        act = 0  # act 1 = field goal, 2 = touchdown, 3 = defensive td
        if sh and diff > 0 and down < 4 and yl > 2:
            dt = tos[d_] if diff <= 16 else 0
            if _kneel(tl, 4 - down, dt):
                yl -= 1
                down += 1
                togo += 1
                P[q, RUSH_ATT] += 1
                P[q, RUSH_YDS] -= 1
                T[off, YDS] -= 1
                st = dt > 0 and clock - 2 > half_end
                if st:
                    tos[d_] -= 1
                clock = _clock(clock, half_end, 2, 40, st)
                continue
        if not sh and tl <= 20 and yl < 50 and down < 4:
            P[q, RUSH_ATT] += 1
            P[q, RUSH_YDS] -= 1
            T[off, YDS] -= 1
            return off, yl - 1, half_end
        if inr and tl <= 25 and (tos[off] == 0 or fgd <= 45 or tl <= 12) and (not sh or -3 <= diff <= 0):
            act = 1
        if act == 0:
            p = t[PRATE]
            if down == 3:
                p = 0.88 if togo >= 5 else (0.55 if togo >= 3 else 0.35)
            elif down == 2 and togo >= 8:
                p += 0.10
            elif down == 1:
                p -= 0.03
            if late and diff < -8:
                p = max(p, 0.80)
            elif late and diff < 0:
                p += 0.12
            elif late and diff > 8:
                p -= 0.25
            elif late and diff > 0:
                p -= 0.12
            if hurry and not sh:
                p = max(p, 0.75)
            p = min(0.95, max(0.15, p))
            if down == 4:
                go = (
                    (togo <= 1 and yl >= 45)
                    or (togo <= 2 and 60 <= yl <= 65)
                    or (yl >= 97 and togo <= 3 and np.random.random() < 0.6)
                )
                if sh and diff < 0:
                    if need <= 3 and inr:
                        go = go and tl > 120
                    elif tl < 300 or (need > 8 and tl < 600):
                        go = True
                if not go:
                    if inr:
                        act = 1
                    else:
                        clock -= 10
                        land = yl + int(np.random.normal(44, 7))
                        return d_, (20 if land >= 100 else max(1, 100 - land)), clock
        if act == 1:
            clock -= 6
            if np.random.random() < 1 / (1 + math.exp(-(6.2 - 0.118 * (fgd + fgpen) + t[KICK]))):
                score[off] += 3
                T[off, FG] += 1
                clock -= 5
                a, b = _kickoff(off, score, clock, half_end, ot)
                return a, b, clock
            return d_, max(20, 100 - (yl - 7)), clock
        r = np.random.random()
        if r < 0.075:
            yl = min(99, yl + 9)
            down = 1
            togo = min(10, 100 - yl)
            clock = _clock(clock, half_end, 8, 0, True)
            continue
        if r < 0.110:
            yl = max(1, yl - 10)
            togo += 10
            clock = _clock(clock, half_end, 8, 0, True)
            continue
        if down == 3:
            T[off, A3] += 1
        T[off, PLAYS] += 1
        play = 6
        stopped = False
        between = 16.0 if hurry else 35.0
        dz = t[DZ3] if down >= 3 else 0.0
        sticks = _shift(STICKS, dz)
        gain = 0
        rz = yl >= 80
        fin = t[FIN] if rz else 0.0
        ff = math.exp(0.6 * fin)
        if np.random.random() < p:
            if np.random.random() < t[SACK]:
                loss = max(1, int(np.random.normal(7, 2.5)))
                yl -= loss
                gain = -loss
                P[q, SACKED] += 1
                T[off, YDS] -= loss
                if np.random.random() < 0.044:
                    T[off, TURN] += 1
                    clock -= play
                    if yl <= 0:
                        act = 3
                    else:
                        return d_, 100 - yl, clock
            elif t[SCRAM] > 0 and np.random.random() < t[SCRAM]:
                g = _run_gain(t[SCRM])
                if down >= 3 and np.random.random() < sticks:
                    g = max(g, togo)
                g = min(g, 100 - yl)
                yl += g
                gain = g
                P[q, RUSH_ATT] += 1
                P[q, RUSH_YDS] += g
                P[q, SCR] += 1
                T[off, YDS] += g
                if hurry and np.random.random() < 0.15:
                    stopped = True
                if np.random.random() < t[FUM]:
                    T[off, TURN] += 1
                    return d_, 100 - min(99, max(1, yl)), clock - play
                if yl >= 100:
                    P[q, RUSH_TD] += 1
                    clock -= play
                    act = 2
            else:
                P[q, PASS_ATT] += 1
                if np.random.random() < t[INTR]:
                    P[q, INT] += 1
                    T[off, TURN] += 1
                    clock -= 10
                    spot = min(99, max(1, yl + int(np.random.normal(14, 8))))
                    ny = 100 - spot + int(np.random.normal(10, 10))
                    if ny >= 100:
                        act = 3
                    else:
                        return d_, max(1, ny), clock
                else:
                    for i in range(nrx[off]):
                        w[i] = rxs[off, i] * (rxr[off, i] if rz else 1.0)
                    i = _pick(w, nrx[off])
                    k = rxi[off, i]
                    P[k, TGT] += 1
                    c = rxc[off, i]
                    if np.random.random() < _shift(c, 0.5 * dz + fin):
                        g = max(-2, int(round(np.random.gamma(1.3, rxy[off, i] * ff / 1.3))))
                        if down >= 3 and np.random.random() < sticks:
                            g = max(g, togo)
                        g = min(g, 100 - yl)
                        yl += g
                        gain = g
                        P[k, REC] += 1
                        P[k, REC_YDS] += g
                        if g > P[k, LONG_REC]:
                            P[k, LONG_REC] = g
                        P[q, CMP] += 1
                        P[q, PASS_YDS] += g
                        T[off, YDS] += g
                        between = 14.0 if hurry else 32.0
                        if hurry and np.random.random() < 0.35:
                            stopped = True
                        if yl >= 100:
                            P[k, REC_TD] += 1
                            P[q, PASS_TD] += 1
                            clock -= play
                            act = 2
                    else:
                        stopped = True
        else:
            for i in range(nru[off]):
                w[i] = rus[off, i] * (rur[off, i] if rz else 1.0)
            i = _pick(w, nru[off])
            k = rui[off, i]
            isq = k == q
            mean = t[QBRUN] if isq else t[YPC] * rum[off, i]
            mean *= ff
            if isq and togo <= 1 and down >= 3:
                mean = 1.5
            g = min(_run_gain(mean), 100 - yl)
            if dz != 0:
                r = sticks - STICKS
                if r > 0 and g < togo and np.random.random() < r / (1 - STICKS):
                    g = min(togo, 100 - yl)
                elif r < 0 and togo <= g < 100 - yl and np.random.random() < -r / STICKS:
                    g = togo - 1
            yl += g
            gain = g
            P[k, RUSH_ATT] += 1
            P[k, RUSH_YDS] += g
            T[off, YDS] += g
            if hurry and np.random.random() < 0.15:
                stopped = True
            if np.random.random() < t[FUM]:
                T[off, TURN] += 1
                return d_, 100 - min(99, max(1, yl)), clock - play
            if yl >= 100:
                P[k, RUSH_TD] += 1
                clock -= play
                act = 2
        if act == 2:
            score[off] += 6
            d = score[off] - score[d_]
            if sh and clock - half_end < 900 and (d == -10 or d == -5 or d == -2 or d == 1 or d == 5):
                score[off] += 2 * (np.random.random() < 0.48)
            else:
                score[off] += 1 * (np.random.random() < 0.95)
            clock -= 5
            a, b = _kickoff(off, score, clock, half_end, ot)
            return a, b, clock
        if act == 3:
            score[d_] += 7
            T[d_, DEFTD] += 1
            clock -= 5
            a, b = _kickoff(d_, score, clock, half_end, ot)
            return a, b, clock
        if yl <= 0:
            score[d_] += 2
            return d_, 35, clock - play
        if milk:
            between += 4
        between *= t[PACE]
        if not stopped and clock - play > half_end:
            if hurry and tos[off] > 0 and tl - play < 100:
                tos[off] -= 1
                stopped = True
            elif sh and 0 < diff <= 16 and tos[d_] > 0 and tl - play < 170:
                tos[d_] -= 1
                stopped = True
        clock = _clock(clock, half_end, play, between, stopped)
        if gain >= togo:
            if down == 3:
                T[off, C3] += 1
            down = 1
            togo = min(10, 100 - yl)
        else:
            down += 1
            togo -= gain
            if down > 4:
                return d_, 100 - yl, clock
    return off, yl, clock


@njit(cache=True)
def _sim(
    n,
    seed,
    tp0,
    qb,
    rxs0,
    rxc0,
    rxy0,
    rxr,
    rxi,
    nrx,
    rus0,
    rum,
    rur,
    rui,
    nru,
    maxfg,
    fgpen,
    form,
    team,
    utgt,
    ucar,
    otm,
    npl,
):
    np.random.seed(seed)
    P = np.zeros((n, npl, 15), np.int16)
    TT = np.zeros((n, 2, 10), np.int16)
    tot = math.sqrt(form * form + 2 * team * team)
    tp = tp0.copy()
    rxs = rxs0.copy()
    rxc = rxc0.copy()
    rxy = rxy0.copy()
    rus = rus0.copy()
    score = np.zeros(2, np.int64)
    tos = np.zeros(2, np.int64)
    z = np.zeros(2)
    for s in range(n):
        th = np.random.normal(0, team) if team > 0 else 0.0
        ta = np.random.normal(0, team) if team > 0 else 0.0
        z[0] = (np.random.normal(0, form) if form > 0 else 0.0) + th - ta
        z[1] = (np.random.normal(0, form) if form > 0 else 0.0) + ta - th
        for o in range(2):
            f = math.exp(z[o] - tot * tot / 2)
            tp[o, YPC] = tp0[o, YPC] * f
            tp[o, SCRM] = tp0[o, SCRM] * f
            tp[o, QBRUN] = tp0[o, QBRUN] * f
            tp[o, SACK] = _shift(tp0[o, SACK], -z[o])
            tp[o, INTR] = _shift(tp0[o, INTR], -z[o])
            for i in range(nrx[o]):
                rxc[o, i] = _shift(rxc0[o, i], 0.5 * z[o])
                rxy[o, i] = rxy0[o, i] * f
                rxs[o, i] = rxs0[o, i] * (math.exp(np.random.normal(0, utgt)) if utgt > 0 else 1.0)
            for i in range(nru[o]):
                rus[o, i] = rus0[o, i] * (math.exp(np.random.normal(0, ucar)) if ucar > 0 else 1.0)
        score[:] = 0
        p_ = P[s]
        t_ = TT[s]
        first = 0 if np.random.random() < 0.5 else 1
        for h in range(2):
            tos[:] = 3
            poss = first if h == 0 else 1 - first
            yl = 32
            clock = 3600.0 if h == 0 else 1800.0
            end = 1800 if h == 0 else 0
            while clock > end:
                poss, yl, clock = _drive(
                    poss,
                    yl,
                    clock,
                    end,
                    score,
                    tos,
                    False,
                    tp,
                    qb,
                    rxs,
                    rxc,
                    rxy,
                    rxr,
                    rxi,
                    nrx,
                    rus,
                    rum,
                    rur,
                    rui,
                    nru,
                    maxfg,
                    fgpen,
                    p_,
                    t_,
                )
            if h == 0:
                t_[0, PTS1H] = score[0]
                t_[1, PTS1H] = score[1]
        if score[0] == score[1] and otm > 0:
            t_[0, OT] = 1
            recv = 0 if np.random.random() < 0.5 else 1
            poss = recv
            yl = 32
            h0 = False
            h1 = False
            done = False
            while not done:
                tos[:] = 2
                clock = 900.0 if otm == 2 else 600.0
                while clock > 0:
                    if poss == 0:
                        h0 = True
                    else:
                        h1 = True
                    kp = score[1 - recv]
                    poss, yl, clock = _drive(
                        poss,
                        yl,
                        clock,
                        0,
                        score,
                        tos,
                        True,
                        tp,
                        qb,
                        rxs,
                        rxc,
                        rxy,
                        rxr,
                        rxi,
                        nrx,
                        rus,
                        rum,
                        rur,
                        rui,
                        nru,
                        maxfg,
                        fgpen,
                        p_,
                        t_,
                    )
                    if not (h0 and h1) and score[1 - recv] > kp:
                        done = True
                        break
                    if h0 and h1 and score[0] != score[1]:
                        done = True
                        break
                if otm != 2:
                    break
        t_[0, PTS] = score[0]
        t_[1, PTS] = score[1]
    return P, TT


def pack(M, names):
    """M: prepared matchup {'home':T,'away':T}; names: player -> index"""
    tp = np.zeros((2, 12))
    qb = np.zeros(2, np.int64)
    f = lambda: np.zeros((2, 24))
    rxs, rxc, rxy, rxr, rus, rum, rur = (f() for _ in range(7))
    rxi = np.zeros((2, 24), np.int64)
    rui = np.zeros((2, 24), np.int64)
    nrx = np.zeros(2, np.int64)
    nru = np.zeros(2, np.int64)
    for o, s in enumerate(("home", "away")):
        T = M[s]
        off = T.get("off_shift", 0.0)
        e = math.exp(off)
        tp[o] = [
            _shift(T["sack"], -off),
            _shift(T["intr"], -off),
            T["ypc"] * e,
            T["pass_rate"],
            T["fum_run"],
            T["pace"],
            T["scramble"],
            T["scr_mean"] * e,
            T["qb_run"] * e,
            T["kick"],
            T["dz3"],
            T.get("fin", 0.0),
        ]
        qb[o] = names[T["qb"]]
        nrx[o] = min(24, len(T["rx"]))
        nru[o] = min(24, len(T["rush"]))
        R = T.get("rz", {})
        for i, (n, sh, c, y) in enumerate(T["rx"][:24]):
            rxs[o, i] = sh
            rxc[o, i] = _shift(min(0.97, c), 0.5 * off)
            rxy[o, i] = max(0.5, y * e)
            rxi[o, i] = names[n]
            rxr[o, i] = R.get(("rx", n), 1.0)
        for i, (n, sh, m) in enumerate(T["rush"][:24]):
            k = T["qb"] if n == "QB" else n
            rus[o, i] = sh
            rum[o, i] = m
            rui[o, i] = names[k]
            rur[o, i] = R.get(("ru", n), 1.0)
    return tp, qb, rxs, rxc, rxy, rxr, rxi, nrx, rus, rum, rur, rui, nru


QB_EXIT = 0.10


def _exits(P, qbs, seed):
    """some starters leave early (injury, benching, blowout): real QBs average about 5% less than their team's passing"""
    r = np.random.default_rng(seed + 7)
    for q in qbs:
        k = np.flatnonzero(r.random(len(P)) < QB_EXIT)
        u = r.uniform(0.1, 0.9, len(k))
        P[k, q, PASS_YDS] = np.round(P[k, q, PASS_YDS] * u)
        for j in (PASS_ATT, CMP, PASS_TD, INT):
            P[k, q, j] = r.binomial(np.maximum(0, P[k, q, j]), u)


def simulate(M, names, n, seed, game, form, team, utgt=0.0, ucar=0.0, exits=False):
    pen = game.get("weather", {}).get("fg_dist_penalty", 0)
    bon = game.get("fg_range_bonus", 0)
    otm = 0 if not game.get("overtime", True) else (2 if game.get("playoff") else 1)
    P, T = _sim(
        int(n),
        int(seed),
        *pack(M, names),
        56 + bon - pen,
        float(pen - bon),
        float(form),
        float(team),
        float(utgt),
        float(ucar),
        otm,
        len(names),
    )
    if exits:
        _exits(P, [names[M["home"]["qb"]], names[M["away"]["qb"]]], int(seed))
    return P, T
