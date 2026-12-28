#!/usr/bin/env python3
"""
nfl_sim.py - a play-by-play Monte Carlo model for any NFL matchup.

    python nfl_sim.py matchup.json                      # simulate and grade every leg/combo
    python nfl_sim.py matchup.json --sims 50000         # more simulations = less noise
    python nfl_sim.py matchup.json --save preds.json    # also save the numbers for grading later
    python nfl_sim.py matchup.json --market-weight 0.7  # how much the blend trusts the market
    python nfl_sim.py --calibrate                       # sanity-check the engine (avg vs avg)

Everything team-specific lives in the JSON matchup file (see matchup_template.json
and README.md). The engine itself knows nothing about any team.

How it works
  1. Each unit's stats are regressed toward a prior (league average by default)
     because early-season samples are small. Interception rates get much heavier
     regression than other stats (game.regression_k_int) because they are mostly noise.
  2. Offense and opposing defense are combined with a log5 / multiplicative
     matchup adjustment relative to league average (LEAGUE, overridable with a
     top-level "league" block in the JSON).
  3. Home-field, weather and stadium (altitude) adjustments are applied.
  4. Questionable players ("availability" in the JSON) each get a chance to play
     and a patch that describes the team without them. Every simulated game draws
     who plays, so the results mix the scenarios, and the report shows each split.
  5. Games are simulated play by play: downs, distance, field position, clock,
     situational run/pass calls, sacks, QB scrambles, interceptions, fumbles,
     penalties, 4th-down decisions, field goals, punts and overtime.
  6. Every leg (moneyline, spread, totals, team totals, player props) is graded
     on every simulated game, so parlay probabilities include correlation.
     Market prices are de-vigged in pairs and blended with the model.
"""
import argparse, copy, datetime, itertools, json, math, random, sys
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------- constants
LEAGUE = dict(comp=0.655, ypa=7.0, sack=0.068, intr=0.022, ypc_rush=4.3,
              pass_rate=0.57, fum_run=0.006)
KICKOFF_START = 32          # avg start after kickoff (2025+ kickoff rules)
PEN_DEF, PEN_OFF = 0.075, 0.035   # per-snap accepted penalty rates
STICKS = 0.55               # share of 3rd/4th-down completions thrown to the sticks
BASE_FG_RANGE = 56          # longest normal FG attempt (yards)
MAX_AVAILABILITY = 8        # questionable players per matchup (2^n scenarios)

# ---------------------------------------------------------------- helpers
def odds(p): return p / (1 - p)
def log5(off, deff, lg):
    o = odds(off) * odds(deff) / odds(lg)
    return o / (1 + o)
def mult(off, deff, lg): return off * deff / lg
def other(side): return 'away' if side == 'home' else 'home'

def val(x, prior, k):
    """A stat can be a plain number (used as-is) or {"value", "n", "prior"}.
    With a sample size n it is regressed toward the prior (league average unless
    given) using k pseudo-observations; with n missing/0/null it is used as-is."""
    if isinstance(x, (int, float)): return float(x)
    p = x.get('prior') if x.get('prior') is not None else prior
    n = x.get('n') or 0
    if n <= 0: return float(x['value'])
    return (x['value'] * n + p * k) / (n + k)

def pick(rng, items, weights):
    r = rng.random() * sum(weights); acc = 0.0
    for it, w in zip(items, weights):
        acc += w
        if r <= acc: return it
    return items[-1]

def league_for(cfg):
    """LEAGUE constants, with any overrides from the JSON's "league" block."""
    lg = dict(LEAGUE)
    for k, v in (cfg.get('league') or {}).items():
        if k.startswith('_'): continue
        if k not in LEAGUE: sys.exit(f"Unknown league key '{k}'. Use one of: {sorted(LEAGUE)}")
        lg[k] = float(v)
    return lg

# ---------------------------------------------------------------- availability
def deep_merge(base, patch):
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict): deep_merge(base[k], v)
        else: base[k] = copy.deepcopy(v)
    return base

def apply_patch(cfg, patch):
    """Return a copy of cfg with an if_out patch applied. Inside "home"/"away",
    "drop_receivers" / "drop_rushers" remove players by name (their targets and
    carries are shared out among the rest); every other key is deep-merged, and
    lists such as "rushers" are replaced whole."""
    c = copy.deepcopy(cfg)
    for side in ('home', 'away'):
        sp = (patch or {}).get(side) or {}
        rest = {k: v for k, v in sp.items() if k not in ('drop_receivers', 'drop_rushers')}
        deep_merge(c[side], rest)
        for key, lst in (('drop_receivers', 'receivers'), ('drop_rushers', 'rushers')):
            names = set(sp.get(key, []))
            missing = names - {r['name'] for r in c[side][lst]}
            if missing: sys.exit(f"{key}: {sorted(missing)} not found in {side} {lst}")
            if names: c[side][lst] = [r for r in c[side][lst] if r['name'] not in names]
    if 'game' in (patch or {}): deep_merge(c.setdefault('game', {}), patch['game'])
    return c

def lineup(cfg, side):
    t = cfg[side]
    return ({t['offense']['qb']} | {r['name'] for r in t['receivers']} |
            {r['name'] for r in t['rushers'] if r['name'] != 'QB'})

def check_availability(cfg):
    avail = cfg.get('availability', [])
    if len(avail) > MAX_AVAILABILITY: sys.exit(f'At most {MAX_AVAILABILITY} availability entries')
    for a in avail:
        if 'player' not in a or 'p_play' not in a: sys.exit('Each availability entry needs "player" and "p_play"')
        if not 0 <= a['p_play'] <= 1: sys.exit(f"{a['player']}: p_play must be between 0 and 1")
        out = apply_patch(cfg, a.get('if_out', {}))
        for side in ('home', 'away'):
            if a['player'] in lineup(out, side):
                sys.exit(f"{a['player']} is still in the {side} lineup in his 'out' scenario. "
                         f"His if_out patch has to drop him (drop_receivers / drop_rushers / a new qb).")
    return avail

# ---------------------------------------------------------------- matchup prep
def build_offense(team, opp, game, is_home, lg):
    """Combine one team's offense with the opponent's defense."""
    k = game.get('regression_k', 150); kr = game.get('regression_k_rush', 100)
    ki = game.get('regression_k_int', 400)     # INT rates are mostly noise: regress hard
    o, d = team['offense'], opp['defense']
    off = dict(comp=val(o['comp'], lg['comp'], k), ypa=val(o['ypa'], lg['ypa'], k),
               sack=val(o['sack_rate'], lg['sack'], k), intr=val(o['int_rate'], lg['intr'], ki),
               ypc=val(o['ypc_rush'], lg['ypc_rush'], kr))
    dfn = dict(comp=val(d['comp_allowed'], lg['comp'], k), ypa=val(d['ypa_allowed'], lg['ypa'], k),
               sack=val(d['sack_rate'], lg['sack'], k), intr=val(d['int_rate'], lg['intr'], ki),
               ypc=val(d['ypc_allowed'], lg['ypc_rush'], kr))
    # manual adjustments (injuries etc.) on the defense, e.g. {"ypa_allowed": +0.3}
    adj = d.get('adjust', {})
    dfn['comp'] += adj.get('comp_allowed', 0); dfn['ypa'] += adj.get('ypa_allowed', 0)
    dfn['sack'] += adj.get('sack_rate', 0); dfn['intr'] += adj.get('int_rate', 0)
    dfn['ypc'] += adj.get('ypc_allowed', 0)
    oadj = o.get('adjust', {})
    for key, src in (('comp', 'comp'), ('ypa', 'ypa'), ('sack', 'sack_rate'), ('intr', 'int_rate'), ('ypc', 'ypc_rush')):
        off[key] += oadj.get(src, 0)

    M = dict(comp=log5(off['comp'], dfn['comp'], lg['comp']),
             ypa=mult(off['ypa'], dfn['ypa'], lg['ypa']),
             sack=log5(off['sack'], dfn['sack'], lg['sack']),
             intr=log5(off['intr'], dfn['intr'], lg['intr']),
             ypc=mult(off['ypc'], dfn['ypc'], lg['ypc_rush']),
             pass_rate=o.get('pass_rate', lg['pass_rate']),
             fum_run=o.get('fumble_rate_run', lg['fum_run']),
             pace=o.get('pace', 1.0))
    # home field (neutral site -> set game.home_field = 0)
    hfa = game.get('home_field', 0.03) * (1 if is_home else -1)
    M['ypa'] *= 1 + hfa; M['ypc'] *= 1 + hfa; M['sack'] *= 1 - hfa
    # weather
    wx = game.get('weather', {})
    M['ypa'] *= wx.get('ypa_mult', 1.0); M['comp'] += wx.get('comp_add', 0.0)
    M['fum_run'] *= wx.get('fumble_mult', 1.0)
    M['ypcomp'] = M['ypa'] / M['comp']
    # QB scrambles: share of non-sack dropbacks where the QB runs (default 0 = off).
    # The mean gain is scaled by the opposing run defense and home field.
    M['scramble'] = float(o.get('scramble_rate', 0.0))
    M['scr_mean'] = float(o.get('scramble_ypc', 6.0)) * (dfn['ypc'] / lg['ypc_rush']) * (1 + hfa)

    # receivers: keep team averages equal to the matchup numbers
    recv = team['receivers']
    tot = sum(r['targets'] for r in recv)
    shares = [r['targets'] / tot for r in recv]
    team_c = sum(s * r['catch_rate'] for s, r in zip(shares, recv))
    team_y = sum(s * r['catch_rate'] * r['ypr'] for s, r in zip(shares, recv)) / team_c
    M['rx'] = [(r['name'], s, min(0.95, M['comp'] * r['catch_rate'] / team_c), M['ypcomp'] * r['ypr'] / team_y)
               for s, r in zip(shares, recv)]
    M['rush'] = [(r['name'], r['share'], r.get('ypc_mult', 1.0)) for r in team['rushers']]
    M['qb'] = o['qb']
    M['kick'] = team.get('kicker_shift', 0.0)
    M['name'] = team['name']
    return M

# ---------------------------------------------------------------- engine
def pass_gain(rng, mean):
    return max(-2, int(round(rng.gammavariate(1.3, mean / 1.3))))

def run_gain(rng, mean):
    g = rng.gammavariate(1.6, (mean + 3 - 0.6) / 1.6) - 3
    if rng.random() < 0.05: g += rng.expovariate(1 / 12)   # breakaway tail
    return int(round(g))

def fg_prob(dist, kshift, game):
    d = dist + game.get('weather', {}).get('fg_dist_penalty', 0) - game.get('fg_range_bonus', 0)
    return 1 / (1 + math.exp(-(6.2 - 0.118 * d + kshift)))

def drive(rng, M, off, yl, clock, half_end, score, st, game, ot=False):
    """Simulate one possession. Returns (next_offense, next_yardline, clock)."""
    T, dfn = M[off], other(off)
    max_fg = BASE_FG_RANGE + game.get('fg_range_bonus', 0) - game.get('weather', {}).get('fg_dist_penalty', 0)
    down, togo = 1, 10
    qb = T['qb']
    while clock > half_end:
        diff = score[off] - score[dfn]
        late = half_end == 0 and clock < 900
        hurry = (late and diff < 0) or (half_end == 1800 and clock - 1800 < 120)
        # ---- play-call tendency
        p = T['pass_rate']
        if down == 3: p = 0.88 if togo >= 5 else (0.55 if togo >= 3 else 0.35)
        elif down == 2 and togo >= 8: p += 0.10
        elif down == 1: p -= 0.03
        if late and diff < -8: p = max(p, 0.80)
        elif late and diff < 0: p += 0.12
        elif late and diff > 8: p -= 0.25
        elif late and diff > 0: p -= 0.12
        p = min(0.95, max(0.15, p))
        # ---- 4th down
        if down == 4:
            fg_dist = (100 - yl) + 17
            go = ((late and diff < 0 and clock < 300) or (togo <= 1 and yl >= 45) or
                  (togo <= 2 and 60 <= yl <= 65) or (yl >= 97 and togo <= 3 and rng.random() < 0.6))
            if not go:
                clock -= 6
                if fg_dist <= max_fg:
                    if rng.random() < fg_prob(fg_dist, T['kick'], game):
                        score[off] += 3; st[f'{off}|fg'] += 1
                        return dfn, KICKOFF_START, clock
                    st[f'{off}|fg_miss'] += 1
                    return dfn, 100 - (yl - 7), clock
                land = yl + int(rng.gauss(44, 7))
                return dfn, (20 if land >= 100 else max(1, 100 - land)), clock
        # ---- penalties
        r = rng.random()
        if r < PEN_DEF:
            yl = min(99, yl + 9); down, togo = 1, min(10, 100 - yl); clock -= 8; continue
        if r < PEN_DEF + PEN_OFF:
            yl = max(1, yl - 10); togo += 10; clock -= 8; continue
        if down == 3: st[f'{off}|3rd_att'] += 1
        st[f'{off}|plays'] += 1
        # ---- dropback
        if rng.random() < p:
            if rng.random() < T['sack']:
                loss = max(1, int(rng.gauss(7, 2.5))); yl -= loss; gain = -loss
                st[f'{qb}|sacked'] += 1; st[f'{off}|yds'] -= loss; clock -= 38 * T['pace']
                if rng.random() < 0.044:          # strip-sack lost
                    st[f'{off}|turnovers'] += 1
                    return dfn, max(1, 100 - yl), clock
            elif T['scramble'] > 0 and rng.random() < T['scramble']:   # QB scramble
                g = run_gain(rng, T['scr_mean'])
                if down >= 3 and rng.random() < STICKS: g = max(g, togo)   # same as completions
                g = min(g, 100 - yl); yl += g; gain = g
                st[f'{qb}|rush_att'] += 1; st[f'{qb}|rush_yds'] += g; st[f'{qb}|scrambles'] += 1
                st[f'{off}|yds'] += g
                clock -= (22 if hurry else 38) * T['pace']
                if rng.random() < T['fum_run']:
                    st[f'{off}|turnovers'] += 1
                    return dfn, 100 - min(99, max(1, yl)), clock
                if yl >= 100:
                    score[off] += 6 + (rng.random() < 0.95); st[f'{qb}|rush_td'] += 1
                    return dfn, KICKOFF_START, clock
            else:
                st[f'{qb}|pass_att'] += 1
                if rng.random() < T['intr']:
                    st[f'{qb}|int'] += 1; st[f'{off}|turnovers'] += 1; clock -= 10
                    spot = min(99, max(1, yl + int(rng.gauss(14, 8))))
                    newy = 100 - spot + int(rng.gauss(10, 10))
                    if newy >= 100:
                        score[dfn] += 7; st[f'{dfn}|def_td'] += 1
                        return off, KICKOFF_START, clock
                    return dfn, max(1, newy), clock
                name, _, c, ym = pick(rng, T['rx'], [x[1] for x in T['rx']])
                st[f'{name}|targets'] += 1
                if rng.random() < c:
                    g = pass_gain(rng, ym)
                    if down >= 3 and rng.random() < STICKS: g = max(g, togo)
                    g = min(g, 100 - yl); yl += g; gain = g
                    st[f'{name}|rec'] += 1; st[f'{name}|rec_yds'] += g
                    st[f'{name}|long_rec'] = max(st[f'{name}|long_rec'], g)
                    st[f'{qb}|cmp'] += 1; st[f'{qb}|pass_yds'] += g; st[f'{off}|yds'] += g
                    clock -= (20 if hurry else 35) * T['pace']
                    if yl >= 100:
                        score[off] += 6 + (rng.random() < 0.95)
                        st[f'{name}|rec_td'] += 1; st[f'{qb}|pass_td'] += 1
                        return dfn, KICKOFF_START, clock
                else:
                    gain = 0; clock -= 6
        # ---- run
        else:
            name, _, ym = pick(rng, T['rush'], [x[1] for x in T['rush']])
            carrier = qb if name == 'QB' else name
            mean = T['ypc'] * ym if name != 'QB' else 2.5
            if name == 'QB' and togo <= 1 and down >= 3: mean = 1.5
            g = min(run_gain(rng, mean), 100 - yl); yl += g; gain = g
            st[f'{carrier}|rush_att'] += 1; st[f'{carrier}|rush_yds'] += g; st[f'{off}|yds'] += g
            clock -= (22 if hurry else 38) * T['pace']
            if rng.random() < T['fum_run']:
                st[f'{off}|turnovers'] += 1
                return dfn, 100 - min(99, max(1, yl)), clock
            if yl >= 100:
                score[off] += 6 + (rng.random() < 0.95); st[f'{carrier}|rush_td'] += 1
                return dfn, KICKOFF_START, clock
        if yl <= 0:                                   # safety
            score[dfn] += 2; return dfn, 35, clock
        if gain >= togo:
            if down == 3: st[f'{off}|3rd_conv'] += 1
            down, togo = 1, min(10, 100 - yl)
        else:
            down += 1; togo -= gain
            if down > 4:
                return dfn, 100 - yl, clock
    return off, yl, clock


def simulate_game(rng, M, game):
    score = {'home': 0, 'away': 0}
    st = defaultdict(float)
    first = rng.choice(['home', 'away'])
    # first half
    poss, yl, clock = first, KICKOFF_START, 3600.0
    while clock > 1800:
        poss, yl, clock = drive(rng, M, poss, yl, clock, 1800, score, st, game)
    st['home|pts_1h'], st['away|pts_1h'] = score['home'], score['away']
    # second half
    poss, yl, clock = other(first), KICKOFF_START, 1800.0
    while clock > 0:
        poss, yl, clock = drive(rng, M, poss, yl, clock, 0, score, st, game)
    # overtime (10 min; both teams get a possession; can end tied)
    if score['home'] == score['away'] and game.get('overtime', True):
        st['ot'] = 1
        poss, yl, clock = rng.choice(['home', 'away']), KICKOFF_START, 600.0
        had = set()
        while clock > 0:
            had.add(poss)
            poss, yl, clock = drive(rng, M, poss, yl, clock, 0, score, st, game, ot=True)
            if len(had) == 2 and score['home'] != score['away']: break
    st['home|pts'], st['away|pts'] = score['home'], score['away']
    return st

# ---------------------------------------------------------------- running
def run(cfg, sims, seed):
    """Simulate. With availability entries, each game first draws who plays
    (independently per player) and uses that scenario's matchup numbers."""
    lg = league_for(cfg)
    avail = check_availability(cfg)
    combos = list(itertools.product([True, False], repeat=len(avail)))   # True = plays
    index = {c: i for i, c in enumerate(combos)}
    Ms, gcfgs, cfgs = [], [], []
    for combo in combos:
        c = cfg
        for a, plays in zip(avail, combo):
            if not plays: c = apply_patch(c, a.get('if_out', {}))
        g = c.get('game', {})
        Ms.append({'home': build_offense(c['home'], c['away'], g, True, lg),
                   'away': build_offense(c['away'], c['home'], g, False, lg)})
        gcfgs.append(g); cfgs.append(c)
    rng = random.Random(seed)
    games = []
    for _ in range(sims):
        i = index[tuple(rng.random() < a['p_play'] for a in avail)] if avail else 0
        st = simulate_game(rng, Ms[i], gcfgs[i])
        st['combo'] = i
        games.append(st)
    cidx = np.array([g['combo'] for g in games], dtype=int)
    ctx = dict(Ms=Ms, cfgs=cfgs, combos=combos, avail=avail, cidx=cidx)
    return games, ctx

def in_lineup(ctx, name, side=None):
    """Boolean mask of simulated games in which this player was active."""
    sides = (side,) if side else ('home', 'away')
    ok = [i for i, c in enumerate(ctx['cfgs']) if any(name in lineup(c, s) for s in sides)]
    return np.isin(ctx['cidx'], ok)

def plays_mask(ctx, player):
    j = [a['player'] for a in ctx['avail']].index(player)
    ok = [i for i, combo in enumerate(ctx['combos']) if combo[j]]
    return np.isin(ctx['cidx'], ok)

# ---------------------------------------------------------------- grading legs
PLAYER_STATS = {'pass_att', 'cmp', 'pass_yds', 'pass_td', 'int', 'sacked', 'rush_att', 'rush_yds',
                'rush_td', 'targets', 'rec', 'rec_yds', 'rec_td', 'long_rec', 'any_td', 'scrambles'}

def arr(games, key):
    if key.endswith('|any_td'):
        p = key.split('|')[0]
        return np.array([g.get(f'{p}|rush_td', 0) + g.get(f'{p}|rec_td', 0) for g in games])
    return np.array([g.get(key, 0) for g in games], dtype=float)

def grade_leg(leg, games):
    """Return (win, push) boolean arrays, one entry per simulated game."""
    t = leg['type']; per = '_1h' if leg.get('period') == '1h' else ''
    if t in ('moneyline', 'spread', 'team_total'):
        team = leg['team']; mine = arr(games, f'{team}|pts{per}'); theirs = arr(games, f'{other(team)}|pts{per}')
    if t == 'moneyline':
        return mine > theirs, mine == theirs
    if t == 'spread':                 # line is from this team's view: -2.5 = favored by 2.5
        d = mine - theirs + leg['line']; return d > 0, d == 0
    if t == 'total':
        tot = arr(games, f'home|pts{per}') + arr(games, f'away|pts{per}')
        return (tot > leg['line'] if leg['side'] == 'over' else tot < leg['line']), tot == leg['line']
    if t == 'team_total':
        return (mine > leg['line'] if leg['side'] == 'over' else mine < leg['line']), mine == leg['line']
    if t == 'player':
        if leg['stat'] not in PLAYER_STATS:
            sys.exit(f"Unknown stat '{leg['stat']}'. Use one of: {sorted(PLAYER_STATS)}")
        x = arr(games, f"{leg['player']}|{leg['stat']}")
        return (x > leg['line'] if leg['side'] == 'over' else x < leg['line']), x == leg['line']
    sys.exit(f'Unknown leg type: {t}')

def leg_prob(leg, win, push, game, active=None):
    """Probability the bet cashes, the way it settles: pushes are refunds (so the
    chance is win / not-push), except moneyline ties follow game.ml_ties:
    "push" (sportsbook default), "half" (resolves 50/50) or "lose".
    Player props are graded only in games where the player is active (void otherwise)."""
    if active is not None: win, push = win[active], push[active]
    n = len(win)
    if n == 0: return float('nan')
    if leg['type'] == 'moneyline':
        rule = game.get('ml_ties', 'push')
        if rule == 'half': return (win.sum() + 0.5 * push.sum()) / n
        if rule == 'lose': return win.mean()
        if rule != 'push': sys.exit("game.ml_ties must be 'push', 'half' or 'lose'")
    rest = n - push.sum()
    return win.sum() / rest if rest else float('nan')

def leg_key(leg, flip=False):
    """Identity of a leg, or (flip=True) of its opposite side - used to de-vig pairs."""
    t = leg['type']; per = leg.get('period', 'game')
    sw = {'over': 'under', 'under': 'over'}
    if t == 'moneyline': return (t, per, other(leg['team']) if flip else leg['team'])
    if t == 'spread':
        return (t, per, other(leg['team']), -leg['line']) if flip else (t, per, leg['team'], leg['line'])
    if t in ('total', 'team_total'):
        return (t, per, leg.get('team'), sw[leg['side']] if flip else leg['side'], leg['line'])
    return (t, leg['player'], leg['stat'], sw[leg['side']] if flip else leg['side'], leg['line'])

def leg_label(leg):
    if 'label' in leg: return leg['label']
    t = leg['type']; per = ' (1H)' if leg.get('period') == '1h' else ''
    if t == 'moneyline': return f"{leg['team']} ML{per}"
    if t == 'spread': return f"{leg['team']} {leg['line']:+g}{per}"
    if t == 'total': return f"{leg['side']} {leg['line']}{per}"
    if t == 'team_total': return f"{leg['team']} TT {leg['side']} {leg['line']}{per}"
    return f"{leg['player']} {leg['stat']} {leg['side']} {leg['line']}"

# ---------------------------------------------------------------- reporting
def report(cfg, games, ctx, market_weight):
    N = len(games); game = cfg.get('game', {})
    h, a = cfg['home']['name'], cfg['away']['name']
    hp, ap = arr(games, 'home|pts'), arr(games, 'away|pts')
    summary = dict(home=h, away=a, sims=N, home_pts=hp.mean(), away_pts=ap.mean(),
                   home_win=np.mean(hp > ap), away_win=np.mean(ap > hp), tie=np.mean(hp == ap),
                   margin=np.mean(hp - ap), total=np.mean(hp + ap),
                   home_yds=arr(games, 'home|yds').mean(), away_yds=arr(games, 'away|yds').mean(),
                   home_turnovers=arr(games, 'home|turnovers').mean(), away_turnovers=arr(games, 'away|turnovers').mean())
    print(f"\n{a} @ {h}   ({N:,} simulations)")
    print(f"  Projected score  {h} {hp.mean():.1f} - {a} {ap.mean():.1f}   (medians {np.median(hp):.0f}-{np.median(ap):.0f})")
    print(f"  Win probability  {h} {summary['home_win']:.1%}   {a} {summary['away_win']:.1%}   tie {summary['tie']:.1%}")
    print(f"  Total points     mean {np.mean(hp + ap):.1f}, median {np.median(hp + ap):.0f}")
    print(f"  Margin ({h})     mean {np.mean(hp - ap):+.1f}")
    print(f"  Yards            {h} {summary['home_yds']:.0f} - {a} {summary['away_yds']:.0f}   "
          f"turnovers {summary['home_turnovers']:.2f} - {summary['away_turnovers']:.2f}")

    # ---- availability splits
    splits = []
    if ctx['avail']:
        print("\n  Questionable players (who plays is drawn in every simulated game)")
        for av in ctx['avail']:
            m = plays_mask(ctx, av['player']); row = dict(player=av['player'], p_play=av['p_play'])
            parts = []
            for tag, mm in (('plays', m), ('out', ~m)):
                if mm.sum() == 0: continue
                hw, mg, tt = np.mean(hp[mm] > ap[mm]), np.mean(hp[mm] - ap[mm]), np.mean(hp[mm] + ap[mm])
                row[tag] = dict(sims=int(mm.sum()), home_win=hw, margin=mg, total=tt)
                parts.append(f"{tag:5s} {h} win {hw:5.1%}, margin {mg:+.1f}, total {tt:.1f}")
            print(f"   {av['player']:20s} p(play) {av['p_play']:.0%}:  " + "  |  ".join(parts))
            splits.append(row)

    # ---- player projections (each player only in games where he is active)
    print("\n  Player projections (mean / median, in games the player is active)")
    for side in ('home', 'away'):
        T = ctx['Ms'][0][side]
        qbs = list(dict.fromkeys(M[side]['qb'] for M in ctx['Ms']))
        for q in qbs:
            mk = in_lineup(ctx, q, side) & np.isin(ctx['cidx'], [i for i, M in enumerate(ctx['Ms']) if M[side]['qb'] == q])
            g = [x for x, keep in zip(games, mk) if keep]
            if not g: continue
            share = f" [{mk.mean():.0%} of games]" if len(qbs) > 1 else ""
            print(f"   {T['name']}: {q}{share} {arr(g, q + '|pass_yds').mean():.0f} pass yds "
                  f"({arr(g, q + '|pass_att').mean():.0f} att, {arr(g, q + '|int').mean():.2f} INT), "
                  f"rush {arr(g, q + '|rush_att').mean():.1f} att / {arr(g, q + '|rush_yds').mean():.0f} yds")
        names = list(dict.fromkeys(n for M in ctx['Ms'] for n, *_ in M[side]['rx']))
        for name in names:
            mk = in_lineup(ctx, name, side); g = [x for x, keep in zip(games, mk) if keep]
            y = arr(g, name + '|rec_yds')
            if y.mean() >= 15:
                tag = f"  [{mk.mean():.0%} of games]" if mk.mean() < 0.999 else ""
                print(f"     {name:22s} rec {arr(g, name + '|rec').mean():4.1f}  yds {y.mean():5.1f} / {np.median(y):4.0f}{tag}")
        rnames = list(dict.fromkeys(n for M in ctx['Ms'] for n, *_ in M[side]['rush'] if n not in qbs and n != 'QB'))
        for name in rnames:
            mk = in_lineup(ctx, name, side); g = [x for x, keep in zip(games, mk) if keep]
            y = arr(g, name + '|rush_yds')
            if y.mean() >= 10:
                print(f"     {name:22s} rush yds {y.mean():5.1f} / {np.median(y):4.0f}")

    # ---- legs: model vs no-vig market vs blend
    legs = cfg.get('legs', []); hits = {}; rows = []
    if legs:
        w = market_weight
        mkt = {leg_key(l): l.get('market') for l in legs}
        print(f"\n  Legs                                   model     mkt  no-vig   blend    edge")
        for leg in legs:
            lab = leg_label(leg); win, push = grade_leg(leg, games); hits[lab] = win
            active = in_lineup(ctx, leg['player']) if leg['type'] == 'player' else None
            pm = leg_prob(leg, win, push, game, active)
            mk, mc = leg.get('market'), mkt.get(leg_key(leg, flip=True))
            fair = mk / (mk + mc) if (mk is not None and mc is not None) else mk
            blend = None if fair is None else w * fair + (1 - w) * pm
            star = '*' if (mk is not None and mc is None) else ' '
            f = lambda x: '     -' if x is None else f"{x:6.1%}"
            print(f"   {lab:36s} {pm:6.1%}  {f(mk)}  {f(fair)}{star} {f(blend)}  "
                  f"{'     -' if blend is None else f'{blend - fair:+6.1%}'}")
            rows.append(dict(label=lab, model=pm, market=mk, no_vig=fair, blend=blend,
                             edge=None if blend is None else blend - fair))
        print(f"   no-vig = market with the bookmaker margin removed, using the opposite leg "
              f"(* = no opposite leg, price used as-is)\n   blend = {w:.0%} no-vig market + {1 - w:.0%} model;"
              f" edge = blend - no-vig.  ML ties: {game.get('ml_ties', 'push')}; other pushes are refunds")
    combos_out = []
    for combo in cfg.get('combos', []):
        m = np.ones(N, bool)
        for lab in combo['legs']:
            if lab not in hits: sys.exit(f"Combo references unknown leg label: {lab}")
            m &= hits[lab]
        pj = m.mean(); indep = np.prod([hits[l].mean() for l in combo['legs']])
        print(f"\n  Combo: {combo.get('label', ' + '.join(combo['legs']))}")
        print(f"    model joint probability {pj:.1%}  (if legs were independent: {indep:.1%}; pushes count as misses)")
        if combo.get('payout'):
            be = 1 / combo['payout']
            print(f"    payout {combo['payout']}x -> break-even {be:.1%}, model EV per $1 {pj * combo['payout'] - 1:+.2f}")
        combos_out.append(dict(label=combo.get('label'), model=pj, independent=indep))
    return dict(summary=summary, availability=splits, legs=rows, combos=combos_out)

def to_jsonable(x):
    if isinstance(x, dict): return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)): return None if math.isnan(x) else round(float(x), 4)
    if isinstance(x, np.integer): return int(x)
    return x

# ---------------------------------------------------------------- calibration
def average_team(name):
    return {"name": name, "kicker_shift": 0,
            "offense": {"qb": f"{name}_QB", "comp": 0.655, "ypa": 7.0, "sack_rate": 0.068, "int_rate": 0.022,
                        "ypc_rush": 4.3, "pass_rate": 0.57, "fumble_rate_run": 0.006, "pace": 1.0},
            "defense": {"comp_allowed": 0.655, "ypa_allowed": 7.0, "sack_rate": 0.068, "int_rate": 0.022,
                        "ypc_allowed": 4.3},
            "receivers": [{"name": f"{name}_WR1", "targets": 8, "catch_rate": .66, "ypr": 13},
                          {"name": f"{name}_WR2", "targets": 6, "catch_rate": .63, "ypr": 12.5},
                          {"name": f"{name}_TE1", "targets": 5, "catch_rate": .72, "ypr": 10},
                          {"name": f"{name}_RB1", "targets": 4, "catch_rate": .80, "ypr": 7},
                          {"name": f"{name}_other", "targets": 9, "catch_rate": .64, "ypr": 11}],
            "rushers": [{"name": f"{name}_RB1", "share": .65}, {"name": f"{name}_RB2", "share": .25},
                        {"name": "QB", "share": .10}]}

def calibrate(sims, seed):
    cfg = {"home": average_team("HOME"), "away": average_team("AWAY"), "game": {}}
    games, _ = run(cfg, sims, seed)
    hp, ap = arr(games, 'home|pts'), arr(games, 'away|pts')
    conv = arr(games, 'home|3rd_conv').sum() / max(1, arr(games, 'home|3rd_att').sum())
    ot = arr(games, 'ot') > 0
    print(f"League-average vs league-average ({sims:,} sims)")
    print(f"  points/team {np.mean((hp + ap) / 2):.1f}   (NFL ~21-23)")
    print(f"  plays/team  {arr(games, 'home|plays').mean():.1f}   (NFL ~60-63)")
    print(f"  yards/team  {np.mean((arr(games, 'home|yds') + arr(games, 'away|yds')) / 2):.0f}")
    print(f"  3rd-down %  {conv:.1%}   (NFL ~38-40%)")
    print(f"  home margin {np.mean(hp - ap):+.1f}  (NFL home edge ~+1.5 to +2)")
    print(f"  home win %  {np.mean(hp > ap):.1%}")
    print(f"  overtime    {ot.mean():.1%} of games; {np.mean(hp[ot] == ap[ot]) if ot.any() else 0:.0%} of OT games end tied")

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Play-by-play NFL Monte Carlo model")
    ap.add_argument('matchup', nargs='?', help='matchup JSON file')
    ap.add_argument('--sims', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--market-weight', type=float, default=None,
                    help='weight on the no-vig market in the blend (default: game.market_weight or 0.7)')
    ap.add_argument('--save', metavar='PATH', help='write the predictions to a JSON file for grading later')
    ap.add_argument('--calibrate', action='store_true', help='run league-average sanity check')
    args = ap.parse_args()
    if args.calibrate:
        return calibrate(args.sims, args.seed)
    if not args.matchup:
        ap.error('give a matchup JSON file, or --calibrate')
    with open(args.matchup) as f:
        cfg = json.load(f)
    w = args.market_weight if args.market_weight is not None else cfg.get('game', {}).get('market_weight', 0.7)
    if not 0 <= w <= 1: ap.error('--market-weight must be between 0 and 1')
    games, ctx = run(cfg, args.sims, args.seed)
    out = report(cfg, games, ctx, w)
    if args.save:
        out.update(created=datetime.datetime.now().isoformat(timespec='seconds'), matchup=args.matchup,
                   seed=args.seed, market_weight=w)
        with open(args.save, 'w') as f:
            json.dump(to_jsonable(out), f, indent=1)
        print(f"\n  Saved predictions to {args.save}")

if __name__ == '__main__':
    main()
