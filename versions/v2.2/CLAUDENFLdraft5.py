#!/usr/bin/env python3
"""
CLAUDENFLdraft5.py - draft 4's play-by-play simulator, now fed by the tested projection model.

    python run_week.py                                                  # makes matchups/*.json for the week
    python CLAUDENFLdraft5.py matchups/NYG_at_DET.json                  # price every leg/combo in the file
    python CLAUDENFLdraft5.py matchups/NYG_at_DET.json --sheet          # fair prices for every common prop
    python CLAUDENFLdraft5.py matchups/NYG_at_DET.json --combo "DET ML; Gibbs TD; Goff 250+ pass" --payout 4.2
    python CLAUDENFLdraft5.py matchups/NYG_at_DET.json --save preds.json     # save BEFORE kickoff
    python CLAUDENFLdraft5.py --grade preds.json --result result.json        # settle into ledger.csv
    python CLAUDENFLdraft5.py --summary

What changed from draft 4
  1. You don't type in stats any more. run_week.py fills in the matchup file.
  2. A "targets" block holds the projected score, yards, catches and TD chances. The engine is tuned
     until its averages match them, then it supplies what a projection can't: how legs move together.
     Files without "targets" (your old ones) still run, with draft 4's own numbers.
  3. Player usage swings from game to game, red-zone roles are separate from the rest of the field, and
     starting QBs sometimes leave early. That makes the odds on big and small games more realistic.
  4. About 30x faster if numba is installed. Without it, everything still works, just slower.
Everything else (legs, odds, availability, combos, EV, --grade, --summary) works as it did in draft 4.
"""
import argparse, copy, csv, datetime, itertools, json, math, os, re, sys

import numpy as np
import engine5, tune5

# ---------------------------------------------------------------- constants
LEAGUE = dict(comp=0.655, ypa=7.0, sack=0.068, intr=0.022, ypc_rush=4.3,
              pass_rate=0.57, fum_run=0.006, third_down=0.393)
THIRD_SCALE = 1.6           # 3rd-down nudge strength. Calibrated (avg vs avg, 20k sims): with it, a
                            # matchup target of 47% / 33% moves the realized 3rd-down rate by the
                            # same log-odds as the target's distance from LEAGUE['third_down']
KICKOFF_START = 32          # avg start after kickoff (2025+ kickoff rules)
PEN_DEF, PEN_OFF = 0.075, 0.035   # per-snap accepted penalty rates
STICKS = 0.55               # share of 3rd/4th-down completions thrown to the sticks
BASE_FG_RANGE = 56          # longest normal FG attempt (yards)
MAX_AVAILABILITY = 8        # questionable players per matchup (2^n scenarios)
FORM_SD = 0.09              # game-to-game swing in an offense's efficiency (log scale)
TEAM_SD = 0.065             # whole-team good/bad day: helps its offense AND hurts the opposing one
RUN_BETWEEN, PASS_BETWEEN = 35, 32   # seconds from whistle to next snap with the clock running
KICK_TIME, PUNT_TIME = 5, 10         # seconds a kickoff / punt takes off the clock
QB_RUN_YPC = 2.5            # designed QB runs (sneaks, options) when not given
XP, TWO_PT = 0.95, 0.48     # extra point / 2-point conversion success
TIMEOUTS_HALF, TIMEOUTS_OT = 3, 2
KNEEL_RUNOFF = 40           # seconds a kneel-down burns when the defense can't stop it
ONSIDE_RECOVERY = 0.08      # chance the kicking team recovers an onside kick
OOB_PASS, OOB_RUN = 0.35, 0.15    # hurry-up completions / runs that get out of bounds
MIN_EV = 0.02               # default EV a leg needs before it is flagged as a bet

# ---------------------------------------------------------------- helpers
def odds(p): return p / (1 - p)
def log5(off, deff, lg):
    o = odds(off) * odds(deff) / odds(lg)
    return o / (1 + o)
def mult(off, deff, lg): return off * deff / lg
def other(side): return 'away' if side == 'home' else 'home'

def shift(p, dz):
    """Move a probability by dz on the log-odds scale."""
    if dz == 0: return p
    return 1 / (1 + math.exp(-(math.log(p / (1 - p)) + dz)))

def val(x, prior, k):
    """A stat can be a plain number (used as-is) or {"value", "n", "prior"}.
    With a sample size n it is regressed toward the prior (league average unless
    given) using k pseudo-observations; with n missing/0/null it is used as-is."""
    if isinstance(x, (int, float)): return float(x)
    p = x.get('prior') if x.get('prior') is not None else prior
    n = x.get('n') or 0
    if n <= 0: return float(x['value'])
    return (x['value'] * n + p * k) / (n + k)

def league_for(cfg):
    """LEAGUE constants, with any overrides from the JSON's "league" block."""
    lg = dict(LEAGUE)
    for k, v in (cfg.get('league') or {}).items():
        if k.startswith('_'): continue
        if k not in LEAGUE: sys.exit(f"Unknown league key '{k}'. Use one of: {sorted(LEAGUE)}")
        lg[k] = float(v)
    return lg

def implied(leg):
    """The price you pay for a leg, as an implied probability (vig included).
    Give either "odds" (American: -110, +145) or "market" (a probability)."""
    if leg.get('odds') is not None:
        o = float(leg['odds'])
        if -100 < o < 100: sys.exit(f"{leg_label(leg)}: American odds must be -100 or lower, or +100 or higher")
        return -o / (-o + 100) if o < 0 else 100 / (o + 100)
    m = leg.get('market')
    if m is not None and not 0 < m < 1:
        sys.exit(f"{leg_label(leg)}: market must be a probability between 0 and 1 (or use \"odds\")")
    return m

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
        drop = set(sp.get('drop_receivers', [])) | set(sp.get('drop_rushers', []))
        if drop and c.get('targets'): c['targets'] = targets_without(c['targets'], drop)
    if 'game' in (patch or {}): deep_merge(c.setdefault('game', {}), patch['game'])
    return c

def remove_out(c, names):
    """Make sure every player drawn as out is gone, even if a later patch replaced
    a whole list (e.g. "rushers") and put him back. c must already be a copy."""
    for side in ('home', 'away'):
        if c[side]['offense']['qb'] in names:
            sys.exit(f"{c[side]['offense']['qb']} is out but is still the {side} QB once the "
                     f"other players' patches are applied too. Check the if_out patches.")
        for lst in ('receivers', 'rushers'):
            c[side][lst] = [r for r in c[side][lst] if r['name'] not in names]
            if not c[side][lst]: sys.exit(f"{side} has no {lst} left when {sorted(names)} are all out")
    return c

def lineup(cfg, side):
    t = cfg[side]
    if cfg.get('targets'): return {t['offense']['qb']} | {p['name'] for p in cfg['targets'][side]['players']}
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
    # QB runs: scrambles are a share of non-sack dropbacks (default 0 = off);
    # designed runs use the QB rusher entry's "ypc". Both scale with the opposing run D.
    run_d = (dfn['ypc'] / lg['ypc_rush']) * (1 + hfa)
    M['scramble'] = float(o.get('scramble_rate', 0.0))
    M['scr_mean'] = float(o.get('scramble_ypc', 6.0)) * run_d
    qb_entry = next((r for r in team['rushers'] if r['name'] == 'QB'), {})
    M['qb_run'] = float(qb_entry.get('ypc', QB_RUN_YPC)) * run_d

    # receivers: keep team averages equal to the matchup numbers. Interceptions are
    # drawn before the target, so the catch chance is scaled up to keep comp% exact.
    recv = team['receivers']
    tot = sum(r['targets'] for r in recv)
    shares = [r['targets'] / tot for r in recv]
    team_c = sum(s * r['catch_rate'] for s, r in zip(shares, recv))
    team_y = sum(s * r['catch_rate'] * r['ypr'] for s, r in zip(shares, recv)) / team_c
    hit = M['comp'] / (1 - M['intr'])
    M['rx'] = [(r['name'], s, min(0.95, hit * r['catch_rate'] / team_c), M['ypcomp'] * r['ypr'] / team_y)
               for s, r in zip(shares, recv)]
    M['rush'] = [(r['name'], r['share'], r.get('ypc_mult', 1.0)) for r in team['rushers']]
    M['qb'] = o['qb']
    M['kick'] = team.get('kicker_shift', 0.0)
    M['name'] = team['name']
    # 3rd down / possession (draft 4). With neither rate given, nothing changes.
    lg3, k3 = lg['third_down'], game.get('regression_k_3rd', 250)
    o3, d3 = o.get('third_down'), d.get('third_down_allowed')
    if o3 is None and d3 is None:
        M['third'], M['dz3'] = lg3, 0.0
    else:
        o3 = lg3 if o3 is None else val(o3, lg3, k3)
        d3 = lg3 if d3 is None else val(d3, lg3, k3)
        M['third'] = log5(o3, d3, lg3)
        M['dz3'] = THIRD_SCALE * (math.log(odds(M['third'])) - math.log(odds(lg3)))
    return M

# ---------------------------------------------------------------- running
class Games:
    """Simulated games stored as arrays. arr(games, 'Jared Goff|pass_yds') reads one stat for every game."""
    TEAM = dict(pts=0, pts_1h=1, yds=2, turnovers=3, plays=4, ot=8, fg=7, def_td=9)
    def __init__(self, P, T, names, combo): self.P, self.T, self.names, self.combo = P, T, names, combo
    def __len__(self): return len(self.T)
    def only(self, mask): return Games(self.P[mask], self.T[mask], self.names, self.combo[mask])
    def get(self, key):
        who, stat = key.split('|')
        if who in ('home', 'away'):
            j = {'3rd_att': 5, '3rd_conv': 6}.get(stat, self.TEAM.get(stat)); return self.T[:, 0 if who == 'home' else 1, j].astype(float)
        i = self.names.get(who)
        if i is None: return np.zeros(len(self))
        if stat == 'any_td': return (self.P[:, i, 8] + self.P[:, i, 12]).astype(float)
        return self.P[:, i, engine5.PSTAT[stat]].astype(float)

def targets_without(tg, out):
    """Projected numbers when some players sit: their work goes to the teammates who play, minus a little."""
    if not tg: return None
    tg = copy.deepcopy(tg)
    for s in ('home', 'away'):
        ps = tg[s]['players']; gone = [p for p in ps if p['name'] in out]; left = [p for p in ps if p['name'] not in out]
        for keys, keep in ((('rec', 'recy'), .85), (('ruy',), .95)):
            for k in keys:
                lost = sum(p.get(k, 0) for p in gone); have = sum(p.get(k, 0) for p in left)
                if lost and have:
                    for p in left: p[k] = p.get(k, 0) * (1 + keep * lost / have)
        if gone:
            tg[s]['pay'] -= .15 * sum(p.get('recy', 0) for p in gone)
            up = 1 + .5 * sum(p.get('atd', 0) or 0 for p in gone) / max(.3, sum(p.get('atd', 0) or 0 for p in left))
            for p in left: p['atd'] = min(.9, (p.get('atd') or 0) * up)
        tg[s]['players'] = left
    return tg

def run(cfg, sims, seed):
    """Simulate. Each combination of questionable players playing or sitting is its own matchup,
    simulated in proportion to its chance. With a "targets" block the engine is tuned to it first."""
    lg = league_for(cfg); avail = check_availability(cfg)
    combos = list(itertools.product([True, False], repeat=len(avail))); rng = np.random.default_rng(seed)
    probs = np.array([math.prod(a['p_play'] if c else 1 - a['p_play'] for a, c in zip(avail, combo)) for combo in combos])
    counts = rng.multinomial(sims, probs / probs.sum()); Ms, cfgs, parts = [], [], []; names = {}
    for i, combo in enumerate(combos):
        c, out = cfg, set()
        for a, plays in zip(avail, combo):
            if not plays: c = apply_patch(c, a.get('if_out', {})); out.add(a['player'])
        if out: c = remove_out(c, out)
        g = c.get('game', {}); M = {'home': build_offense(c['home'], c['away'], g, True, lg), 'away': build_offense(c['away'], c['home'], g, False, lg)}
        tg = targets_without(c.get('targets'), out)
        if tg and counts[i]:
            M, N = tune5.tune(M, tg, g, n=4000 if engine5.FAST else 700, iters=12 if engine5.FAST else 6)
            fs, ts, ut, uc, ex = tune5.FORM, tune5.TEAM, tune5.UTGT, tune5.UCAR, True
        else:
            N = tune5.name_index(M); fs, ts, ut, uc, ex = FORM_SD, TEAM_SD, 0., 0., False
        fs, ts = float(g.get('form_sd', fs)), float(g.get('team_form_sd', ts))
        for n in N: names.setdefault(n, len(names))
        Ms.append(M); cfgs.append(c)
        if counts[i]: parts.append((i, N) + engine5.simulate(M, N, counts[i], seed * 1000 + i, g, fs, ts, ut, uc, ex))
    P = np.zeros((sims, len(names), 15), np.int16); T = np.zeros((sims, 2, 10), np.int16); cidx = np.zeros(sims, int); k = 0
    for i, N, p, t in parts:
        m = len(t); T[k:k + m] = t; cidx[k:k + m] = i
        for n, j in N.items(): P[k:k + m, names[n]] = p[:, j]
        k += m
    order = rng.permutation(sims); games = Games(P[order], T[order], names, cidx[order])
    return games, dict(Ms=Ms, cfgs=cfgs, combos=combos, avail=avail, cidx=games.combo)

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
                'rush_td', 'targets', 'rec', 'rec_yds', 'rec_td', 'long_rec', 'any_td', 'scrambles'}   # any_td = rushing or receiving

def arr(games, key): return games.get(key)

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
                   margin=np.mean(hp - ap), margin_sd=np.std(hp - ap), total=np.mean(hp + ap),
                   total_sd=np.std(hp + ap),
                   home_yds=arr(games, 'home|yds').mean(), away_yds=arr(games, 'away|yds').mean(),
                   home_turnovers=arr(games, 'home|turnovers').mean(), away_turnovers=arr(games, 'away|turnovers').mean())
    print(f"\n{a} @ {h}   ({N:,} simulations)")
    print(f"  Projected score  {h} {hp.mean():.1f} - {a} {ap.mean():.1f}   (medians {np.median(hp):.0f}-{np.median(ap):.0f})")
    print(f"  Win probability  {h} {summary['home_win']:.1%}   {a} {summary['away_win']:.1%}   tie {summary['tie']:.1%}")
    print(f"  Total points     mean {np.mean(hp + ap):.1f}, median {np.median(hp + ap):.0f}, SD {np.std(hp + ap):.1f}")
    print(f"  Margin ({h})     mean {np.mean(hp - ap):+.1f}, SD {np.std(hp - ap):.1f}")
    print(f"  Yards            {h} {summary['home_yds']:.0f} - {a} {summary['away_yds']:.0f}   "
          f"turnovers {summary['home_turnovers']:.2f} - {summary['away_turnovers']:.2f}")
    pl = {s: arr(games, f'{s}|plays').mean() for s in ('home', 'away')}
    c3 = {s: arr(games, f'{s}|3rd_conv').sum() / max(1, arr(games, f'{s}|3rd_att').sum()) for s in ('home', 'away')}
    summary.update(home_plays=pl['home'], away_plays=pl['away'], home_3rd=c3['home'], away_3rd=c3['away'])
    print(f"  Plays, 3rd down  {h} {pl['home']:.1f} plays, {c3['home']:.1%} on 3rd   "
          f"{a} {pl['away']:.1f} plays, {c3['away']:.1%} on 3rd")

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
            g = games.only(mk)
            if not len(g): continue
            share = f" [{mk.mean():.0%} of games]" if len(qbs) > 1 else ""
            print(f"   {T['name']}: {q}{share} {arr(g, q + '|pass_yds').mean():.0f} pass yds "
                  f"({arr(g, q + '|pass_att').mean():.0f} att, {arr(g, q + '|int').mean():.2f} INT), "
                  f"rush {arr(g, q + '|rush_att').mean():.1f} att / {arr(g, q + '|rush_yds').mean():.0f} yds")
        names = list(dict.fromkeys(n for M in ctx['Ms'] for n, *_ in M[side]['rx'] if not n.endswith(' other')))
        for name in names:
            mk = in_lineup(ctx, name, side); g = games.only(mk)
            y = arr(g, name + '|rec_yds')
            if y.mean() >= 15:
                tag = f"  [{mk.mean():.0%} of games]" if mk.mean() < 0.999 else ""
                print(f"     {name:22s} rec {arr(g, name + '|rec').mean():4.1f}  yds {y.mean():5.1f} / {np.median(y):4.0f}{tag}")
        rnames = list(dict.fromkeys(n for M in ctx['Ms'] for n, *_ in M[side]['rush'] if n not in qbs and n != 'QB'))
        for name in rnames:
            mk = in_lineup(ctx, name, side); g = games.only(mk)
            y = arr(g, name + '|rush_yds')
            if y.mean() >= 10:
                print(f"     {name:22s} rush yds {y.mean():5.1f} / {np.median(y):4.0f}")

    # ---- legs: model vs price paid vs no-vig market vs blend, and EV at the price paid
    legs = cfg.get('legs', []); hits = {}; probs = {}; rows = []
    min_ev = game.get('min_ev', MIN_EV)
    if legs:
        w = market_weight
        mkt = {leg_key(l): implied(l) for l in legs}
        print(f"\n  {'Legs':38s} model   price  no-vig   blend      EV")
        for leg in legs:
            lab = leg_label(leg)
            if lab in hits: sys.exit(f"Two legs are both labelled '{lab}'. Give one of them a \"label\".")
            win, push = grade_leg(leg, games)
            is_prop = leg['type'] == 'player'
            active = in_lineup(ctx, leg['player']) if is_prop else np.ones(N, bool)
            pm = leg_prob(leg, win, push, game, active if is_prop else None)
            hits[lab] = (win & ~push, active)         # outright wins, and games the leg isn't void
            mk, mc = implied(leg), mkt.get(leg_key(leg, flip=True))
            fair = mk / (mk + mc) if (mk is not None and mc is not None) else mk
            blend = None if fair is None or math.isnan(pm) else w * fair + (1 - w) * pm
            ev = None if blend is None else blend / mk - 1
            bet = ev is not None and ev >= min_ev
            probs[lab] = (pm, blend)
            star = '*' if (mk is not None and mc is None) else ' '
            f = lambda x: '     -' if x is None else f"{x:6.1%}"
            evs = '      -' if ev is None else f"{ev:+7.1%}"
            print(f"   {lab:36s} {pm:6.1%}  {f(mk)}  {f(fair)}{star} {f(blend)} {evs}{'  <- bet' if bet else ''}")
            rows.append(dict(label=lab, leg=leg, model=pm, price=mk, no_vig=fair, blend=blend, ev=ev, bet=bool(bet),
                             paired=mk is not None and mc is not None))
        print(f"   price = what you pay, as a probability (vig included); no-vig = price with the vig removed "
              f"using the opposite leg\n   (* = no opposite leg given, so the vig is still in it); "
              f"blend = {w:.0%} no-vig + {1 - w:.0%} model.\n   EV = expected profit per $1 at the price you pay, "
              f"using the blend. Flagged as a bet when EV >= {min_ev:.0%}.\n   ML ties: {game.get('ml_ties', 'push')}; "
              f"other pushes are refunds; props on a player who doesn't play are void.")
    combos_out = []
    for combo in cfg.get('combos', []):
        labs = combo['legs']
        for lab in labs:
            if lab not in hits: sys.exit(f"Combo references unknown leg label: {lab}")
        # priced on the games where every player in the combo plays (a sportsbook
        # voids a leg whose player sits, which changes the payout)
        live = np.ones(N, bool)
        for lab in labs: live &= hits[lab][1]
        if not live.any(): sys.exit(f"Combo {labs}: its players never all play in the simulations")
        m = live.copy()
        for lab in labs: m &= hits[lab][0]
        pj = m.sum() / live.sum()
        indep = float(np.prod([hits[l][0][live].mean() for l in labs]))
        lift = pj / indep if indep > 0 else float('nan')
        # same correlation, but each leg moved from the model's chance to the blend's
        adj = 1.0
        for l in labs:
            pm, bl = probs[l]
            if bl is not None and pm > 0: adj *= bl / pm
        pb = min(1.0, pj * adj)
        print(f"\n  Combo: {combo.get('label', ' + '.join(labs))}")
        print(f"    model {pj:.1%}   blend {pb:.1%}   (if the legs were independent: {indep:.1%}; "
              f"correlation x{lift:.2f})")
        note = (f"; priced on the {live.mean():.0%} of sims where all its players play - "
                f"otherwise a leg is void" if live.mean() < 0.999 else "")
        print(f"    a pushed leg counts as a miss here, so this is slightly on the low side{note}")
        cev = None
        if combo.get('payout'):
            be = 1 / combo['payout']; cev = pb * combo['payout'] - 1
            print(f"    payout {combo['payout']}x -> break-even {be:.1%}, EV per $1 {cev:+.2f} (blend)")
        combos_out.append(dict(label=combo.get('label', ' + '.join(labs)), legs=labs, model=pj, blend=pb,
                               independent=indep, correlation=lift, payout=combo.get('payout'), ev=cev))
    return dict(summary=summary, availability=splits, legs=rows, combos=combos_out,
                ml_ties=game.get('ml_ties', 'push'), min_ev=min_ev)

def to_jsonable(x):
    if isinstance(x, dict): return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [to_jsonable(v) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (np.floating, float)): return None if math.isnan(x) else round(float(x), 4)
    if isinstance(x, np.integer): return int(x)
    return x

# ---------------------------------------------------------------- quick combos and fair prices
def all_players(ctx):
    return list(dict.fromkeys(n for M in ctx['Ms'] for sd in ('home', 'away') for n in
                              [M[sd]['qb']] + [r[0] for r in M[sd]['rx']] + [r[0] for r in M[sd]['rush']] if n != 'QB' and not n.endswith(' other')))

def find_player(text, ctx):
    """Match 'Gibbs', 'st. brown' or a full name to one player in the game."""
    k = lambda x: re.sub(r'[^a-z ]', '', x.lower().replace('-', ' ')).strip(); names = all_players(ctx); t = k(text)
    for test in (lambda n: k(n) == t, lambda n: k(n).endswith(' ' + t), lambda n: t in k(n)):
        m = [n for n in names if test(n)]
        if len(m) == 1: return m[0]
        if len(m) > 1: sys.exit(f"'{text}' could be {', '.join(m)}. Use the full name.")
    sys.exit(f"Can't find a player called '{text}'. Players in this game: {', '.join(names)}")

STAT_WORDS = [(r'pass(ing)? tds?|td pass(es)?', 'pass_td'), (r'pass(ing)?( yards| yds)?', 'pass_yds'), (r'rush(ing)?( yards| yds)?', 'rush_yds'),
              (r'rec(eiving)? (yards|yds)|yards|yds', 'rec_yds'), (r'rec(s|eptions?)?|catches', 'rec'), (r'ints?|interceptions?', 'int'), (r'tds?|touchdowns?', 'any_td')]
def parse_leg(text, cfg, ctx):
    """'DET ML', 'NYG +6.5', 'over 49.5', 'Gibbs TD', 'Goff 250+ pass', 'St. Brown 6+ rec', 'Nabers under 74.5 rec yds'"""
    t = ' '.join(text.split()); side = {cfg[s]['name'].lower(): s for s in ('home', 'away')}
    m = re.fullmatch(r'(over|under|o|u) ?(\d+(\.\d+)?)', t, re.I)
    if m: return dict(type='total', side='over' if m[1][0].lower() == 'o' else 'under', line=float(m[2]), label=t)
    m = re.fullmatch(r'(\w+) (ml|win|to win|moneyline)', t, re.I)
    if m and m[1].lower() in side: return dict(type='moneyline', team=side[m[1].lower()], label=t)
    m = re.fullmatch(r'(\w+) ([+-]\d+(\.\d+)?)', t)
    if m and m[1].lower() in side: return dict(type='spread', team=side[m[1].lower()], line=float(m[2]), label=t)
    m = re.fullmatch(r'(.+?) (?:anytime )?(?:td|touchdown)', t, re.I)
    if m and not re.search(r'\d', m[1]): return dict(type='player', player=find_player(m[1], ctx), stat='any_td', side='over', line=.5, label=t)
    m = re.fullmatch(r'(.+?) (?:(\d+)\+|(over|under|o|u) ?(\d+(?:\.\d+)?)) ?(.*)', t, re.I)
    if m:
        stat = next((s for p, s in STAT_WORDS if re.fullmatch(p, m[5].strip().lower())), None)
        if stat is None: sys.exit(f"'{t}': say which stat, for example pass, pass TD, rush, rec yds or rec.")
        if m[2]: return dict(type='player', player=find_player(m[1], ctx), stat=stat, side='over', line=float(m[2]) - .5, label=t)
        return dict(type='player', player=find_player(m[1], ctx), stat=stat, side='over' if m[3][0].lower() == 'o' else 'under', line=float(m[4]), label=t)
    sys.exit(f"Can't read the leg '{t}'. Try: DET ML; NYG +6.5; over 49.5; Gibbs TD; Goff 250+ pass; St. Brown 6+ rec; Nabers 70+ rec yds")

def american(p): return '-' if p <= 0 or p >= 1 else (f"{-100 * p / (1 - p):.0f}" if p >= .5 else f"+{100 * (1 - p) / p:.0f}")

def price_combo(text, cfg, games, ctx, payout=None):
    legs = [parse_leg(x, cfg, ctx) for x in re.split(r'\s*;\s*', text.strip().strip(';'))]; live = np.ones(len(games), bool); hit = live.copy(); ps = []
    for l in legs:
        if l['type'] == 'player': live &= in_lineup(ctx, l['player'])
    for l in legs:
        w, p = grade_leg(l, games); hit &= w & ~p; ps.append((w & ~p)[live].mean())
    pj = hit[live].mean(); ind = float(np.prod(ps)); se = math.sqrt(max(pj * (1 - pj), 1e-9) / live.sum())
    print('\n  Combo')
    for l, p in zip(legs, ps): print(f"   {l['label']:36s} {p:6.1%}   fair {american(p)}")
    if pj == 0: print('   This never happened in the simulations.'); return
    print(f"\n   All of them hit: {pj:.1%} (+/- {1.96 * se:.1%})   fair payout {1 / pj:.2f}x ({american(pj)})")
    print(f"   Multiplying the legs gives {ind:.1%}, so moving together makes this x{pj / ind:.2f} as likely")
    if payout: print(f"   At {payout}x you need {1 / payout:.1%} to break even. Expected value per $1: {pj * payout - 1:+.2f}")

def sheet(cfg, games, ctx):
    print('\n  Fair chances (no market price needed). Compare these with what Polymarket or a book charges.')
    for side in ('home', 'away'):
        q = ctx['Ms'][0][side]['qb']; g = games.only(in_lineup(ctx, q, side)); f = lambda n, st, ls, G: '  '.join(f"{l}+ {np.mean(arr(G, n + '|' + st) >= l):4.0%}" for l in ls)
        print(f"\n   {cfg[side]['name']}\n    {q}: pass {f(q, 'pass_yds', (200, 225, 250, 275, 300), g)}   pass TD {f(q, 'pass_td', (1, 2, 3), g)}   rush {f(q, 'rush_yds', (10, 20, 30, 40), g)}   TD {np.mean(arr(g, q + '|any_td') > 0):.0%}")
        ps = [n for M in ctx['Ms'] for n in [r[0] for r in M[side]['rx']] + [r[0] for r in M[side]['rush']] if n != 'QB' and not n.endswith(' other')]
        for n in dict.fromkeys(ps):
            g = games.only(in_lineup(ctx, n, side))
            if not len(g): continue
            a, b = arr(g, n + '|rec_yds').mean(), arr(g, n + '|rush_yds').mean()
            if a + b < 12: continue
            row = [f"TD {np.mean(arr(g, n + '|any_td') > 0):4.0%}"]
            if b >= 10: row.append('rush ' + f(n, 'rush_yds', (25, 40, 50, 60, 70, 80, 100), g))
            if a >= 10: row.append('rec yds ' + f(n, 'rec_yds', (25, 40, 50, 60, 70, 80, 100), g)); row.append('catches ' + f(n, 'rec', (2, 3, 4, 5, 6, 7), g))
            print(f"    {n:22s} " + '\n                           '.join(row))

# ---------------------------------------------------------------- grading real results
LEDGER_FIELDS = ['created', 'matchup', 'game', 'label', 'type', 'model', 'price', 'no_vig', 'blend',
                 'ev', 'bet', 'paired', 'outcome', 'profit']

def over_under(x, line, side):
    if x == line: return 'push'
    return 'win' if (x > line) == (side == 'over') else 'loss'

def settle(leg, res, ml_ties):
    """How one leg settled in the real game: 'win', 'loss', 'push', 'void',
    or None when the result file doesn't have the numbers it needs."""
    t = leg['type']; per = '_1h' if leg.get('period') == '1h' else ''
    pts = lambda side: res.get(f'{side}_pts{per}')
    if t in ('moneyline', 'spread', 'team_total'):
        mine, theirs = pts(leg['team']), pts(other(leg['team']))
        if mine is None or (theirs is None and t != 'team_total'): return None
    if t == 'moneyline':
        if mine == theirs: return {'lose': 'loss', 'half': 'half'}.get(ml_ties, 'push')
        return 'win' if mine > theirs else 'loss'
    if t == 'spread': return over_under(mine - theirs + leg['line'], 0, 'over')
    if t == 'team_total': return over_under(mine, leg['line'], leg['side'])
    if t == 'total':
        hh, aa = pts('home'), pts('away')
        if hh is None or aa is None: return None
        return over_under(hh + aa, leg['line'], leg['side'])
    if t == 'player':
        name = leg['player']
        if name in res.get('inactive', []): return 'void'
        s = res.get('players', {}).get(name)
        if s is None: return None
        stat = leg['stat']
        if stat == 'any_td' and 'any_td' not in s:
            if 'rush_td' not in s and 'rec_td' not in s: return None
            x = s.get('rush_td', 0) + s.get('rec_td', 0)
        elif stat not in s: return None
        else: x = s[stat]
        return over_under(x, leg['line'], leg['side'])
    return None

def num(x):
    if x is None: return ''
    x = float(x)
    return '' if math.isnan(x) else round(x, 4)

def grade(preds_path, result_path, ledger_path):
    with open(preds_path) as f: preds = json.load(f)
    with open(result_path) as f: res = json.load(f)
    s = preds['summary']; ml_ties = preds.get('ml_ties', 'push')
    name = f"{s['away']} @ {s['home']}"
    hp, ap = res.get('home_pts'), res.get('away_pts')
    print(f"\n{name}")
    print(f"  Projected  {s['home']} {s['home_pts']:.1f} - {s['away']} {s['away_pts']:.1f}   "
          f"(home win {s['home_win']:.1%})")
    if hp is not None and ap is not None:
        print(f"  Actual     {s['home']} {hp} - {s['away']} {ap}   margin miss {(hp - ap) - s['margin']:+.1f}, "
              f"total miss {(hp + ap) - s['total']:+.1f}")
    seen = set()
    if os.path.exists(ledger_path):
        with open(ledger_path, newline='') as f:
            seen = {(r['created'], r['matchup'], r['label']) for r in csv.DictReader(f)}
    new, skipped = [], 0
    print(f"\n  {'Leg':36s} result  model  blend      EV")
    for r in preds.get('legs', []):
        if 'leg' not in r:
            sys.exit("This predictions file was saved by an older draft. Re-run the matchup with --save first.")
        key = (str(preds.get('created')), str(preds.get('matchup')), r['label'])
        if key in seen: skipped += 1; continue
        out = settle(r['leg'], res, ml_ties)
        if out is None:
            print(f"   {r['label']:36s} (no result data - add it to the result file to grade this leg)"); continue
        profit = None
        if r.get('price'): profit = {'win': 1 / r['price'] - 1, 'loss': -1.0,
                                     'half': 0.5 / r['price'] - 1}.get(out, 0.0)
        f = lambda x: '     -' if x is None else f"{x:6.1%}"
        print(f"   {r['label']:36s} {out:6s} {f(r.get('model'))} {f(r.get('blend'))} "
              f"{'      -' if r.get('ev') is None else format(r['ev'], '+7.1%')}{'  (bet)' if r.get('bet') else ''}")
        new.append(dict(created=key[0], matchup=key[1], game=name, label=r['label'], type=r['leg']['type'],
                        model=num(r.get('model')), price=num(r.get('price')), no_vig=num(r.get('no_vig')),
                        blend=num(r.get('blend')), ev=num(r.get('ev')), bet=int(bool(r.get('bet'))),
                        paired=int(bool(r.get('paired'))),
                        outcome=out, profit=num(profit)))
    if skipped: print(f"   ({skipped} legs from this file were already in {ledger_path}, skipped)")
    if new:
        exists = os.path.exists(ledger_path)
        with open(ledger_path, 'a', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
            if not exists: wr.writeheader()
            wr.writerows(new)
        print(f"\n  Added {len(new)} legs to {ledger_path}")
    summary(ledger_path)

def summary(ledger_path):
    if not os.path.exists(ledger_path): sys.exit(f"No ledger at {ledger_path} yet. Grade a game first with --grade.")
    with open(ledger_path, newline='') as f: rows = list(csv.DictReader(f))
    fl = lambda v: None if v in ('', None) else float(v)
    games = {(r['created'], r['matchup']) for r in rows}
    print(f"\nLedger {ledger_path}: {len(rows)} legs from {len(games)} games")
    dec = [r for r in rows if r['outcome'] in ('win', 'loss') and fl(r['model']) is not None]
    if not dec: print("  No settled win/loss legs yet."); return
    y = np.array([r['outcome'] == 'win' for r in dec], float)
    pm = np.array([fl(r['model']) for r in dec])
    print(f"  All legs:  {int(y.sum())}-{len(y) - int(y.sum())} (model expected {pm.sum():.1f} wins)")
    # only legs priced on both sides have the vig properly removed, so only they give a fair comparison
    priced = [i for i, r in enumerate(dec) if r.get('paired') == '1' and fl(r['blend']) is not None]
    if not priced: print("  (Model vs market needs legs priced on both sides - add the opposite side's odds too.)")
    if priced:
        yy = y[priced]
        b = {k: np.mean((np.array([fl(dec[i][k]) for i in priced]) - yy) ** 2) for k in ('model', 'no_vig', 'blend')}
        verdict = ('the model is more accurate than the market so far' if b['model'] < b['no_vig'] else
                   'the market is more accurate than the model so far')
        print(f"  Brier score on {len(priced)} two-sided legs (lower = better): model {b['model']:.4f}   "
              f"no-vig market {b['no_vig']:.4f}   blend {b['blend']:.4f}")
        print(f"    -> {verdict}")
    bets = [r for r in rows if r['bet'] == '1' and r['outcome'] in ('win', 'loss', 'push', 'void', 'half')]
    if bets:
        wn = sum(r['outcome'] == 'win' for r in bets); ls = sum(r['outcome'] == 'loss' for r in bets)
        pu = len(bets) - wn - ls; units = sum(fl(r['profit']) or 0 for r in bets)
        print(f"  Flagged bets: {wn}-{ls}-{pu}, {units:+.2f} units at 1 unit each, "
              f"ROI {units / max(1, wn + ls):+.1%}")
    allp = [fl(r['profit']) for r in rows if fl(r['profit']) is not None and r['outcome'] in ('win', 'loss', 'push', 'half')]
    if allp:
        print(f"  Betting every priced leg: {sum(allp):+.2f} units over {len(allp)} (expect about minus the vig)")
    if len(dec) < 150:
        print(f"  Only {len(dec)} settled legs, and legs from the same game move together, so this is "
              f"still mostly noise. Keep logging.")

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

def calibrate(sims, seed, form_sd=None):
    game = {} if form_sd is None else {"form_sd": form_sd}
    cfg = {"home": average_team("HOME"), "away": average_team("AWAY"), "game": game}
    games, _ = run(cfg, sims, seed)
    hp, ap = arr(games, 'home|pts'), arr(games, 'away|pts')
    m = hp - ap
    conv = arr(games, 'home|3rd_conv').sum() / max(1, arr(games, 'home|3rd_att').sum())
    att = arr(games, 'HOME_QB|pass_att').sum()
    ot = arr(games, 'ot') > 0
    print(f"League-average vs league-average ({sims:,} sims)")
    print(f"  points/team {np.mean((hp + ap) / 2):.1f}   (NFL ~21-23)")
    print(f"  plays/team  {arr(games, 'home|plays').mean():.1f}   (NFL ~60-63)")
    print(f"  yards/team  {np.mean((arr(games, 'home|yds') + arr(games, 'away|yds')) / 2):.0f}")
    print(f"  comp% / YPA {arr(games, 'HOME_QB|cmp').sum() / att:.3f} / {arr(games, 'HOME_QB|pass_yds').sum() / att:.2f}"
          f"   (inputs {LEAGUE['comp']} / {LEAGUE['ypa']})")
    print(f"  3rd-down %  {conv:.1%}   (NFL ~38-40%)")
    print(f"  home margin {np.mean(m):+.1f}  (NFL home edge ~+1.5 to +2)")
    print(f"  home win %  {np.mean(hp > ap):.1%}")
    print(f"  margin SD   {np.std(m):.1f}   (NFL ~13.5-14)")
    print(f"  total SD    {np.std(hp + ap):.1f}   (NFL ~13-14)")
    print(f"  decided by exactly 3 / 7 / 1-8 pts: {np.mean(abs(m) == 3):.1%} / {np.mean(abs(m) == 7):.1%} / "
          f"{np.mean((abs(m) >= 1) & (abs(m) <= 8)):.1%}   (NFL ~14-15% / ~9% / ~50%)")
    print(f"  overtime    {ot.mean():.1%} of games; {np.mean(hp[ot] == ap[ot]) if ot.any() else 0:.0%} of OT games end tied")

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Play-by-play NFL Monte Carlo model")
    ap.add_argument('matchup', nargs='?', help='matchup JSON file')
    ap.add_argument('--sims', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--market-weight', type=float, default=None,
                    help='weight on the no-vig market in the blend (default: game.market_weight or 0.7)')
    ap.add_argument('--combo', metavar='LEGS', help='price one combo, legs separated by semicolons, for example "DET ML; Gibbs TD; over 49.5"')
    ap.add_argument('--payout', type=float, help='with --combo: what it pays per $1, for example 4.2')
    ap.add_argument('--sheet', action='store_true', help='fair chances for every common prop')
    ap.add_argument('--save', metavar='PATH', help='write the predictions to a JSON file for grading later')
    ap.add_argument('--grade', metavar='PREDS', help='settle a saved predictions file against --result')
    ap.add_argument('--result', metavar='RESULT', help='JSON with the real final score and player stats')
    ap.add_argument('--ledger', default='ledger.csv', help='running results file (default ledger.csv)')
    ap.add_argument('--summary', action='store_true', help='show how the model is doing so far')
    ap.add_argument('--calibrate', action='store_true', help='run league-average sanity check')
    ap.add_argument('--form-sd', type=float, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.calibrate:
        return calibrate(args.sims, args.seed, args.form_sd)
    if args.grade:
        if not args.result: ap.error('--grade needs --result result.json')
        return grade(args.grade, args.result, args.ledger)
    if args.summary:
        return summary(args.ledger)
    if not args.matchup:
        ap.error('give a matchup JSON file, or --calibrate / --grade / --summary')
    with open(args.matchup, encoding='utf-8') as f:
        cfg = json.load(f)
    w = args.market_weight if args.market_weight is not None else cfg.get('game', {}).get('market_weight', 0.7)
    if not 0 <= w <= 1: ap.error('--market-weight must be between 0 and 1')
    games, ctx = run(cfg, args.sims, args.seed)
    if args.combo: return price_combo(args.combo, cfg, games, ctx, args.payout)
    if args.sheet: return sheet(cfg, games, ctx)
    out = report(cfg, games, ctx, w)
    if args.save:
        out.update(created=datetime.datetime.now().isoformat(timespec='seconds'), matchup=args.matchup,
                   seed=args.seed, market_weight=w)
        with open(args.save, 'w') as f:
            json.dump(to_jsonable(out), f, indent=1)
        print(f"\n  Saved predictions to {args.save}")

if __name__ == '__main__':
    main()
