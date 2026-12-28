#!/usr/bin/env python3
"""
nfl_sim.py - a play-by-play Monte Carlo model for any NFL matchup.

    python nfl_sim.py matchup.json               # simulate and grade every leg/combo
    python nfl_sim.py matchup.json --sims 50000  # more simulations = less noise
    python nfl_sim.py --calibrate                # sanity-check the engine (avg vs avg)

Everything team-specific lives in the JSON matchup file (see matchup_template.json
and README.md). The engine itself knows nothing about any team.

How it works
  1. Each unit's stats are regressed toward a prior (league average by default)
     because early-season samples are small.
  2. Offense and opposing defense are combined with a log5 / multiplicative
     matchup adjustment relative to league average.
  3. Home-field, weather and stadium (altitude) adjustments are applied.
  4. Games are simulated play by play: downs, distance, field position, clock,
     situational run/pass calls, sacks, interceptions, fumbles, penalties,
     4th-down decisions, field goals, punts and overtime.
  5. Every leg (moneyline, spread, totals, team totals, player props) is graded
     on every simulated game, so parlay probabilities include correlation.
"""
import argparse, json, math, random, sys
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------- constants
LEAGUE = dict(comp=0.655, ypa=7.0, sack=0.068, intr=0.022, ypc_rush=4.3,
              pass_rate=0.57, fum_run=0.006)
KICKOFF_START = 32          # avg start after kickoff (2025+ kickoff rules)
PEN_DEF, PEN_OFF = 0.075, 0.035   # per-snap accepted penalty rates
STICKS = 0.55               # share of 3rd/4th-down completions thrown to the sticks
BASE_FG_RANGE = 56          # longest normal FG attempt (yards)

# ---------------------------------------------------------------- helpers
def odds(p): return p / (1 - p)
def log5(off, deff, lg):
    o = odds(off) * odds(deff) / odds(lg)
    return o / (1 + o)
def mult(off, deff, lg): return off * deff / lg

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

# ---------------------------------------------------------------- matchup prep
def build_offense(team, opp, game, is_home):
    """Combine one team's offense with the opponent's defense."""
    k = game.get('regression_k', 150); kr = game.get('regression_k_rush', 100)
    o, d = team['offense'], opp['defense']
    off = dict(comp=val(o['comp'], LEAGUE['comp'], k), ypa=val(o['ypa'], LEAGUE['ypa'], k),
               sack=val(o['sack_rate'], LEAGUE['sack'], k), intr=val(o['int_rate'], LEAGUE['intr'], k),
               ypc=val(o['ypc_rush'], LEAGUE['ypc_rush'], kr))
    dfn = dict(comp=val(d['comp_allowed'], LEAGUE['comp'], k), ypa=val(d['ypa_allowed'], LEAGUE['ypa'], k),
               sack=val(d['sack_rate'], LEAGUE['sack'], k), intr=val(d['int_rate'], LEAGUE['intr'], k),
               ypc=val(d['ypc_allowed'], LEAGUE['ypc_rush'], kr))
    # manual adjustments (injuries etc.) on the defense, e.g. {"ypa_allowed": +0.3}
    adj = d.get('adjust', {})
    dfn['comp'] += adj.get('comp_allowed', 0); dfn['ypa'] += adj.get('ypa_allowed', 0)
    dfn['sack'] += adj.get('sack_rate', 0); dfn['intr'] += adj.get('int_rate', 0)
    dfn['ypc'] += adj.get('ypc_allowed', 0)
    oadj = o.get('adjust', {})
    for key, src in (('comp', 'comp'), ('ypa', 'ypa'), ('sack', 'sack_rate'), ('intr', 'int_rate'), ('ypc', 'ypc_rush')):
        off[key] += oadj.get(src, 0)

    M = dict(comp=log5(off['comp'], dfn['comp'], LEAGUE['comp']),
             ypa=mult(off['ypa'], dfn['ypa'], LEAGUE['ypa']),
             sack=log5(off['sack'], dfn['sack'], LEAGUE['sack']),
             intr=log5(off['intr'], dfn['intr'], LEAGUE['intr']),
             ypc=mult(off['ypc'], dfn['ypc'], LEAGUE['ypc_rush']),
             pass_rate=o.get('pass_rate', LEAGUE['pass_rate']),
             fum_run=o.get('fumble_rate_run', LEAGUE['fum_run']),
             pace=o.get('pace', 1.0))
    # home field (neutral site -> set game.home_field = 0)
    hfa = game.get('home_field', 0.03) * (1 if is_home else -1)
    M['ypa'] *= 1 + hfa; M['ypc'] *= 1 + hfa; M['sack'] *= 1 - hfa
    # weather
    wx = game.get('weather', {})
    M['ypa'] *= wx.get('ypa_mult', 1.0); M['comp'] += wx.get('comp_add', 0.0)
    M['fum_run'] *= wx.get('fumble_mult', 1.0)
    M['ypcomp'] = M['ypa'] / M['comp']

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

def other(side): return 'away' if side == 'home' else 'home'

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
        # ---- pass
        if rng.random() < p:
            if rng.random() < T['sack']:
                loss = max(1, int(rng.gauss(7, 2.5))); yl -= loss; gain = -loss
                st[f'{qb}|sacked'] += 1; clock -= 38 * T['pace']
                if rng.random() < 0.044:          # strip-sack lost
                    st[f'{off}|turnovers'] += 1
                    return dfn, max(1, 100 - yl), clock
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
                    st[f'{qb}|cmp'] += 1; st[f'{qb}|pass_yds'] += g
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
            st[f'{carrier}|rush_att'] += 1; st[f'{carrier}|rush_yds'] += g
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

# ---------------------------------------------------------------- grading legs
PLAYER_STATS = {'pass_att', 'cmp', 'pass_yds', 'pass_td', 'int', 'sacked', 'rush_att', 'rush_yds',
                'rush_td', 'targets', 'rec', 'rec_yds', 'rec_td', 'long_rec', 'any_td'}

def arr(games, key):
    if key.endswith('|any_td'):
        p = key.split('|')[0]
        return np.array([g.get(f'{p}|rush_td', 0) + g.get(f'{p}|rec_td', 0) for g in games])
    return np.array([g.get(key, 0) for g in games], dtype=float)

def grade_leg(leg, games):
    t = leg['type']; per = '_1h' if leg.get('period') == '1h' else ''
    if t in ('moneyline', 'spread', 'team_total'):
        team = leg['team']; mine = arr(games, f'{team}|pts{per}'); theirs = arr(games, f'{other(team)}|pts{per}')
    if t == 'moneyline':
        return mine > theirs
    if t == 'spread':                 # line is from this team's view: -2.5 = favored by 2.5
        return mine - theirs + leg['line'] > 0
    if t == 'total':
        tot = arr(games, f'home|pts{per}') + arr(games, f'away|pts{per}')
        return tot > leg['line'] if leg['side'] == 'over' else tot < leg['line']
    if t == 'team_total':
        return mine > leg['line'] if leg['side'] == 'over' else mine < leg['line']
    if t == 'player':
        if leg['stat'] not in PLAYER_STATS:
            sys.exit(f"Unknown stat '{leg['stat']}'. Use one of: {sorted(PLAYER_STATS)}")
        x = arr(games, f"{leg['player']}|{leg['stat']}")
        return x > leg['line'] if leg['side'] == 'over' else x < leg['line']
    sys.exit(f'Unknown leg type: {t}')

def leg_label(leg):
    if 'label' in leg: return leg['label']
    t = leg['type']; per = ' (1H)' if leg.get('period') == '1h' else ''
    if t == 'moneyline': return f"{leg['team']} ML{per}"
    if t == 'spread': return f"{leg['team']} {leg['line']:+g}{per}"
    if t == 'total': return f"{leg['side']} {leg['line']}{per}"
    if t == 'team_total': return f"{leg['team']} TT {leg['side']} {leg['line']}{per}"
    return f"{leg['player']} {leg['stat']} {leg['side']} {leg['line']}"

# ---------------------------------------------------------------- reporting
def report(cfg, games, M):
    N = len(games)
    h, a = cfg['home']['name'], cfg['away']['name']
    hp, ap = arr(games, 'home|pts'), arr(games, 'away|pts')
    print(f"\n{a} @ {h}   ({N:,} simulations)")
    print(f"  Projected score  {h} {hp.mean():.1f} - {a} {ap.mean():.1f}   (medians {np.median(hp):.0f}-{np.median(ap):.0f})")
    print(f"  Win probability  {h} {np.mean(hp > ap):.1%}   {a} {np.mean(ap > hp):.1%}   tie {np.mean(hp == ap):.1%}")
    print(f"  Total points     mean {np.mean(hp + ap):.1f}, median {np.median(hp + ap):.0f}")
    print(f"  Margin ({h})     mean {np.mean(hp - ap):+.1f}")

    print("\n  Player projections (mean / median)")
    for side in ('home', 'away'):
        T = M[side]
        q = T['qb']
        print(f"   {T['name']}: {q} {arr(games, q + '|pass_yds').mean():.0f} pass yds "
              f"({arr(games, q + '|pass_att').mean():.0f} att, {arr(games, q + '|int').mean():.2f} INT)")
        for name, *_ in T['rx']:
            y = arr(games, name + '|rec_yds')
            if y.mean() >= 15:
                print(f"     {name:22s} rec {arr(games, name + '|rec').mean():4.1f}  yds {y.mean():5.1f} / {np.median(y):4.0f}")
        for name, *_ in T['rush']:
            nm = q if name == 'QB' else name
            y = arr(games, nm + '|rush_yds')
            if y.mean() >= 10:
                print(f"     {nm:22s} rush yds {y.mean():5.1f} / {np.median(y):4.0f}")

    legs = cfg.get('legs', [])
    hits = {}
    if legs:
        print("\n  Legs                                        model   market    edge")
        for leg in legs:
            lab = leg_label(leg); hit = grade_leg(leg, games); hits[lab] = hit
            pm = hit.mean(); mk = leg.get('market')
            mk_s = f"{mk:6.1%}" if mk is not None else "     -"
            ed_s = f"{pm - mk:+6.1%}" if mk is not None else "     -"
            print(f"   {lab:42s} {pm:6.1%}   {mk_s}  {ed_s}")
    for combo in cfg.get('combos', []):
        m = np.ones(N, bool)
        for lab in combo['legs']:
            if lab not in hits: sys.exit(f"Combo references unknown leg label: {lab}")
            m &= hits[lab]
        pj = m.mean(); indep = np.prod([hits[l].mean() for l in combo['legs']])
        print(f"\n  Combo: {combo.get('label', ' + '.join(combo['legs']))}")
        print(f"    model joint probability {pj:.1%}  (if legs were independent: {indep:.1%})")
        if combo.get('payout'):
            be = 1 / combo['payout']
            print(f"    payout {combo['payout']}x -> break-even {be:.1%}, model EV per $1 {pj * combo['payout'] - 1:+.2f}")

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
    games, M = run(cfg, sims, seed)
    hp, ap = arr(games, 'home|pts'), arr(games, 'away|pts')
    conv = arr(games, 'home|3rd_conv').sum() / max(1, arr(games, 'home|3rd_att').sum())
    print(f"League-average vs league-average ({sims:,} sims)")
    print(f"  points/team {np.mean((hp + ap) / 2):.1f}   (NFL ~21-23)")
    print(f"  plays/team  {arr(games, 'home|plays').mean():.1f}   (NFL ~60-63)")
    print(f"  3rd-down %  {conv:.1%}   (NFL ~38-40%)")
    print(f"  home margin {np.mean(hp - ap):+.1f}  (NFL home edge ~+1.5 to +2)")
    print(f"  home win %  {np.mean(hp > ap):.1%}")

# ---------------------------------------------------------------- main
def run(cfg, sims, seed):
    game = cfg.get('game', {})
    M = {'home': build_offense(cfg['home'], cfg['away'], game, True),
         'away': build_offense(cfg['away'], cfg['home'], game, False)}
    rng = random.Random(seed)
    games = [simulate_game(rng, M, game) for _ in range(sims)]
    return games, M

def main():
    ap = argparse.ArgumentParser(description="Play-by-play NFL Monte Carlo model")
    ap.add_argument('matchup', nargs='?', help='matchup JSON file')
    ap.add_argument('--sims', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--calibrate', action='store_true', help='run league-average sanity check')
    args = ap.parse_args()
    if args.calibrate:
        return calibrate(args.sims, args.seed)
    if not args.matchup:
        ap.error('give a matchup JSON file, or --calibrate')
    with open(args.matchup) as f:
        cfg = json.load(f)
    games, M = run(cfg, args.sims, args.seed)
    report(cfg, games, M)

if __name__ == '__main__':
    main()
