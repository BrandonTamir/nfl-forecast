#!/usr/bin/env python3
"""
CLAUDENFLdraft4.py - a play-by-play Monte Carlo model for any NFL matchup.

    python CLAUDENFLdraft4.py matchup.json                        # simulate and price every leg/combo
    python CLAUDENFLdraft4.py matchup.json --sims 50000           # more simulations = less noise
    python CLAUDENFLdraft4.py matchup.json --save preds.json      # save the numbers BEFORE kickoff
    python CLAUDENFLdraft4.py matchup.json --market-weight 0.7    # how much the blend trusts the market
    python CLAUDENFLdraft4.py --grade preds.json --result result.json   # settle a game into ledger.csv
    python CLAUDENFLdraft4.py --summary                           # how the model is doing so far
    python CLAUDENFLdraft4.py --calibrate                         # sanity-check the engine (avg vs avg)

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
  5. Every simulated game also draws each offense's "form" for the day (good day /
     bad day, game.form_sd), so the spread of outcomes matches real NFL games
     instead of every game being played by identical teams.
  6. Games are simulated play by play: downs, distance, field position, clock,
     timeouts, the two-minute warning, situational run/pass calls, sacks, QB
     scrambles, interceptions, fumbles, penalties, 4th-down decisions, field goals
     (including last-second kicks), punts, kneel-downs, 2-point tries, onside
     kicks and overtime.
  7. Every leg (moneyline, spread, totals, team totals, player props) is graded
     on every simulated game, so parlay probabilities include correlation.
     Market prices are de-vigged in pairs and blended with the model, and EV is
     measured against the price you actually pay (vig included).
  8. --save writes the predictions; after the game, --grade settles them against
     the real box score into a running ledger (ledger.csv), and --summary shows
     whether the model is beating the market.

New optional JSON keys in draft 3 (old matchup files still work unchanged)
  legs[].odds            American odds (-110, +145) instead of "market" (a probability)
  game.form_sd           game-to-game swing in each offense's efficiency (default FORM_SD; 0 = off)
  game.team_form_sd      whole-team good/bad day (default TEAM_SD; 0 = off)
  game.min_ev            EV a leg needs to be flagged as a bet (default 0.02 = 2%)
  game.playoff           true -> overtime keeps going until someone wins
  rushers "QB" entry     "ypc": average gain on designed QB runs (default 2.5)

New optional JSON keys in draft 4 (draft 3 matchup files still work, with identical results)
  offense.third_down          3rd-down conversion rate, e.g. {"value": 0.455, "n": 88}
  defense.third_down_allowed  3rd-down conversion rate allowed, e.g. {"value": 0.258, "n": 62}
  league.third_down           league 3rd-down conversion rate (default 0.393)
  game.regression_k_3rd       pseudo-attempts these are regressed with (default 250: they are noisy)
      The regressed rates are combined (log5) into a matchup target. On 3rd and 4th down,
      completions, reaching the sticks and short runs are nudged toward that target.
      This is how possession dominance (long drives, quick opponent punts, so a lopsided
      share of the game's plays) gets into the engine; tempo stays in "pace".
  game.ml_ties "half"         now also used when grading: a tied moneyline pays half
      (Polymarket settles a tie at $0.50), recorded in the ledger as "half".
  Availability entries can be defenders or kickers too: leave out drop_receivers /
      drop_rushers and patch "defense" / "kicker_shift" instead.
  The report and --save now include plays and 3rd-down conversion per team.
"""
import argparse, copy, csv, datetime, itertools, json, math, os, random, sys
from collections import defaultdict

import numpy as np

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

def apply_form(T, z, sd):
    """One offense on one simulated day. z ~ N(0, sd) moves its yardage, catch,
    sack and interception rates together: good days and bad days, plus the fact
    that our inputs are estimates. Centred so the average day is unchanged."""
    f = math.exp(z - sd * sd / 2)
    U = dict(T)
    U['ypc'] = T['ypc'] * f; U['scr_mean'] = T['scr_mean'] * f; U['qb_run'] = T['qb_run'] * f
    U['rx'] = [(n, s, shift(c, 0.5 * z), y * f) for n, s, c, y in T['rx']]
    U['sack'] = shift(T['sack'], -z); U['intr'] = shift(T['intr'], -z)
    return U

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

def run_clock(clock, half_end, play_time, between, stopped):
    """Clock after one snap: the play itself, plus the time until the next snap
    unless the clock stopped. The clock always stops at the two-minute warning."""
    before = clock
    clock -= play_time if stopped else play_time + between
    tw = half_end + 120
    if before > tw and clock < tw: clock = min(tw, before - play_time)
    return clock

def can_kneel(t_left, kneels, def_tos):
    """Can the leading team run out the clock with kneel-downs from here?"""
    t = t_left
    for _ in range(kneels):
        before = t; t -= 2
        if t <= 0: return True
        if def_tos > 0: def_tos -= 1; continue
        t -= KNEEL_RUNOFF
        if before > 120 and t < 120: t = min(120, before - 2)    # two-minute warning
        if t <= 0: return True
    return False

def kickoff(rng, kicker, score, clock, half_end, ot):
    """Kickoff after a score -> (next_offense, yardline). A team trailing late
    by 1-16 tries an onside kick."""
    recv = other(kicker)
    behind = score[recv] - score[kicker]
    if half_end == 0 and not ot and 0 < behind <= 16 and clock < 180:
        if rng.random() < ONSIDE_RECOVERY: return kicker, 48
        return recv, 55
    return recv, KICKOFF_START

def drive(rng, M, off, yl, clock, half_end, score, st, game, tos, ot=False):
    """Simulate one possession. Returns (next_offense, next_yardline, clock).
    tos holds each team's timeouts left in this half and is updated in place."""
    T, dfn = M[off], other(off)
    max_fg = BASE_FG_RANGE + game.get('fg_range_bonus', 0) - game.get('weather', {}).get('fg_dist_penalty', 0)
    second_half = half_end == 0          # second half and overtime
    down, togo = 1, 10
    qb = T['qb']

    def field_goal(yl, clock):
        clock -= 6
        if rng.random() < fg_prob(117 - yl, T['kick'], game):
            score[off] += 3; st[f'{off}|fg'] += 1; clock -= KICK_TIME
            return kickoff(rng, off, score, clock, half_end, ot) + (clock,)
        st[f'{off}|fg_miss'] += 1
        return dfn, max(20, 100 - (yl - 7)), clock       # spot of the kick, or the 20

    def touchdown(clock):
        score[off] += 6
        d = score[off] - score[dfn]
        if second_half and clock - half_end < 900 and d in (-10, -5, -2, 1, 5):
            score[off] += 2 * (rng.random() < TWO_PT)        # standard late-game 2-point chart
        else:
            score[off] += rng.random() < XP
        clock -= KICK_TIME
        return kickoff(rng, off, score, clock, half_end, ot) + (clock,)

    def defensive_td(clock):
        score[dfn] += 7; st[f'{dfn}|def_td'] += 1; clock -= KICK_TIME
        return kickoff(rng, dfn, score, clock, half_end, ot) + (clock,)

    while clock > half_end:
        t_left = clock - half_end
        diff = score[off] - score[dfn]; need = -diff
        late = second_half and clock < 900
        if second_half:
            hurry = ((diff < 0 and (t_left < 240 or (need > 8 and t_left < 480) or (need > 16 and late)))
                     or (diff == 0 and t_left < 120))      # tied late: drive for the winning FG
        else:
            hurry = t_left < 120
        milk = second_half and diff > 0 and t_left < 420
        fg_dist = 117 - yl; in_range = fg_dist <= max_fg

        # ---- victory formation: a leading team kneels when that ends the game
        if second_half and diff > 0 and down < 4 and yl > 2:
            def_tos = tos[dfn] if diff <= 16 else 0
            if can_kneel(t_left, 4 - down, def_tos):
                yl -= 1; down += 1; togo += 1
                st[f'{qb}|rush_att'] += 1; st[f'{qb}|rush_yds'] -= 1; st[f'{off}|yds'] -= 1
                stopped = def_tos > 0 and clock - 2 > half_end
                if stopped: tos[dfn] -= 1
                clock = run_clock(clock, half_end, 2, KNEEL_RUNOFF, stopped)
                continue
        # ---- end of the first half when backed up: kneel it out
        if not second_half and t_left <= 20 and yl < 50 and down < 4:
            yl -= 1; st[f'{qb}|rush_att'] += 1; st[f'{qb}|rush_yds'] -= 1; st[f'{off}|yds'] -= 1
            return off, yl, half_end
        # ---- last snap of a half: kick if points help (any time in the 1st half;
        #      in the 2nd half / OT only to tie or take the lead)
        if in_range and t_left <= 25 and (tos[off] == 0 or fg_dist <= 45 or t_left <= 12) \
                and (not second_half or -3 <= diff <= 0):
            return field_goal(yl, clock)

        # ---- play-call tendency
        p = T['pass_rate']
        if down == 3: p = 0.88 if togo >= 5 else (0.55 if togo >= 3 else 0.35)
        elif down == 2 and togo >= 8: p += 0.10
        elif down == 1: p -= 0.03
        if late and diff < -8: p = max(p, 0.80)
        elif late and diff < 0: p += 0.12
        elif late and diff > 8: p -= 0.25
        elif late and diff > 0: p -= 0.12
        if hurry and not second_half: p = max(p, 0.75)
        p = min(0.95, max(0.15, p))
        # ---- 4th down
        if down == 4:
            go = ((togo <= 1 and yl >= 45) or (togo <= 2 and 60 <= yl <= 65) or
                  (yl >= 97 and togo <= 3 and rng.random() < 0.6))
            if second_half and diff < 0:
                if need <= 3 and in_range: go = go and t_left > 120      # a FG ties or wins: kick it
                elif t_left < 300 or (need > 8 and t_left < 600): go = True
            if not go:
                if in_range: return field_goal(yl, clock)
                clock -= PUNT_TIME
                land = yl + int(rng.gauss(44, 7))
                return dfn, (20 if land >= 100 else max(1, 100 - land)), clock
        # ---- penalties (pre-snap time only; the clock stops)
        r = rng.random()
        if r < PEN_DEF:
            yl = min(99, yl + 9); down, togo = 1, min(10, 100 - yl)
            clock = run_clock(clock, half_end, 8, 0, True); continue
        if r < PEN_DEF + PEN_OFF:
            yl = max(1, yl - 10); togo += 10
            clock = run_clock(clock, half_end, 8, 0, True); continue
        if down == 3: st[f'{off}|3rd_att'] += 1
        st[f'{off}|plays'] += 1
        play_time, stopped = 6, False
        between = 16 if hurry else RUN_BETWEEN   # time from the whistle to the next snap
        dz3 = T['dz3'] if down >= 3 else 0.0     # 3rd/4th-down nudge toward the matchup's conversion rate
        sticks = shift(STICKS, dz3) if dz3 else STICKS
        # ---- dropback
        if rng.random() < p:
            if rng.random() < T['sack']:
                loss = max(1, int(rng.gauss(7, 2.5))); yl -= loss; gain = -loss
                st[f'{qb}|sacked'] += 1; st[f'{off}|yds'] -= loss
                if rng.random() < 0.044:          # strip-sack lost
                    st[f'{off}|turnovers'] += 1; clock -= play_time
                    if yl <= 0: return defensive_td(clock)
                    return dfn, 100 - yl, clock
            elif T['scramble'] > 0 and rng.random() < T['scramble']:   # QB scramble
                g = run_gain(rng, T['scr_mean'])
                if down >= 3 and rng.random() < sticks: g = max(g, togo)   # same as completions
                g = min(g, 100 - yl); yl += g; gain = g
                st[f'{qb}|rush_att'] += 1; st[f'{qb}|rush_yds'] += g; st[f'{qb}|scrambles'] += 1
                st[f'{off}|yds'] += g
                if hurry and rng.random() < OOB_RUN: stopped = True
                if rng.random() < T['fum_run']:
                    st[f'{off}|turnovers'] += 1; clock -= play_time
                    return dfn, 100 - min(99, max(1, yl)), clock
                if yl >= 100:
                    st[f'{qb}|rush_td'] += 1; clock -= play_time
                    return touchdown(clock)
            else:
                st[f'{qb}|pass_att'] += 1
                if rng.random() < T['intr']:
                    st[f'{qb}|int'] += 1; st[f'{off}|turnovers'] += 1; clock -= 10
                    spot = min(99, max(1, yl + int(rng.gauss(14, 8))))
                    newy = 100 - spot + int(rng.gauss(10, 10))
                    if newy >= 100: return defensive_td(clock)
                    return dfn, max(1, newy), clock
                name, _, c, ym = pick(rng, T['rx'], [x[1] for x in T['rx']])
                st[f'{name}|targets'] += 1
                if rng.random() < (shift(c, 0.5 * dz3) if dz3 else c):
                    g = pass_gain(rng, ym)
                    if down >= 3 and rng.random() < sticks: g = max(g, togo)
                    g = min(g, 100 - yl); yl += g; gain = g
                    st[f'{name}|rec'] += 1; st[f'{name}|rec_yds'] += g
                    st[f'{name}|long_rec'] = max(st[f'{name}|long_rec'], g)
                    st[f'{qb}|cmp'] += 1; st[f'{qb}|pass_yds'] += g; st[f'{off}|yds'] += g
                    between = 14 if hurry else PASS_BETWEEN
                    if hurry and rng.random() < OOB_PASS: stopped = True
                    if yl >= 100:
                        st[f'{name}|rec_td'] += 1; st[f'{qb}|pass_td'] += 1; clock -= play_time
                        return touchdown(clock)
                else:
                    gain = 0; stopped = True          # incompletion stops the clock
        # ---- run
        else:
            name, _, ym = pick(rng, T['rush'], [x[1] for x in T['rush']])
            carrier = qb if name == 'QB' else name
            mean = T['ypc'] * ym if name != 'QB' else T['qb_run']
            if name == 'QB' and togo <= 1 and down >= 3: mean = 1.5
            g = min(run_gain(rng, mean), 100 - yl)
            if dz3:                                   # same 3rd/4th-down nudge for runs
                r = sticks - STICKS
                if r > 0 and g < togo and rng.random() < r / (1 - STICKS): g = min(togo, 100 - yl)
                elif r < 0 and togo <= g < 100 - yl and rng.random() < -r / STICKS: g = togo - 1
            yl += g; gain = g
            st[f'{carrier}|rush_att'] += 1; st[f'{carrier}|rush_yds'] += g; st[f'{off}|yds'] += g
            if hurry and rng.random() < OOB_RUN: stopped = True
            if rng.random() < T['fum_run']:
                st[f'{off}|turnovers'] += 1; clock -= play_time
                return dfn, 100 - min(99, max(1, yl)), clock
            if yl >= 100:
                st[f'{carrier}|rush_td'] += 1; clock -= play_time
                return touchdown(clock)
        if yl <= 0:                                   # safety
            score[dfn] += 2; clock -= play_time
            return dfn, 35, clock
        # ---- clock: leaders milk it, and timeouts stop it when time matters
        if milk: between += 4
        between *= T['pace']
        if not stopped and clock - play_time > half_end:
            if hurry and tos[off] > 0 and t_left - play_time < 100:
                tos[off] -= 1; stopped = True
            elif second_half and 0 < diff <= 16 and tos[dfn] > 0 and t_left - play_time < 170:
                tos[dfn] -= 1; stopped = True
        clock = run_clock(clock, half_end, play_time, between, stopped)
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
    tos = {'home': TIMEOUTS_HALF, 'away': TIMEOUTS_HALF}
    poss, yl, clock = first, KICKOFF_START, 3600.0
    while clock > 1800:
        poss, yl, clock = drive(rng, M, poss, yl, clock, 1800, score, st, game, tos)
    st['home|pts_1h'], st['away|pts_1h'] = score['home'], score['away']
    # second half
    tos = {'home': TIMEOUTS_HALF, 'away': TIMEOUTS_HALF}
    poss, yl, clock = other(first), KICKOFF_START, 1800.0
    while clock > 0:
        poss, yl, clock = drive(rng, M, poss, yl, clock, 0, score, st, game, tos)
    # overtime: both teams get a possession unless the defense scores on the first one;
    # after that the next score wins. Regular season: one 10-minute period, can end tied.
    # Playoffs (game.playoff): 15-minute periods until someone wins.
    if score['home'] == score['away'] and game.get('overtime', True):
        st['ot'] = 1
        playoff = game.get('playoff', False)
        recv = rng.choice(['home', 'away'])
        poss, yl, had, done = recv, KICKOFF_START, set(), False
        while not done:
            tos = {'home': TIMEOUTS_OT, 'away': TIMEOUTS_OT}
            clock = 900.0 if playoff else 600.0
            while clock > 0:
                had.add(poss)
                kicking_pts = score[other(recv)]
                poss, yl, clock = drive(rng, M, poss, yl, clock, 0, score, st, game, tos, ot=True)
                if len(had) == 1 and score[other(recv)] > kicking_pts: done = True; break
                if len(had) == 2 and score['home'] != score['away']: done = True; break
            if not playoff: break
    st['home|pts'], st['away|pts'] = score['home'], score['away']
    return st

# ---------------------------------------------------------------- running
def run(cfg, sims, seed):
    """Simulate. With availability entries, each game first draws who plays
    (independently per player) and uses that scenario's matchup numbers; then
    it draws each offense's form for the day."""
    lg = league_for(cfg)
    avail = check_availability(cfg)
    combos = list(itertools.product([True, False], repeat=len(avail)))   # True = plays
    index = {c: i for i, c in enumerate(combos)}
    Ms, gcfgs, cfgs = [], [], []
    for combo in combos:
        c, out = cfg, set()
        for a, plays in zip(avail, combo):
            if not plays:
                c = apply_patch(c, a.get('if_out', {})); out.add(a['player'])
        if out: c = remove_out(c, out)
        g = c.get('game', {})
        Ms.append({'home': build_offense(c['home'], c['away'], g, True, lg),
                   'away': build_offense(c['away'], c['home'], g, False, lg)})
        gcfgs.append(g); cfgs.append(c)
    rng = random.Random(seed)
    games = []
    for _ in range(sims):
        i = index[tuple(rng.random() < a['p_play'] for a in avail)] if avail else 0
        g = gcfgs[i]; Mi = Ms[i]
        sd, td = float(g.get('form_sd', FORM_SD)), float(g.get('team_form_sd', TEAM_SD))
        if sd > 0 or td > 0:
            th, ta = rng.gauss(0, td), rng.gauss(0, td)          # whole-team form
            zs = {'home': rng.gauss(0, sd) + th - ta, 'away': rng.gauss(0, sd) + ta - th}
            tot = math.sqrt(sd * sd + 2 * td * td)
            Mi = {s: apply_form(Mi[s], zs[s], tot) for s in ('home', 'away')}
        st = simulate_game(rng, Mi, g)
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
