#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON {"snapshot_date": ..., "games": [...]} from
/input/<id>.in (or an argv override) and writes {"ranked": [...]} to
/output/<id>.out: the eligible games (visits < 25,000) most likely to
pass 100,000 visits within the 30 days after the snapshot, likeliest
first, at most 10 ids. An empty list is a deliberate answer when the
week looks like a no-breakout week.

Method (fitted on the 12 public practice snapshots):
  * One-day spikes are removed first: a day that jumps to more than
    3x the series median and more than 2.2x the median of its
    neighbours, plus the decaying tail that follows it, is replaced
    by the pre-spike level. A spike on the first day has no
    neighbours, so the series median stands in as its pre-spike
    level. A spike that fades is not a breakout.
  * Each remaining game gets a breakout probability from a logistic
    model over recent level, coverage of the visits still needed,
    log-linear growth slope over the last 7 days, recent 3-day slope,
    favorites share, session length, age, and launch interactions.
    Games released more than 60 days ago never broke out in the
    practice set (0 of 868), so they are never picked.
  * The week kind is read off the data: the median game's
    second-half / first-half daily-visits ratio (week vitality).
    Viral weeks (vitality >= 1.15) get up to 10 picks, normal weeks
    (1.00-1.15) up to 8, quiet weeks (0.93-1.00) up to 3, and a
    no-breakout-like week (vitality < 0.93) gets an empty list unless
    a single candidate is overwhelmingly strong.
  * Only candidates with probability >= 0.15 are picked.

Standard library only, fully deterministic (no randomness, no
network, no clock): identical input bytes give identical output
bytes. Runs in well under a second per snapshot.
"""

import glob
import json
import math
import os
import sys

# --- fitted logistic model (fit on the 12 public practice snapshots) ---
INTERCEPT = -3.95126
WEIGHTS = {
    "logL": 0.423543,
    "cov": 0.408861,
    "logL7": 0.164403,
    "s7": 1.254967,
    "sr": -0.354748,
    "fav": 0.360575,
    "sess": 0.237704,
    "logdays": 0.149585,
    "launch": 0.025552,
    "logL_x_launch": -0.060049,
    "fav_x_launch": 0.084287,
    "sess_x_launch": 0.183828,
    "visits": -0.082925,
    "last_ratio": 0.427802,
    "s7_x_cov": 0.467023,
}
MEANS = {
    "logL": 5.184386,
    "cov": -2.871145,
    "logL7": 5.013874,
    "s7": 0.016018,
    "sr": 0.007794,
    "fav": 0.052269,
    "sess": 1.370844,
    "logdays": 2.572759,
    "launch": 0.251201,
    "logL_x_launch": 1.405288,
    "fav_x_launch": 0.012922,
    "sess_x_launch": 0.329197,
    "visits": 0.526501,
    "last_ratio": 1.048165,
    "s7_x_cov": -0.039190,
}
SDS = {
    "logL": 1.212671,
    "cov": 1.245137,
    "logL7": 1.205898,
    "s7": 0.065175,
    "sr": 0.122801,
    "fav": 0.028128,
    "sess": 0.725997,
    "logdays": 1.041291,
    "launch": 0.433704,
    "logL_x_launch": 2.490771,
    "fav_x_launch": 0.026386,
    "sess_x_launch": 0.669615,
    "visits": 0.593058,
    "last_ratio": 0.203265,
    "s7_x_cov": 0.191439,
}
FEATURES = list(WEIGHTS)

# --- pick-rule constants ---
FLOOR = 0.15          # minimum breakout probability to pick a game
MAX_PICKS = {"viral": 10, "normal": 8, "quiet": 3}
NO_BREAKOUT_VITALITY = 0.93
STANDOUT_P = 0.60     # a candidate this strong overrides a dead week
MAX_AGE_DAYS = 60     # no game older than this broke out in practice
ELIGIBLE_VISITS = 25000


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def clean_spikes(dv):
    """Replace one-day spikes (and their fading tail) with the level
    just before the spike. A spike is a day more than 3x the series
    median and more than 2.2x the median of the up-to-3 preceding
    days (the series median stands in for day 0, which has none)."""
    n = len(dv)
    base = median(dv)
    out = list(dv)
    i = 0
    while i < n:
        v = dv[i]
        prev = [dv[j] for j in range(max(0, i - 3), i) if dv[j] > 0]
        # A spike on day 0 has no earlier days: fall back to the series
        # median as the pre-spike level instead of skipping the check.
        prev_med = median(prev) if prev else base
        if base > 0 and v > 3 * base and prev_med > 0 and v > 2.2 * prev_med:
            k = i
            while k < n and dv[k] > 2 * base:
                out[k] = prev_med
                k += 1
            i = k
        else:
            i += 1
    return out


def loglin(vals):
    """Slope of log(value) against day index (positive values only);
    None when fewer than 3 positive values."""
    xs = []
    ys = []
    for i, v in enumerate(vals):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    """Feature dict for one game, or None when it cannot be scored."""
    dv = g.get("daily_visits") or []
    if not dv:
        return None
    cdv = clean_spikes(dv)
    level = sum(cdv[-3:]) / 3
    if level <= 0:
        return None
    npos = sum(1 for v in dv if v > 0)
    visits = g.get("visits", 0)
    fav = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0)
    days = g.get("days_since_release", 1)
    launch = 1 if npos < 7 else 0
    slope = None
    if npos >= 7:
        slope = loglin(cdv[-7:])
    s7 = max(-0.05, min(0.30, slope)) if slope is not None else 0.0
    sr_raw = loglin(cdv[-3:]) if npos >= 7 else None
    sr = max(-0.3, min(0.3, sr_raw or 0.0)) if npos >= 7 else 0.0
    need = (100000 - visits) / 30.0
    l7 = sum(cdv[-7:]) / 7
    fav_c = min(fav, 0.12)
    sess_c = min(sess, 30.0)
    cov = math.log(level / need)
    return {
        "logL": math.log(level),
        "cov": cov,
        "logL7": math.log(max(1, l7)),
        "s7": s7,
        "sr": sr,
        "fav": fav_c,
        "sess": sess_c / 10,
        "logdays": math.log(max(1, days)),
        "launch": launch,
        "logL_x_launch": math.log(level) * launch,
        "fav_x_launch": fav_c * launch,
        "sess_x_launch": (sess_c / 10) * launch,
        "visits": visits / 10000,
        "last_ratio": min(cdv[-1] / max(1, level), 1.5),
        "s7_x_cov": s7 * cov,
    }


def breakout_prob(feat):
    z = INTERCEPT
    for k in FEATURES:
        z += WEIGHTS[k] * (feat[k] - MEANS[k]) / SDS[k]
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def vitality(games):
    """Median per-game second-half / first-half daily-visits ratio:
    reads the week kind (viral / normal / quiet / no-breakout)."""
    ratios = []
    for g in games:
        if not isinstance(g, dict):
            continue
        dv = g.get("daily_visits") or []
        n = len(dv)
        if n < 4:
            continue
        h = n // 2
        first = sum(dv[:h])
        second = sum(dv[h:])
        if first > 0:
            ratios.append(second / first)
    if not ratios:
        return 1.0
    ratios.sort()
    return ratios[len(ratios) // 2]


def rank(snapshot):
    games = snapshot.get("games") or []
    if not isinstance(games, list):
        games = []
    scored = []
    for g in games:
        if not isinstance(g, dict):
            continue
        visits = g.get("visits", 0)
        if visits >= ELIGIBLE_VISITS:
            continue
        if g.get("days_since_release", 1) > MAX_AGE_DAYS:
            continue
        feat = game_features(g)
        if feat is None:
            continue
        scored.append((breakout_prob(feat), str(g.get("id"))))
    # highest probability first; id breaks ties deterministically
    scored.sort(key=lambda t: (-t[0], t[1]))
    v = vitality(games)
    if v < NO_BREAKOUT_VITALITY:
        if not scored or scored[0][0] < STANDOUT_P:
            return []
        limit = 2
    elif v >= 1.15:
        limit = MAX_PICKS["viral"]
    elif v >= 1.00:
        limit = MAX_PICKS["normal"]
    else:
        limit = MAX_PICKS["quiet"]
    return [gid for p, gid in scored[:limit] if p >= FLOOR]


def main(argv):
    if len(argv) > 1:
        in_path = argv[1]
        out_path = argv[2] if len(argv) > 2 else None
    else:
        ins = sorted(glob.glob("/input/*.in"))
        if not ins:
            return 1
        in_path = ins[0]
        out_path = None
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    if out_path is None:
        stem = os.path.splitext(os.path.basename(in_path))[0]
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", stem + ".out")
    else:
        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    os.chmod(out_path, 0o644)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
