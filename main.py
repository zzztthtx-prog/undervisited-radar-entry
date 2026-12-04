"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [game ids]} with at most 10 ids, all under 25,000 total visits.

Method (fitted on the 12 public practice snapshots, 68 breakouts):
  1. Hard filter: only games with visits < 25,000 and days_since_release <= 59
     (no game older than 59 days broke out in any practice snapshot).
  2. Per game, robust features of the 14 daily counts: a spike-resistant recent
     level (median of nonzero values in the last 7 days), Theil-Sen log-slopes
     over the whole window, the first 7 days and the last 7 days (sustained
     growth needs both ends positive), the spread of day-over-day log changes
     (steady growers sit in a narrow band; one-day spikes blow it up), a
     spike ratio, favorites share, session length, and a 30-day projection
     margin (exponential extrapolation of the recent level at the fitted
     growth rate, decaying, vs. the visits still needed to reach 100k).
  3. A logistic model (weights fitted offline, embedded below) scores each
     game; games are ranked by that score.
  4. Week gate: if the established games' daily visits are drifting down
     steeply AND almost no steady grower exists, the week looks like a
     no-breakout week, so the answer is the empty list (any pick scores 0
     in such a week, an empty list scores 1).
  5. Otherwise output the games scoring >= 0.18, up to 10, skipping games
     with fewer than 2 nonzero days or an extreme spike (uninformative).

I/O: the grader mounts one case at /input/<id>.in and expects the answer at
/output/<id>.out. This program also accepts input/output paths as argv, and
falls back to stdin/stdout. Pure standard library, deterministic.
"""

import json
import math
import os
import sys

# --- fitted logistic model (trained on the 12 practice snapshots) ---
# Feature order: loglvl, r_full, r_late, r_early, diff_sd, logspike_cap,
# big_spike, margin, fav, sess/20, logdays, launch, lognz, logcover
COEF = [0.343085, 0.2354, 0.23327, 0.617728, -0.242785, 0.175969, -0.041694,
        0.586466, 0.391384, 0.245239, 0.333957, -0.012096, -0.195101, 0.33304]
INTERCEPT = -4.292197
MU = [5.26523, 0.00968, 0.003854, 0.006108, 0.296825, 0.649349, 0.156228,
      -1.878779, 0.053105, 0.694604, 2.56857, 0.229869, 2.181797, -2.789661]
SD = [1.215045, 0.115641, 0.142081, 0.087599, 0.188492, 0.488579, 0.363072,
      1.377255, 0.030532, 0.390325, 1.039654, 0.420749, 0.735262, 1.244524]

P_THRESH = 0.18
MAX_PICKS = 10
MAX_DAYS = 59
GATE_DRIFT = -0.008
GATE_STEADY_MAX = 4


def theil_sen_slope(idx, vals):
    """Median pairwise slope of log daily visits (robust to one-day spikes)."""
    slopes = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            slopes.append((vals[b] - vals[a]) / (idx[b] - idx[a]))
    if not slopes:
        return 0.0
    slopes.sort()
    m = len(slopes)
    return slopes[m // 2] if m % 2 else 0.5 * (slopes[m // 2 - 1] + slopes[m // 2])


def median(xs):
    xs = sorted(xs)
    m = len(xs)
    if m == 0:
        return 0.0
    return xs[m // 2] if m % 2 else 0.5 * (xs[m // 2 - 1] + xs[m // 2])


def game_features(g):
    d = [float(x) for x in g.get("daily_visits") or []]
    visits = float(g.get("visits", 0))
    days = int(g.get("days_since_release", 1))
    n = len(d)
    nz_vals = [x for x in d[-7:] if x > 0]
    lvl = median(nz_vals) if nz_vals else 0.0
    nz_idx = [i for i, x in enumerate(d) if x > 0]
    logv = [math.log(d[i]) for i in nz_idx]
    r_full = theil_sen_slope(nz_idx, logv)
    idx7 = [i for i in range(max(0, n - 7), n) if d[i] > 0]
    r_late = theil_sen_slope(idx7, [math.log(d[i]) for i in idx7])
    idx0 = [i for i in range(0, 7) if d[i] > 0]
    r_early = theil_sen_slope(idx0, [math.log(d[i]) for i in idx0])
    diffs = [math.log(d[i] / d[i - 1]) for i in range(1, n)
             if d[i] > 0 and d[i - 1] > 0]
    if len(diffs) >= 2:
        mean_d = sum(diffs) / len(diffs)
        diff_sd = min(math.sqrt(sum((x - mean_d) ** 2 for x in diffs) / len(diffs)), 1.5)
    else:
        diff_sd = 0.5
    last7 = d[-7:] if n >= 7 else d
    mx = max(last7) if last7 else 0.0
    rest = (sum(last7) - mx) / max(len(last7) - 1, 1)
    spike = mx / max(rest, 1.0)
    need = 100000.0 - visits
    req = need / 30.0
    # 30-day projection: recent level compounding at the fitted growth rate,
    # growth rate decaying 3% a day (growth never lasts at full speed).
    rr = min(max(r_full, 0.0), 0.25)
    proj = 0.0
    level = lvl
    gr = rr
    for _ in range(30):
        level *= (1.0 + gr)
        proj += level
        gr *= 0.97
    margin = math.log(max(visits + proj, 1.0)) - math.log(100000.0)
    return {
        "id": g.get("id"),
        "visits": visits,
        "days": days,
        "fav": float(g.get("favorites", 0)) / max(visits, 1.0),
        "sess": float(g.get("avg_session_min", 0.0)),
        "lvl": lvl,
        "r_full": r_full,
        "r_late": r_late,
        "r_early": r_early,
        "diff_sd": diff_sd,
        "spike": spike,
        "cover": lvl / max(req, 1.0),
        "margin": margin,
        "nz": len(nz_idx),
        "launch": 1.0 if days <= 5 else 0.0,
    }


def score(f):
    x = [
        math.log(max(f["lvl"], 1.0)),
        f["r_full"],
        f["r_late"],
        f["r_early"],
        f["diff_sd"],
        math.log(min(max(f["spike"], 1.0), 5.0)),
        1.0 if f["spike"] > 4.0 else 0.0,
        f["margin"],
        f["fav"],
        f["sess"] / 20.0,
        math.log(max(f["days"], 1)),
        f["launch"],
        math.log(max(f["nz"], 1)),
        math.log(max(f["cover"], 1e-3)),
    ]
    z = INTERCEPT
    for c, m, s, v in zip(COEF, MU, SD, x):
        z += c * (v - m) / s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def eligible(g):
    return float(g.get("visits", 0)) < 25000 and int(g.get("days_since_release", 1)) <= MAX_DAYS


def is_steady(f):
    return (f["lvl"] >= 150 and f["r_early"] > 0.05 and f["r_late"] > 0.05
            and f["diff_sd"] <= 0.45)


def rank(snapshot):
    games = snapshot.get("games") or []
    feats = [game_features(g) for g in games if eligible(g)]
    # Week gate: established games drifting down + almost no steady grower
    # means a week where nothing breaks out: answer empty.
    big = [g for g in games if float(g.get("visits", 0)) >= 25000]
    if big:
        lens = [len(g.get("daily_visits") or []) for g in big]
        t_days = min(lens) if lens else 0
        if t_days >= 3:
            totals = []
            for t in range(t_days):
                totals.append(sum(float((g.get("daily_visits") or [0])[t])
                                  for g in big))
            xs = list(range(t_days))
            mx = sum(xs) / float(t_days)
            logs = [math.log(max(v, 1.0)) for v in totals]
            my = sum(logs) / float(t_days)
            num = sum((x - mx) * (lv - my) for x, lv in zip(xs, logs))
            den = sum((x - mx) ** 2 for x in xs)
            drift = num / den if den else 0.0
        else:
            drift = 0.0
    else:
        drift = 0.0
    steady_n = sum(1 for f in feats if is_steady(f))
    if drift < GATE_DRIFT and steady_n <= GATE_STEADY_MAX:
        return []
    scored = sorted(((score(f), f) for f in feats), key=lambda t: -t[0])
    picks = []
    for p, f in scored:
        if p >= P_THRESH and f["nz"] >= 2 and f["spike"] <= 6.0:
            picks.append(f["id"])
        if len(picks) >= MAX_PICKS:
            break
    return picks


def main():
    in_path = out_path = None
    args = sys.argv[1:]
    if len(args) >= 2:
        in_path, out_path = args[0], args[1]
    elif len(args) == 1:
        in_path = args[0]
    if in_path is None and os.path.isdir("/input"):
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if ins:
            in_path = os.path.join("/input", ins[0])
            out_path = os.path.join("/output", ins[0][:-3] + ".out")
    if in_path is not None:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    else:
        snapshot = json.load(sys.stdin)
    picks = rank(snapshot)
    text = json.dumps({"ranked": picks}, separators=(",", ":"))
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
