"""Undervisited Radar — rank the Roblox games most likely to hit 100k visits.

Takes one snapshot ({"snapshot_date": ..., "games": [...]}) and answers
{"ranked": [...]} with at most ten ids, every one under 25,000 visits.

The idea, fitted on the twelve public practice snapshots:
  * Only games under 25,000 visits and no older than 59 days can be picked
    (nothing older ever broke out in the practice set).
  * Each candidate game gets fourteen robust signals from its fourteen
    daily counts: a spike-proof recent level (median of the nonzero last
    seven days), Theil-Sen slopes of log daily visits over the full window
    and over the first and last seven days (steady growers are positive at
    both ends; a one-day spike is not), how jumpy the day-to-day log steps
    are, a spike ratio, favorites share, session length, and a thirty-day
    projection margin (the recent level compounding at the fitted growth
    rate, the rate fading 3% a day, against the visits still owed to 100k).
  * A logistic model scores each game. Its weights were fitted in-session
    with Adam on the practice snapshots (L2-regularised) and are embedded
    below; games are ranked by that score.
  * A week gate: when the big established games are sliding down hard and
    almost no steady grower exists, the week is a dead one, so the answer
    is the empty list (any pick scores 0 in a dead week; an empty list
    scores 1).
  * Otherwise take the games scoring at least 0.18, at most ten, skipping
    games with fewer than two nonzero days or a wild spike.

Reads /input/<id>.in and writes /output/<id>.out when those exist, else
takes argv paths, else stdin/stdout. Standard library only, deterministic.
"""

import json
import math
import os
import sys

# --- logistic model, fitted in-session on the 12 practice snapshots ---
# Feature order: loglvl, r_full, r_late, r_early, diff_sd, logspike_cap,
# big_spike, margin, fav, sess/20, logdays, launch, lognz, logcover
COEF = [0.3247244306600286, 0.24482412110611612, 0.23382116560051236, 0.5798071043430257, -0.20865152072364854, 0.14152454916622034, -0.04138111276168217, 0.5533903318505673, 0.3669908731235157, 0.23281620157769511, 0.25443252804316324, -0.008754703833619868, -0.1302957376310339, 0.3171479406202176]
INTERCEPT = -4.1911620391721085
MU = [5.265230316264773, 0.009680394300267159, 0.003854011919790671, 0.006108121829808662, 0.2968247076263809, 0.6493490349567479, 0.15622849277357193, -1.8787791954269926, 0.0531053373658471, 0.6946042670337234, 2.5685702747953765, 0.22986923606331727, 2.181797317673213, -2.789660667675992]
SD = [1.2150453455105523, 0.11564059859598165, 0.14208058687178365, 0.08759895633126404, 0.18849214803457212, 0.48857948305709215, 0.3630718259783729, 1.3772545347268257, 0.030531761658506348, 0.3903253601215118, 1.0396537471845428, 0.42074858333092957, 0.7352616985854474, 1.2445241667357123]

CUTOFF = 0.18
MAX_PICKS = 10
MAX_AGE = 59
GATE_DRIFT = -0.008
GATE_STEADY_MAX = 4


def _median(values):
    """Middle of a sorted list (mean of the middle two when even)."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    mid = count // 2
    if count % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _slope(days, logs):
    """Theil-Sen slope: median of all pairwise log-slopes."""
    slopes = []
    for a in range(len(days)):
        for b in range(a + 1, len(days)):
            slopes.append((logs[b] - logs[a]) / (days[b] - days[a]))
    return _median(slopes)


def _features(game):
    """Fourteen signals plus the bookkeeping the picker needs."""
    daily = [float(v) for v in game.get("daily_visits") or []]
    visits = float(game.get("visits", 0))
    age = int(game.get("days_since_release", 1))
    span = len(daily)
    live = [i for i, v in enumerate(daily) if v > 0]
    tail = [v for v in daily[-7:] if v > 0]
    level = _median(tail) if tail else 0.0
    logs = [math.log(daily[i]) for i in live]
    slope_all = _slope(live, logs)
    late_days = [i for i in range(max(0, span - 7), span) if daily[i] > 0]
    slope_late = _slope(late_days, [math.log(daily[i]) for i in late_days])
    early_days = [i for i in range(0, 7) if daily[i] > 0]
    slope_early = _slope(early_days, [math.log(daily[i]) for i in early_days])
    steps = [math.log(daily[i] / daily[i - 1]) for i in range(1, span)
             if daily[i] > 0 and daily[i - 1] > 0]
    if len(steps) >= 2:
        mean_step = sum(steps) / len(steps)
        jitter = min(math.sqrt(sum((s - mean_step) ** 2 for s in steps)
                               / len(steps)), 1.5)
    else:
        jitter = 0.5
    week = daily[-7:] if span >= 7 else daily
    peak = max(week) if week else 0.0
    others = (sum(week) - peak) / max(len(week) - 1, 1)
    spike = peak / max(others, 1.0)
    # Thirty-day projection: the recent level compounding at the fitted
    # growth rate, the rate itself fading 3% a day.
    rate = min(max(slope_all, 0.0), 0.25)
    ahead = 0.0
    running = level
    growth = rate
    for _ in range(30):
        running *= 1.0 + growth
        ahead += running
        growth *= 0.97
    margin = math.log(max(visits + ahead, 1.0)) - math.log(100000.0)
    return {
        "id": game.get("id"),
        "visits": visits,
        "age": age,
        "fav": float(game.get("favorites", 0)) / max(visits, 1.0),
        "sess": float(game.get("avg_session_min", 0.0)),
        "level": level,
        "slope_all": slope_all,
        "slope_late": slope_late,
        "slope_early": slope_early,
        "jitter": jitter,
        "spike": spike,
        "cover": level / max((100000.0 - visits) / 30.0, 1.0),
        "margin": margin,
        "nz": len(live),
        "launch": 1.0 if age <= 5 else 0.0,
    }


def _score(f):
    """Logistic probability that this game breaks out."""
    raw = [
        math.log(max(f["level"], 1.0)),
        f["slope_all"],
        f["slope_late"],
        f["slope_early"],
        f["jitter"],
        math.log(min(max(f["spike"], 1.0), 5.0)),
        1.0 if f["spike"] > 4.0 else 0.0,
        f["margin"],
        f["fav"],
        f["sess"] / 20.0,
        math.log(max(f["age"], 1)),
        f["launch"],
        math.log(max(f["nz"], 1)),
        math.log(max(f["cover"], 1e-3)),
    ]
    z = INTERCEPT
    for coef, mean, scale, value in zip(COEF, MU, SD, raw):
        z += coef * (value - mean) / scale
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _eligible(game):
    return float(game.get("visits", 0)) < 25000 and \
        int(game.get("days_since_release", 1)) <= MAX_AGE


def _steady(f):
    return (f["level"] >= 150 and f["slope_early"] > 0.05
            and f["slope_late"] > 0.05 and f["jitter"] <= 0.45)


def pick(snapshot):
    """The ranked shortlist for one snapshot (possibly empty)."""
    games = snapshot.get("games") or []
    feats = [_features(g) for g in games if _eligible(g)]
    # Week gate: the big games sliding down plus almost no steady grower
    # means a dead week, where only an empty list scores.
    big = [g for g in games if float(g.get("visits", 0)) >= 25000]
    drift = 0.0
    if big:
        widths = [len(g.get("daily_visits") or []) for g in big]
        days = min(widths) if widths else 0
        if days >= 3:
            totals = [sum(float((g.get("daily_visits") or [0])[t])
                          for g in big) for t in range(days)]
            xs = list(range(days))
            mx = sum(xs) / float(days)
            ys = [math.log(max(v, 1.0)) for v in totals]
            my = sum(ys) / float(days)
            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            den = sum((x - mx) ** 2 for x in xs)
            drift = num / den if den else 0.0
    steady = sum(1 for f in feats if _steady(f))
    if drift < GATE_DRIFT and steady <= GATE_STEADY_MAX:
        return []
    ordered = sorted(((_score(f), f) for f in feats), key=lambda t: -t[0])
    picks = []
    for prob, f in ordered:
        if prob >= CUTOFF and f["nz"] >= 2 and f["spike"] <= 6.0:
            picks.append(f["id"])
        if len(picks) >= MAX_PICKS:
            break
    return picks


def main():
    src = dst = None
    args = sys.argv[1:]
    if len(args) >= 2:
        src, dst = args[0], args[1]
    elif len(args) == 1:
        src = args[0]
    if src is None and os.path.isdir("/input"):
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if ins:
            src = os.path.join("/input", ins[0])
            dst = os.path.join("/output", ins[0][:-3] + ".out")
    if src is not None:
        with open(src, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    else:
        snapshot = json.load(sys.stdin)
    text = json.dumps({"ranked": pick(snapshot)}, separators=(",", ":"))
    if dst is not None:
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
