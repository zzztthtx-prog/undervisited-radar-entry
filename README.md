# Undervisited Radar

Ranks the Roblox games under 25,000 visits most likely to pass 100,000 visits
within 30 days. Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500, 15 places).

## Run

```sh
python3 main.py                 # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json
cat snapshot.json | python3 main.py   # stdin -> stdout
```

Pure Python 3 standard library, deterministic, ~0.06s per snapshot
(2s cap per case).

## How it works

1. **Hard filter.** Only games with `visits < 25,000` and
   `days_since_release <= 59` can be picked. In all 12 practice snapshots
   (1,453 eligible games, 68 breakouts) no game older than 59 days ever
   broke out.
2. **Robust per-game features** of the 14 daily counts:
   - spike-resistant recent level (median of nonzero values, last 7 days);
   - Theil–Sen log-slopes over the whole window, first 7 days and last 7
     days — a real grower is positive at both ends, a one-day spike is not;
   - spread of day-over-day log changes (steady growers live in a narrow
     band; spike/fade games blow it up);
   - spike ratio (max day vs. mean of the rest), favorites share,
     session length;
   - a 30-day projection margin: recent level compounding at the fitted
     growth rate (decaying 3%/day) vs. the visits still needed for 100k.
3. **Logistic model** (14 features, weights fitted in-session with Adam,
   L2-regularised, embedded in `main.py`) scores every eligible game.
4. **Week gate.** If established games' daily visits drift down steeply
   *and* almost no steady grower exists, the week is a no-breakout week:
   answer `[]` (any pick scores 0 there, an empty list scores 1).
5. Otherwise output games scoring ≥ 0.18, up to 10, skipping games with
   fewer than 2 nonzero days or an extreme spike.

## Local verification (my own re-implementation of the published scoring formula)

| case | type | score | bar 0.4 |
|------|------|-------|---------|
| ex1  | sponsor example | 1.0000 | pass |
| p01  | quiet | 0.2346 | fail |
| p02  | quiet | 0.7654 | pass |
| p03  | quiet | 0.7654 | pass |
| p04  | normal | 0.6844 | pass |
| p05  | normal | 0.5856 | pass |
| p06  | normal | 0.4622 | pass |
| p07  | viral | 0.6458 | pass |
| p08  | viral | 0.8007 | pass |
| p09  | viral | 0.7191 | pass |
| p10–p12 | no-breakout | 1.0000 (empty list) | pass |

Dev total **92/100 points (12/13 cases)**. Leave-one-snapshot-out
cross-validation of the same pipeline (refit on 11 snapshots, test the
held-out one): 11/12 practice snapshots pass the 0.4 bar — only the
known hard case p01 fails. Naive baselines for comparison, measured the
same way (top-10 eligible by last-day visits, top-10 by total visits):
4/100 points, 1/13 pass each.

The one miss (p01, a quiet week) is a known hard case: one of its two
breakouts is a 3-day-old launch with almost no history, which no snapshot
signal ranks highly. p01 still clears the 0.2 bar.
