# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cashonly1nly/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cashonly1nly/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records and ranks the
games under 25,000 total visits most likely to pass 100,000 visits within
the following 30 days, likeliest first.

## How it works

1. **Spike removal.** A one-day spike that fades within days is not a
   breakout. Any day jumping to more than 3× the series median and
   2.2× its neighbours' median — plus the decaying tail after it — is
   replaced by the pre-spike level before any feature is computed.
2. **Breakout probability.** A logistic model scores every eligible
   game on recent level, how much of the visits still needed that
   level already covers, log-linear growth over the last 7 days,
   recent 3-day slope, favorites share, session length, age, and
   launch interactions. The weights were fitted on the 12 public
   practice snapshots. Games released more than 60 days ago never
   broke out in the practice set (0 of 868), so they are never picked.
3. **Week-kind detection.** The median game's second-half /
   first-half daily-visits ratio reads the week: viral weeks get up
   to 10 picks, normal weeks up to 8, quiet weeks up to 3. On a
   no-breakout-like week (ratio below 0.93) the program outputs an
   empty list — which scores 1 when nothing broke out — unless one
   candidate is overwhelmingly strong. Only candidates with
   probability ≥ 0.15 are ever picked.

## Run it

The grader runs `main.py` with the snapshot mounted at `/input/<id>.in`;
the answer is written to `/output/<id>.out` (mode 0644). For local
testing, input and output paths can be passed as arguments:

```sh
python3 main.py examples/input/p01.in /tmp/p01.out
```

Python 3.13, standard library only, no network, no randomness — two
runs on the same input write byte-identical files in well under a
second per snapshot.

## Results on the public examples

Checked with the kit's reference checker (`node
examples/reference/checker/pack/main.ts <input> <reference> <answer>`),
bar 0.4 on the practice snapshots and 1.0 on the brief's example:

| case | score | case | score | case | score |
|------|-------|------|-------|------|-------|
| ex1  | 1.000 | p05  | 0.413 | p09  | 0.531 |
| p01  | 0.469 | p06  | 0.540 | p10  | 1.000 |
| p02  | 0.469 | p07  | 0.624 | p11  | 1.000 |
| p03  | 0.704 | p08  | 0.870 | p12  | 1.000 |
| p04  | 0.616 |      |       |      |       |

All 13 pass. Leave-one-case-out validation (refit on 11 cases, test the
12th) also passed all 12 practice snapshots, total score 7.89 / 12.
