# NNUE data regeneration measurements — 2026-12-03

Measurements are recorded in
[`nnue-regeneration-2026-12-03.json`](nnue-regeneration-2026-12-03.json).
The regenerated data uses the hand-written `bootstrap-v1` evaluator with
1,000 search nodes per move, 50,000 games, seed 5100 and 12 threads.
The comparison tables place the regenerated-data results alongside the
2026-11-16 experiment recorded in the same summary.

## Generation

| Setting | Value |
|---|---:|
| First game ID | 0 |
| Depth ceiling | 64 |
| Hash per thread | 8 MiB |
| Game move limit | 320 |
| Random opening plies | 8 |
| Random exploration through ply | 32 |
| Random exploration probability | 0.05 |
| Temperature | 0 |
| Near-best window | 100 cp |
| Quiet-check filter | enabled |
| Quiet-capture filter | enabled |
| Shard byte budget | 32,212,254,720 bytes |

Evaluator SHA256:
`6d363bc62fbdaa7054be376eaeca02ac175739f92c78cf00c46a3b0f258c8389`.

| Quantity | Measured value |
|---|---:|
| Completed games | 50,000 |
| Positions written | 3,332,226 |
| Positions omitted because search has no completed iteration | 343,896 |
| Total search nodes | 5,394,134,080 |
| Generation session time | 4,908.8 s |

Outcomes use the native reason codes recorded in the summary:

| Reason code | Games |
|---|---:|
| 1 | 49,030 |
| 2 | 1 |
| 3 | 245 |
| 4 | 1 |
| 5 | 495 |
| 6 | 228 |

## Training

Training uses CUDA, seed 5151 and all 3,332,226 positions in 50,000 shards.
Each epoch contains 3,000,452 training records and 331,774 validation records,
with learning rate 0.001. Teacher correlation uses scores and predictions
clipped to +/-3000 cp. Losses and correlations below are rounded to six
decimal places.

| Features | Epoch | Train loss | Validation loss | Teacher correlation |
|---|---:|---:|---:|---:|
| plain | 1 | 0.507538 | 0.537720 | 0.912078 |
| plain | 2 | 0.492669 | 0.537878 | 0.915388 |
| plain | 3 | 0.487841 | 0.539124 | 0.917996 |
| factorised | 1 | 0.501914 | 0.531107 | 0.932447 |
| factorised | 2 | 0.491307 | 0.532817 | 0.930448 |
| factorised | 3 | 0.487250 | 0.534919 | 0.930963 |

Both variants select epoch 1 and report early stopping at epoch 3.

| Features | Selected epoch | Validation loss | Teacher correlation at selected epoch | Training time |
|---|---:|---:|---:|---:|
| plain | 1 | 0.537720 | 0.912078 | 162.2 s |
| factorised | 1 | 0.531107 | 0.932447 | 175.7 s |

The 2026-11-16 dataset contains 3,619,695 positions from 50,000 games at
1,000 nodes per move. Its factorised model has best validation loss 0.575710
and teacher correlation 0.875430.

## Comparisons against the hand-written evaluator

Each comparison contains 400 games. Counts are wins / losses / draws from
the NNUE candidate's perspective. Score counts a draw as half a win;
percentages are rounded to the nearest tenth, with ties rounded upward.

| Features | Budget | Games | 2026-12-03 W / L / D | Score | 2026-11-16 W / L / D | Score |
|---|---|---:|---:|---:|---:|---:|
| plain | 1,000 nodes | 400 | 73 / 322 / 5 | 18.9% | 133 / 224 / 43 | 38.6% |
| plain | 10,000 nodes | 400 | 58 / 342 / 0 | 14.5% | 41 / 354 / 5 | 10.9% |
| plain | 10 ms | 400 | 66 / 331 / 3 | 16.9% | 72 / 306 / 22 | 20.8% |
| factorised | 1,000 nodes | 400 | 156 / 237 / 7 | 39.9% | 129 / 205 / 66 | 40.5% |
| factorised | 10,000 nodes | 400 | 140 / 259 / 1 | 35.1% | 72 / 326 / 2 | 18.3% |
| factorised | 10 ms | 400 | 139 / 258 / 3 | 35.1% | 105 / 246 / 49 | 32.4% |

## Reproduction

`data/nnue-regenerated` and `output/nnue-regeneration` are repository-relative
placeholders for the data and experiment output directories.

```sh
build/shogi_search_selfplay --out data/nnue-regenerated --games 50000 \
  --nodes 1000 --depth 64 --threads 12 --seed 5100 --first-id 0 \
  --hash-mb 8 --max-moves 320 --opening-plies 8 --random-until 32 \
  --random-probability 0.05 --temperature 0 --near-best 100 \
  --quiet-check 1 --quiet-capture 1 --byte-budget 32212254720

.venv/bin/python scripts/benchmark_nnue.py --training-comparison \
  --data 'data/nnue-regenerated/*.hlnn1' --device cuda --games 400 \
  --out output/nnue-regeneration
```

The training-comparison command evaluates both feature variants with the
node and time budgets listed above.
