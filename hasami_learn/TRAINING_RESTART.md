# Opt-in AlphaZero restart implementation and measurements

The restart and replay measurements dated 2026-12-02 use generated positions.
The Hasami capped-game measurements dated 2026-12-03 record GPU self-play runs.
`configs/shogi-alphazero-v2.json` starts a fresh standard-shogi run;
`configs/shogi-alphazero.json` is unchanged. The tiny counterpart runs two CPU
iterations and exercises checkpoint/resume, evaluation, and play loaders.

## Options and compatibility

- `network.params.output_init: "small"` zero-initializes the final output linear
  weights and biases after the existing initialization. ResNet, MLP and TileNet
  support it. Omitting it preserves the original random-number consumption and
  state dictionaries, checked against pre-change hashes with torch seed 197.
- ResNet `policy_channels` and `value_channels` enable independent convolution,
  batch-normalization, ReLU and flatten reductions. An omitted width defaults to
  `head_channels`; omitting both preserves the shared reduction and all old keys.
  Auxiliary heads read the concatenated policy and value reduced features in
  the separate layout, and the shared reduction otherwise. Network parameters
  continue to travel in worker jobs and checkpoint manifests.
- `replay.compact: true` retains each field's declared dtype exactly. A row is
  bit-packed only when reconstruction matches its bytes, including signed zero.
  Otherwise it uses lossless zlib compression, or raw bytes if smaller. Fractional
  shogi planes and float32 policy targets are never quantized. Default replay
  retains its previous uint8-mask / float16-policy storage. Legacy archives load
  into either mode; compact archives require compact mode to avoid silent loss.
  Archive metadata checks shapes, dtypes, offsets and ring bounds; decoding is
  size-bounded and never uses pickle. Resizing retains the newest records.
- Compact payloads allocate on insertion. `nbytes`/`capacity_nbytes` account for
  populated bytes objects and allocated row lists, rather than a hypothetical
  dense allocation. The trainer checks this actual storage after each update.
  `sample_nbytes` reports the rounded-up mean payload size. RSS below additionally
  includes the interpreter, libraries, allocator and other process memory.
- `replay.holdout_fraction > 0` is supported by AlphaZero. Each iteration selects
  `ceil(fraction * games_per_iteration)` whole games using an isolated seed derived
  from run seed, iteration and stream identifier 17491. Zero never draws from
  that stream. Selected games bypass training and symmetry augmentation. A separate
  4,096-row ring retains their newest samples; each update evaluates at most the
  newest 1,024 rows, in batches of at most 256, under eval mode and no gradients.
  Losses use the same policy and mixed value targets as training. Empty holdouts
  report zero samples and null losses. Replay persistence commits both buffers
  with the checkpoint and verifies both hashes on resume; inference bundles omit
  both buffers. The optimizer samples only the training buffer.
- `algorithm.params.fpu_reduction` defaults to null (unvisited Q = 0). PUCT uses
  the mover-relative parent backed-up mean minus the reduction, clamped to
  [-1, 1], and the network value before any child visits. Gumbel's root and
  interior completed-Q selection are unchanged. Native MCTS now uses ABI v4.
- AlphaZero still uses `algorithm.params.temperature_plies`. Explicit conflicting
  self-play and algorithm keys produce one warning in the trainer's startup
  `info` metric, naming both values and the effective algorithm value. Loading
  succeeds. Omitted self-play keys remain omitted through serialization; v2 has
  no warning.
- `evaluation.opening_seed` defaults to null, preserving iteration-dependent
  openings. An explicit seed is forwarded unchanged, without altering effective
  game counting. Held-out losses appear in the progress text and HTML.

## Measurements

Command: `.venv/bin/python -m hasami_learn.replay_benchmark`.
The buffer was filled through `add` with 1,000,000 samples, cycling over 128
fresh positions reached by seeded random legal shogi moves. Each position has
a synthetic float32 Dirichlet policy on legal moves. No sample deduplication is
used. This is a replay benchmark, not a playing-strength or optimizer benchmark.

| Quantity | Measured value |
|---|---:|
| Legacy shogi sample storage | 22,444 bytes |
| Compact mean payload | 847.645606 bytes/sample |
| Compact storage including row/list overhead | 1,011.645830 bytes/sample |
| Full buffer accounted storage | 1,011,645,830 bytes |
| Process resident memory with full buffer | 1,614,082,048 bytes |
| Process resident memory before allocation | 554,057,728 bytes |
| Process resident memory after release | 571,846,656 bytes |
| Fill time through public add | 58.244412 s |
| Sampling 256 rows × 400 batches | 2.304599 s |
| Sampling throughput | 44,432.883911 samples/s |
| Fresh full v2 network mean absolute value | 0.0 |
| Mean legal-policy entropy / log(legal count) | 1.000000001863 |
| Minimum entropy ratio across 128 positions | 0.999999761581 |

The million-sample buffer was released before building the full v2 network and
before any full validation suite. Arbitrary incompressible input falls back to
raw bytes and can exceed this size; compact storage never sacrifices precision
to enforce a size target. The historical eight-second optimizer phase was not
remeasured by this sampling-only benchmark.

## Hasami restart configuration and memory estimate (2026-12-02)

`configs/hasami-alphazero-v2.json` is a standalone fresh-run configuration using
the existing opt-in corrections. It selects the C++ game and search backends,
128 simulations, a 64-channel / 4-block ResNet with separate 16/8-channel heads,
small output initialization, compact replay and a 5% whole-game holdout.
`configs/alphazero.json`, the autoloop configurations and published weights are
unchanged. The capped-game measurements below cover the GPU self-play runs
with this configuration.

The tiny counterpart keeps horizontal symmetry augmentation enabled and uses
two CPU iterations. The regression suite verifies checkpoint/resume, fixed
evaluation openings, the same `create_agent` factory used by the Hasami GUI,
and loading through `AgentRegistry`. With four generated Hasami games of four
plies and a 25% test holdout, one game contributes four unaugmented holdout
rows; the other three contribute 24 training rows including mirrors. The test
checks that neither held-out originals nor their mirrors reach training or
the augmentation function. A fresh network built from the full configuration
also passes mean absolute value < 0.1 and legal-policy entropy within 5% of
`log(legal count)` on 32 generated positions and their mirrors. Six seed-197
state-dictionary hashes captured before the `nn.Linear` bias-argument cleanup
remain identical for policy/value and Q heads on ResNet, MLP and TileNet,
including auxiliary heads.

Memory commands (separate processes, run sequentially):

```sh
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m tests.learn.measure_hasami_replay --storage legacy
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m tests.learn.measure_hasami_replay --storage compact
```

Measured on Linux CPU with Python 3.10.12, NumPy 2.2.6 and torch 2.11.0+cu128;
CUDA was hidden for both processes. Each buffer was populated through `add`
with **8,192 samples**, cycling over 128 positions reached by seeded random
legal Hasami moves (seed 65) and their 128 horizontal mirrors. Policy targets
are synthetic float32 Dirichlet distributions on legal moves, with float32
synthetic values. Planes retain real capture and repetition features. There is
no sample deduplication. Only generated data was used; no worktree's `runs/`
directory was read or written for these measurements.

| Quantity | Legacy | Compact |
|---|---:|---:|
| Payload bytes/sample | 22,603 | 1,567.37890625 |
| Accounted storage bytes/sample | 22,603 | 1,731.40625 |
| Accounted storage, 8,192 rows | 185,163,776 bytes | 14,183,680 bytes |
| Process RSS before buffer allocation | 563,216,384 bytes | 563,159,040 bytes |
| Process RSS with populated buffer | 748,425,216 bytes | 578,023,424 bytes |
| Measured RSS increase | 185,208,832 bytes | 14,864,384 bytes |
| Fill time through public `add` | 0.155488 s | 0.668960 s |
| Extrapolated storage, 1,000,000 rows | 22,603,000,000 bytes | 1,731,406,250 bytes |
| Extrapolated process RSS, 1,000,000 rows | 23,171,716,384 bytes | 2,377,659,040 bytes |

Storage extrapolation is `buffer.nbytes() / 8192 * 1000000`. Compact accounting
includes populated bytes objects and row lists; legacy accounting is the dense
array payload (uint8 masks and float16 policies). Compact replay preserves the
original float32 bytes, checked before/after persistence and sampling on all
256 original/mirrored samples.

RSS estimates use `baseline_RSS + (filled_RSS - baseline_RSS) / 8192 * 1000000`:
approximately **23.17 GB (21.58 GiB)** legacy and **2.38 GB (2.21 GiB)** compact.
The million-row buffers were **not allocated**. These are linear extrapolations
for this generated corpus, including process baseline but excluding a training
network, optimizer, holdout buffer, self-play/search work and sampling batches.
Allocator behavior and different positions/policy distributions can change the
actual resident size. The measurement utility caps allocation at 8,192 rows;
these numbers are neither a training-process RAM budget nor a strength result.

## Hasami capped-game measurements (2026-12-03)

Measured on 2026-12-03: three GPU runs of the full Hasami v2 configuration
differ only in `selfplay.truncation_value` (0.0, -0.2 and -1.0), with 256
self-play games per iteration and `selfplay.max_plies` set to 300. Capped
targets are symmetric in these measurements. The table reports capped games
per iteration. The 0.0 and -0.2 columns cover iterations through 21 and 13;
the -1.0 column covers iterations through 12.
Empty cells mark iterations outside the recorded measurements.

| Iteration | 0.0 | -0.2 | -1.0 |
|---|---:|---:|---:|
| 1 | 44 | 44 | 44 |
| 2 | 7 | 7 | 3 |
| 3 | 5 | 2 | 5 |
| 4 | 7 | 9 | 3 |
| 5 | 3 | 4 | 5 |
| 6 | 6 | 7 | 6 |
| 7 | 4 | 9 | 3 |
| 8 | 7 | 9 | 11 |
| 9 | 30 | 63 | 22 |
| 10 | 82 | 162 | 38 |
| 11 | 116 | 185 | 85 |
| 12 | 157 | 211 | 65 |
| 13 | 163 | 203 | |
| 14 | 210 | | |
| 15 | 207 | | |
| 16 | 199 | | |
| 17 | 179 | | |
| 18 | 145 | | |
| 19 | 157 | | |
| 20 | 174 | | |
| 21 | 162 | | |

The -1.0 run also measures reversals: a reversal exactly undoes the mover's
own previous move. The shares below refer to each side's moves in capped games;
the two sides are ordered by reversal share. The last column reports how often
the side with more reversals leads in captures. A dash marks an unreported value.

| Iteration | Capped games | Reversal share, side with more / side with fewer | Mean ply of the last capture | Side with more reversals is the capture leader |
|---|---:|---:|---:|---:|
| 5 | 5 | 12 % / 1 % | 255 | - |
| 9 | 22 | 32 % / 17 % | 226 | 72 % |
| 12 | 65 | 55 % / 12 % | 197 | 16 % |
| 16 | 121 | 63 % / 20 % | 176 | 17 % |

In capped games, one side moves a piece back and forth between two squares for
most of the game; this side mostly has fewer captures. Reversals also occur in
decided games: their share in five-capture wins is 6 % at iteration 5 and 49 %
at iteration 16. A symmetric capped-game target gives both players the same
outcome component regardless of the capture lead.

## Hasami checkpoint evaluation (2026-12-03 evening)

The table compares the last checkpoints of two runs whose self-play mostly
reaches the ply cap with the published `hasami-alphazero-iter44` model
(2026-11-16). The evaluation follows the published model's protocol: 40 games
per opponent, 8 random opening plies, opening seed 7, seed 7, 64 simulations,
a 300-ply cap and the native backend. Entries are wins-losses-draws; capped
evaluation games count as draws, with their count in parentheses. Both v2 runs
use no score adjudication. Score rates with Wilson 95 % intervals for iteration
21 are random 0.950 (0.835-0.986), greedy 0.425 (0.285-0.578), and alphabeta:1
0.125 (0.055-0.261); for iteration 24 they are random 0.913 (0.785-0.967),
greedy 0.338 (0.211-0.492), and alphabeta:1 0.088 (0.033-0.215).

| Model | random | greedy | alphabeta:1 |
|---|---|---|---|
| Published `hasami-alphazero-iter44` (2026-11-16) | 14-2-24 (24 capped) | 0-15-25 (1 capped) | 0-39-1 (0 capped) |
| v2 configuration, `truncation_value` 0.0, no adjudication, iteration 21 | 37-1-2 (2 capped) | 2-8-30 (1 capped) | 4-34-2 (0 capped) |
| v2 configuration, `truncation_value` -1.0, no adjudication, iteration 24 | 34-1-5 (5 capped) | 1-14-25 (1 capped) | 3-36-1 (1 capped) |

## Capped-game score adjudication

`selfplay.truncation_adjudication` is `"none"` by default, preserving the
symmetric `selfplay.truncation_value` target. `"score"` opts AlphaZero into
two-player score adjudication for games capped by `selfplay.max_plies`.
The optional GameSpec hook `unfinished_scores(game)` supplies one finite score
per fixed player; an absent hook or a returned `None` supplies no score.
Hasami returns captures by black (seat 0) and white (seat 1), identically on
the Python and native backends.

With unequal scores, the leader receives `+selfplay.truncation_lead_value`
and the other player receives its negative as the outcome component. This
value defaults to 1.0 and accepts `(0, 1]`. Equal or unavailable scores use
`selfplay.truncation_value` for both players. Both Hasami v2 configurations
select `"score"`, lead value 1.0 and truncation value 0.0. Thus a capped self-play
game gives the capture leader +1.0 and the other player -1.0; level captures
give both players 0.0 as a draw target. Value mixing applies afterward as
`(1 - value_target_mix) * outcome + value_target_mix * root_value`, with the
root value belonging to that sample's mover. Horizontal mirrors preserve
the player-to-score mapping, and held-out games use the same targets.

Runner-cap identity, scores and adjudication settings travel with trajectories
through sequential, batched/table and spawned-worker collection. With `"score"`,
self-play archives retain these fields and exact root/mix values for dataset rebuilding;
compact replay and checkpoint/resume retain the resulting targets. Archives
without these fields keep their existing targets. Collect metrics add
`extra.capped_adjudicated_seat0`, `extra.capped_adjudicated_seat1` and
`extra.capped_left_level` only with `"score"`; the last includes unavailable
scores. Counts include held-out games and exclude adapter truncations.

The self-play cap is applied by the runner, outside the search tree. The
adjudication option leaves Python and native search results unchanged for the
same position and random stream. Adapter-level truncation retains its existing
handling, including its search truncation value. Game termination, repetition
draw contempt, `play_matches` and `autoloop.evaluate` retain their semantics;
a capped evaluation game still scores 0.5.

Configuration validation accepts `"score"` only for two-player AlphaZero.
PPO, REINFORCE, DQN, adversarial/league, supervised and practical learners
require `"none"`. Games with three or more players reject `"score"` because
the option defines a two-player comparison.

## Hasami score-adjudicated capped games (2026-12-03 evening)

The table reports capped self-play games per iteration for two runs with score
adjudication, 256 games per iteration, a 300-ply cap and lead value 1.0. The
runs use level-capture values -1.0 and 0.0. Each entry is the total capped count
followed by seat 0 leads / seat 1 leads / level. The -1.0 run ends at iteration
11; the 0.0 run continues at iteration 7 as of this measurement. Empty cells
mark iterations outside the recorded measurements.

| Iteration | Adjudication, level value -1.0 | Adjudication, level value 0.0 |
|---|---|---|
| 1 | 44 (14/17/13) | 44 (14/17/13) |
| 2 | 6 (2/0/4) | 8 (1/1/6) |
| 3 | 5 (2/2/1) | 4 (1/2/1) |
| 4 | 8 (4/1/3) | 2 (0/1/1) |
| 5 | 2 (1/0/1) | 3 (1/2/0) |
| 6 | 5 (0/2/3) | 10 (0/0/10) |
| 7 | 13 (2/2/9) | 62 (21/6/35) |
| 8 | 13 (3/5/5) | |
| 9 | 73 (9/19/45) | |
| 10 | 117 (18/15/84) | |
| 11 | 162 (42/17/103) | |

## NNUE data regeneration

The measurements of the 2026-12-03 NNUE data regeneration (generation settings, positions written and omitted,
training and the three 400-game comparisons) are recorded in
[`nnue/nnue-regeneration-2026-12-03.md`](nnue/nnue-regeneration-2026-12-03.md).
