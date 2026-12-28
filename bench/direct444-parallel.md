# Short 4×4×4 solutions with a shared four-second deadline

The four-GPU search averaged **38.79 moves** on 100 fresh scrambles.
It solved all 100 in less than four seconds on warm hardware. The
target mean was 35–38 moves. The most common answer was 39.

[All 100 timed solutions and normal references](direct444-parallel.tsv) ·
[How to run the solver](../ml/direct444/README.md#share-the-four-second-budget-across-gpus)

## Test design

The CLI generated 100 scrambles of 100 turns each with seed 9203819.
No cube repeated up to a change of hold within the set or matched the
earlier 1,000 cases, the two bridge sets or the two timed A100 sets.
The four-GPU configuration was chosen before solving this set.
The solver counts outer and wide turns in OBTM. The independent Rust
verifier solved all 100 cases with the recorded words and also verified
all 100 normal-mode references.

| Search | Mean moves | 37 | 38 | 39 | 40 | 41 | 42 | Mean seconds | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anycube normal | 40.53 | 0 | 1 | 8 | 35 | 49 | 7 | — | — | — |
| 4 × H200 NVL | 38.79 | 2 | 24 | 67 | 7 | 0 | 0 | 3.289 | 3.357 | 3.701 |

The four-GPU run saved **1.74 moves** on average. It was shorter on 92
cubes, equal on seven and longer on one. A paired bootstrap interval for
the mean saving is 1.56–1.92 moves (10,000 resamples, NumPy seed 42,
percentiles 2.5 and 97.5). This describes variation across the tested
positions. The normal run processed several positions concurrently and
is used for lengths only. We did not compare with full mode.

The four workers combined visited an average of 26.88 of 27 partitions
at depth 15 and 35.38 of 567 at depth 16. The GPU checks and warmup
took 27.55 seconds before the first timed request, excluding imports.
All 400 worker reports reached the coordinator by the deadline.

A separate run of the packaged solver took 28.54 seconds from process
launch to readiness with the integration checks enabled. Five additional
100-turn scrambles sent one at a time through stdin took 3.265–3.304
seconds each through receipt of the complete JSON response. These five
checks are separate from the benchmark.

## What ran

The search still reduces each 4×4×4 position to many outer-turn problems.
It reuses the [previous network](direct444-cuda.md) with SHA-256
`b5f70473964078de64b9ccc492c9f2aa3c7b8d2d106340796a480c8638295a00`.
No fitting took place in this experiment. The solver receives only the
scramble and searches from its sticker state. Normal mode and the Rust
verifier run separately. No normal-mode answer enters the CUDA search.

* Build a graph of centre partitions eight turns from the staging goal.
  For each partition keep both possible parities of a shortest path.
  Rule out branches whose remaining moves cannot bring the wings to
  the required parity.
* Split paths through 15 turns by the first of 27 canonical moves. Use
  remaining time to sample 567 partitions at depth 16. The GPU tests
  wing separation in all three frames.
* Use a ten-turn membership filter to reach longer pairing suffixes.
  Match against the eight-turn table, apply the paths to the actual
  sticker state on the GPU and deduplicate reduced positions by length.
  The first pass collects prefixes through 27 moves, followed by a
  separate pass for lengths 28 and 29.
* Look for a first answer with a neural beam. Also try to reach the
  38-move target directly from many reduced positions. An outer-turn
  filter covers nine moves. It uses four moves from one side and
  five from the other. Resolve its positives with another move and
  the eight-turn path table. A filter hit alone cannot produce an
  answer. Each worker and the coordinator replay solutions on stickers.

All four workers receive the same start timestamp. The coordinator
includes dispatch, per-cube work, return of the answer and sticker
verification in its elapsed time. It accepts improving results and
waits until all workers finish or the common 3.78-second cutoff expires.
Kernel scheduling, bounded buffers, possible hash collisions and the
cutoff can all affect the length. The time limit is best effort.
Startup, network transit and queueing are outside the per-cube timer.
This is a test of interactive latency with a warm solver and one cube
at a time.

## Reproduction

The test ran with Python 3.11, PyTorch 2.7.1+cu126, NumPy 2.2.6 and
CuPy 13.6.0. Follow the [CUDA instructions](../ml/direct444/README.md#share-the-four-second-budget-across-gpus)
to prepare the geometry, checkpoint and loader path. Generate the
scrambles and the normal-mode reference on the CPU host.

```sh
target/release/anycube scrambles --size 4 --length 100 --count 100 --seed 9203819 > hold.txt
target/release/anycube bench hold.txt --parallel --out normal.tsv
```

On the CUDA host, copy the same 100 lines to `hold.txt` and run the
following command from the directory with the Python files.

```sh
python -m cuda444.parallel --geometry geometry.json --model weights.npz \\
  --devices 4 --check --inputs hold.txt --out outcomes.jsonl
```

Replay the recorded CUDA words with the independent verifier at the
repository root. Change column 6 to column 4 to replay the references.

```sh
awk -F '\t' 'NR>1 {print $2 "\t" $6}' bench/direct444-parallel.tsv > answers.tsv
target/release/anycube verify --size 4 answers.tsv
```
