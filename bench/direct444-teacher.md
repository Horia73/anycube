# Exact middle distances and full-cube throughput on a 4×4×4

The [training set](direct444-middle-labels.tsv) contains 3,528 distinct states
after the last wide quarter turn of a verified native solution. From each
state we found the shortest path to a legal outer-turn finish using only
outer turns and wide half turns. This restricted problem is called G2 here.
Both a quarter turn and a half turn cost one move.

| Measure | Native middle | Shortest G2 |
|---|---:|---:|
| Total moves | 42,810 | 42,008 |
| Mean | 12.1344 | 11.9070 |

The new paths saved one move in 732 cases, two in 32 and three in two.
The other 2,762 original paths were already shortest. Replaying the
original outer-turn suffix after each replacement failed in all 766
changed cases. A different endpoint needs a new finish. The 0.2273 move
saving describes this phase in isolation.

| Exact distance | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Roots | 3 | 27 | 105 | 331 | 659 | 1,227 | 977 | 147 | 48 | 4 |

Each suffix along a shortest G2 path is itself shortest from its starting
position. Replaying the paths gives 42,008 distinct 96-sticker states before
their next move, plus the endpoints. States from one path are correlated.
Keep the whole file on the training side of any split. The counts give no
distribution of unrestricted 4×4×4 distances.

## Search and checks

We verified the native solution on all 96 stickers, took the physical
state after its final wide quarter turn and used the remaining path through
its last wide turn as an initial upper bound. Opposite colours are already
on opposing axes at this boundary. The goal has uniform centres in one
of 24 proper frames, paired wings, even edge flip and matching corner
and edge permutation signs. Legal inputs preserve zero total corner twist.

There are 18 outer turns and three wide half turns up to changes of hold.
A half turn of the opposite wide block differs by a half rotation of the
whole cube. Subsequent turns can be renamed in that frame. Equal-face
powers combine and same-axis turns commute, so one ordering suffices.
An outer turn preserves the goal in both directions. Every nonempty shortest
path therefore ends in a wide half turn.

The GPU indexes all canonical suffixes ending in such a turn, plus the
empty word. For joining, it stores a fingerprint of the twelve unordered
pairs of wing locations and the centre layout modulo the four proper colour
frames on fixed axes. Every word is retained in its bucket, including
duplicate matchings. A forward search probes the entire chain. All matches
undergo full sticker replay with parity checks. A match-buffer overflow
aborts the run. The two sides can meet in any move order at the join,
which admits redundant paths and keeps every shortest path.

A verified length *d* needs exclusion only through *d*−1. For the deep
pass the last four solutions of length 16 were certified after exhausting
length 15. Both splits reproduced the same 3,457 witnesses on the cases
certified in the first pass. The independent Rust cubie checker accepted
all 3,528 paths and all 32 complete solves.

## Measurements

One NVIDIA A100 80 GB PCIe ran each pass. The two passes each processed the
same original 3,528 training inputs independently.

| Reverse depth | Words indexed | Forward limit | Exact | Unresolved | Warm search and replay | Total | Exact/s including setup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | 66,052,237 | 6 | 3,457 | 71 | 1.561 s | 2.553 s | 1,354 |
| 8 | 1,053,628,813 | 8 | 3,528 | 0 | 5.736 s | 6.919 s | 510 |

The total starts after imports and includes input checks, GPU indexing
and JSONL output. Renting, installing dependencies and copying data are
outside these timers. Depth 15 alone took 4.397 s for the 17 hardest
remaining cases. The fast pass retained bounds of 14 to 15–17 for 71 cases.
[Per-depth timings and counts](direct444-teacher-timing.json)

### Full-cube calibration

The [32 complete solves](direct444-teacher-fast.tsv) averaged **42.96875**
moves. Serial warm time was 1.726 s for 32/32, or **18.54 solved/s**.
Setup plus a separate warm-up took 7.748 s, bringing this small batch to
9.474 s. Median time per request was 50.0 ms and the slowest took 116.0 ms.
The 90-turn scrambles came from rows 129–160 of `new.tsv` (one-based).
Twenty-four also occur in the training source. Use this sample for timing
only.

The solver received just 96 stickers for each case. It staged one eighth
of the search at depth 13, collected up to 512 reductions through move 25,
then used a width-8,192 beam with the existing finish checkpoint. One
retry used all staging partitions, a limit of 4,096 reductions through
move 26 and width 32,768. The timing includes that retry and replay.
The full solver does not use any of the new shortest G2 labels.

## Recheck

The TSV columns give one-based case number, native prefix length `q`,
initial upper bound `before`, final lower bound `lower`, proof flag
`optimal`, length `moves`, physical stickers `root` in URFDLB order and
the move sequence `word`. The proof flag applies only to G2. To check
the witnesses on a CPU from the repository root, run

```sh
cargo run --locked --no-default-features --example check_teacher444 -- \
  bench/direct444-middle-labels.tsv bench/direct444-teacher-fast.tsv
```

To repeat the exhaustive exclusion on CUDA, use PyTorch and CuPy with
at least 20 GB free. The published paths serve only as verified upper
bounds. The program ignores stored proof flags and lower bounds, so this
rerun starts with tighter bounds and will have different timings.

```sh
mkdir -p target/teacher
cargo run --quiet --example direct444 > target/teacher/geometry.json
PYTHONPATH=ml/direct444 python -m cuda444.middle_labels \
  --geometry target/teacher/geometry.json \
  --source bench/direct444-middle-labels.tsv --radius 16 \
  --out target/teacher/answers.jsonl --stats target/teacher/timing.json
```

For the original experiment, supply the native training bank with
`case`, `facelets`, `single` and `single_word` columns and use radius
13 or 16. The timing JSON records the original file hashes.
`ml/direct444/teacher_report.py` checks the exported rows and writes the
TSVs. The full-cube benchmark is a separate command, `python -m
cuda444.teacher_fast`, taking `--geometry`, `--model`, `--inputs` and
`--out`.
