# Late wide turns and longer wing pairing on the 4×4×4

The extended search averaged **37.99 OBTM** on 100 scrambles of 100
moves each. Keeping a second verified answer from the earlier four-GPU
run lowered that to **37.98**. The second answer helped only on case 22.
The combined set is still **98 moves** above a mean of 37.00.

[Extended solutions and timings](direct444-quarter.tsv) ·
[Combined solutions and native full comparison](direct444-combined.tsv) ·
[Earlier search](direct444-late.md) · [Distance bounds](direct444-distance.md)

| Search | 36 | 37 | 38 | 39 | 40 | 41 | 42 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native normal | 0 | 0 | 3 | 7 | 39 | 49 | 2 | 40.40 |
| Native full | 0 | 0 | 11 | 25 | 46 | 18 | 0 | 39.71 |
| Earlier search | 2 | 8 | 58 | 31 | 1 | 0 | 0 | 38.21 |
| Extended search | 3 | 14 | 64 | 19 | 0 | 0 | 0 | 37.99 |
| Extended plus earlier four-GPU run | 3 | 14 | 65 | 18 | 0 | 0 | 0 | 37.98 |

The combined search won 89 times and tied 11 times against native full.
It saved 1.73 moves on average with a paired 95% bootstrap interval of
1.54–1.92. Compared with native normal it won 96 times and tied four
times. The saving was 2.42 moves with interval 2.23–2.61. Relative to
the previous 38.21 result, it improved 20 answers, saving 0.23 moves
on average with interval 0.14–0.33. Each interval uses 10,000 paired
resamples and NumPy seed 42. The comparisons use different amounts of
compute and the same development positions throughout. They measure
solution lengths on this set. A fresh test is needed for generalization.

## Which changes helped?

| Additional search | Inputs | Shorter answers | Moves saved | Mean warm seconds per attempted input |
|---|---:|---:|---:|---:|
| Short pairings through 15 | 100 | 1 | 1 | 1.530 |
| Wide quarter turn at 16, reductions through 29 | 100 | 12 | 14 | 13.836 |
| Wide quarter turn at 17 | 25 | 4 | 5 | 42.214 |
| Staged by 14, reduction at 29 | 21 | 2 | 2 | 10.308 |
| Staged at 16, reduction at 30 | 21 | 0 | 0 | 54.322 |

The two longest pairing probes illustrate the cost of leaving too
few moves for the finish. The 14 + 15 probe streamed 6.51 billion
reductions and saved one move each on cases 5 and 61. The 16 + 14 probe
streamed 38.87 billion and saved none. These counts include repetitions.
On this batch, skipping the latter would preserve all 100 lengths and
reduce cumulative mean search time from **46.72 to 35.31 seconds**.
The median with both probes was 22.51 seconds, p95 was 134.28 and
the maximum was 159.761 seconds. These timings apply to the extended
search. The four-GPU alternative was a separate run.

We visited all 27 partitions on both early passes and all 567 partitions
on 79 of the 100 requests at 16. At 17 the workers visited 57,549 of
281,475 job slots. All worker summaries arrived. Visiting a partition
can still leave paths untested inside it.

Case 54 improved from 38 to 36. The lines show the 16 moves through the
last wide quarter turn, 12 further moves to finish the centres and wing
pairs and eight outer turns.

```text
Uw Rw' D2 Fw2 D' Fw2 Uw F Fw U' Uw2 Rw2 Fw' Rw B' Uw'
D L B Rw2 U' B' Dw2 L2 U2 Fw2 L' Fw2
L2 F' L' R F2 U' L' D2
```

## How much room remains?

The Python sticker model and Rust verifier accepted all 100 words in
each of the extended, four-GPU, native full and combined runs. A separate
[local search](../examples/window444.rs) checked all **2,798** contiguous
11-turn windows in the combined words and all 2,799 in the extended run.
We reused checks of identical words on identical inputs. The program
enumerates alternative paths up to five turns from either end. It
joins on labelled wing permutations after adjusting for cube orientation,
then replays each potential shortening on the original input. We found
no replacement of at most ten moves. A shorter global solution could
change a longer section or multiple sections at once. The only certified
individual lower bound we have on all these inputs is 15.

The [counting argument](direct444-distance.md#why-the-restrictions-matter-more-than-another-gpu)
gives a mean floor of 36.8781 for uniform positions when wide quarter
turns must stop by 17 and all wide turns by 30. Even with unlimited
time that family would need over 87.81% of answers at 37 moves or less
to average 37. Only 17 of the 100 benchmark answers reached that length.
The benchmark uses long walks, so the population bound serves as a guide.
The next challenge is to search later wide quarter turns efficiently.

## How late can a wide quarter turn help?

The earlier search allowed wide quarter turns through move 16.
We now try a particular later move, from 17 through 25. For move 17
we enumerate one additional leading turn and all compatible two-turn
partitions of the existing 16-move centre search. This yields 11,259
nonempty jobs. At move 25 there are 383,850,604,232,712 jobs. A dynamic
program counts legal continuations and assigns each worker a distinct
sequence of jobs without constructing the full list. We charge every
leading move and replay the whole answer from the original scramble.

One GPU warp computes all 24 wing locations and 24 centre colours from
four blocks of four turns. The existing learned priority table scores
the resulting wing matching and centre class. We defer full sticker
replay until after this screen. The CUDA check compares these coordinates
with the 96-sticker simulation on a sample of up to 500,001 paths.

We ran a short [pilot](direct444-quarter-pilot.tsv) on the first three
positions above 38, cases 2, 5 and 10. Each used a single H200 NVL.
The allowances were 10 seconds for move 17 and five for each later
position. We report total candidates divided by measured warm time.
The 17 search used up to twelve pairing moves and the others used up
to eleven, leaving at most 29 moves for reduction in the first two
variants. The table compares these specific searches, each with a
different sample of leading moves.

| Last wide quarter turn | Shortest reduction observed | Reductions through 29 per GPU second | Reductions through 28 per GPU second |
|---:|---:|---:|---:|
| 17 | 24 | 638,352 | 39,998 |
| 18 | 25 | 46,591 | 2,805 |
| 19 | 26 | 3,051 | 196 |
| 21 | 28 | 5.36 | 0.08 |
| 25 | 33 | 0 | 0 |

All 15 short runs retained the 39-move answer. The earliest reduction
seen at move 25 left only five outer turns for a 38-move solution.
The [counting model](direct444-distance.md) allows many short solutions
with late wide turns. Our search reached only a tiny fraction of those
paths. The pilot measures search productivity and cannot determine the
optimal last wide turn. It preceded the table change described below.

## What the controls revealed

A single centre and wing matching can have thousands of different
pairing paths. The old table walked at most 64 linked entries per
lookup. Longer paths could occupy every slot visited for a common key.
We constructed four positions with a known 38-move word, supplied the
first 25 moves, then tested the pairing search and final outer lookup.
The earlier index missed both controls with a six-move pairing suffix.
Reversing the insertion order alone caused a different regression in
the tests of longer lookups.

The revised table separates paths of up to eight moves from those of
length nine. It gives the shortest paths priority within the smaller
table. All four constructed suffixes and the existing GPU checks passed.
These controls test recovery from a known prefix. They are excluded
from the benchmark. The search still uses bounded chains and buffers,
learned filtering and time limits. It can miss shorter solutions.

## Search schedule

A wide turn moves two adjacent layers. The first cutoff below is the
last allowed wide quarter turn in the search. After this cutoff, all
18 outer moves and the three wide half turns remain available. Once the
centres are uniform and the wings paired with legal parity, the search
can finish using outer turns. For a 38-move solution, reducing at move
29 leaves a budget of nine moves. Reducing at 30 leaves eight.

Each input started with its verified word from the 38.21 run. The two
branches below share this starting word. We retain the shortest valid
word seen, including the starting word.

- **Through 15** revisits short pairings through move 26 using the
  revised pairing table. All requests had six seconds on four H200 NVLs.
- **At 16** extends the earlier 28-turn reductions to 29. All 32 inputs
  initially longer than 38 had 28 seconds each on four H200s. The other
  68 ran on four H200 NVLs with a shared time budget. Before each of these
  requests we divided the remaining part of a 2,250-second allowance
  among the outstanding cases, capping each allowance at 32 seconds.
  The clock started at solver initialization and included the 15 pass
  and 24 requests at 17.

If the 16 pass still had a solution longer than 38, we tried a new wide
quarter turn at 17, retaining the solution from 16 as an upper bound.
The first request had 64 seconds. After a spot interruption the other
24 had 42 seconds each on the second host. We kept each completed
request exactly once. Setup and checks after imports cost 41.99 and
38.37 seconds on the two four-GPU hosts.

Two further probes took the same 21 remaining 39-move words as seeds.
Each ran independently on one GPU. These probes test different ways of
allocating moves between staging, pairing and the outer finish.

- **16 + 14** looks only for reductions at 30 after the last wide
  quarter turn at 16. Pairing uses three forward moves, two intermediate
  moves and a nine-turn path from the reverse table. The allowance was
  55 seconds on one H200 NVL.
- **14 + 15** looks only for reductions at 29 from positions already
  staged at 14. For each of the 21 moves that preserve staging, we
  select compatible prefixes before applying the same 14-turn pairing
  lookup. We allow 27 seconds on one H200.

The times in the main TSV sum warm requests on different machines,
including the earlier searches and both extra probes when applicable.
They exclude process initialization, transmission, pilot runs, the
independent bounds, CPU comparisons and offline verification. They
are a measure of cumulative search time per input. The combined table
reports solution lengths only. Its additional solvers used separate runs.

The columns `after16` and `after17` follow the late branch. The
`early` column follows the independent short branch. The `probe14`
and `probe30` columns show lengths on the two final probes, with zero
for skipped cases. The `q` and `probe` prefixes group per-pass metrics.
The `parts` count records jobs visited and `staged` counts centre
prefixes before matching. The `roots` count includes streamed reductions
before deduplication. Some shorter reductions are deduplicated locally.
Neither count represents a number of distinct full solutions. The
`missing` columns count worker reports that missed the deadline.

## Reproduction

Use the [CUDA solver environment](../ml/direct444/README.md#share-the-four-second-budget-across-gpus)
with the existing geometry, outer model and learned ranking. The first
command runs from the repository root. Transfer the resulting two-column
file to the solver directory on a CUDA host, then run the second command
there.

```sh
awk -F '\t' 'NR > 1 {print $2 "\t" $7}' bench/direct444-late.tsv > seeds.tsv
python -u continuation.py --devices 4 --inputs seeds.tsv --probe14 --probe30 > run.jsonl
```

The [driver](../ml/direct444/continuation.py) uses a fixed 16-second
allowance on the 68 shorter inputs and 42 seconds on all requests at 17.
It uses the same workers for both extra passes. To match the one-device
runs more closely, omit both probe options and send the words still
above 38 to two separate `cuda444.parallel` runs. Use
`--devices 1 --matching 1 --late-seconds 55 --only30` for the first
and `--devices 1 --matching 1 --late-seconds 27 --quarter 14` for the
second. Both require the weights, geometry and ranking. Running order,
GPU load and time limits affect the resulting words.

To reproduce the combined result, take the shorter verified word for
each scramble across the extended and [four-GPU](direct444-ranked.tsv)
runs. The native full baseline below used the same inputs and a parallel
batch on a rented Linux host with 27 Rayon threads. We compare lengths
only. The parallel batch gives no single-request latency.

For independent verification run these commands from the repository
root. The window search is optional.

```sh
cargo build --release --example window444 --bin anycube
target/release/anycube scrambles --size 4 --length 100 --count 100 --seed 9203820 > next.txt
RAYON_NUM_THREADS=27 target/release/anycube bench next.txt --mode full --parallel --out full.tsv
awk -F '\t' 'NR > 1 {print $2 "\t" $10}' bench/direct444-quarter.tsv > answers.tsv
target/release/anycube verify --size 4 answers.tsv
awk -F '\t' 'NR > 1 {print $2 "\t" $8}' bench/direct444-combined.tsv > combined.tsv
target/release/anycube verify --size 4 combined.tsv
target/release/examples/window444 11 <answers.tsv >checked.tsv
cmp answers.tsv checked.tsv
```
