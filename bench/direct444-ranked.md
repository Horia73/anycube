# Search before and after wing pairing

The first controlled comparison uses four GPUs and two searches on
each request. Both use a neural model for the outer turns. The second
configuration adds a smaller network before the wings have been paired,
extends the search by one move and changes how time is allocated across
branches. These changes were tested together.

| Four workers on the same 100 cases | Mean OBTM | At most 38 | Mean seconds | p95 | Max |
|---|---:|---:|---:|---:|---:|
| [Earlier matching search](direct444-matching.tsv) | 38.57 | 40 | 3.394 | 3.589 | 3.603 |
| [Learned priorities and longer lookahead](direct444-ranked.tsv) | 38.44 | 52 | 3.335 | 3.590 | 3.601 |

The longer search produced 15 shorter answers, 82 ties and three longer
answers. It saved 0.13 moves on average with a paired 95% bootstrap
interval of 0.05–0.22 moves. Against normal Anycube on the same positions
it saved 1.96 moves on average with 94 wins, five ties and one loss. The
normal-mode mean was 40.40. See the sequential timings below.

## Early scoring

A wide half turn can disrupt up to four pairs. Overlaying the current
wing pairing with a solved pairing produces alternating cycles. The sizes
of these cycles form one of the 77 integer partitions of 12. The scorer sees
this shape and the centre class, including the arrangement of opposite
colours. It can rank positions before the actual pairing is known.

We generated 402,653,184 synthetic suffix samples on a spot A100 and
25,165,824 more for evaluation. Each sequence uses all outer turns and
wide half turns as its allowed set, with a final wide half turn.
A 208,135-parameter network learns how often each centre and cycle class
occurs along short paths compared with uniformly sampled pairings.
Its scores are stored as three small GPU lookup tables. There is no
per-node PyTorch call in this phase.

At the threshold covering 9.41% of the reference distribution, the filter
retained 99.18%, 98.58% and 97.78% of sampled 11-, 12- and 13-turn paths.
These fractions measure retention on paths sampled with replacement.
Solvability is measured separately by replay on cube inputs. On one development batch of
40 million staged prefixes, the filtered search retained 18,960 of
19,750 distinct 27-turn endpoints in 0.044 s versus 0.308 s. This
single batch illustrates the tradeoff. The timed search uses a variable
threshold and spends the saved time exploring more branches.

The two matching workers increased their average number of first-turn
partitions from 15.43 to 23.76 out of 27 and their locally deduplicated
endpoints from 1.52 million to 31.20 million. Their own solution mean
fell from 38.81 to 38.53. The other pair of workers averaged 38.80.
The combined four-worker result used code from `a0243bd` on H200 NVLs.
All 400 worker reports arrived before the deadline. Warmup and the
integration checks took 29.02 s after imports.

## Eight GPUs and a late lookup

On the same 100 cases we ran six matching and two split workers in
parallel, using `4a96b6d` on H200 NVLs. Each warm request averaged
3.401 s, with median 3.348 s, p95 3.598 s and maximum 3.612936 s.
All 800 worker reports arrived on time. Initialization, warmup and
checks took 36.15 s after imports. [Complete results](direct444-ranked-8.tsv)

| Method | Mean OBTM | 36 | 37 | 38 | 39 | 40 | 41 | 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal Anycube | 40.40 | 0 | 0 | 3 | 7 | 39 | 49 | 2 |
| Four GPUs with ranking | 38.44 | 1 | 5 | 46 | 45 | 3 | 0 | 0 |
| Eight GPUs with ranking | 38.33 | 2 | 6 | 50 | 41 | 1 | 0 | 0 |

Against normal mode the eight GPUs produced 94 shorter solutions and
six ties. The mean saving was 2.07 moves with a paired 95% bootstrap
interval of 1.88–2.26. Against the ranked four-GPU search the eight GPUs
won 10 times, tied 88 times and lost twice. The saving was 0.11 moves
with interval 0.03–0.21. Both the amount of hardware and the search
changed. The next 134 moves saved across these 100 positions would
bring the mean strictly below 37.

The matching workers visited 26.97 of the 27 first moves per cube.
On average, they produced 42.95 million locally deduplicated endpoints
of length at most 28 and streamed another 200.80 million candidates at
length 29 to a nine-turn lookup. Streaming happens before deduplication
and the time limit can truncate a scan. Four cubes had a worker that
improved its own answer during this lookup. Three final answers have
their last wide turn at move 29. The matching workers alone averaged
38.42 and the split workers 38.82. Each group supplied the shortest word on some inputs.

In case 25 the first beam on the winning worker found a 42-move word.
After the fifteenth move of the final word, opposite centre colours
share axes and three of the twelve wing pairs are together. At move
29 all centres are uniform and all wings are paired. The nine-turn
index found a seven-turn finish. This gives 36 moves overall.

```text
B D' B2 U F Rw U' B2 L D2 R2 F Rw' Uw Rw
R2 F' U' R2 F2 D Rw2 F R' F2 U2 Rw2 U Uw2
F2 D L R F2 D U2
```

Among the 58 answers at or below 38 moves, 48 have their last wide
quarter turn at move 14 or 15 and none after move 15. This reflects
the search restrictions. It gives no lower bound for unrestricted
paths on these scrambles. The [full-cube comparison](../ml/direct444/NO_REDUCTION.md#timed-comparison-on-100-long-scrambles)
tests a separate solver allowing wide turns through the final move.

## Timing the Mac

On a ten-core Apple M1 Pro with 16 GiB we ran the release build on
the same input file, one request at a time. Each process loaded its
tables once in 0.04 s or less. All 200 warm solves passed the built-in
check. We also replayed every word independently.
[Mac timings and solutions](direct444-mac.tsv)

| Mode | Cases | Mean OBTM | Mean s | Median s | p95 s | Maximum s |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 100 | 41.26 | 0.161 | 0.127 | 0.289 | 1.781 |
| Normal | 100 | 40.40 | 0.709 | 0.657 | 1.218 | 1.758 |
| CPU experiment with aim.py | 10 | 40.50 | 17.629 | 18.525 | 20.494 | 20.770 |

Maximum times are rounded up to milliseconds. The CPU experiment
used the first ten inputs, with a normal-mode reference of 40.60 on
these ten. Each call to `aim.solve` used the default CPU arguments and
three PyTorch threads in one Python process. Calls include native
subprocesses, candidate generation, model loading when needed, search
and verification. Dashes in the remaining rows indicate untested cases.
The Mac has no CUDA support. We did not run the large GPU solver or
train any network on the Mac.

## Reproduction

Generate the [matching inputs](direct444-matching.md#reproduction-and-timing)
with the following commands at the repository root.

```sh
cargo build --release --example pool444 --bin anycube
target/release/anycube scrambles --size 4 --length 100 --count 100 --seed 9203820 > next.txt
target/release/anycube bench next.txt --mode fast --out fast.tsv
target/release/anycube bench next.txt --mode normal --out normal.tsv
```

On a CUDA host use the [parallel search instructions](../ml/direct444/README.md#share-the-four-second-budget-across-gpus)
with `--ranking ranking.npz --devices 4 --matching 2` or
`--ranking ranking.npz --devices 8 --matching 6`. The two ranked runs
used the same input order and weights. Each row represents one independent
request, including dispatch and verification and excluding process startup
and network transport. The solver deadline is best effort. The Rust
verifier and the separate Python sticker model accepted all words.
All intervals use 10,000 paired resamples of the 100 cases with NumPy
seed 42. The comparisons reuse the matching set during development.
They do not measure performance on a fresh random-state sample.
