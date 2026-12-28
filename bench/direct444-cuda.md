# 4×4×4 with a four-second search budget

The goal was 35–38 moves on long scrambles in OBTM. The CUDA solver reached
that interval on **10 of 100 new cubes**. The average was **39.50 moves**.
The longest verified search took **3.520 seconds** on one warm A100. These
measurements do not establish an optimum or a hard latency bound.

[New test set and every answer](direct444-cuda-final.tsv) ·
[Development run](direct444-cuda-bench.tsv) ·
[All timed hits from both runs](direct444-cuda-short.tsv) ·
[Run the solver](../ml/direct444/README.md)

## Results

For each set, the solver processed the 100 cubes one at a time, in order.
Each scramble is 100 turns long. No state repeated up to a whole-cube
rotation across the two sets or matched the earlier 1,000 scrambles or
either bridge set. The second set was held out during development. The
normal baselines ran in parallel on the Mac and are used for lengths only.

| Test | Normal mean | CUDA mean | Shorter / equal / longer | 35–38 in <4 s | Mean seconds | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development, 9203817 | 40.38 | 39.42 | 67 / 32 / 1 | 9 | 2.358 | 3.220 | 3.691 |
| Held out, 9203818 | 40.43 | 39.50 | 61 / 36 / 3 | 10 | 3.048 | 3.465 | 3.520 |

On the held-out set the mean saving over Anycube normal was 0.93 moves. A
paired bootstrap interval from 10,000 resamples of the 100 positions was
0.74 to 1.13 (NumPy default_rng with seed 42, percentiles 2.5 and 97.5).
This measures variation across these cases for one run. Branch order and
cutoff timing can also change the result. There is no comparison with full
mode on these positions.

| Length | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Development | 0 | 1 | 1 | 7 | 43 | 42 | 6 | 0 |
| Held out | 0 | 0 | 0 | 10 | 38 | 44 | 8 | 0 |

The timer includes applying the scramble, generating candidate prefixes,
searching the endings and replaying the returned solution. The GPU is
synchronized at the start and end. The first request comes after a one-time
table build, model load and warmup on an independent scramble. The held-out
run spent 7.01 seconds in startup after Python imports. In a separate test
the packaged solver took 8.99 seconds from process launch through warmup.
Three further 100-turn scrambles sent over stdin took 2.92, 3.26 and 3.35
seconds each through receipt of the full response. Per-cube latency excludes
the network, queueing and model training. The time checks run at search
boundaries. A slow kernel or a loaded host can overrun one. 100 of the 100
held-out results arrived in under four seconds.

## What changed

The initial direct 54-million parameter network searched whole 4×4×4 states
with beam width 262,144. Its average on the development set was 48.53 moves.
Using an untimed Rust search of up to 600 million joint nodes for prefixes
through 26 turns, followed by neural outer turns, brought that to 39.40.
Generating the prefixes alone could take minutes. These runs are excluded
from the timed successes.

The timed version searches for centre and wing paths on the GPU. It does not
read precomputed solutions, whole answers from normal mode, or scramble
inverses. The search derives all moves from the scrambled sticker state. The
remaining 3×3×3 search is still a reduction method.

1. Search a graph of centre partitions, working backwards seven moves
   from the staged state. Generate paths from the input through 13 turns
   and then try four partitions at 14. Reject incompatible wings in
   each of the three possible frames.
2. Meet these positions with an index of legal pairing suffixes through
   eight moves. A filter adds one turn of lookahead. Check matching
   prefixes on stickers, then retain distinct outer-turn problems in
   order of prefix length. Frontier and candidate caps make this an
   incomplete search.
3. Share one neural beam across roots from all prefix lengths, charging
   each prefix its actual length. Try the inverse and the forward
   direction in the reduced group. A final attempt in a different
   orientation focuses on prefixes through 25 moves if time permits.
   Index outer-turn paths through seven moves and use a filter for
   eight. Try another move before the filter, extending this to two at
   depth 28 in the final configuration.
4. Verify hits against the full cube. Independently replay every
   reported word in the Rust verifier. A hash or filter hit alone
   cannot decide a solve.

The development run used the nine-move lookup throughout and split the
depth-14 effort after five moves. Its GPU compaction could reorder these
partitions between launches. The final version partitions by the first move
and spends extra effort specifically at depth 28. We also added an earlier
deadline on prefix enumeration. The two runs used different scrambles. Their
means cannot isolate the effect of those changes.

## Reproduction and checks

Use the [CUDA setup](../ml/direct444/README.md). The outer-turn network has
6,379,036 parameters and saw 536,870,912 new training states in 305.832
seconds on the rented A100. The inference checkpoint has SHA-256
`b5f70473964078de64b9ccc492c9f2aa3c7b8d2d106340796a480c8638295a00`. The
timed experiment used Python 3.11, PyTorch 2.7.1+cu126, NumPy 2.2.6 and CuPy
13.6.0 on one A100 SXM4 with 40 GB. The normal comparison used the release
build and cached Rust tables.

```sh
target/release/anycube scrambles --size 4 --length 100 --count 100 --seed 9203818 > fresh.txt
target/release/anycube bench fresh.txt --parallel --out normal.tsv
PYTHONPATH=ml/direct444 python -m cuda444.timed --geometry target/direct444/geometry.json \
  --model ml/direct444/runs/finish/weights.npz --inputs fresh.txt --out fresh.jsonl
for dataset in bench/direct444-cuda-bench.tsv bench/direct444-cuda-final.tsv
do
  tail -n +2 "$dataset" | cut -f2,6 > target/cuda-answers.tsv
  target/release/anycube verify --size 4 target/cuda-answers.tsv
done
target/release/anycube verify --size 4 bench/direct444-cuda-short.tsv
```

The two full TSV files use one-based row numbers. Their `attempts` field
contains arrays of direction (true means inverse), width, hold, length if
improved, and cumulative seconds. The short file contains only pairs of
scramble and verified solution. It is a selection of hits from the two
recorded runs and does not estimate the success rate.

The two interruptible rentals in this round were a short RTX 3080 Ti pilot
and an A100 at 0.2066 USD per hour including storage. Their total estimated
rental cost was 0.166 USD from the reported rates and durations. This
excludes bandwidth and any invoice adjustments. Both rentals were destroyed
after retrieval.
