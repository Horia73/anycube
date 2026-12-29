# Late wide quarter turns on 100 long 4×4×4 scrambles

After a longer search the mean fell from **38.33 to 38.21 OBTM**.
The shortest answer was 36. We are still 122 moves away from a mean
strictly below 37 on these 100 inputs.

[All solutions, bounds and times](direct444-late.tsv) · [Initial run](direct444-ranked.md)
· [What is feasible in this family](direct444-distance.md)

| Solver | 36 | 37 | 38 | 39 | 40 | 41 | 42 | Mean | Mean s | Maximum s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native normal on M1 Pro | 0 | 0 | 3 | 7 | 39 | 49 | 2 | 40.40 | 0.709 | 1.758 |
| Ranked search on eight H200 NVLs | 2 | 6 | 50 | 41 | 1 | 0 | 0 | 38.33 | 3.401 | 3.613 |
| Ranked plus conditional continuation | 2 | 8 | 58 | 31 | 1 | 0 | 0 | 38.21 | 7.226 | 18.842 |

We retained every original input and verified each initial solution.
The continuation ran on **all 42** answers above 38. It improved ten
answers, including two that went from 39 to 37. The other 58 inputs
incurred no extra solve time. The mean saving was 0.12 over the ranked
search with a paired 95% bootstrap interval of 0.05–0.20. Against native
normal mode we saved 2.19 on average, with interval 2.00–2.38, 94 wins
and six ties. Resampling used 10,000 draws and NumPy seed 42. The Python
sticker model and independent Rust verifier accepted all 100 final words.
The data were used during development and warrant a fresh test before
making general performance claims.

## Search and measurements

The extension uses the learned wing priorities with all eight workers.
It enumerates the last four turns of a 16-turn centre staging in advance.
The table contains 46,980 suffixes grouped under 9,600 centre and
wing-parity keys. Every suffix ends in a wide quarter turn. Its
penultimate turn has a different axis, since commuting the last turn
to position 15 would otherwise put it in the earlier search family.
The kernel joins the suffixes to the centre frontier after 12 moves.
The wing matching and remaining centre colours are solved together,
with an outer-turn lookup from reductions through turn 28.

We partitioned the first two turns into 567 jobs. Workers visited all
partitions on 41 of the 42 requests and 562 on one. They reported on
average 28.82 million endpoints per continuation after local deduplication.
All 336 worker reports arrived. Fixed-size frontiers, filtering, deadline
checks and hash tables can discard candidates. This is a heuristic search.
A separate [unrestricted 7+7 check](direct444-distance.md#reproduce-the-calculations)
ruled out solutions of length through 14 on each of the 100 inputs.
No word in this batch is certified optimal.

The continuation ran separately on eight H200 NVLs with a 16-second
allowance. It used 9.107 s on average across the 42 requests, with p95
12.695 s and maximum 15.379 s. The combined column sums the two measured
warm request times for each input. Median combined time was 3.593 s and
p95 was 15.104 s. Maxima are rounded up to milliseconds. The times exclude
transport, setup of both processes (36.15 and 36.93 s after imports)
and the independent lower-bound experiment. We have no timing for
the CUDA algorithm on the Mac.

## Reproduction

Use the [ranked search environment](../ml/direct444/README.md#share-the-four-second-budget-across-gpus).
The continuation loads the checked-in first-pass solutions as starting
words. To run it from scratch, produce the first pass with the ranked
solver and apply the same length threshold. Input order is preserved.

```sh
awk -F '\t' 'NR > 1 && $5 > 38 { print $2 "\t" $6 }' bench/direct444-ranked-8.tsv > above38.tsv
```

On the CUDA host, after copying this file alongside the solver and weights,
run the following command.

```sh
python -u -m cuda444.parallel --devices 8 --matching 8 --ranking ranking.npz \
  --geometry geometry.json --model weights.npz --check --inputs above38.tsv \
  --out extra.jsonl --late-seconds 16
```

Match rows by scramble. Each second-pass case number is local to the
filtered file. The result can vary with GPU load and parallel traversal
order. The TSV uses one-based input numbers. The `lower` column records
the independent bound. The `moves` column is the upper bound supplied by
the final word. The `seconds` column sums the two solve times, and
`bound_seconds` records the separate verification search.
