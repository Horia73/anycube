# Direct 4×4×4 search on one H200

December 28, 2026. The larger network with a beam of 16,384 solved all
100 long scrambles in **59.83 moves on average**. Normal Anycube solved
the same positions in **40.49**. In 59 of the 100 direct solutions even
the final turn was wide. A mandatory 3×3×3 phase can be eliminated, but
this first direct solver did not improve any of the long solutions.
The optimum on these positions is unknown.

[Training and search instructions](../ml/direct444/README.md) ·
[Scrambles, solutions and misses](direct444.tsv)

The [follow-up on a spot GPU](direct444-spot.md) doubles the training
data and tests a faster search on 100 additional positions.

## Long scrambles

These are the first 100 rows of [scrambles-1000.txt](scrambles-1000.txt),
each 100 moves long. All lengths are OBTM. The network receives the sticker
state. It has no access to the scramble, reference path or phase information
during search. We replayed every reported solution in Rust. Each row uses
one hold, 12 proposals per parent once the beam fills, a policy weight of
0.25 and an exact lookup through five moves. No normal solver fallback was
used in a direct search.

| Method | Beam | Limit | Solved | Mean on solves | Range | Normal mean on those cases |
|---|---:|---:|---:|---:|---:|---:|
| Normal Anycube at `31a9fe0` | — | — | 100/100 | 40.49 | 39–42 | 40.49 |
| 5.2M parameters | 4,096 | 64 | 17/100 | 60.53 | 47–64 | 40.24 |
| 9.0M parameters | 4,096 | 64 | 34/100 | 60.00 | 51–64 | 40.59 |
| Average both predictions | 4,096 | 64 | 38/100 | 59.29 | 49–64 | 40.53 |
| 9.0M parameters | 16,384 | 96 | 100/100 | 59.83 | 47–80 | 40.49 |

The wide run reached 80 of 100 by move 64. Extending the limit accounted
for the remaining 20. The shortest direct answer across the four runs for
each case averaged 58.54. Choosing between all four and normal mode would
still select normal every time. The baseline in the GPU logs is an older
40.64-move run from `default-results.tsv`. The table uses a fresh paired
normal run. Means over different subsets can be misleading.

On the first 20 positions, increasing the beam again from 16,384 to 65,536
at the same limit of 96 cut the mean from 59.90 to 55.05. It shortened 15
solutions, solved all 20 in 46–62 moves and used about 2.57 seconds per
case on the H200, excluding startup and table building. Normal averaged
40.45 on these 20. Some jobs shared the GPU, so the times are descriptive.
This subset is exploratory.

## Known short paths

We generated 100 positions per length with a separate random stream. Each
scramble is a known upper bound on the shortest solution. The two columns
per model count successes at a limit of 64 and successes at or below that
upper bound. All use a beam of 4,096.

| Walk | 5.2M solved | 5.2M within bound | 9.0M solved | 9.0M within bound |
|---:|---:|---:|---:|---:|
| 12 | 100 | 100 | 100 | 100 |
| 16 | 99 | 90 | 99 | 95 |
| 20 | 68 | 26 | 79 | 36 |
| 24 | 40 | 3 | 58 | 5 |

Trying eight holds per position with the 9.0M model and a hard limit of 20
solved 52 of the 100 length-20 walks within the bound. Each new hold
searched for a shorter word than any hit so far.

The Rust run with `--time 800` on these 100 positions solved them all
in 38.55 moves on average, with three at or below 20. Picking the shorter
of that answer and the eight-hold solution for each case improved 50,
tied on two, and used the Rust result alone on the 48 misses. The mean
fell to **29.42**, with 53 at or below 20. Including the longer direct
run with one hold as a third option lowered the mean to 28.94.
These are per-position combinations of separately verified solutions.
The combined methods use extra compute.

The 800 ms target was soft. Actual time in the Rust run averaged 1.234 s
per cube with a median of 0.847 s and maximum of 17.117 s. It ran with
two Rayon threads while another CPU search was active. A timed run can
change with hardware and load.

We also started a full normal run on the 20-turn set. It was stopped
after 20 minutes, before the CLI emitted per-case results.
We exclude it from the table. The 100 long positions above have a
complete normal comparison.

### Three certified positions

In the 12-turn set, both networks shortened cases 10 and 12 (zero-based)
to ten moves. Exhaustive checks excluded any solution through nine turns
for each. The 98 other solutions matched the length of the walk. We have
no optimality certificate for them.

For `R Fw D R2 Bw' U R Fw2 D F U2`, normal mode used 31 moves. Given
only the 96 stickers, the smaller network found
`U2 F' D' Bw2 L' D' Bw L2 U' Fw' L'`. A separate [exhaustive check](../ml/direct444/certify.py)
excluded every solution through ten turns. **Eleven is optimal on this
example.** We chose it after seeing the normal result. It
demonstrates a specific failure mode and is excluded from all means.

## Reproduction and audit

Both networks used four residual blocks and were trained from scratch on
the H200 for 65,536 batches of 16,384 fresh walk examples, with seed 444
and widths 768 and 1,024. The training scripts sampled walks through length
40 and learned both the walk length and an inverse move. Each run saw
1,073,741,824 examples, with repeats possible. Neither used replay.
The larger model predicted 39.12% of the labelled inverse moves on the
validation sample, up from 37.38%. These labels get less informative when
several routes reach a position. A useful next test is to fit on shorter,
verified paths found by search and keep a fresh evaluation set.

Run the commands in [the guide](../ml/direct444/README.md) first. On the
GPU, from the extracted directory with both sets of weights, the extra
measurements used the following arguments.

```sh
python search.py --geometry geometry.json --model run1/weights.npz \
  --ensemble run2/weights.npz --inputs long.txt --out combo/long \
  --width 4096 --branch 12 --budget 64 --limit 100
python search.py --geometry geometry.json --model run2/weights.npz \
  --inputs long.txt --out broad/long --width 16384 --branch 12 --budget 96 --limit 100
python search.py --geometry geometry.json --model run2/weights.npz \
  --inputs long.txt --out deep/long --width 65536 --branch 12 --budget 96 --limit 20
python search.py --geometry geometry.json --model run2/weights.npz \
  --inputs walk20.txt --out holds8/walk20 --width 4096 --branch 12 --budget 20 \
  --limit 100 --holds 8
```

In the TSV, `case` is zero-based within each set. `normal` is the current
Rust comparison, `main1` and `main2` are the small and large networks using
the same narrow beam, and the next four columns correspond to the extra
commands above. The final column `timed20` records the time-limited Rust
run. A dash means a miss. A dot means a run was omitted.

The 14 neural runs cover 1,320 attempts on 500 positions, with 904 returned
solutions and 416 misses. The replay below includes all 1,106 solutions,
including the Rust comparisons and the two answers to the 11-turn example.
Run these commands from the repository root.

```sh
d=target/direct444
RAYON_NUM_THREADS=3 target/release/anycube bench bench/scrambles-1000.txt --limit 100 --out "$d/current.tsv"
RAYON_NUM_THREADS=2 nice -n 8 target/release/anycube bench "$d/walk20.txt" --limit 100 --time 800 --out "$d/timed20.tsv"
awk -F '\t' 'NR > 1 {for (i=4; i<=NF; i++) if ($i!="." && $i!="-") print $3 "\t" $i}' \
  bench/direct444.tsv > "$d/all-solutions.tsv"
target/release/anycube verify --size 4 "$d/all-solutions.tsv"
```

To check the two length-10 certificates with the same code used for
the [worked example](../ml/direct444/README.md#certify-a-short-solution),
run the following from the repository root.

```sh
awk -F '\t' '$1=="walk12" && ($2==10 || $2==12) {print $3 "\t" $6}' bench/direct444.tsv |
while IFS="$(printf '\t')" read -r scramble solution; do
  python ml/direct444/certify.py --geometry target/direct444/geometry.json \
    --scramble "$scramble" --solution "$solution"
done
```
