# Transferring the finish model to native 6×6×6 and 7×7×7 searches

[6×6×6 words and lengths](transfer67-6.tsv) · [7×7×7 words and lengths](transfer67-7.tsv)

Trying more continuations shortened two of the sixteen 6×6×6 solutions
and four of the sixteen 7×7×7 solutions. **Ranking by prefix length alone
found the best available result on every case** at the largest budget.
We checked this by [trying every endpoint](transfer67-all.tsv) at the same
finish depth. A better ranking cannot save more moves on this particular
sample with the same candidate pools and finish effort. Earlier decisions
or different endings are the next place to look.

| Size | Normal | Prefix | Frozen | Joint | Every endpoint |
|---|---:|---:|---:|---:|---:|
| 6×6×6 | 109.8125 | 109.5625 | 109.6250 | 109.6250 | 109.5625 |
| 7×7×7 | 150.1875 | 149.8750 | 149.8750 | 149.8750 | 149.8750 |

At a smaller budget the rankings did matter. For 7×7×7 the joint score
reached the same 149.875 mean with 32 attempts, where prefix length gave
150.000. For 6×6×6 at 64 attempts the joint score missed one improvement
found by prefix order. These comparisons concern a fixed search procedure.
The true optimum remains unknown.

## Matched comparison

Each size uses 16 new 300-turn random-move scrambles. The two native
solvers first return their ordinary `normal` solution. We keep that word
for the fallback and freeze the part through stage three as the starting
point for alternative continuations. For 6×6×6 this includes staging, inner
preparation and inner reduction. For 7×7×7 it includes staging, matching
and inner edges. The starting prefix therefore benefits from the original
solver's search. This experiment measures the incremental benefit of
reopening the surviving path, including any extra work.

The adapter checks that **every** sticker agrees with its proposed 5×5×5
block. The five surviving rows and columns are 0, 1, floor((N−1)/2), N−2
and N−1. The six middle colours determine a relabelling for even cubes.
Every 5×5×5 turn acts on one or two outer layers and leaves the collapsed
blocks intact. From this point we run a fresh 5×5×5 search at normal width
with `e_keep=512`. Prefix lengths include the frozen stages. At a reduced
endpoint, the resulting 96-sticker projection, exact domino distance and
frozen 4×4×4 network are handled as in the
[5×5×5 comparison](hybrid555.md). Weights and geometry have the same
digests. There was no training or GPU rental.

All policies use the same number K of endpoints from each pool. **Prefix**
selects by moves already spent, **Domino** adds the exact distance to a
domino subgroup over the three axes, **Frozen** adds the predicted finish
length, and **Joint** adds both the prediction and 0.25 times that exact
distance. **Shuffled** randomly permutes the predictions before adding
them to the prefix. All rankings are fixed before evaluating the tails.
The exact distances apply only to the domino subgoal.

The quick search uses first-phase depth 10 and returns an independent
solution for every endpoint. The extra search tries to beat normal at
first-phase depth 12. It keeps normal whenever no shorter solution appears.
The same quick or bounded finish is reused when two policies choose the
same endpoint. All move counts are OBTM.

| Size | Finish | K | Prefix | Domino | Frozen | Joint | Shuffled |
|---|---|---:|---:|---:|---:|---:|---:|
| 6×6 | quick | 8 | 111.1875 | 111.2500 | 111.0625 | 111.1875 | 111.8750 |
| 6×6 | quick | 32 | 110.7500 | 110.8750 | 110.8125 | 110.6875 | 111.3125 |
| 6×6 | quick | 64 | 110.5625 | 110.5625 | 110.6875 | 110.6875 | 110.8750 |
| 6×6 | extra | 8 | 109.7500 | 109.6875 | 109.6250 | 109.6250 | 109.8125 |
| 6×6 | extra | 32 | 109.6250 | 109.6875 | 109.6250 | 109.6250 | 109.6875 |
| 6×6 | extra | 64 | 109.5625 | 109.5625 | 109.6250 | 109.6250 | 109.6875 |
| 7×7 | quick | 8 | 151.7500 | 151.7500 | 151.7500 | 151.6875 | 152.6250 |
| 7×7 | quick | 32 | 151.4375 | 151.1875 | 151.1250 | 151.1250 | 151.5625 |
| 7×7 | quick | 60 | 151.1250 | 151.0625 | 151.0000 | 151.0000 | 151.3125 |
| 7×7 | extra | 8 | 150.0000 | 150.0625 | 150.0000 | 150.0000 | 150.1250 |
| 7×7 | extra | 32 | 150.0000 | 149.9375 | 149.8750 | 149.8750 | 149.9375 |
| 7×7 | extra | 60 | 149.8750 | 149.8750 | 149.8750 | 149.8750 | 149.8750 |

We requested up to 64 distinct endpoints per policy and used a common K
within each size. The smallest pool had 83 on 6×6×6 and 60 on 7×7×7, so the
largest budgets were 64 and 60. Across all cases there were 2,385 and
2,030 endpoints, respectively. All 4,415 projections were distinct. The
fixed prefixes averaged 58.375 and 99.6875 moves. Even allowing every
endpoint, the quick search gave 110.5625 and 150.9375. Both are longer
than the corresponding normal mean.

Every reported word was checked on all 216 or 294 stickers. The independent
CLI replayed 496 of 496 results per size, counting repeated policy choices,
and 4,461 of 4,461 additional rows for the all-endpoint audit. The latter
includes 4,415 quick results, 14 successful bounded continuations and the
32 best available words. Results for all repeated endpoints agreed exactly.

### Measured time

| Size | Normal | Reopen outer search | Rank | Quick | Extra |
|---|---:|---:|---:|---:|---:|
| 6×6×6 | 9,215.1 | 632.3 | 26.6 | 12.0 | 476.1 |
| 7×7×7 | 8,933.6 | 530.9 | 23.7 | 9.9 | 469.0 |

Times are means in milliseconds per cube on a shared M1 Pro with three
Rayon threads and two PyTorch inference threads. Each finish time covers
the union of decisions across all five policies, excluding input parsing
and full replay. Search and machine load varied between cubes. The numbers
do not establish a single-policy latency. There are only 16 cubes per size
and the fallback prevents a regression by construction.

## Reproduce

The [5×5×5 transfer notes](hybrid555.md) list dependencies and checkpoint
hashes. The baseline uses each solver's built-in default search settings.
The alternate paths are experimental and leave those defaults unchanged.

```sh
export RAYON_NUM_THREADS=3 PYTHONPATH=ml/direct444 OMP_NUM_THREADS=2
cargo build --release --no-default-features --locked --bin anycube --example transfer67
a=target/release/anycube
h=target/release/examples/transfer67
f=target/native67
m=ml/direct444/runs/finish
mkdir -p "$f"
for n in 6 7
do
  "$a" scrambles --size "$n" --count 16 --length 300 --seed "1293514$n" > "$f/blind-$n.txt"
  "$a" "bench$n" "$f/blind-$n.txt" --mode normal --out "$f/base-$n.tsv"
  python ml/direct444/transfer67.py --size "$n" --scrambles "$f/blind-$n.txt" \
    --baseline "$f/base-$n.tsv" --out "$f/input-$n.tsv"
  "$h" generate "$n" 512 < "$f/input-$n.tsv" > "$f/candidates-$n.tsv"
  k=64
  if test "$n" = 7; then k=60; fi
  python ml/direct444/hybrid555.py --weights "$m/weights.npz" --geometry "$m/geometry.json" \
    --pool "$f/candidates-$n.tsv" --baseline "$f/base-$n.tsv" --keep "$k" \
    --order "$f/order-$n.jsonl" --jobs "$f/jobs-$n.tsv"
  "$h" quick "$n" 10 < "$f/jobs-$n.tsv" > "$f/quick-$n.tsv"
  "$h" finish "$n" 12 < "$f/jobs-$n.tsv" > "$f/hits-$n.tsv"
  python ml/direct444/hybrid555_report.py --order "$f/order-$n.jsonl" \
    --hits "$f/hits-$n.tsv" --quick "$f/quick-$n.tsv" --budgets 8 32 "$k" \
    --verify "$f/verify-$n.tsv" --out "$f/report-$n.tsv"
  "$a" verify --size "$n" "$f/verify-$n.tsv"
  awk -F '\t' 'BEGIN {OFS="\t"} NR==FNR {base[$1+1]=$5; next}
    NF==4 {print $1,$2,$4,base[$1]; next} {print $1,$3}' \
    "$f/base-$n.tsv" "$f/candidates-$n.tsv" > "$f/all-jobs-$n.tsv"
  "$h" quick "$n" 10 < "$f/all-jobs-$n.tsv" > "$f/all-quick-$n.tsv"
  "$h" finish "$n" 12 < "$f/all-jobs-$n.tsv" > "$f/all-hits-$n.tsv"
done
```

To verify the checked-in normal, prefix and joint solutions without a model,
run the following from the repository root with the CLI built.

```sh
for n in 6 7
do
  awk -F '\t' 'NR>1 {for(i=NF-2;i<=NF;i++) print $(NF-3) "\t" $i}' \
    "bench/transfer67-$n.tsv" > target/replay67.tsv
  target/release/anycube verify --size "$n" target/replay67.tsv
done
```
