# Can a better finish shorten 8×8 and 9×9 solutions?

The 8×8 mean fell from **222.2 to 221.7** OBTM. The 9×9 mean fell
from **288.3 to 288.0**. At 64 attempts, ranking by the exact distance
to a domino subgroup plus the path length reached the best result
available from these candidate sets and the bounded finish on every case.
Adding the 4×4 network gave the same result. Improving that ranking alone
has little room here. An earlier search over wing or centre choices could
change which endpoints become available.

[8×8 paths](transfer888.tsv) · [8×8 costs](transfer888-costs.tsv) ·
[9×9 paths](transfer999.tsv) · [9×9 costs](transfer999-costs.tsv)

## Matched pilot

We ran the native generic solver afresh on the first ten rows each of
[scrambles888-20.txt](scrambles888-20.txt) and
[scrambles999-20.txt](scrambles999-20.txt), with 320 and 360 turns per
scramble. We retained its entire path through the last turn moving three
or more layers. That fixed 170.7 and 236.7 moves respectively, leaving
only 51.5 and 51.6 native moves available for replacement on average.
These are small, reused samples.

The [Rust adapter](../examples/transfer67.rs) checks every sticker before
collapsing the inner layers to a single middle layer. It renames colours
using the six middle blocks, preserving the original face directions.
From this 5×5 it runs normal reductions with `e_keep=512`. A first
8×8 pilot at 192 yielded only 45 distinct positions on case 1. At 512,
every case had at least 86. For each distinct reduced position, the
adapter exports the full prefix, the 96-sticker projection and d, the
exact minimum number of outer turns to reach a domino subgroup on any
axis. This distance is exact for that intermediate goal only.

The frozen 4×4 value v averages four holds. Each policy selects exactly
K endpoints using stable order by prefix cost g, g+d, g+v, g+v+0.25d,
or g plus shuffled v. The quick search uses first-phase depth 10 and
returns a complete solution independently. The bounded search tries to
beat the native answer with depth 12, retaining it on a miss. All policies
receive the same number of finish attempts. These depths refer to the
first phase of the 3×3 solver. All estimates use CPU inference only.

| Size | Finish | K | Prefix | Domino | Frozen | Joint | Shuffled |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 | Quick | 8 | 223.3 | 223.4 | 223.6 | 223.4 | 223.8 |
| 8 | Quick | 32 | 223.3 | 223.3 | 223.2 | 223.3 | 223.3 |
| 8 | Quick | 64 | 223.1 | 223.1 | 223.2 | 223.2 | 223.1 |
| 8 | Bounded | 8, 32, 64 | 221.7 | 221.7 | 221.7 | 221.7 | 221.7 |
| 9 | Quick | 8 | 289.3 | 289.2 | 289.2 | 288.9 | 289.4 |
| 9 | Quick | 32 | 288.9 | 288.8 | 288.8 | 288.8 | 288.9 |
| 9 | Quick | 64 | 288.9 | 288.8 | 288.8 | 288.8 | 288.8 |
| 9 | Bounded | 8 | 288.1 | 288.1 | 288.1 | 288.1 | 288.1 |
| 9 | Bounded | 32 | 288.1 | 288.0 | 288.1 | 288.0 | 288.1 |
| 9 | Bounded | 64 | 288.1 | 288.0 | 288.0 | 288.0 | 288.1 |

The bounded joint score improved 3/10 native 8×8 solutions and 2/10
native 9×9 solutions. Its advantage over prefix order was zero and
0.1 moves respectively. The 9×9 difference comes from one case. The
paired 95% bootstrap interval for that difference spans 0 to 0.3 moves
over 10,000 resamples with seed 42. We have no evidence here of a gain
over the non-neural domino score.

We also evaluated every endpoint separately after selection. On 1,355
8×8 endpoints and 1,246 9×9 endpoints, the best quick means were 223.0
and 288.8. The bounded means were 221.7 and 288.0. These are empirical
best results for a fixed pool and finish effort. Full-cube optimality
remains unknown. A separate CLI replay verified 620/620 selected-policy
words, including repeated winners. All 2,635 words from the full
endpoint pass also verified, counting the 20 native solutions, 2,601
quick answers and 14 strict improvements. The two checks overlap.

## Replay without model files

In the costs TSV, `case` is one-based, `id` zero-based in pool order,
`cut` is the fixed length and `g` the entire length before the outer
finish. `quick` and `extra` are full solution lengths, with native fallback
in `extra`. A dash in `extra_tail` means a miss. The common opening comes
from `normal_word` in the matching paths file. Group by original case
before splitting any training and test samples.

```sh
cargo build --release --no-default-features --locked --bin anycube --example transfer67
for n in 8 9
do
  b="bench/transfer$n$n$n"
  python ml/direct444/transfer_large.py replay "$b.tsv" "$b-costs.tsv" > target/replay-$n.tsv
  target/release/anycube verify --size "$n" target/replay-$n.tsv
done
```

## Reproduce the search

Use the native cached tables, NumPy, PyTorch and the same frozen finish
checkpoint and geometry as the [5×5 transfer](../ml/direct444/hybrid555.py).
The local checkpoint SHA-256 starts with `b5f70473964078de`. The cached
native binary used for the pilot starts with `e670b33dc0bc6c3e`.
Native generation used two Rayon threads. Candidate generation used
one, and finishes used one on size 8 and two on size 9. The original
processes overlapped under machine load, so timing columns describe
individual stages only.

```sh
a=target/release/anycube
h=target/release/examples/transfer67
m=ml/direct444
f=target/native89
mkdir -p "$f"
for n in 8 9
do
  head -n 10 "bench/scrambles$n$n$n-20.txt" > "$f/scrambles-$n.txt"
  b="$f/base-$n.tsv"
  c="$f/candidates-$n.tsv"
  RAYON_NUM_THREADS=2 "$a" benchn "$f/scrambles-$n.txt" --size "$n" --out "$b"
  python "$m/transfer_large.py" inputs "$b" "$f/scrambles-$n.txt" > "$f/inputs-$n.tsv"
  RAYON_NUM_THREADS=1 "$h" generate "$n" 512 < "$f/inputs-$n.tsv" > "$c"
  python "$m/hybrid555.py" --weights "$m/runs/finish/weights.npz" \
    --geometry "$m/runs/finish/geometry.json" --pool "$c" --baseline "$b" \
    --keep 64 --order "$f/order-$n.jsonl" --jobs "$f/jobs-$n.tsv"
  python "$m/transfer_large.py" jobs "$b" "$c" > "$f/all-jobs-$n.tsv"
  export RAYON_NUM_THREADS=$((n - 7))
  for p in "" "all-"
  do
    "$h" quick "$n" 10 < "$f/${p}jobs-$n.tsv" > "$f/${p}quick-$n.tsv"
    "$h" finish "$n" 12 < "$f/${p}jobs-$n.tsv" > "$f/${p}hits-$n.tsv"
  done
  python "$m/hybrid555_report.py" --order "$f/order-$n.jsonl" --quick "$f/quick-$n.tsv" \
    --hits "$f/hits-$n.tsv" --budgets 8 32 64 --verify "$f/verify-$n.tsv" --out "$f/report-$n.tsv"
  python "$m/transfer_large.py" costs "$b" "$c" --quick "$f/all-quick-$n.tsv" \
    --hits "$f/all-hits-$n.tsv" --verify "$f/all-verify-$n.tsv" > "$f/costs-$n.tsv"
  "$a" verify --size "$n" "$f/verify-$n.tsv"
  "$a" verify --size "$n" "$f/all-verify-$n.tsv"
done
```
