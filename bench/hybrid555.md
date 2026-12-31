# Selecting reduced 5×5×5 positions with a 4×4×4 finish model

[First comparison](hybrid555.tsv) · [Wider early search](hybrid555-wide.tsv) ·
[Combined solutions](hybrid555-combined.tsv)

On 64 scrambles, normal mode averaged **66.953 OBTM**. Selecting
128 extra positions with a frozen network and an exact intermediate distance
brought this to **66.813**. Giving the same 128 attempts to the shortest
reductions brought it to **66.875**. The second difference is only 0.063
moves. It favoured the joint score on four cubes and the simpler control on
one. Its paired 95% bootstrap interval for moves saved was −0.016 to +0.156.

The larger effect came from the earlier phases. With more centre and wing
search, trying only 64 endpoints gave **66.359** for both the frozen and
joint scores, saving 38 turns on 27 cubes and tying on 37. The same wider
pool gave **66.375** for simple prefix order. The model saved a single
additional turn across all 64 cubes. Improving which reductions survive
looks more useful than scaling this particular finish network.

Keeping the shorter joint answer from the two runs for each cube yielded
**66.281** with 30 wins and 34 ties against normal. The corresponding
prefix control gave 66.328. This exploratory combination pays for both
searches. Neither experiment measures an advantage over built-in full mode.

## What the model sees

The input has 250 random moves per cube, with seed 12935147. The 5×5×5
solver stages both kinds of centres and reduces the wings against the middle
edges. We keep all returned reductions in length order, taking the first
occurrence of each reduced 3×3×3 state per scramble. The Rust worker checks
that each state is reduced before projecting out the middle rows and columns.
The remaining 96 stickers give the exact input representation expected by the
4×4×4 finish model. The six search variants include the inverse and three axes.

Let `g` count the moves already spent. On each reduced position the existing
first-phase table supplies `d`, the **exact** minimum number of outer turns
to reach a domino subgroup over all three axes. This exact label applies to
that subgoal only. A second score `v` averages the frozen finish network's
value in frames 0, 7, 13 and 19. The model has 6,379,036 parameters.
All inference ran on the CPU. There was no training or rental.

The five policies rank by `g`, `g+d`, `g+v`, `g+v+0.25d` and `g+shuffled(v)`.
The shuffle uses seed 81357 plus the 1-based case number. Stable ties keep
the source order. The results from normal mode and all later search outcomes
are excluded from ranking. Each policy selects exactly K positions. Overlaps
are evaluated once and charged to each policy's K.

## Two comparisons

The first pool uses normal settings with `e_keep=700`. The second shifts
effort earlier, using full settings for centre staging and phases C and P,
then `e_keep=256`. Both use a separate finish policy from the built-in
modes. E is a search target. The solver can return more or fewer distinct
endpoints after tied searches and deduplication.

**Quick** solves each selected endpoint independently with first-phase depth
10, continuing until a solution is found if necessary. It uses no incumbent.
**Extra** starts with the verified normal solution and tries to beat it with
a first-phase cap of 12. Misses retain the normal solution. This keeps the
final length from increasing by construction. The comparison with `g`
estimates how much the scores contribute at the same candidate budget.

| Reduction search | Finish | K | Prefix | Domino | Frozen | Joint | Shuffled |
|---|---|---:|---:|---:|---:|---:|---:|
| Normal early | quick | 8 | 68.2656 | 68.1406 | 68.7656 | 68.7188 | 69.3438 |
| Normal early | quick | 32 | 68.0000 | 67.8281 | 67.9531 | 67.9375 | 68.3750 |
| Normal early | quick | 128 | 67.7656 | 67.6406 | 67.5781 | 67.5938 | 67.8438 |
| Normal early | extra | 8 | 66.9531 | 66.9062 | 66.8906 | 66.8906 | 66.9531 |
| Normal early | extra | 32 | 66.9375 | 66.9062 | 66.8750 | 66.8750 | 66.9531 |
| Normal early | extra | 128 | 66.8750 | 66.8750 | 66.8281 | 66.8125 | 66.9375 |
| Wider early | quick | 8 | 67.9375 | 67.9062 | 68.0781 | 68.1094 | 68.7344 |
| Wider early | quick | 32 | 67.5156 | 67.5000 | 67.5156 | 67.4844 | 67.8281 |
| Wider early | quick | 64 | 67.3906 | 67.3594 | 67.3281 | 67.3125 | 67.5469 |
| Wider early | extra | 8 | 66.5938 | 66.5938 | 66.6562 | 66.6562 | 66.7500 |
| Wider early | extra | 32 | 66.4219 | 66.4531 | 66.4062 | 66.4062 | 66.5625 |
| Wider early | extra | 64 | 66.3750 | 66.3750 | 66.3594 | 66.3594 | 66.4375 |

The table gives mean OBTM. Both pools use the same 64 cubes. The wider
experiment followed the first result and is exploratory. We replayed every
returned word on 150 stickers. Independent CLI verification of the baseline
and all 30 policy/budget/finish combinations passed 1,984 of 1,984 per pool.
This counts repeated words whenever policies agree. The TSVs include the
scrambles, all lengths and the normal, prefix and joint words for the largest
extra budget. These are upper bounds. The global optimum is unknown.

Across the two pools we labelled 47,569 and 17,901 positions, respectively,
with 58,756 different 96-sticker projections in their union. Of these
35,482 have an exact domino distance of nine. Any training follow-up should
use new evaluation cubes and separate the examples by scramble before
training. Endpoint-level splits could let related prefixes leak across sets.

On an M1 Pro with three Rayon threads and two inference threads, normal
averaged 933 ms. The two generators averaged 2,239 and 2,238 ms per cube
including distance lookups, and ranking averaged 83 and 33 ms. The sets
of endpoints selected across all five policies contained 18,362 and 8,743
jobs. Solving each union took 29 and 12 ms per cube for the quick search,
then 1,493 and 587 ms per cube for the extra search. These are separate
stage timings, excluding process startup, parsing and verification. They
include work shared by all five policies and concurrent machine load.
No end-to-end single-policy latency was measured.

The early choice of how many endpoints to try matters. With just eight
quick finishes, the first pool favoured the exact domino score at 68.141,
while the frozen model gave 68.766. At 128 quick finishes the frozen model
saved 0.188 moves over prefix order, with a paired interval of +0.031 to
+0.375. Paired intervals use 10,000 resamples of the 64 scrambles and seed
42. They are descriptive and unadjusted for the comparisons in this pilot.

## Reproduce

Use the repository's Rust toolchain, the native solver tables, NumPy and
PyTorch. The frozen finish checkpoint and geometry are run artifacts
outside Git, in `ml/direct444/runs/finish`. Their SHA-256 digests are
`b5f70473964078de64b9ccc492c9f2aa3c7b8d2d106340796a480c8638295a00` and
`94194f791e78641320e54fd332645c89034fc970ae406e9f1a8db654a4c5ed92`.
The linked solution words can be verified without either artifact.

```sh
export RAYON_NUM_THREADS=3 PYTHONPATH=ml/direct444 OMP_NUM_THREADS=2
cargo build --release --locked --no-default-features --bin anycube --example hybrid555
a=target/release/anycube
h=target/release/examples/hybrid555
f=target/five
m=ml/direct444/runs/finish
mkdir -p "$f"
"$a" scrambles --size 5 --count 64 --length 250 --seed 12935147 > "$f/blind.txt"
"$a" bench5 "$f/blind.txt" --mode normal --out "$f/base.tsv"
run_five_comparison() {
  s="$1"
  "$h" "$2" "$3" < "$f/blind.txt" > "$f/candidates$s.tsv"
  python ml/direct444/hybrid555.py --weights "$m/weights.npz" --geometry "$m/geometry.json" \
    --pool "$f/candidates$s.tsv" --baseline "$f/base.tsv" --keep "$4" \
    --order "$f/order$s.jsonl" --jobs "$f/jobs$s.tsv"
  "$h" quick 10 < "$f/jobs$s.tsv" > "$f/quick$s.tsv"
  "$h" finish 12 < "$f/jobs$s.tsv" > "$f/hits$s.tsv"
  python ml/direct444/hybrid555_report.py --order "$f/order$s.jsonl" \
    --hits "$f/hits$s.tsv" --quick "$f/quick$s.tsv" --budgets 8 32 "$4" \
    --verify "$f/verify$s.tsv" --out "$f/report$s.tsv"
  "$a" verify --size 5 "$f/verify$s.tsv"
}
run_five_comparison '' generate 700 128
run_five_comparison -wide wide 256 64
```

To replay the checked-in full words without the model, use a built CLI.

```sh
target/release/anycube verify --size 5 bench/hybrid555-combined.tsv
for report in bench/hybrid555.tsv bench/hybrid555-wide.tsv
do
  awk -F '\t' 'NR>1 {for(i=NF-2;i<=NF;i++) print $(NF-3) "\t" $i}' "$report" > target/replay555.tsv
  target/release/anycube verify --size 5 target/replay555.tsv
done
```
