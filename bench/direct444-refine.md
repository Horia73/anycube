# Reopening the reduction boundary of 128 hybrid 4×4 solutions

The [checked paths](direct444-refine.tsv) averaged **38.1875 OBTM** on the
same 128 development positions as the [standalone hybrid](direct444-branches.md).
All 22 saved moves came from retaining the best available earlier solution
for each cube. The new CPU search around the reduction boundary added zero
savings. There are two 36-move solutions, fifteen with 37 moves,
sixty-eight with 38 and forty-three with 39. Reaching 37 on these inputs
requires 152 more moves saved.

| Cumulative pool | Total | Mean |
|---|---:|---:|
| Standalone hybrid | 4,910 | 38.359375 |
| Plus earlier flexible control | 4,896 | 38.250000 |
| Nine archived columns | 4,889 | 38.1953125 |
| Including neural trials and their repaired paths | 4,888 | 38.187500 |
| Recompute outer turns | 4,888 | 38.187500 |
| Also reopen the preceding six turns | 4,888 | 38.187500 |

The nine columns are `single`, `shape`, `location`, `control`, `guided`,
`seed`, `reference`, `early` and `native` from the
[branches comparison](direct444-branches.tsv). They supply 409 distinct
words across the 128 positions. The larger pool adds the
[middle pilot](direct444-middle-pilot.tsv) on the first 64 cases and
the [opening](direct444-opening.tsv), [polish](direct444-polish.tsv) and
[synthetic](direct444-synthetic.tsv) trials. This gives 2,714 verified
input solutions. The middle pilot saved the last move on case 34.
All input and returned paths passed both Rust cubie replay and independent
Python sticker replay.

We saved one move on 13 cases, two on three cases, and three on one case.
The other 111 cases tied. Mean savings were 0.171875 with a paired
95% bootstrap interval of 0.09375 to 0.265625 over these cases (10,000
resamples, seed 42). The same cases served to choose the pools.
These are upper bounds for this reused development set. The archived runs
used different budgets and some shared earlier searches. We have no
end-to-end timing for recomputing all of them together.

## Reduction detours

For each source word find its last wide turn at position *w*. The first
check keeps the prefix through *w* and searches only outer turns with the
native optimal 3×3 solver. Among equivalent reduced endpoints we keep a
shortest prefix. Eight calls hit the 524,288-node budget.

The [new experiment](../examples/refine444.rs) also keeps the prefix through
*w*−6 and tries to reach a legal reduction in one through eight turns.
We run it on words with *w* at most 30. All outer turns and wide turns
are allowed up to a change of hold, including late wide quarter turns
that temporarily split opposite centre colours. The 2,011,374 reverse
words of lengths one through five end in a wide turn. Each forward
path of one through three turns joins a five-turn reverse word. A fixed
order removes commuting duplicates. The index stores the partition of
the centres by colour and the partition of the wings into matching pairs
as a fingerprint. All chain members are retained. The cubie model checks
every candidate for uniform centres, paired wings, even flip and consistent
corner and edge permutation signs.

Across all 128 inputs, 8,818,842 joins led to 2,453,002 reduced endpoints
after verification and deduplication per input. The counts include
previously known endpoints. For each endpoint, the shortest prefix and
current best complete length determine the maximum useful outer distance.
The native exact outer search ruled out a shorter answer for **2,452,212**
of these endpoints. Another 790 hit the 8,192-node budget. The node
allowances are checked in batches. Neither this result nor the eight
earlier budget stops gives a global proof. The two CPU checks together took
72.092 seconds wall time on a Mac with three Rayon workers and cached
tables. The per-row times include concurrent work and overlap.

## Opening check

All 212 distinct paths tied for the shortest archived length on their own
inputs went through a [separate local check](../examples/window444.rs).
The [previous local study](direct444-quarter.md) checked windows of 11
moves on a different set. Here we attempted to replace 12 by at most 11
moves, at the beginning and centred on the last wide quarter turn and
last wide turn. Each boundary window includes six moves before the cut
and six after it. We keep the original suffix up to a change of hold.

The shortened path consists of up to six moves followed by up to five.
The index of 109,942,624 canonical first halves now stores a move code,
a fingerprint tag and a chain link per entry. Full wing permutations are
needed only up through depth five. Each window tests all 5,303,422 second
halves, including the empty word. Every index chain is searched without
a probe limit. The final replay rejects both fingerprint collisions and
matches of the wings that leave incorrect centres or corners. A positive
control with a known shorter path passed on the full six-move index.

The first 212 windows took 49.88 seconds with 1.99 GB peak resident memory.
The 424 boundary windows took another 109.25 seconds. None of the 636
checked windows yielded a shorter solution in 3,372,976,392 probes.
These checks leave open alternatives that change several distant moves
together or that use different prefixes from the outset.

## Reproduce

Use the repository's Rust tables and a Python environment with NumPy and
PyTorch. These commands do no training. The input assembly and audit read
the five checked-in data files and keep their original one-based case IDs.

```sh
mkdir -p target/refine
cargo build --release --locked --no-default-features \
  --example direct444 --example refine444 --example window444
target/release/examples/direct444 > target/refine/geometry.json
python ml/direct444/refine_report.py --geometry target/refine/geometry.json \
  --out target/refine/inputs.tsv
RAYON_NUM_THREADS=3 target/release/examples/refine444 \
  target/refine/inputs.tsv 6 2 > target/refine/checked.tsv
python ml/direct444/refine_report.py --geometry target/refine/geometry.json \
  --audit target/refine/checked.tsv
python ml/direct444/refine_report.py --geometry target/refine/geometry.json \
  --openings target/refine/openings.tsv
RAYON_NUM_THREADS=3 target/release/examples/window444 12 1 \
  < target/refine/openings.tsv > target/refine/replaced.tsv
cmp target/refine/openings.tsv target/refine/replaced.tsv
RAYON_NUM_THREADS=3 target/release/examples/window444 12 boundaries \
  < target/refine/openings.tsv > target/refine/boundaries.tsv
cmp target/refine/openings.tsv target/refine/boundaries.tsv
```
