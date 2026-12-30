# What solution lengths can we aim for on a 4×4×4?

For uniformly sampled legal positions the mean optimal length in OBTM
is **at least 34.8942 moves**. At least 89.937% of positions require 35
or more moves. Even a perfect solver would rarely get below 34. The
counting argument provides a population bound. A particular cube might
be solved in 15 turns, or it might require more than 35.

[Uniform sample, upper confidence limit and flexible wide turns](direct444-population.md)

[Integer counts by depth](direct444-distance.tsv) · [Wide-turn cutoffs](direct444-limits.tsv) · [Code](../ml/direct444/distance.py)

| Length | Upper bound on fraction solvable in this many moves or fewer | Illustrative fraction at exactly this length |
|---|---:|---:|
| Up to 32 | 0.02354% | 0.024% combined |
| 33 | 0.48665% | 0.462% |
| 34 | 10.06237% | 9.087% |
| 35 | 100% | 77.942% |
| 36 | 100% | 12.486% |

The ceilings are rounded upwards. A ceiling of 100% gives no information
about how many positions remain beyond that distance. The right-hand
column comes from an independent-occupancy model. The exact distribution
and the optimal lengths of the 100 long scrambles are unknown.

## Counting paths that could be shortest

One outer or two-layer turn by 90°, −90° or 180° costs one move.
Whole-cube rotations are free. Holding the DBL corner fixed leaves
27 generators. The [position count](https://www.jaapsch.net/puzzles/cube4.htm) is

```text
N = (8! × 3^7 / 24) × 24! × 24! / (4!)^6
  = 7,401,196,841,564,901,869,874,093,974,498,574,336,000,000,000.
```

1. For each endpoint choose the shortest word, breaking ties in a
   fixed lexicographic order. The program checks that the 27 generators
   cover all 36 physical turns in all 24 holds and are closed under
   inversion. Turns on parallel layers commute. Consecutive powers of
   one generator merge or cancel.
2. Enumerate words of length through five obeying those pair rules.
   Compare exact permutations of **all 96 labelled stickers**. Remove
   every local word with a shorter or lexicographically earlier equivalent.
   Substituting the alternative preserves the endpoint from any start.
   Thus the chosen word for each endpoint survives. Additional coincidences
   due to centre colours can make this count an overestimate.
3. Count surviving words by remembering the longest suffix that is the
   prefix of any forbidden word. All path counts use arbitrary precision
   integers. Let W(d) be the cumulative count through d. At most W(d)
   positions can be reached that quickly.
4. For a uniform position with optimal distance D, use
   P(D ≤ d) ≤ min(1, W(d)/N). Adding the resulting lower bounds on
   P(D > d) over nonnegative d gives the mean floor. The program uses
   rational arithmetic until writing the table. The first five-turn
   window improves the two-turn floor from 34.88560284 to 34.89426257.

## Why the restrictions matter more than another GPU

The following bounds apply to **all** solutions of each permitted
form, even with unlimited search time. Column one is the latest
allowed wide quarter turn. Column two is the latest wide turn of any
angle. After that only outer turns are allowed. The percentages are
rounded up and the mean floors are rounded down.

| Last allowed wide 90° | Last allowed wide | At most 35 | At most 36 | Mean floor | Illustrative mean |
|---:|---:|---:|---:|---:|---:|
| 15 | 29 | 0.42% | 5.57% | 37.1997 | 37.42 |
| 16 | 29 | 0.55% | 7.26% | 36.9568 | 37.31 |
| 16 | 30 | 0.65% | 8.65% | 36.9065 | 37.23 |
| 17 | 29 | 0.72% | 9.46% | 36.8978 | 37.19 |
| 17 | 30 | 0.85% | 11.27% | 36.8781 | 37.11 |
| 18 | 29 | 0.93% | 12.32% | 36.8668 | 37.07 |
| 20 | 30 | 1.88% | 24.96% | 36.7301 | 36.80 |
| 22 | 32 | 4.53% | 60.27% | 36.3483 | 36.50 |
| 25 | 33 | 11.92% | 100% | 35.8712 | 36.08 |

The restricted calculation puts wide turns first on each axis.
Sorting a parallel pair across a cutoff can only move its wide turn
earlier. Two powers of the same block merge at the earlier position.
If that position only allows a half turn, both powers are half turns
and cancel. Later moves can shift earlier since the allowed move sets
are nested. Within a phase, equivalent replacements use the phase's
own alphabet. At a cutoff we retain the last letter for the boundary
test. A longer rule can extend one letter into the preceding phase
when that letter also belongs to the new alphabet. These rewrites
preserve eligibility. The 16/29 row covers a superset of the paths
tested by the ranked and late searches.

For the 16/29 row, the maximum expected saving below 37 is the sum
of the cumulative ceilings through 36, about 0.078402 moves. Each
solution above 37 costs at least one extra turn. To average **under
37** within this family on uniform inputs therefore requires **over
92.15% at 37 moves or less**. The timed search and its longer
[continuation](direct444-late.md) reached 10 out of 100 on the
random-move benchmark. The population calculation is a guide to which
restrictions to relax, separate from the benchmark.

The newer continuation also tries 17/29 and 16/30. The 17/30 row
contains both families and allows extra words outside their union.
The maximum expected saving below 37 in this larger family is
0.121847 moves, rounded up. This follows by summing the cumulative
ceilings through 36. For a solver with a mean no greater than 37,
the expected excess above 37 can be at most that large. Since every
longer answer costs at least one move, more than **87.81%** of answers
would have to be 37 or shorter. In particular a 36.5 mean is impossible
within these cutoffs on uniform positions. This conclusion leaves
open the unrestricted case and the behaviour of any particular sample.

## A model of typical distances, with a sanity check

Suppose the remaining words landed independently and uniformly on
positions. Poisson occupancy gives the estimate P(D > d) ≈ exp(−W(d)/N).
This gives a 4×4×4 mean near **35.02**. Words share long prefixes,
some positions have many more paths than others, and the five-turn
rules miss longer equivalences. The estimate can be optimistic.
In particular its tiny predicted tail beyond 36 cannot be used to
rule out hard positions. It does not estimate the diameter reliably.

We ran the same method on a 3×3×3 using only outer turns and no
centre orientation. It reproduces the short counts through five moves.
The illustrative model puts about 0.29% at distance 19. The
[Cube20 team's estimated distribution](https://www.cube20.org/)
puts approximately 1.5 quintillion out of 43.25 quintillion there,
about 3.5%. This discrepancy illustrates the risk of taking a model's
individual percentages literally. No extrapolation error bar is known
for the 4×4×4.

## Reproduce the calculations

Use the geometry from [the preparation script](../ml/direct444/README.md#reproduce-the-input-bundle).
All three counting commands run on CPU and need no weights.

```sh
geometry=target/direct444/geometry.json
python ml/direct444/distance.py --geometry "$geometry" > counts.tsv
python ml/direct444/distance.py --geometry "$geometry" --limits > limits.tsv
python ml/direct444/distance.py --geometry "$geometry" --size 3 > comparison.tsv
```

For individual lower bounds, run the following command separately
on a CUDA host in the solver directory. It only needs the geometry
and input scrambles. The count excludes paths through 14 for each
of these inputs. It does not prove that the existing words are shortest.

```sh
python -m cuda444.bound --geometry geometry.json --inputs next.txt --forward 7
```

The check normalizes the anchor, builds the full-cube radius-seven
index and joins against all forward words through seven moves. For
lengths above four it enumerates both halves independently, including
redundant joins. Hash collisions may trigger extra lookups. The
underlying path table resolves them by replay. A truncated hit list
or missing forward chunk aborts a negative result. One positive
control at every join length from 7 to 14 runs first. All 100 queries
tested 3,004,629,580 forward combinations each. The check is separate
from the heuristic solver and its request time.
