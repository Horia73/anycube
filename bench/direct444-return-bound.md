# How far can one return during pairing take the 4×4×4 search?

With a cutoff of **15** for unrestricted wide quarter turns, pairing by
**28** and one optional return of at most nine turns, the population mean
is at least **37.3128 OBTM**. At most **63.55%** of uniform positions
can be solved within 37 turns in this family. The statement even allows
perfect filtering, unlimited time and unlimited memory.

This rules out a population mean of 37 for the family used by the
[paired branch experiment](../ml/direct444/cuda444/branches.py).
The estimate applies to a solver covering the full population. A finite
sample can have a lower mean. Running other algorithms as a fallback
can also change the family. The [unrestricted floor](direct444-distance.md)
remains 34.8942.

[Counts](direct444-return-bound.tsv) ·
[Counting program](../ml/direct444/return_bound.py) ·
[Return table](direct444-reopen.md)

| Last free quarter turn | Last wide turn | Without return | With one return | Upper bound on fraction ≤37 with return |
|---:|---:|---:|---:|---:|
| 15 | 27 | 37.4370 | 37.4243 | 53.24% |
| 15 | 28 | 37.3288 | 37.3128 | 63.55% |
| 15 | 29 | 37.1997 | 37.1798 | 75.85% |
| 16 | 28 | 37.1251 | 37.1054 | 82.74% |
| 16 | 29 | 36.9568 | 36.9320 | 98.77% |
| 17 | 30 | 36.8781 | 36.8752 | 100% |
| 20 | 30 | 36.7301 | 36.7249 | 100% |
| 22 | 32 | 36.3483 | 36.3356 | 100% |

Both mean columns round lower bounds down. Percentages round upper
bounds up. A row with a lower bound below 37 still requires a constructive
search to demonstrate a mean of 37. The change between two floors is
not an estimate of the gain in solution length.

## Family being counted

Write Q for a two-layer quarter turn, H for a two-layer half turn,
and O for any outer turn. Let q and w be the two cutoffs.

1. The ordinary words have only O or H after q and only O after w.
2. In addition, a prefix with no Q after q may be followed by **one**
   block of at most nine turns that maps the three sets of eight
   opposite-face centres to the same three sets in any order. The
   block contains an even number of Q turns. Its last wide turn is at
   or before w. Only O turns follow the block.

The [CUDA decoder](../ml/direct444/cuda444/twin.cu) appends zero
or more O or H moves to a staged prefix. It then appends a single
indexed tail. A returning tail comes from the
[axis and parity join](../ml/direct444/cuda444/returns.py). Relabeling
moves by a cube symmetry preserves both properties. The remaining lookup
uses outer turns. The shared first pass uses ordinary words. The count
relaxes the centre, wing, parity and table constraints outside the block
and allows every such prefix. It also allows the block to start before q.

## Why the count is an upper bound

Fix the oriented DBL corner at each step. The 27 generators cover all
physical turns up to a change of hold and preserve the O, H and Q types.
This holds for all 24 orientations and 36 physical turns, as checked by
the [normalization test](../ml/direct444/test_distance.py). A change of
hold can permute the names of the three centre sets. Hence the block
condition uses **unlabeled** sets. In the fixed frame the solved target
is unique. Inverting any word on that target specifies one input up to
rotation.

For an ordinary word use the [five-turn rules](direct444-distance.md)
with wide generators first within each run of parallel turns. Within
a phase, shorten equivalent local words or take the lexicographically
first representative in that phase's alphabet. Across phase boundaries
apply only the two-turn rules. Moving a wide turn earlier across an
outer move respects the cutoffs. Merging powers and cancellations
can only advance the remaining moves. Repeating these strictly decreasing
rewrites leaves a representative counted by the phase automaton.

For a word with a block, work separately inside its three parts. In the
block only, sort commuting turns **outer first**, merge powers and
remove cancellations. These operations preserve the full effect,
the axis condition and Q parity. Move any leading O and H turns into
the prefix, and any trailing O turns into the suffix. These moves
preserve centre grouping, so the remaining block still maps the axis
sets to axis sets. If no Q remains, the word is ordinary. Otherwise
the remaining block starts with Q and ends with a wide turn. Call this
the core. Canonicalize the prefix with the q cutoff and the outer
suffix independently. If the core now ends by q, the whole word
belongs to the ordinary family.

| Core length | 1–4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|
| Words | 0 | 1,080 | 12,456 | 155,064 | 2,460,840 | 38,820,600 |

The program enumerates lengths up to four directly. For longer cores,
join a four-turn prefix to an inverse tail of one to five turns.
Rename the three labels in order of first occurrence and encode the
24 labels in base three. Two keys agree exactly when the partitions
agree up to relabeling. At the join check the parity of Q and the
ordering of the two neighboring turns. Direct replay of 96 stickers
independently checks all five-turn cores. These counts differ from the
GPU table, which stores physical words with labeled axes and may
include long stretches of O and H before the first Q.

Let A(d) count ordinary words, P(j) count prefixes with cutoff q alone,
C(r) count cores, and T(k) count outer suffixes. At total length d use

```text
W(d) = A(d) + sum P(j) C(r) T(k)
               j + r + k = d,  q < j + r ≤ w
```

We allow repetitions and every join between those three parts. A
shortening can place a word in a smaller length bucket. Consequently
it is the **cumulative** count through d that upper-bounds reachable
positions. Divide by the position count N and cap at one. Summing one
minus each ceiling for d from 0 to 44 bounds the mean from below.
All count and tail arithmetic uses integers and rational numbers.

## Reproduce

From the repository root with the exported geometry and NumPy installed,

```sh
python ml/direct444/return_bound.py --geometry target/direct444/geometry.json
PYTHONPATH=ml/direct444 python -m unittest test_returns test_return_bound test_distance
```
