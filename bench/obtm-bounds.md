# How short can NxN solutions be?

There are two different questions. On a **uniformly sampled legal 20×20**
the optimal mean is at least 689.5068 OBTM. On the **one recorded 20×20**
below we can certify only 74 ≤ D ≤ 1,753. The first statement counts
possible endpoints in the whole population. The second uses that cube's
actual stickers and a verified solution. Neither gives the exact optimum.

[Population bounds](obtm-bounds.tsv) · [Per-case certificates and paths](obtm-cases.tsv) ·
[Counting code](../ml/direct444/obtm_bounds.py) · [Case checks](../ml/direct444/obtm_cases.py) ·
[Tests](../ml/direct444/test_obtm_bounds.py)

## Uniform legal positions

A turn of any outer block by 90°, 180° or −90° costs one. Whole-cube
rotations are free. The first three numerical columns are successively
stronger **lower bounds on the population mean**. The percentile columns
bound the smallest integer distance at which the CDF reaches 5%, 50%
or 95%. The last column also gives a lower bound. We round down throughout.

| Size | Raw moves | Sorted parallel runs | Verified rewrites | P05 | Median | P95 | Fraction requiring at least P95 floor |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 29.8059 | 34.8856 | 34.8942 | 34 | 35 | 35 | 89.9376% |
| 5 | 47.9476 | 51.6080 | 51.6122 | 51 | 52 | 52 | 62.6000% |
| 6 | 67.2232 | 74.9535 | 74.9549 | 75 | 75 | 75 | 95.6229% |
| 7 | 92.8722 | 98.3283 | 98.3321 | 98 | 98 | 99 | 34.7747% |
| 8 | 117.4059 | 127.9519 | 127.9528 | 128 | 128 | 128 | 95.3789% |
| 9 | 149.5988 | 157.7014 | 157.7026 | 157 | 158 | 158 | 70.7784% |
| 10 | 179.2054 | 192.9746 | 192.9749 | 193 | 193 | 193 | 97.5314% |
| 12 | 252.8693 | 269.9623 | 269.9626 | 270 | 270 | 270 | 96.3128% |
| 15 | 387.9050 | 405.2504 | 405.2523 | 405 | 405 | 406 | 25.9709% |
| 20 | 654.9932 | 689.5042 | 689.5068 | 689 | 690 | 690 | 51.0364% |

Equal percentile floors do not imply equal actual percentiles. Once the
word count exceeds the population, the counting argument says nothing
about how far the remaining tail extends. On 5×5 it improves the
[earlier upper bound](direct444-orbits.md) on the fraction solvable
within 51 turns from 37.804% to 37.399903%. On 20×20 the large gain
comes from changing the alphabet and sorting parallel turns. All the
extra identities together add less than 0.003 moves to the floor there.

### Why these counts are valid

Use the [standard coloured-cube orbit count](https://www.speedcubing.com/chris/ccproof.html)
with same-colour centres within each orbit indistinguishable. For
n layers there are floor((n−2)/2) wing orbits and floor((n−2)²/4)
mobile centre orbits. Each wing orbit contributes 24! and each centre
orbit 24! / (4!)⁶. Multiply by 8! × 3⁷ / 24 on even sizes, where an
oriented corner fixes the hold. On odd sizes the six fixed centres
already fix the hold. The multiplier is 8! × 3⁷ × 12! × 2¹⁰, including
the middle edges with constrained flip and matched permutation parity.
Call the resulting population N. We do not divide again for a colour
rename, a reflection or a search symmetry.

Raw sequences have 18 floor(n/2) choices per move. Instead, anchor one
corner and retain cuts of widths 1 through n−1 from U, R or F. A turn
from the opposite end equals the complementary width from this end
at the same power, followed by a whole rotation. Relabel later turns
to move the rotation to the end. Even when a width crosses the fixed
centres on an odd cube this is just a change of hold. The even midpoint
needs one representative. These 9(n−1) generators fix the anchored corner.

Parallel blocks commute. Sort each run and combine powers on the same
block. A run of j moves has C(n−1,j) × 3ʲ choices given its axis. There
are three axes for the first run and two thereafter. Every shortest
path has a representative in this count.

For the third column take a shortest representative with lexicographically
first word among ties. Each [rewrite](obtm-shortlex.tsv) replaces a
subword by a strictly shorter or lexicographically earlier word having
the **same permutation of every labelled sticker**. The chosen word
cannot contain such a subword. There are 7,730 non-pair rules discovered
on four layers through length five, each row two hexadecimal byte strings.
The first 18 symbols describe widths 1 and 3, the last nine width 2,
with three powers for each of U, R and F within each width. Try each
pair of complementary widths k and n−k on the larger cube. Use n/2 for
the last nine symbols on even cubes and skip all rules using them on odd
cubes. Also try commuting pairs of matched half turns at different
widths. The program checks **every proposed identity and ordering anew
at each size**, so validity never depends on extrapolating the small cube.

Discard redundant forbidden words that contain another forbidden word.
Track how many surviving words end with each proper prefix p of a
forbidden word. To extend to a nonempty p, start with the previous count
for p without its last letter. Subtract the previous counts for w without
its last letter over all forbidden w ending with p. A forbidden word wholly
inside p is impossible. The other exclusion events are disjoint because
no forbidden word is a suffix of another. Sum single-letter counts to
obtain the next total. Initial conditions are one empty word and zero
nonempty endings. This recurrence reproduces every archived
[4×4 count](direct444-distance.tsv).

Let W(d) count surviving words cumulatively through d. Integer counts and
rational arithmetic give P(D > d) ≥ max(0, 1 − W(d)/N). Sum these tails
from zero for the mean floor. For percentile p, count the depths where
the tail bound is strictly greater than 1−p. The TSV records nine such
percentiles and the last two positive tail bounds as percentages.

## What can be proved for individual positions?

For each root we retained the shortest available word in the explicitly
listed input files in `obtm_cases.cases`. This is a retrospective minimum
over different searches. The samples mix uniform facelets on 4×4 with
random walks on the other sizes. They cannot establish a typical optimality
gap or measure one solver's performance.

| Size | Roots | Mean certified lower bound | Mean verified upper bound |
|---:|---:|---:|---:|
| 4 | 128 | 11.578125 | 38.1953125 |
| 5 | 128 | 15.1171875 | 66.0703125 |
| 6 | 32 | 18.875 | 107.875 |
| 7 | 32 | 22.65625 | 148 |
| 8 | 10 | 26.2 | 221 |
| 9 | 10 | 30.1 | 279.7 |
| 10 | 5 | 33.4 | 376.8 |
| 12 | 1 | 43 | 573 |
| 15 | 1 | 51 | 944 |
| 20 | 1 | 74 | 1,753 |

These inexpensive lower bounds ignore most of the centre work. They
are particularly loose on large cubes. On small cubes deeper individual
search can also provide stronger certificates.

### A separate charge for each move width

Index the 24 directed edges by an ordered pair of perpendicular face
normals (a,b). Start at the end in direction a × b. At offset t from
that end, record the ordered pair of sticker colours on a and b. At
t=0 a corner supplies the pair. Even the odd middle edge has two
distinct directed readings. For every t this array H(t) is a permutation
of the 24 ordered adjacent colour pairs. It starts as the identity,
and a legal rotation takes each slot to another slot with the same t
because proper rotations preserve cross products.

Compare H(k−1) and H(k) for 1 ≤ k ≤ floor(n/2). On any move whose
width differs from k these adjacent slots rotate together or stay
together. The relative permutation H(k−1)⁻¹ H(k) changes only by
conjugation. A width-k move separates exactly the four slots looking
down its axis, and at the even midpoint also the four reverse slots.
On one group of four the extra action is a 4-cycle or two disjoint
transpositions. The relative permutation is the identity when solved,
in every hold.

Give a cycle of length j weight floor(2j/3). A transposition merging
two cycles increases total weight by zero or one. A split cannot
increase it. A 4-cycle is three transpositions. If one splits, the
increase is at most two. If all three merge, four initial cycles become
one, and rounding down four terms can lose at most 8/3, hence at most
two whole units. Double transpositions also gain at most two. Applying
the inverse gives the same bound on a decrease. Divide total weight
by two, or four at the even midpoint, and take the ceiling to bound the
number of turns of width k.

We also compare adjacent face strips at every fixed tangential offset,
from 1 through n−2. For each of 24 ordered normal and inward directions,
check whether the two neighbouring stickers disagree. Other widths
permute the comparisons. A width-k turn can change only four, or eight
at the even midpoint. Divide the maximum mismatch count over offsets by
that capacity and round up. The first strip comparison crosses from edge
to centre. The others compare neighbouring centre strips.

Take the maximum of the two bounds **within** each width and sum **across**
widths. The centre comparison did not improve any of the 348 initial
bounds. Finally, on an unsolved position take the maximum with one plus
the minimum bound after one legal move. That raised 58 certificates by
one move. In the case TSV, `edges` and `centres` give the two vectors
before this last step. All full words were replayed on the original
stickers. The implementation also checks that no width bound exceeds
the count of that width in the solution.

## Reproduce

From the repository root with Python 3.11+ and NumPy, the checked-in
rules suffice to verify all bounds. Regenerating the rules is optional
and uses more memory than verification.

```sh
mkdir -p target
export PYTHONPATH=ml/direct444
python -m unittest test_obtm_bounds
python ml/direct444/obtm_bounds.py --out target/bounds.tsv
cmp target/bounds.tsv bench/obtm-bounds.tsv
python ml/direct444/obtm_cases.py --out target/cases.tsv
cmp target/cases.tsv bench/obtm-cases.tsv
python ml/direct444/obtm_bounds.py --discover --out target/rules.tsv
cmp target/rules.tsv bench/obtm-shortlex.tsv
```
