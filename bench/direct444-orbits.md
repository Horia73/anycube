# Exact short examples, phase boundaries and meeting tables

All lengths count [outer block turns](https://www.worldcubeassociation.org/regulations/#12a5).
Rotating the whole cube is free. The following computations use the CPU only.
They do not change the default solver.

## A phase boundary that costs a turn

Consider the 4×4 scramble `Uw R2 U R2 Uw`. All 24 centres are already on
their correct opposite-colour axes. A wide quarter turn would break this
property. All outer turns and wide half turns preserve it.

| Legal moves | Shortest solution | Length |
|---|---|---:|
| All | `Uw' R2 U' R2 Uw'` | 5 |
| Outer and wide half turns | `U Uw2 R2 U' R2 U'` | 6 |

The [test](../ml/direct444/test_orbits.py) excludes unrestricted solutions of
length at most four by a 2+2 search. It checks every physical generator in
every hold, then excludes restricted solutions of length at most five by
comparing full sticker arrays in the two balls of radii two and three.
Both solutions also passed the Rust verifier. This establishes a cost
of one turn for this particular lock on this particular position.

[Kociemba's description](https://www.kociemba.org/math/imptwophase.htm)
explains a related omission in the standard two-phase algorithm for 3×3.
For 4×4 take a sequence of nested move sets, using one fixed physical
frame for the outer finish.

1. All moves.
2. Outer turns and wide half turns.
3. All outer turns.
4. Powers of U and D, plus R2, L2, F2 and B2.

For any solution word, put each cut immediately after the last move
outside the next set, using zero if there is none. The cuts are ordered
by inclusion. A phase may be empty. This preserves a representation of
every optimal word but allows the entire word to fall in the first
phase. An algorithm that stops at the first qualifying state or caps
a cut still needs a separate proof of completeness.

For exact search, lower bounds from relaxed problems must allow the
moves of the search being bounded. Take the maximum of overlapping
admissible bounds. With a verified incumbent of length L, pruning
at g + h ≥ L is sound for finding a strictly shorter solution.
A network can order expansions. Its predictions alone do not prove
that a subtree is irrelevant.

## Reversible compression

The [enumerator](../ml/direct444/orbits.py) first fixes the DBL corner
to remove physical rotations. It then uses the 48 simultaneous changes
of sticker frame and colour names that fix the solved state. These
include reflections. Every generator maps to a generator after the
corner is re-anchored. As a result, all orbit members have identical
distance to solved and corresponding optimal moves. The action map
depends on the re-anchoring of the actual input.

| Exact distance | Distinct visible states | Representatives |
|---:|---:|---:|
| 0 | 1 | 1 |
| 1 | 27 | 4 |
| 2 | 567 | 29 |
| 3 | 11,742 | 334 |
| 4 | 243,152 | 5,624 |
| 5 | 5,026,667 | 108,448 |
| Total | 5,282,156 | 114,440 |

We expanded one parent per orbit with all 27 generators. We compared
all 96 sticker bytes to identify equivalent children and checked each
representative's moves against the preceding layer. Counting distinct
images of each orbit recovers the layer sizes. A separate local comparison
against the full uncompressed BFS matched every state, distance and
optimal move mask, including all 6,024,102 optimal first actions.

The compressed NPZ took 402,446 bytes in this run. It stores a path
from solved, a bit mask and an orbit size per representative, plus move
names and geometry for path replay. Expansion uses the original frame
geometry. The archive is training data. A random-access solver index,
its workspace and its latency must be measured independently.
Sample orbits in proportion to their size for uniform sampling of states
in a layer. Keep a whole orbit together when splitting training data.

## Why an explicit 18 + 18 table remains large

Suppose a fixed table stores M representatives for the solved side.
Grant it all 48 symmetry images per entry, all forward paths through
depth 18, free lookup and no overhead. From any single meeting state,
at most W = 667,113,302,670,733,318,659,212 starting positions can reach
it within 18 turns. Reverse each prefix and use the [word bound](direct444-distance.tsv)
at depth 18. The [rewrites](direct444-distance.md) preserve full sticker
permutations and apply from every state. W bounds the number of endpoints
without requiring a transitive graph of visible positions.

To cover 90% of the [4×4 space](https://www.jaapsch.net/puzzles/cube4.htm)
of size N, we need 48 × M × W ≥ 0.9 × N. Thus M ≥ 208,019,297,807,100,893,481.
A hypothetical single bit per representative already costs **26.002 EB**
in decimal units. This is a necessary condition on fixed tables of
explicit meeting states. It makes no claim that 90% actually have
distance ≤36. It does not bound implicit representations, partial pattern
databases or tables generated specifically for the input.

## A separate 5×5 lower bound

The [number of legal positions](https://www.jaapsch.net/puzzles/cube5.htm)
up to whole-cube rotations is

```text
N5 = 8! × (24!)³ × 12! × 3⁷ × 2¹⁰ / (4!)¹².
```

With fixed central facelets, a three- or four-layer move is equivalent
to one on the complementary block after a free rotation. Move the
rotations to the end by relabelling subsequent moves. On each axis
only four blocks are needed, width one or two from either end. Their
turns commute. Merge turns on the same block and sort each run.

A run of k turns on one axis has at most C(4,k) × 3^k forms. There are
three choices of axis for the first run, then two for each next run.
Let w(0) = 1. Count by the last run for d > 0.

```text
w(d) = sum over k = 1..min(4,d) of
       w(d−k) × C(4,k) × 3^k × (3 if k=d else 2)
P(D ≤ d) ≤ min(1, sum of w(0)..w(d) / N5)
E[D] = sum over d ≥ 0 of P(D > d)
```

The [calculation](../ml/direct444/meet_bound.py) uses rational arithmetic.
An [independent count](../ml/direct444/test_distance.py) forbids out-of-order
adjacent pairs on the same axis and agrees through depth 52.

| For uniform legal 5×5 states | Rigorous bound, rounded outwards |
|---|---:|
| Fraction solvable in ≤50 | ≤1.345% |
| Fraction solvable in ≤51 | ≤37.804% |
| Fraction requiring ≥52 | ≥62.196% |
| Mean optimal length | ≥51.608 |

The comparison [native benchmark](mac555-long.md) uses long random
walks and gives verified solution lengths on a different distribution.

## Reproduce

Generate the [sticker geometry](../ml/direct444/README.md#reproduce-the-input-bundle)
first. From the repository root with NumPy installed, run

```sh
python ml/direct444/orbits.py --geometry target/direct444/geometry.json --save target/orbits5.npz
python ml/direct444/meet_bound.py
PYTHONPATH=ml/direct444 python -m unittest test_orbits test_matching test_returns test_cube test_distance test_population
```
