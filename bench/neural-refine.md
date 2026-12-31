# Which intermediate goals are worth keeping?

[Every attempt on walks](neural-refine.tsv) · [Three directly sampled 20×20s](uniform20.tsv) · [Solver and weights](../ml/direct444/REFINED.md) · [Full archive of verified solutions](refine-best.tsv)

The largest controlled gain came from dropping an intermediate colour
constraint. At the same beam width it saved **3.91 moves on 6×6** and
**6.94 on 8×8** compared with separate matching and pairing. A second
finding concerns where to start the neural continuation. On 20×20 an
early handoff after assigning centre axes gave **1,693 OBTM** on three
directly sampled positions. AnyCube averaged 1,751.33 on them. These are
feasibility results. Three examples give very little information about
the distribution of solution lengths.

## Paired searches

Each comparison uses identical starting stickers. A turn of an outer
block by 90°, 180° or −90° costs one move. Whole-cube rotations are free.
The **full** column starts with scrambled stickers. It combines learned
policies and distance estimates, staged beam search, physical projections,
a learned outer-turn finish and an exact short lookup. The **hybrid**
column includes the moves of a classical prefix, followed by a neural
continuation. No row substitutes the native word for a missed continuation.
The **earlier full** column is from the [previous experiment](neural-n.md)
and for 6 and 7 includes selection across two widths.

| Size, sample | Cases | AnyCube normal | Earlier full | New full | Full shorter / tied / longer vs normal | Hybrid |
|---|---:|---:|---:|---:|---:|---:|
| 6 original | 32 | 109.188 | 108.844 | 106.875 | 24 / 1 / 7 | 30/32 solved |
| 6 fresh | 32 | 109.000 | — | 106.250 | 26 / 2 / 4 | — |
| 7 original | 32 | 150.938 | 149.469 | 149.344 | 20 / 2 / 10 | 150.094 |
| 8 original | 10 | 222.2 | 229.0 | 215.4 | 9 / 0 / 1 | 215.7 |
| 8 fresh | 16 | 219.750 | — | 216.875 | 12 / 0 / 4 | — |
| 9 | 10 | 288.3 | 283.7 | 281.5 | 8 / 1 / 1 | 278.5 |
| 10 | 5 | 383.2 | 386.4 | 371.0 | 4 / 0 / 1 | 364.6 |
| 12 | 1 | 577 | 580 | 565 | 1 / 0 / 0 | 547 |
| 15 | 1 | 946 | 977 | 915 | 1 / 0 / 0 | 895 |
| 20 walk | 1 | 1,754 | 1,917 | 1,850 | 0 / 0 / 1 | 1,652 |

Full runs solved 140/140 walks. Hybrid continuations solved 90/92.
The two misses occurred at the joint 6×6 goal on cases 10 and 17.
The 30 successful continuations averaged 109.433, compared with 109.100
for the matching native words. The CLI's optional hybrid mode retains
a verified native answer if a continuation fails or is longer.

The original sets are reused random walks. Two held-out tests used
the same frozen search, with new AnyCube walks of length 300 on 6×6
(seed 812639537) and 320 on 8×8 (seed 812639539). Inputs were checked
for overlap under rotations and colour reorientations. The paired 95%
bootstrap interval for **full minus normal** is [−4.03, −1.34] moves
on the 32 new 6×6s and [−5.75, +0.19] on the 16 new 8×8s. A smaller
average on the latter sample remains compatible with no population
gain. Each interval resamples whole positions 10,000 times with seed
42. It only measures sampling variability for these checkpoints.

## Separating the effects of the new subgoal

A particular row need only agree across the cut that collapses two
layers. Requiring it to already match its nearest solved centre can
discard good solutions. [Together](../ml/direct444/n_joint.py) learns
one goal for inner wing pairs, central 2×2 blocks, valid parity and
equal oblique strips. The reverse generator mixes allowed endpoint
colours using legal turns. The model also sees which sticker pairs would
meet across a cut after a half turn. Two separate [contact models](../ml/direct444/n_contacts.py)
score matches on seven layers and nested rows of nine layers.
All three used 49,152 updates with batches of 4,096 generated examples
on rented CUDA devices. The networks have 8.91M, 8.86M and 9.29M
parameters respectively. There was no training on the Mac.

| Comparison | Joint | Split | Joint wins / ties / losses | Paired interval for joint − split |
|---|---:|---:|---:|---:|
| 6 original, 32 | 106.875 | 110.781 | 28 / 2 / 2 | [−4.88, −2.91] |
| 8 fresh, 16 | 216.875 | 223.813 | 16 / 0 / 0 | [−7.63, −6.19] |

The paired arms share width 131,072, up to 4,096 survivors and four
restarts on a failed centre step. Even sizes can search more than one
valid assignment of colours to axes. For 8 and up the search defers
some parity tests until the last affected row and retains up to 2,048
full states per nested step. The split control changes only the joint
goal and its associated network and move vocabulary. Earlier full
comparisons change several factors at once.

Full search times were 2.86 s on the original 6×6s and 3.72 s on 7×7
(RTX 4090), 2.21 s on the new 6×6s (A100 PCIe), and 4.64 s on the new
8×8s (A100 SXM4). For the original 8 through 20, A100 PCIe means were
4.82, 5.88, 8.75, 16.98, 29.05 and 59.61 s respectively. The 8×8 split
control resumed from seven saved records on a second A100 variant.
These are per-position timings after model loading. Comparisons by
length have different hardware and compute budgets. Hybrid GPU timings
in the data exclude the cost of the native solve.

## Twenty layers without a scramble history

[The old 1,000-turn walk](history-upper.md) admits a verified 987-move
solution by simplifying its inverse. Neither solver was given that walk.
To remove this dependence on the generator we separately sampled three
20×20 positions from [piece coordinates](../ml/direct444/n_uniform.py),
with seed 823649121. We randomly permuted the eight corners, sampled
seven independent twists and fixed their sum with the eighth. Each of
the nine wing orbits received an independent permutation of 24 oriented
pieces. Each of the 81 mobile centre orbits received an independent
shuffle of its 24 stickers, four per colour. Equal-colour labels within
an orbit are indistinguishable and absorb centre permutation parity.
A random hold has the same multiplicity for every coloured position.
The native validator accepted all three inputs. All nine answers were
replayed on 2,400 stickers. Rust independently reproduced each initial
position from the inverse answer, allowing a solved colour orientation.

| Case | AnyCube | Full | Hybrid | Native prefix | Full prefix |
|---|---:|---:|---:|---:|---:|
| 1 | 1,735 | 1,775 | 1,671 | 762 | 824 |
| 2 | 1,760 | 1,855 | 1,694 | 779 | 927 |
| 3 | 1,759 | 1,831 | 1,714 | 785 | 885 |
| Mean | 1,751.33 | 1,820.33 | 1,693.00 | 775.33 | 878.67 |

Both prefix lengths refer to the first point on the actual word when all
centre axes agree and all wing permutation signs are even. The hybrid
starts there on the native path. Its suffix averaged 917.67 moves, versus
976 for the native suffix. Compared with full search the hybrid saved
103.33 moves in the prefix and another 24 in the suffix. The hybrid used
a complete native solve averaging 45.67 s plus 44.55 s of A100 PCIe time
for the continuation. Full search averaged 55.82 s on A100 SXM4.

A 1,000-move mean would require a 40.9% reduction from 1,693. Even a
repeat of the rough 52-to-43 improvement on 4×4 would yield around
1,400. Native centre work alone averaged 1,438.67 moves versus 295.67
for wings and 17 for the outer finish. Eliminating the outer finish
would have little effect. The [unrestricted uniform mean floor](obtm-bounds.md)
is 689.50. The [raw neural schedule](obtm-schedule.md) has its own floor
of 867.32 with infeasibility counted as infinite. Neither floor estimates
the true optimum. The second does not apply to hybrid solutions.

On [six further directly sampled inputs](axis-cover.md), the first
ordinary staging path plus a neural continuation averaged **1,688**,
winning all six against AnyCube normal (1,748.17). A different staging
search with one-step lookahead averaged 1,691.50 after continuation.
Keeping the shorter of the two answers averaged **1,670** and cost
74.52 seconds of GPU time on average, plus both prefix searches.
This is a two-search portfolio. The three-case test above takes its
prefix from the completed AnyCube word, so the two experiments use
different handoffs.

## Comparisons and audit

In a [follow-up on 6×6](palettes6.md), deferring one colour decision
gave 105.375 on the 64 walks combined and 105.469 on another 32
directly sampled positions. AnyCube normal scored 108.688 on those 32.
There is a [counting obstruction](obtm-deadlines.md) to targeting
55 on 5×5 or 80 on 6×6 while keeping the observed early deadlines
for wide quarter turns.

The [4×4 archive selection](direct444-refine.md) reached 38.1875 on 128
inputs. The [5×5 portfolio](refine5.md) reached 65.09375 on the second
set of 64. Additional [width searches](skeleton5.md) saved one more move
on case 23, for 65.078125. The
[retrospective library](refine-best.tsv) records the shortest verified
position-only words available across the earlier 348 inputs and the 48
new walks. Its case lower bounds are independently computed from the
positions. Its upper bounds exclude histories and can be weaker than a
known inverse walk. This library measures what has been found by many
attempts. It cannot be used as the timing or score of a single solver.

[Instructions](../ml/direct444/REFINED.md) cover the standalone CLI and
both replay commands. The raw comparison includes 280 attempts and
140 reference words. We checked all 418 successful words using Python
and Rust. The separate directly sampled experiment has its own checker.
All benchmarks report raw lengths before the optional CLI cleanup.
