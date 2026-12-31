# Can the neural 20×20 search average under 1,000 moves?

Counting leaves this open. The raw generic neural schedule has a mean
floor of **867.32 OBTM** on uniform legal positions. A 1,000-move target
is at most 15.3% above the best mean this schedule could achieve, if
attainable. [Unrestricted solutions](obtm-bounds.md) have a weaker
counting floor of 689.50. These bounds cannot predict an attainable mean.

| Size | Centre-axis prefix mean floor | Full mean floor | Full median floor |
|---:|---:|---:|---:|
| 8 | 52.876304 | 129.955547 | 130 |
| 9 | 70.935144 | 166.529398 | 167 |
| 10 | 92.951573 | 207.915633 | 208 |
| 12 | 144.805372 | 303.866674 | 304 |
| 15 | 243.877915 | 481.967682 | 482 |
| 20 | 465.179647 | 867.322211 | 867 |

These are separate lower bounds, rounded down. The full length already
includes the prefix. They apply to the cheapest raw word following this
schedule for each cube, counting infeasibility as infinity. They give no
guarantee on a success-only sample, a finite random walk, one scramble,
a native solver, a native prefix or words shortened after search.

## A relaxation of the search

Take [the generic steps](../ml/direct444/n_generic.py) at N ≥ 8.
Allow zero or more moves per stage and drop all intermediate goals,
caps and beam limits. The first pass allows all turns on its selected
widths. The second excludes outer R/L and allows wide quarter turns
only on R/L. Other wide turns there must be half turns. Next come
bands and matches with all outer powers and only wide half turns
at the selected depths. A joint last match using the same two depths
fits by leaving the final single-depth step empty. For each [remaining
orbit](../ml/direct444/n_solve.py) allow all outer turns and half turns
on its width, including any reframe. Finally allow all turns on widths
one and two. The prefix study stops at the end of the second pass.

Assign each letter to the earliest compatible stage at or after the
previous assignment. This never blocks a valid word, since the greedy
assignment is no later at any step than any legal assignment. For
each permutation choose its shortest, then lexicographically first
word in this enlarged language. Within a stage, adjacent moves on
parallel blocks must be strictly increasing by block index. Otherwise
swap commuting moves or combine powers on one block. The old stage
assignment still witnesses legality of the replacement, even if the new
greedy assignment changes. This argument imposes no order across a
change of stage. The [counter](../ml/direct444/obtm_schedule.py) tracks
the last stage and block, accumulating suffix sums per axis to exclude
the disordered pairs. It counts a superset of the needed representatives.

For a fixed physical word, running it backwards from the 24 possible
solved holds gives at most 24 input positions modulo rotation. Three
choices for which opposite pair plays R/L cover all frame choices.
Thus if W(d) counts the surviving words through length d, then
P(length ≤ d) ≤ 72 W(d) / N, with N the [legal population](obtm-bounds.md).
Sum the complementary tail bounds over all nonnegative d for the mean.

For the prefix, project each mobile centre to its opposite colour pair.
Each of the floor((n−2)²/4) centre orbits has 24! / (8!)³ equiprobable
arrangements, independent across orbits in the uniform oriented population.
One can sample a uniform hold on even cubes to count these patterns.
The staging check requires each face's centres on the correct axis.
Running a fixed prefix backwards from each of six assignments of pairs
to axes gives at most six input patterns. Use the same tail calculation
with factor 3 × 6 and the product of orbit counts. This drops the wing
sign check. It requires no assumption that residual subproblems stay
independent after the solver chooses a prefix.

Run from the repository root with the neural environment activated.

```sh
python ml/direct444/obtm_schedule.py
PYTHONPATH=ml/direct444 python -m unittest test_obtm_schedule
```
