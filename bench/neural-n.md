# Neural search from a scrambled cube, sizes 5 to 20

[Full replays and transfer controls](neural-n.tsv) · [5×5 variants](neural-five.tsv) · [Running the solver](../ml/direct444/N.md) · [Previous 5×5 experiments](direct555.md) · [4×4 controls](direct444-opening.md)

## What was measured

Every row below starts with the scrambled stickers. The neural searches
receive neither the scramble sequence nor any reference solve. They
use hand-designed intermediate goals, legal move subsets, trained value
and policy networks, and an exact reverse lookup of radius four on a
5×5 projection. The resulting word must solve all 6N² stickers on the
original cube. No native solver was used as a fallback for these numbers.

| Size | Solved | Neural OBTM | AnyCube normal | Shorter / equal / longer | Mean GPU s |
|---|---:|---:|---:|---:|---:|
| 5×5 second set | 64/64 | 66.641 | 66.531 | 26 / 10 / 28 | 7.32 |
| 6×6 | 32/32 | 108.844 | 109.188 | 19 / 4 / 9 | 5.70 |
| 7×7 | 32/32 | 149.469 | 150.938 | 19 / 2 / 11 | 7.71 |
| 8×8 | 10/10 | 229.0 | 222.2 | 1 / 1 / 8 | 4.89 |
| 9×9 | 10/10 | 283.7 | 288.3 | 7 / 0 / 3 | 6.51 |
| 10×10 | 5/5 | 386.4 | 383.2 | 4 / 0 / 1 | 9.56 |
| 12×12 | 1/1 | 580 | 577 | 0 / 0 / 1 | 12.46 |
| 15×15 | 1/1 | 977 | 946 | 0 / 0 / 1 | 28.88 |
| 20×20 | 1/1 | 1,917 | 1,754 | 0 / 0 / 1 | 62.27 |

OBTM counts an outer block turn of any legal width as one move, including a
half turn. A100 PCIe timings include all attempts and their word checks,
one position at a time, excluding setup. The length comparison uses the
Rust implementation in this repository at normal settings. The compute
budgets differ. The solver CLI additionally merges commuting turns on an
axis. The benchmark reports raw lengths before this cleanup.

For 6×6 and 7×7 we used two sets of 16 random walks of 300 moves with
generator seeds 12935146, 12935147, 93501676 and 93501677 respectively
for the original pair and new pair. We checked for overlap up to rotations.
The two sets are pooled above. For 8×8 and up the walks were reused
from the [earlier transfer experiment](endpoint-transfer.md). Walk lengths
were 320, 360, 400, 600, 750 and 1,000. The positions are random walks,
with no claim of uniform sampling. The three largest sizes each contribute
one feasibility check. The benchmarks are exploratory.

## Where the 3×3 problem remains

We trained four new specialists for 6×6 and three for 7×7. The first
two on each size stage inner centres and form compatible rows of two or
three stickers. The 5×5 A and B models are reused for the outer centres.
Matching then brings the rows into agreement with their neighbours on
the inner ring, allowing a consistent colour reversal on each pair of
opposite faces. On even cubes the fourth model pairs the innermost wings
and solves the four central stickers of each face. This step checks the
permutation signs of corners and paired edges.

Larger cubes reuse these networks on nested selections of layers.
Two more networks trained on 8×8 and 9×9 align the middle columns on
adjacent rows. After staging from the inside out, the solver matches
neighbouring rows from the rim inwards. It then projects each remaining
wing orbit to a 5×5 task. Every selected continuation is lifted to the
full cube before making the next projection. On 20×20 there were 125
centre and inner reduction steps followed by eight 5×5 wing tasks.
No models were trained specifically for 10, 12, 15 or 20.

A final learned policy scores outer turns of the reduced state using
corners and middle edges. This is a 3×3 subproblem. The exact lookup
can also close a gap using wider turns, subject to complete replay.
The earlier [43.82-move 4×4 method](direct444-synthetic.md) keeps
wide half turns available throughout its main search and has no
mandatory reduction boundary.

We used 24,576 AdamW updates of 4,096 generated examples per new
6×6 or 7×7 network. The two row models used 32,768 updates each.
The 5×5 checkpoints are the same six synthetic networks as before.
All training ran on CUDA. No fit used the reference words.

## Misses and restarts

On the original 16 positions of each size, width 131,072 with 4,096
retained candidates solved 16/16 at both sizes. Doubling both limits
gave 16/16 at 6×6 and 14/16 at 7×7. A larger beam changes the inputs
of subsequent phases. On the second set, the smaller search solved
14/16 at 7×7 and the wider one solved 15/16 after an additional attempt
with a smaller prefix weight. The failed cases were disjoint. Both
widths solved all the new 6×6 cases. For both sets, we kept the shorter
available answer per position and counted the runtime of both searches.

The first and second 6×6 sets averaged 109.125 and 108.5625 with
this rule, compared with 109.8125 and 108.5625 for normal. The 7×7
means were 150.0 and 148.9375 versus 150.1875 and 151.6875.
Paired 95% bootstrap intervals for neural minus normal on the pooled
sets were [−1.125, +0.469] and [−3.031, +0.031] moves, respectively.
The intervals resample complete positions 10,000 times with seed 42.
They exclude uncertainty from training and tuning. The current evidence
cannot establish a consistent lead.

On the first position of each larger size, the original search solved
9×9 and 10×10 and missed 8×8, 12×12, 15×15 and 20×20. We added up to
six restarts of a failed centre task from different legal continuations.
Every added turn is charged. The larger sizes in the main table use this
revised search at width 131,072 with 512 retained states between centre
steps and up to 4,096 in the wing phases. The 20×20 case used six
separate restarts. A failure is an explicit result of this finite search.
Success on these inputs gives no guarantee on unseen positions.

## Transfer with the same classical start

We also kept the native prefix through staging and matching, including
the innermost reduction on even sizes. For sizes above seven the cut is
at least the reported centre length and after the last turn wider than
the first remaining wing task. The neural search only sees the resulting
stickers. This isolates the wing and finish policies. It also lets a
reference solution influence the choice of cut, so these rows describe
continuations of a known prefix. Each reported length includes the prefix.

| Size | Inputs | Normal | Width 131,072 | Width 262,144 | Shorter of the two |
|---|---:|---:|---:|---:|---:|
| 6×6 | 16 | 109.8125 | 110.75 | 110.25 | 110.125 |
| 7×7 | 16 | 150.1875 | 150.375 | 149.6875 | 149.5 |
| 8×8 | 10 | 222.2 | 222.4 | 221.6 | 221.5 |
| 9×9 | 10 | 288.3 | 289.5 | 288.1 | 288.0 |
| 10×10 | 5 | 383.2 | 383.0 | 382.0 | 381.4 |
| 12×12 | 1 | 577 | 577 | 573 | 573 |
| 15×15 | 1 | 946 | 950 | 944 | 944 |
| 20×20 | 1 | 1,754 | 1,755 | 1,753 | 1,753 |

## 5×5 and the 60-move target

The 5×5 development and second sets have 64 positions each. Both
use 250-turn walks. The same six networks, axis frames and label
selection are described in [the previous study](direct555.md).
The two original widths were 131,072 on the development set and
262,144 on the second set, both continuing after the first hit.

- On the first set, consulting the next network near the end of both
  pairing phases gave 67.906 versus 67.984 originally. Raising the
  prefix price to 1.25, keeping 12 label choices and reducing the
  handoff weight to 0.30 gave 67.953.
- Two new 8.8-million-parameter networks were trained for 32,768
  updates of 4,096 examples each. On the first 12 cases, joining the
  centre phases gave 71.167, joining the pairing phases gave 69.333
  and joining both gave 71.333, versus 68.000 with separate phases.
  Each variant solved all 12.
- On the second set, with unchanged models, price 0.9, four labels,
  six axis frames and continued final search, increasing the width from
  262,144 to 524,288 and the retained pool from 8,192 to 16,384 improved
  67.4375 to **66.6719** in 4.858 s. The shorter of the two answers gave
  **66.6406**, ranging from 63 to 69. Normal averaged 66.5313. The
  95% paired interval for the two-run strategy minus normal was
  [−0.234, +0.453]. The 60-move mean is still 6.64 moves away.

The earlier improvement on 4×4 came mainly from changing when the
opening policy handed control to the finish model. At fixed width,
a gradual handoff from turn 15 through 25 improved 51.711 to 46.078.
Longer training reached 45.516 and a fourfold increase in width reached
43.852. Neither the size of this gain nor the distance to AnyCube is
a bound on what remains possible on a different puzzle.

## Replays

The TSVs contain the reference words, selected neural words, failures
of individual attempts and times. In `neural-n.tsv`, attempt 1 and
attempt 2 refer to 131,072 and 262,144. The full solves from 8×8 up
use a single width. In `neural-five.tsv`, attempts are original, blended,
and repriced for the first set, then original and doubled width for the
second. The local research archive retains every attempted word with
its model and input digests. The replay script checks the solutions
against the original scrambled cube before calling the Rust verifier.
All 909 word checks passed in Python and Rust. They include references,
repeated controls and alternative words for the same positions. There
were 92 distinct full scrambles across sizes 6 through 20, and 128 at 5×5.
