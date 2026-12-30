# Flexible 4×4×4 search with a full-cube scorer

On 128 fresh uniform positions the flexible search averaged **38.4375
OBTM** with and without the adapted 54M model. Both saved 39 moves
against the existing single-GPU reference. The target of 36–37 remains
open. Reaching 37 on these inputs requires 184 more moves saved.

[Inputs, answers, timing and phase traces](direct444-flex.tsv) ·
[Paired CUDA search](../ml/direct444/cuda444/flex.py) ·
[Earlier return experiment](direct444-reopen.md)

| Method | Mean | ≤37 | 38 | 39 | ≥40 | Mean seconds | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native normal | 40.28125 | 0 | 1 | 20 | 107 | — | — | — |
| Shared GPU first pass | 38.828125 | 6 | 19 | 94 | 9 | 3.192 | 3.587 | 3.600 |
| GPU reference | 38.7421875 | 8 | 23 | 91 | 6 | 7.827 | 7.875 | 7.904 |
| Flexible | 38.4375 | 13 | 45 | 70 | 0 | 7.675 | 7.927 | 7.989 |
| Flexible + 54M | 38.4375 | 10 | 50 | 68 | 0 | 7.719 | 7.923 | 7.969 |

All five methods solved all 128 inputs. The flexible search alone
found one 36 and twelve 37s. Adding the new scorer gave two 36s and
eight 37s. None of the timed GPU results reached the eight-second limit.
This run did not measure complete CPU or Mac solutions.

| Change | Shorter | Equal | Longer | Mean moves saved | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Reference → flexible | 34 | 90 | 4 | 0.3047 | 0.1797 to 0.4375 |
| Reference → flexible + 54M | 35 | 90 | 3 | 0.3047 | 0.1875 to 0.4375 |
| Flexible → flexible + 54M | 7 | 115 | 6 | 0.0000 | −0.0703 to 0.0703 |

The pilot required a mean saving of at least 0.20 moves against the
reference with no loss of coverage, equivalent to 26 moves on this
sample. Both variants cleared that threshold. Adding the 54M model
gave zero net saving, so we retain the flexible search as the candidate
and stop scaling this model. The regular Anycube solver is unchanged.
The paired interval allows a small effect in either direction.

## What changed on the cube?

The model changed the order of opening partitions on all 128 inputs.
Combined with the first pass, the two flexible methods each visited
every opening on the same 83 inputs. Visiting a partition can still
leave untested paths inside it. The model also scored 24,225,411
reductions. The two flexible methods returned different words on 24
inputs and different lengths on 13.

* On input 85 the reference took 39 and the flexible control took 38.
  The guided search tried the opening `Fw2` in partition 25, which the
  control missed. It finished in 36 with its last wide turn at 21,
  outside the range where the new model scores reductions.
* On input 97 the flexible control took 37 and the guided search took
  39. In total 26 of the 35 wins for the guided search over the
  reference changed 39 to 38.

The flexible searches produced 4,629,429 and 4,539,321 records respectively
whose reduction ended in a wide quarter turn after move 17. These counts
include repetitions and records that may have missed the deadline for
the finish. They omit late quarter turns followed by a wide half turn.
No returned solution from either search used a wide quarter turn after
17. On every returned GPU word we also inspected the 24 centres at each
step. Once each pair of opposite faces held one opposite-colour class,
this grouping stayed intact. The improvement cannot be credited to
winning paths that leave and restore the centre groups.

## An upper bound from all runs

Taking the shortest verified word for each position across all recorded
runs gives **38.3359375** (two 36s, fourteen 37s, 51 38s and 61 39s).
Even this choice needs another 171 moves saved for a mean of 37.
Combining runs exceeds a single solve budget.

The [fixed-sample calculation](direct444-population.md) with cap 55
gives a one-sided 99% upper confidence limit of **38.940** on the
population mean optimal distance. Shorter verified solutions for a
fixed sample can only tighten this limit, even if methods are tuned on
the sample. The [counting lower bound](direct444-distance.md) remains
34.8942. Neither number certifies the optimum of any of these positions.

## When can scoring change the set of checked candidates?

The [search loop](../ml/direct444/cuda444/flex.py) reorders at most the
first 98,304 reductions of a given length in one partition. The
[outer solver](../ml/direct444/cuda444/fast.py) requests blocks of
2²⁶ probes. For reduction length k and target 37, the nine-move
lookup leaves d = 37 − k − 9 forward moves. For d ≤ 5 the
[GPU scanner](../ml/direct444/cuda444/radius.py) fits a whole number
of roots in one block. The following counts are exact for the move
generator, before any lookup matches.

| k | d | Forward words per root | Roots in a full block |
|---:|---:|---:|---:|
| 23 | 5 | 577,368 | 116 |
| 24 | 4 | 43,254 | 1,551 |
| 25 | 3 | 3,240 | 20,712 |
| 26 | 2 | 243 | 276,168 |
| 27 | 1 | 18 | 3,728,270 |

To reproduce the counts, start with the empty path, append all 18
outer moves, then repeatedly append allowed successors from
`cube.ALLOWED` restricted to 18 moves. Divide 2²⁶ by each layer size
and round down. At k = 26 and target 37 the entire scored prefix
fits inside the first block. Reordering it leaves the membership
of **every block** unchanged. Inference still consumes time. At
k = 27 the model never scores the reduction. Shorter prefixes
can benefit when their scored portion crosses a block boundary.

This explains one limitation of this placement of the model. It
does not determine the effect of scoring the opening or the effect
at a different target. A follow-up should count blocks actually
visited and test selecting between competing groups of reductions
before spending time on a full block.

## Inputs and checks

We generated 128 independent positions with the [uniform sampler](../examples/sample444.rs)
before scoring the alternatives. We kept every draw in order. All 128 happen
to differ even after [symmetry reduction](direct444-orbits.md), with no
overlap with the 324 source positions used for continuation comparisons
or the [earlier uniform set](direct444-uniform.tsv). These are development
cases. The earlier 37.97 result used the shortest known words from repeated,
longer runs on a [different set of 100 scrambles](direct444-reopen.md).

The GPU received 96 sticker colours per position. A SHA-256 digest links
each record to those bytes. The [report code](../ml/direct444/flex_report.py)
applies each word to its original position, checks lengths, the last wide
quarter turn, the shared time charge and preservation of the first solution.
For each input it also inverts the native word, verifies that the resulting
scramble reproduces the input up to a legal colour rotation, and sends that
scramble and the five answers through the independent Rust verifier.
All 640 replays passed. The measured columns share solutions by design.

## Search

Every GPU variant starts from the same saved result of one
[ranked first pass](../ml/direct444/cuda444/matching.py). It uses
precomputed pairing priorities, the outer lookup table and an existing
6.4M specialist where needed. We charged the measured cost of this pass
to each variant. None of the three variants reads the native solution.
All three retain a reduced outer-turn finish.

* **Reference** continues the established search with a wide quarter
  turn at depth 16 and pairing through 29.
* **Flexible** revisits stages through 15 with the
  [return table](direct444-reopen.md) and tries reductions through 27.
  Previously visited partitions come last. The order of reduction
  lengths starts at 25, 26, 24 and 23. The search uses the nine-turn
  outer lookup to try to improve the incumbent.
* **Flexible + 54M** also [orders](../ml/direct444/flex_score.py) the 27
  opening partitions by the network policy. For reduction lengths
  22–26 it scores up to 98,304 positions per batch, using the predicted
  remaining length minus 0.3 times the largest outer action probability.
  The rest remain available if time permits. The other flexible variant
  keeps the same original cheap pairing priorities without these calls.

The two flexible searches alternate which runs first on successive
positions. GPU runs used one H200 NVL at a time, with an eight-second
warm target per input, including scoring. Table setup, CUDA compilation,
preflight checks and restoring saved records after spot interruptions
are outside this timing. Deadlines are checked between operations.
These are measurements of throughput with resident tables. Memory and
latency on portable hardware remain separate questions.

The paired intervals use the 2.5th and 97.5th percentiles of mean
differences over 10,000 resamples of the 128 positions with replacement
(NumPy seed 42). Positive differences favour the second method. This
captures sampling variation across inputs within the recorded runs.
Device load, table ordering and the finite deadline can change results
on a repeat. The two flexible searches isolate the effect of using the
new model under the same time target. The comparison with the reference
also changes the search order, depth limits and available paths.

## Training and short-walk diagnostic

We updated an existing 54,112,284-parameter network on one A100 SXM4
80 GB. The CUDA run took 258.3 s including data preparation and
validation. AdamW with bfloat16 forward passes ran 12,288 updates with
8,192 examples each, or 100,663,296 examples counting reuse.

| Per batch | Training signal |
|---:|---|
| 5,120 | Outer walks of length 6–18, in the same fixed-corner frame as the full puzzle |
| 1,280 | Varied walks using the full move set |
| 1,024 | Exact length and the set of all optimal first moves at distances 1–5 |
| 768 | 384 pairs comparing the cost of verified continuations at equal prefix depth |

The [trainer](../ml/direct444/flex_train.py) expanded the orbits of all
5,282,155 non-goal states through five moves. The solved state needs no
first action. Each mask rewards the sum of probability on optimal
actions. For later positions, 12,438 pairs came from previously verified
solutions, augmented with 48 symmetry transforms. A shorter recorded
continuation supplies a preference. It does not certify the order of the
true optimal distances.

On separate synthetic outer walks the mean absolute error against walk
length fell from 1.824 to 1.553. First-action accuracy against the
generated inverse move rose from 39.17% to 41.24%. Walk length can
exceed the distance. We also [tested](../ml/direct444/flex_diagnostic.py)
how often a short outer walk scores in the best 1% relative to 32,768
background walks of length 80. On 4,096 walks of length 11, the prior
full model retained 1,854, the adapted one 2,053 and the existing small
specialist 2,265. See the [complete diagnostic](direct444-flex-filter.tsv).
The specialist remains a useful control for future ranking experiments.

## Replay

The raw bundle contains the initial and adapted weights, geometry, exact
labels, continuation pairs, inputs, code, training log and recorded runs.
In the extracted bundle, verification only needs Python and NumPy.

```sh
python flex_report.py --geometry geometry.json --native normal.tsv \
  --base results/base.jsonl --arms results/arms.jsonl \
  --save checked.tsv --rust verify.tsv
```

From the repository root, the Rust command is
`target/release/anycube verify --size 4 /path/to/verify.tsv`. To regenerate
the preference archive from the checked-in development results, use

```sh
python ml/direct444/flex_train.py --geometry target/direct444/geometry.json \
  --build bench --out prefs.npz
```

The following commands run inside a fresh copy of the bundle on CUDA.
The first command is optional and saves its weights separately. The
benchmark uses the archived `flex.npz` unless given `--model`. The two
searches load `inputs.npy` and resume at missing case IDs. We used PyTorch
2.7.1 with CUDA 12.6 and CuPy 13.6.0.

```sh
python -u flex_train.py --steps 12288 --seconds 690 --out retrained.npz
python -u -m cuda444.flex --mode base
python -u -m cuda444.flex --mode flex
python flex_report.py --geometry geometry.json --native normal.tsv \
  --base base.jsonl --arms arms.jsonl --save fresh.tsv
```
