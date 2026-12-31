# Can small projections rank a large cube's centre choices?

[Paired path scores](axis-cover.tsv) · [Native candidate pools](axis-choices.tsv) · [Larger per-parent cap](axis-choices-wide.tsv) · [Full solves on 20×20](neural-refine.md)

## A geometric check

A suggestion from Claude Opus 5.6 was to score 12 views of a 20×20,
each looking like an 8×8. We implemented and tested this idea with
frozen weights. The geometric cover works. The current network misses
a large part of that cover.

Number the nine internal depths 1 through 9. Place them in a 3×3
array. Each of the 12 lines of the affine plane over three elements
gives three depths. Select these three, their mirror images and the two
outer faces. Every pair of distinct depths lies on one line. Thus the
views contain each of the 72 off-diagonal centre orbits once and each
of the nine diagonal orbits four times. Each orbit has 24 stickers.

The available 8×8 specialist only reads 48 of the 81 orbits across
these views. Its input compares which side of the U/R/F versus D/L/B
split a colour belongs to. Swapping one U and one R centre inside a
visible orbit leaves every input feature identical, although two
stickers now lie on the wrong axis. This shows why raw band distance
is unsuitable as a general axis distance.

We tried mapping membership of each opposite colour pair to the binary
input in turn and summing the three outputs. We also cycled which
depth plays the central role within each triple and averaged those
scores. The latter reads all 72 off-diagonal orbits. This is only a
scoring transformation. No physical turn is lifted from a reordered view.
The models were trained for a different objective. We did no additional
training and made no changes to solver decisions.

## Does the score recognise progress?

We sampled every sixteenth position up to staging on each of the
three native and three neural paths in [uniform20.tsv](uniform20.tsv).
The first column measures how often the score decreased after another
16 turns. At each shared nonzero depth, we also checked which score
favoured the path with the shorter recorded continuation to staging.
The native path won on all three original inputs. A simple baseline
counts misplaced centres after the best assignment of colour axes.
Only strict wins count in the table.

| Score | Progress out of 307 | Shorter path out of 144 | First 384 moves out of 72 |
|---|---:|---:|---:|
| Original band sum | 156 | 74 | 40 |
| Axis recoding | 225 | 104 | 35 |
| Axis recoding with three depth orders | 261 | 106 | 39 |
| Misplaced centres | 203 | 102 | 37 |

These are repeated observations from **three** starting positions.
The apparent success of recoding concentrates late in the path. The
scores might detect a characteristic of one algorithm. They do not
establish whether a model can distinguish siblings in one search.

## Does it help at actual branch points?

We sampled six other 20×20 states from pieces, seed 9301872.
A second review suggested saving real competing branches and checking
outcomes independently of the ranking. We ran a shorter test with a
precise horizon. At each of 15 transitions from forming centre rows to
placing them on faces, we saved the sorted, deduplicated states after
the per-parent cut and before the global width-16 cut. For each state
we obtained the shortest length of the very next face step under its
native phase constraints. The second pass allows either wing sign at
these steps. No label enters the network score.

We compared the original selection, breaking length ties by the cycled
score, and 512 random tie orderings. The hypothetical best looks at
the true next-step lengths on the entire pool, allowing even a longer
prefix. All rows use the same search up to that decision. After the
decision we compare the cheapest prefix plus next step within the
selected set. The original search continues unchanged. We never
add these local savings to estimate a complete solution.


| Max per parent | Candidates over 90 decisions | Network | Random | Best among ties | Best anywhere |
|---|---:|---:|---:|---:|---:|
| 8 | 2,723 | −0.022 | −0.020 | +0.022 | +0.044 |
| 64 | 12,202 | −0.033 | +0.017 | +0.189 | +0.267 |

Entries are mean moves saved at one decision relative to native
selection. The network improved 2, tied 85 and worsened 3 decisions
with the ordinary cap. With the larger cap the counts were 2, 83 and 5.
We would want a different signal before spending on more training.
This test cannot tell whether a predictor of the full remaining path
would help. It is also narrower than the suggested independent rollout
test with different search seeds for ranking and validation.

## Does actual lookahead help?

We then applied the information in the search. With 64 children per
parent, we sorted by prefix length plus the cost of the next face step
at all 15 decisions, keeping 16 and breaking ties in the original order.
The next step still has to find the moves itself. The row searches use
their ordinary width of 50,000, with the same automatic retries as usual.
Here the decisions affect every subsequent pool.

| Case | Ordinary cap 8 | Cap 64 | Cap 64 with lookahead |
|---|---:|---:|---:|
| 1 | 774 | 786 | 773 |
| 2 | 773 | 796 | 777 |
| 3 | 784 | 776 | 781 |
| 4 | 784 | 762 | 769 |
| 5 | 782 | 788 | 778 |
| 6 | 779 | 759 | 762 |
| Mean | 779.33 | 777.83 | 773.33 |

All [18 prefixes](axis-staging.tsv) were replayed on the full cubes.
The average saving of six moves over ordinary staging (0.77%) falls
short of the proposed 5% target of 39. Compared with cap 64 alone,
lookahead saved 4.5 on average and won on three of the six inputs.
This is a research probe in the test build. The default Rust solver
continues to use ordinary selection.

## Does the prefix gain survive the continuation?

We used the first returned prefix of ordinary staging and the first
returned prefix with lookahead. Both start the same neural continuation
with the same weights, width 131,072, up to 4,096 survivors and four
restarts on a failed centre step. Each pair ran on the same spot A100
PCIe. The native reference uses a separate full normal AnyCube solve.
Its own later phases can use several available prefixes. The two hybrids
are scored on the actual words returned, including the prefix. They have
no access to the word found by the reference solve.

| Case | AnyCube normal | Ordinary prefix + neural | Lookahead prefix + neural | Shorter of the two hybrids |
|---|---:|---:|---:|---:|
| 1 | 1,757 | 1,743 | 1,798 | 1,743 |
| 2 | 1,729 | 1,656 | 1,618 | 1,618 |
| 3 | 1,760 | 1,674 | 1,673 | 1,673 |
| 4 | 1,742 | 1,700 | 1,654 | 1,654 |
| 5 | 1,749 | 1,642 | 1,716 | 1,642 |
| 6 | 1,752 | 1,713 | 1,690 | 1,690 |
| Mean | 1,748.17 | 1,688.00 | 1,691.50 | 1,670.00 |

Python and Rust independently checked all [18 answers](axis-full.tsv).
The ordinary hybrid beat normal on 6/6 cases, saving 60.17 moves on
average. The lookahead prefix saved 6 on average but its suffix cost
9.5 more, a net loss of 3.5. The paired bootstrap 95% interval for
lookahead minus ordinary hybrid was [−32.0, +41.33] moves (10,000
resamples of six whole cases, seed 42). This small test does not
resolve which has the better population mean. We keep the original
selection for now.

Choosing the shorter verified word from the two searches saved another
18 moves over the ordinary hybrid, at 74.52 seconds of combined GPU
time per case versus 37.77 for the ordinary continuation. Neither
timing includes staging. The native reference averaged 38.68 seconds
of search on CPU. The last column is a two-search result with no
equal-compute control. It does not isolate a benefit from lookahead.
Even this result is 40.1% away from 1,000 moves as a fraction of its
length. This experiment gives no estimate of the optimal mean.

## Reproduction

Run from the repository root with the usual native tables installed and
the research archive extracted in `$research`. The two pools are large,
so they are included in the archive under `axis/` along with all starts,
prefixes, paired inputs and raw continuations. Search ties and timings
may differ across runs. For deterministic replay of the archived trials,
use `work="$research/axis"` in the second block.

```sh
m=ml/direct444
work=target/axis-pools
python "$m/n_uniform.py" "$work" --seed 9301872 --count 6
RAYON_NUM_THREADS=5 cargo test --release --lib staging:: -- --ignored --test-threads=1
python "$m/n_axis_staging.py" "$work" "$work/axis-staging.tsv" --prepare
```

```sh
python "$m/n_axis_cover.py" "$research/bands.npz" bench/uniform20.tsv target/axis-cover.tsv
python "$m/n_axis_choices.py" "$research/bands.npz" "$work/pools.tsv" target/axis-choices.tsv
python "$m/n_axis_choices.py" "$research/bands.npz" "$work/wide.tsv" target/axis-choices-wide.tsv
python "$m/n_axis_staging.py" "$work" target/axis-staging.tsv
python "$m/n_axis_staging.py" "$work" target/axis-full.tsv --weights "$research" --verify target/release/anycube
```

For a new experiment, generate `solve1.txt` to `solve6.txt` and
`timing1.txt` to `timing6.txt` with the native command
`anycube solve --size 20 --state "$state"`, capturing stdout and stderr
respectively. In each prepared directory (`p1`, `p2`) with a copy of
the model files and geometry, run `n_solve.py --inputs staged20
--variant axes,delay,pool,contacts,bands,joint --width 131072 --keep 4096
--restarts 4` on CUDA to produce the two logs.
