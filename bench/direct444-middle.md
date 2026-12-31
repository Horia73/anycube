# Which middle moves help the complete 4×4×4 solution?

We trained two specialists and compared them on 64 new uniform inputs.
A separate solver for outer turns helped more than replacing the middle
policy. The new search reached **40.250 OBTM** on its own and **39.906**
when we kept the shorter of its solution and the native answer. The
[previous GPU hybrid](direct444-branches.md) averaged 38.359 on a
different sample with a larger search budget. This experiment does not
improve that result.

[Development pilot](direct444-middle-pilot.tsv) ·
[Fresh paired solutions](direct444-middle-fresh.tsv) ·
[Exact reduction witnesses](direct444-middle-labels.tsv) ·
[Paired outer finishes](direct444-middle-costs.tsv)

## A shorter phase can cost moves later

The [G2 study](direct444-teacher.md) found the restricted minimum for all
3,528 training roots. The original verified solution sets the prefix
ending at the last wide quarter turn. G2 allows all outer turns and wide
half turns, with opposite wide turns identified up to a change of hold.
The goal is a reduction with valid 3×3 orientation and permutation parity.
A half turn and a quarter turn each cost one OBTM.

Keeping the original witness when it is shortest leaves 766 changed
paths. On this subset we re-solved the old and new endpoints independently
with the same native six-variant `Effort::FAST` finish. Every returned
suffix solved the physical position.

| Choice on the 766 changed training roots | Prefix | G2 | Outer turns | Total |
|---|---:|---:|---:|---:|
| Original reduction | 11.798 | 12.620 | 16.456 | 40.873 |
| First shorter G2 witness | 11.798 | 11.573 | 18.958 | 42.329 |
| Keep shorter total from both | | | | 40.824 |

The shortest G2 witness improved **23** totals, tied **54** and worsened
**689**. In case 706 a 13-turn middle and a 15-turn finish became 12 and
20. At the same prefix length of 13, this changes 41 to 45. The original
solver had already selected its reductions with the final cost in mind.
This is a diagnostic on selected training cases. The finishes are upper
bounds and the G2 certificates say nothing about unrestricted optimality.

For a fixed prefix, a useful target for ranking a candidate reduction is
its length plus the cost of the best continuation found from that exact
endpoint. The G2 distance is useful for estimating the work left in that
phase. The [separate 1,000-case study](direct444-polish.md) found that
ranking up to eight minimum-length paths by their complete cost saved
0.615 turns compared with taking the first minimum.

## Training on one A100 PCIe per run

Start both runs from the same 5.39M-parameter [opening guide](direct444-opening.md).
Use the same seed, 32,768 AdamW updates, batch size 8,192 and the final
checkpoint. Each update mixes three sources.

* 25% exact distances to a relaxed grouping goal. We ran a complete
  reverse search to depth six with the 21 G2 generators, then sampled
  new states at depth seven. The key stores the three centre partitions
  and all 24 wing mates. It forgets corner identities, centre handedness
  and reduction parity. The 1,509,435 training rows are exact for this
  relaxation. Complete layers store all shortest first moves. The
  sampled layer can miss alternatives.
* 62.5% legal reverse walks at lengths 7–16 with upper-bound distances.
* 12.5% paths from 3,528 training roots. The first run uses all eligible
  middle decisions in the native paths (1,043,856 after reorientation).
  The second uses 42,008 decisions on certified G2 paths in 24 frames
  (1,008,192 after reorientation). We checked that rewinding each G2
  witness from solved preserves the grouping seen by the model. The
  physical labels retain the original centres, wings and corners.

The network has no feature identifying the cost of a particular outer
permutation. Distinct states with the same grouping and parity input
receive identical predictions. The certified labels affect one part of
the training mixture. Neither network certifies the path it proposes.

| Model | Absolute error in remaining middle moves | Next move agreement |
|---|---:|---:|
| Original opening model | 1.0182 | 65.41% |
| Native middle trajectories | 0.9953 | 67.63% |
| Certified G2 trajectories | 0.9278 | 67.39% |

These metrics cover 1,622 decisions on 128 held-out native paths.
Agreement measures imitation of a single witness. Other moves can
be equally good. Training took about 122 seconds per run after startup.

## Full solutions

The direct control uses the opening model, blends into a full-cube
model from depth 15 and switches completely at 25. The adapted versions
replace the middle value and policy on staged positions of even wing
parity from depth 10. The full-cube model can still make wide moves.
A verified bridge joins the two ends of the solution up to eight moves.

The split search collects grouped states through depth 29. It checks all
centres, both wings of each pair, the corner twists, edge flips and the
permutation signs. It keeps the shortest prefix for each distinct
reduced state, launches the outer solver in both directions and charges
each candidate its actual prefix length. The 6.38M outer model uses a
nine-turn lookup. A grouped position is retired even if the parity test
rejects it. The finite beams, per-depth transfer cap of 8,192 grouped
positions and the six-second search deadline can all exclude solutions.

### First 64 development positions

| Configuration | Mean OBTM | Mean warm seconds |
|---|---:|---:|
| Direct control | 45.672 | 0.348 |
| Direct with native middle guide | 44.703 | 0.407 |
| Same guide, handoff at depth 28 | 43.703 | 0.425 |
| Split, original guide | 41.078 | 0.580 |
| Split with native middle guide | 41.016 | 0.664 |

All five runs used width 32,768 with outer width 131,072 where applicable.
We kept the original depth-25 handoff in the matched fresh comparisons.
The later handoff is an exploratory change to the schedule.

### 64 additional uniform positions

All six GPU methods solved 64/64. Each length is the mean over the
same positions. The three components end at the last wide quarter turn,
the last wide turn and the solved cube. We identify the cuts from each
returned word, including in the direct solver.

| Configuration | First | Middle | Outer | Mean OBTM | Mean s | p95 s |
|---|---:|---:|---:|---:|---:|---:|
| Native normal | | | | 40.344 | | |
| Direct control | 12.406 | 16.594 | 14.484 | 43.484 | 1.037 | 1.145 |
| Direct with native middle guide | 11.438 | 16.469 | 14.922 | 42.828 | 1.242 | 1.337 |
| Direct with G2 guide | 11.813 | 15.703 | 15.422 | 42.938 | 1.306 | 1.402 |
| Split, original guide | 11.406 | 13.297 | 15.547 | **40.250** | 1.589 | 1.836 |
| Split with native middle guide | 11.609 | 12.953 | 15.859 | 40.422 | 1.900 | 2.125 |
| Split with G2 guide | 11.594 | 12.906 | 15.984 | 40.484 | 1.995 | 2.230 |

Moving from the direct control to the split control saved 3.234 turns
(95% interval 2.828 to 3.641). It improved 60 cases and tied four at
higher computational cost. Against native normal the split control won
20, tied 28 and lost 16. The estimated saving of 0.094 has a 95% interval
of −0.188 to 0.375.

The G2 specialist shortened the direct control by 0.547 turns (0.250 to
0.859). It lengthened the split control by 0.234 (0.063 to 0.422).
Within the split search, the native and G2 specialists tied on 53 of 64
lengths. The G2 guide saved 0.391 middle moves relative to the original
guide, but added 0.188 in the opening and 0.438 in the finish, subject to
rounding. This is the reason to retain the original split control and
train for downstream cost before scaling the middle guide.

| Additional work using the same logged solutions | Mean OBTM | Shorter / equal / longer vs native |
|---|---:|---:|
| Keep shorter of native and split control | 39.906 | 20 / 44 / 0 |
| Keep shortest of the three split searches | 40.125 | 24 / 27 / 13 |
| Keep shortest of native and all three split searches | 39.844 | 24 / 40 / 0 |

These are retrospective selections. Every chosen word and its source
are in the TSV. The two additional specialist searches saved four
turns in total over native plus the split control on 64 cubes.
The smallest average here still exceeds the 36–37 goal.

## Inputs, timing and checks

The Rust sampler used rejection sampling and independent random bytes.
We excluded the 24-frame orbits of training, validation, development
and earlier fresh roots. Only bare facelets and the checkpoints went to
the evaluation workers. Each case rotates the run order within its pair.
No GPU solver received a reference solution or used a native fallback.
Width was 131,072 with outer width 524,288, and a quota of three wide
quarter turns after move 18. The split control offered an average of
8,439 distinct legal reductions per cube.

The base pair ran on an A100 PCIe 80 GB. The native-label run resumed
after 35 cases on an A100 SXM4 80 GB. The G2 run used an A100 SXM4 40 GB.
The pilot resumed after 50 cases on an A100 SXM4 40 GB. Saved rows are
matched by position, checkpoint hashes and search settings before resuming.
Seconds include search and sticker verification after warm-up. They
exclude model loading, table generation and machine startup. The
experiments match search widths. They have different inference costs and
hardware. Combined results require running all named methods.

The Python audit checks all 96 stickers and replays the reduction
boundaries. The release Rust CLI independently verified 384/384 pilot
rows and 640/640 fresh rows, including native solutions and selections
that reuse verified words. All means count raw returned moves. The
reported intervals use 10,000 paired bootstrap resamples over positions
with seed 42. The comparisons are exploratory.

## Reproduction

The local experiment bundle is `ml/direct444/runs/middle/Cube444-Middle-GPU.zip`.
It includes the original and adapted weights, training arrays, frozen
evaluation inputs, run records and checksums. Extract it into an empty
directory. Use Python 3.11 with NumPy and PyTorch. The GPU tests used
PyTorch 2.7.1, CUDA 12.6 and CuPy 13.6.0. The archive has an offline audit
that requires no GPU.

```sh
shasum -a 256 -c SHA256SUMS
python middle_report.py --pilot --out pilot-check
python middle_report.py --out fresh-check
python middle_certified.py --labels direct444-middle-labels.tsv --out checked.npy
cmp checked.npy optimal.npy
```

From the repository root, `BUNDLE` pointing to the extracted folder,
replay and recompute the endpoint comparison with the native solver.

```sh
cargo run --release --locked --no-default-features --example middle_cost444 -- \
  "$BUNDLE/train.tsv" bench/direct444-middle-labels.tsv > target/costs.tsv
cmp target/costs.tsv bench/direct444-middle-costs.tsv
cargo build --release --locked --no-default-features --bin anycube
target/release/anycube verify --size 4 "$BUNDLE/pilot-check.replay"
target/release/anycube verify --size 4 "$BUNDLE/fresh-check.replay"
```

To repeat the two training runs and fresh evaluations **on CUDA**, use
new filenames in the extracted directory. The stored checkpoints remain
unchanged. The benchmark commands below use the original experiment
weights. Newly trained checkpoints may differ because of GPU arithmetic.

```sh
python middle.py --train train.npy --out repeat-native.npz
python middle.py --train optimal.npy --out repeat-g2.npz
python middle_bench.py --input new.npy --width 131072 --outer 524288 \
  --modes control split --out repeat-base.jsonl
python middle_bench.py --input new.npy --width 131072 --outer 524288 \
  --modes adapt hybrid --out repeat-native.jsonl
python middle_bench.py --input new.npy --width 131072 --outer 524288 \
  --modes adapt hybrid --middle certified.npz --out repeat-g2.jsonl
```
