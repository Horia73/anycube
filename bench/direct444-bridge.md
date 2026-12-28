# Direct 4×4×4 search and neural continuations

December 28, 2026. **We did not reach 37–38 moves on average.**
On 100 new 100-turn scrambles, direct search with the new scoring rule
averaged **50.71** moves. The best of five neural continuations with
Rust prefixes averaged **40.09**. Anycube normal averaged **40.23**
and full **39.60**. Keeping the shortest answer across the three CPU
modes and all five continuations gave **39.54**. Just five turns in
total came from adding those beams to the CPU pool. These results
measure length in OBTM. They establish neither optimality nor a speedup.

[All 100 test cases](direct444-bridge.tsv) · [24 calibration cases](direct444-bridge-val.tsv) · [Setup and commands](../ml/direct444/README.md)

## Direct search from stickers alone

The 54.1 M network has a value head and a policy over 27 turns. We
tested whether to penalize paths where it recommends immediately undoing
the incoming move. If the probability on that inverse is p, add
`R * max(0, log(27 * p))` to the move cost. The policy weight scales
the result. This uses the same forward pass as scoring the next move.
It requires no reduction path or native final solver.

| Attempt at width 65,536 | Mean | Range | Shorter / tied / longer vs normal |
|---|---:|---:|---:|
| Wide, existing rule | 51.44 | 44–59 | 0 / 0 / 100 |
| Wide, R = 0.5 | 50.71 | 44–58 | 0 / 0 / 100 |
| Shortest of the two | 50.45 | 44–58 | 0 / 0 / 100 |

Against the existing rule on the same positions, the new rule found
**35 shorter, 49 equal and 16 longer** answers. It saved 0.73 moves
on average (95% interval 0.34–1.14). The earlier [47.08 result](direct444-pieces.md)
used eleven attempts on a different set, including larger beams. This
comparison keeps the model, width, inputs, hold and branch count fixed.

All four calibration attempts solved 24/24 at width 32,768. With policy
weight 0.25 and history discount 0.65, the original rule averaged 52.92,
R = 0.5 averaged 52.83 and R = 1 averaged 53.54. With R = 0.5, discount
0.85 and weight 0.45 the mean was 53.83. We chose the best of the three
new configurations before evaluating direct Wide on the 100 test cases.
To reproduce `new_direct`, append `--reversal 0.5` to the `wide_direct`
command below and change its output path. The earlier mixed-model
diagnostic is stored separately in `direct`.

Intervals use the 2.5th and 97.5th percentiles of mean paired changes
over 10,000 resamples of the positions, with NumPy `default_rng(42)`.
They quantify variation across cases for these runs. They omit model,
hardware and configuration selection uncertainty.

## Hybrid search on the same positions

| Method | Mean OBTM | Range | Shorter / tied / longer vs normal |
|---|---:|---:|---:|
| Normal | 40.23 | 38–42 | 0 / 100 / 0 |
| Wider CPU search | 40.11 | 38–42 | 12 / 86 / 2 |
| Full | 39.60 | 38–41 | 51 / 48 / 1 |
| First inverse beam | 40.93 | 38–43 | 9 / 40 / 51 |
| First forward beam | 41.05 | 38–43 | 11 / 27 / 62 |
| Best of both directions at two widths | 40.26 | 38–42 | 22 / 59 / 19 |
| Inverse with one extra level of paths | 40.34 | 37–42 | 24 / 44 / 32 |
| Best of the five hybrid attempts | **40.09** | 37–42 | 27 / 58 / 15 |
| Normal, wider and the five attempts | **39.88** | 37–42 | 29 / 71 / 0 |
| All three CPU modes and the five attempts | **39.54** | 37–41 | 53 / 47 / 0 |

All rows solved 100/100. The first inverse attempt was chosen on the
calibration set. It lost to normal by 0.70 moves on average (95% interval
0.50–0.91). The larger combinations are exploratory. Some were added
after seeing earlier results on this set.

**Without complete native answers**, the five hybrid attempts averaged
0.14 moves shorter than normal. The interval for that saving was −0.02 to
0.30. They tied the mean of taking the better of normal and wider
on every position, with 18 wins, 64 ties and 18 losses. Full still won by
0.49 moves on average. The interval includes zero, and all five attempts
still depend on reduction paths.

**With complete native answers**, the first two CPU modes already save
14 turns in total over normal. Adding the five hybrid attempts saves 21
more turns on 18 cases. Against full, the other CPU modes improve one
case and the hybrid adds five one-turn wins. All methods together give
one solution of length 37 and seven of length 38. The target of **37–38
on average** is still out of reach in these runs.

### A 37-move example

On test case 41 (line 42 of the scramble file), all three native searches
gave 38. The inverse beam with the extra pool found the following
37-turn answer. It is an upper bound. We singled this case out after
testing. The same word also appeared on CPU with the five-attempt command
at an initial width of 1,024.

```text
R' Uw2 R2 L2 D2 Rw' D2 F2 Fw L2 B' Rw' D' Rw2 U R Uw2 L2 D L U D2 L Uw2 L2 F L R' D' L' B' L2 D L2 U F U'
```

Replay the recorded answer without a model from the repository root.

```sh
awk -F '\t' '$1 == 41 {print $2 "\t" $13}' bench/direct444-bridge.tsv > case41.tsv
target/release/anycube verify --size 4 case41.tsv
```

## What goes into the search

All 100 test scrambles have 100 moves. After combining commuting turns and
cancellations with `Frames.compact`, the lengths range from 73 to 98.
The test cases and 24 calibration cases are distinct up to rotation and
are absent from the project's original 1,000 positions. These are random
walks. The scramble length is an upper bound on the solution length.

The direct solver starts with the stickers alone. The hybrid gets partial
paths from [a Rust example](../examples/prefix444.rs) that exits before
the final native 3×3×3 search. It exports the original facelets and each
path in the original frame. For every path it checks the centre blocks
and paired edges. The standard and wider pools jointly provide 26,273
distinct words across the test set, from 9 to 1,782 per case. Adding an
extra level to the wider pool increased the union to 266,871 distinct
starting words. The minimum length stayed the same in all 100 cases,
averaging 23.11. Each beam counts the full starting word and admits it
at its actual depth. The beam can still propose all 27 canonical
4×4×4 turns, including wide turns. The finish table covers up to five moves.

* **Inverse** starts from the endpoints as supplied. The uniform centres
  fix a colour frame. Two ordered stickers on each corner or wing determine
  that piece's rotation. We invert the resulting permutation, solve in
  that direction, and map the reversed answer back through its final rotation.
  Inversion is disabled when centres are split across faces.
* **Forward** removes the final move of every path and deduplicates
  before continuing. At width 65,536, in 79 of the 100 solutions the state
  just after the final wide turn matched one of the exported endpoints
  up to rotation. The other 21 reached a different endpoint. Only 39 matched
  a starting word literally. This distinction matters when adjacent turns
  commute or change the hold.
* **Mixed model diagnostic** (column `direct`) uses width 16,384, hold 0 and a budget of
  80 moves. It solved 78/100 at a mean of 68.40 on those 78. None beat
  normal. This model was trained for the end of the search. The
  [wider model](direct444-pieces.md) solved all 100 of these same positions
  from scratch, with a larger search budget.

### Choosing the model and directions

All network fitting ran on a rented GPU. We trained a 9,025,564-parameter
residual network from scratch for 49,152 updates of 8,192 examples, with
no solutions or benchmarks in the training stream. Three quarters of
training walks begin with a random 14–24 outer turns. The remainder
are unrestricted from the start. When possible, two reference centre
stickers define the network input colours. Sticker replay always uses
the original colours.

On the [24 calibration cases](direct444-bridge-val.tsv), normal averaged
40.33. At width 65,536, inverse averaged 40.875, forward with one move
removed 41.25, forward on intact endpoints 41.29, and forward with three
removed 41.96. All four solved every case. We selected inverse as the
primary attempt and trimming one move as its forward companion before
running either hybrid on the test set. The mixed model used directly
solved 20/24 at 70.25 on hits.

The primary inverse attempt on the 100 test cases averaged **40.93**.
At that same width, changing one part of the run gives two checks.

* With the previous 9 M seed network on exactly the same paths, the mean
  was 41.28. The new model won 33, tied 58 and lost 9, saving 0.35 moves
  on average (paired 95% interval 0.17–0.55). Training duration, targets
  and colour handling differ. This comparison measures their combined effect.
* With the new model but only the normal prefix pool, the mean was 41.20.
  Combining the two pools saved 0.27 moves on average (0.11–0.44).
  Once both complete native answers are also available, the old and new
  inverse attempts yield 40.05 and 40.04 respectively. The model advantage
  narrows to just one turn in total under that selection rule.

The 262,144-wide inverse search averaged 40.59 on the two original pools.
Adding the third pool lowered that to 40.34, with 23 wins, 74 ties
and three losses. It processed about ten times as many starting paths.
The extra-pool calibration run used width 65,536 and averaged 40.83.

### Cost and verification

Training the mixed model took 620.155 seconds on an interruptible
RTX 3080 Ti at 0.09056 USD/hour including storage, about **0.016 USD**
for the timed training loop. It processed 402,653,184 examples. The
subsequent direct experiments reused existing weights. The estimate
across this round's nine leases was **0.147 USD**. It includes
provisioning and interrupted attempts. We multiplied each duration by
its last quoted hourly rate, including stopped time in the estimate.
It excludes network fees, billing adjustments and earlier studies.
All leases were released. No invoice was available to the scoped key.

The independent Rust verifier replayed all 1,278 recorded test answers
and 260 calibration answers on the original positions. Repeated answers
across columns count once per recorded attempt. The test corpus has
22 misses and the calibration corpus four, all in the mixed direct
diagnostic.

### Reproduce the comparison

Follow the [setup, training and single-input commands](../ml/direct444/README.md).
Use seed 4440811 and count 24 for calibration, then seed 4440812 and
count 100 for testing. The normal CPU answers were recorded before
the prefix refactor. A rerun after it returned the same 100 words.

```sh
exe=target/release/anycube
export RAYON_NUM_THREADS=5
"$exe" bench test.txt --parallel --mode normal --out normal.tsv
"$exe" bench test.txt --parallel --mode normal --n2 50000 --k3 50000 \
  --joint-nodes 120 --out wider.tsv
"$exe" bench test.txt --parallel --mode full --out full.tsv
```

The recorded full run used ten consecutive batches of ten cases. Full
has a shared node budget, so scheduling can affect the particular answer.
For the GPU runs use the separate files listed in the setup. The only
test data uploaded were scrambles and partial paths. No complete native
solutions were provided to the network. The direct script takes
scrambles, converts them to stickers and has no path input.

```sh
python search.py --model mixed/weights.npz --geometry geometry.json \
  --inputs test.txt --limit 100 --out direct --device cuda --parent-value \
  --cache --history 0.65 --budget 80 --width 16384 --branch 12
python search.py --model wide.npz --geometry geometry.json \
  --inputs test.txt --limit 100 --out wide_direct --device cuda --parent-value \
  --cache --history 0.65 --budget 96 --width 65536 --branch 12
python bridge.py --model mixed/weights.npz --geometry geometry.json \
  --inputs test.txt --prefixes test.prefixes --prefixes test.wide \
  --out four --device cuda --portfolio --width 65536
python bridge.py --model mixed/weights.npz --geometry geometry.json \
  --inputs test.txt --prefixes test.prefixes --prefixes test.wide \
  --prefixes test.extra --trim 0 --inverse --width 262144 --device cuda --out extra
```

To reproduce individual columns, replace `--portfolio` with
`--trim 0 --inverse` or `--trim 1`. All attempts use hold 0. The suffix
`4` denotes four times the original width, or 262,144. The `base` control
omits `--prefixes test.wide`. The `seed` control replaces the model with the
[previous seed weights](direct444-pieces.md). Both use inverse and the
initial width. Neither control is used to pick a final answer. The combined
command reuses one model and finish table. Each recorded attempt ran
independently.

In the TSVs, cases are zero-based. A dot marks a miss. The last three
pairs of columns in the test file give the selected source and length
for the five hybrid attempts, those five plus normal and wider, and those
five plus all three native modes. Equal lengths keep the first candidate
in column order. Per-case times in seconds exclude neural setup, prefix
generation, transfer and independent verification for the GPU rows. Some
direct and hybrid runs overlapped on one GPU. CPU rows include concurrent
work on other cubes. Only lengths are comparable.

```sh
awk -F '\t' 'FNR > 1 {
  last = FILENAME ~ /-val\.tsv$/ ? 13 : 15
  for (i=3; i<=last; i++) if ($i != ".") print $2 "\t" $i
}' bench/direct444-bridge.tsv bench/direct444-bridge-val.tsv > replay.tsv
target/release/anycube verify --size 4 replay.tsv
```

The mixed model has SHA-256
`2c14ca6da1a9aff7f593440ee00cf0caf787f90dddb1fc68650675464ab92e66`.
The wide network uses the [earlier weights and training recipe](direct444-pieces.md).
