# Direct 4×4×4 search below 50 moves

December 28, 2026. A seven-round search with the [existing A100 model](direct444-spot.md)
solved **100 of 100 new positions in 48.25 OBTM on average**. The first
round averaged 55.73 moves. Round 4 was the first below 50, with
49.63 moves in 6.39 seconds per cube. The last three rounds together
saved another 1.38 moves per cube and added 7.26 seconds.

[All solutions and timings](direct444-rounds.tsv) · [Code and setup](../ml/direct444/README.md)

The [next experiment](direct444-hybrid.md) trains on verified paths,
changes how the beam ranks moves and tries a hybrid on new positions.

## Average length and cumulative search time

All seven rows include the same 100 cases. The solver retains a new answer
only when it is strictly shorter. “Improved” compares with the preceding
round. “Under 50” excludes solutions of exactly 50 moves. The hold index
specifies the orientation tried in that round.

| Round | Hold | Beam width | Policy weight | Mean moves | Range | Under 50 | Improved | Seconds/cube |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 65,536 | 0.25 | 55.73 | 48–70 | 8 | — | 0.597 |
| 2 | 0 | 262,144 | 0.25 | 51.52 | 44–58 | 25 | 78 | 2.588 |
| 3 | 1 | 262,144 | 0.25 | 50.40 | 44–55 | 39 | 40 | 4.508 |
| 4 | 2 | 262,144 | 0.25 | 49.63 | 42–55 | 50 | 31 | 6.386 |
| 5 | 3 | 262,144 | 0.25 | 49.25 | 42–54 | 57 | 17 | 8.240 |
| 6 | 4 | 524,288 | 0.25 | 48.51 | 42–53 | 75 | 31 | 11.841 |
| 7 | 5 | 262,144 | 0.45 | 48.25 | 42–53 | 80 | 11 | 13.643 |

Relative to round one, 97 solutions improved, 3 were unchanged and
none grew longer. The mean saving was **7.48 moves** (13.4%).
The largest saving was 22 moves on line 278. The final median was
48 and 87 solutions used at most 50 moves.

The archived Anycube default solver averaged **40.57** on the same
positions, a gap of 7.68 moves. Anycube had the shorter solution in every
case. We compare lengths only. The shortest possible solutions are
unknown, so this gap cannot establish how close either solver is to optimal.

For a measure of variation across positions, we resampled 100 row indices
with replacement 10,000 times using NumPy `default_rng(42)`, keeping each
row's results together. The 2.5th and 97.5th percentiles of the sample
means were 47.85–48.64 moves for the final search and 6.74–8.26 moves for
the saving over round one. These intervals describe variation on this type
of input. They exclude hardware and training variation.

## How many outer turns follow the last wide turn?

We counted the single-layer turns after each solution's last two-layer
turn. An outer turn keeps solved centres uniform and paired wings together.
By reversing this suffix from the solved state, the position just after
the last wide turn must already have uniform centres and paired edges.
This describes the moves actually used. It cannot reveal whether a solver
internally chose a phase boundary or could have followed a shorter path.

| Search | Mean wide turns | Mean outer turns at end | Ends on a wide turn | At most 5 outer turns at end | 10 or more |
|---|---:|---:|---:|---:|---:|
| Archived Anycube | 9.42 | 16.90 | 0 | 0 | 100 |
| Direct, seven rounds | 22.10 | 1.83 | 70 | 90 | 9 |

The direct search spent an average of 46.42 moves up to and
including the last wide turn. The archived search spent 23.67.
The extra moves before that point cost more than the saving at the end.
On line 277, just before the neural solver's final move, two centres
were uniform and eight edges were paired. Its 42nd move, `Bw'`, solved
the cube. Anycube used 41 moves, ending with 16 single-layer turns.

## Cost of a larger test

At the measured speed and the same spot price, 1,000 comparable positions
would cost about **$0.34** for four rounds or **$0.72** for seven. At
$0.30/hour, those estimates rise to **$0.53** and **$1.14**. They assume
1.77 and 3.79 GPU hours respectively. They cover search only, excluding
setup, training, data transfer and interruptions.

## Experiment controls

* The settings were fixed before testing lines 201–300 of
  `scrambles-1000.txt`, counting from one. The first 300 positions were
  distinct after normalizing the DBL corner. Each input has 100 turns.
  We checked every input against the archived stickers in `default-results.tsv`.
  Only the resulting sticker array enters search. The GPU received no
  reference solutions. Rust replayed all 700 cumulative answers and the
  100 reference answers. A retained answer can appear in several rounds.
* We used the first 12 positions of the original set to try different
  holds and beam sizes. With width 65,536, the best of 1, 4, 8 and 16 holds
  averaged 54.25, 51.25, 49.92 and 49.67 moves. A single wider search at
  width 262,144 averaged 50.75 moves. Calibration used a budget of 80 per
  attempt. All 240 calibration solutions passed independent replay.
* We reused the same 9,025,564-parameter model for every round. No additional
  training took place. All rounds score moves using the parent state.
  The beam proposes up to 12 moves per parent once a level exceeds its
  width. The first limit is 96 moves. Each later search must beat the
  best answer by at least one move. Changing the hold rotates the cube
  and relabels colours together. The model can rank the same physical
  moves differently in different holds.
* All 27 canonical turns, including wide turns, are available throughout
  the search subject to pruning. A table covers endings of up to
  five 4×4 moves. There is no 3×3 solver call.
  The beam discards paths. Every hit is checked on the actual stickers.
* One interruptible NVIDIA A100 PCIe 80 GB ran the search sequentially with
  Python 3.11.13, NumPy 2.2.6 and PyTorch 2.7.1 on CUDA 12.6. Times include
  search and replay inside the solver. They exclude loading, table setup,
  saving results and independent verification. BF16 ties can change which
  paths survive on another system. The estimated rental cost including
  calibration and setup was **$0.085** at $0.1896/hour for
  26.8 minutes with 20 GB storage. The estimate excludes traffic
  and uses the quoted rate and elapsed time.

## Reproduce

The measured search ran at commit `f99e052`. Later versions add
`--rounds 7` as a shortcut for the same seven stages. The extended
`more/weights.npz` has SHA-256
`e0ceac69670864ef12d96713c1326ccaf41815c18b8c7eb98e1df57bb52b01eb`.
Follow the [setup](../ml/direct444/README.md) to prepare the files.
Extract the scrambles from the repository root.

```sh
sed -n '201,300p' bench/scrambles-1000.txt > target/direct444/test.txt
```

On the GPU, place `test.txt` and `more/weights.npz` next to the extracted
scripts and `geometry.json`, then run the following command. A repeated
invocation with the same settings resumes after the last complete round.

```sh
python -u rounds.py --model more/weights.npz --geometry geometry.json \
  --inputs test.txt --out sweep --device cuda --budget 96 \
  --stage 0,65536,12,0.25 \
  --stage 0,262144,12,0.25 \
  --stage 1,262144,12,0.25 \
  --stage 2,262144,12,0.25 \
  --stage 3,262144,12,0.25 \
  --stage 4,524288,12,0.25 \
  --stage 5,262144,12,0.45
```

After copying the results to `target/direct444/sweep`, compare the final
and initial runs from the repository root.

```sh
d=target/direct444
python ml/direct444/verify.py --dir "$d/sweep/07" --against "$d/sweep/01" \
  --limit 100 --inputs "$d/test.txt"
```

The TSV starts with the source line number, scramble and archived
solution. The next seven columns hold the best answer through each
round. The last seven hold cumulative search times in seconds. To
verify the table without Python or the network weights, use the Rust CLI.

```sh
cargo build --locked --release --no-default-features --bin anycube
awk -F '\t' 'NR>1 {for (i=3; i<=10; i++) print $2 "\t" $i}' \
  bench/direct444-rounds.tsv > target/direct444-words.tsv
target/release/anycube verify --size 4 target/direct444-words.tsv
```
