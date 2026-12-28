# Direct 4×4×4 on a spot GPU

December 28, 2026. A second experiment following the [first H200 run](direct444.md).
We doubled the number of training examples for the 9,025,564-parameter model.
We also tried ranking all proposed moves from a single evaluation of their
parent. The normal Anycube solver is unchanged.

[Per-position results](direct444-spot.tsv) · [Instructions](../ml/direct444/README.md)

The [next experiment](direct444-rounds.md) reuses the extended weights
and measures the effect of progressively wider searches and additional
holds on another 100 positions.

## New positions

We set aside rows 101–200 of `scrambles-1000.txt` before the experiment.
These are 100 more 100-turn scrambles. The GPU received the scrambles
without solutions. The search took only the resulting stickers as input.
We compared the answers to `default-results.tsv` after search and
replayed the reference words and every new solution with Rust.

| Network and scoring | Beam width | Solved | Mean moves | Range | Mean seconds |
|---|---:|---:|---:|---:|---:|
| Original, score children | 16,384 | 100/100 | 59.18 | 47–81 | 1.778 |
| Extended, score children | 16,384 | 100/100 | 57.73 | 44–77 | 1.728 |
| Extended, use parent scores | 65,536 | 100/100 | **55.42** | 44–64 | **0.592** |
| Archived normal Anycube | — | 100/100 | 40.62 | — | — |

With the same search settings, extra training saved **1.45 moves** on
average. The extended model found 60 shorter solutions, 3 ties and 37
longer solutions. Changing the scoring and widening the beam together
saved a further **2.31 moves** and gave a 2.92× speedup over the extended
model's standard search. The counts for that change were 66 shorter, 8
ties and 26 longer. The individual contributions of scoring and width
were not measured on this set.

The final configuration beat the initial network on 71 cases, tied on
two and lost on 27. It found ten solutions of at most 50 moves. Every
archived normal solution was shorter than every neural answer on its
own position. Even choosing the shortest of the three neural answers
per case averaged 53.76 moves. There is still a substantial gap to the
normal solver.

One A100 PCIe 80 GB ran these measurements sequentially after training.
Each used one hold, a 96-move budget, 12 proposals per parent once the
beam fills, a policy weight of 0.25 and the same exact five-move ending.
The timings cover search and solution replay and exclude loading and table
building. All lengths are OBTM. The shortest possible lengths are unknown.

## Original positions

Each row covers 100 positions with one hold. The first three rows used
a limit of 64 moves. The last row used a limit of 96. Means in the last
column include only the cases solved by both networks.

| Group | Beam width | Before solved | After solved | Both | Shorter / tied / longer | Mean change |
|---|---:|---:|---:|---:|---:|---:|
| walk20 | 4,096 | 79 | 86 | 72 | 25 / 36 / 11 | −1.08 |
| walk24 | 4,096 | 58 | 70 | 44 | 26 / 4 / 14 | −1.02 |
| narrow, long scrambles | 4,096 | 34 | 60 | 21 | 9 / 3 / 9 | −0.48 |
| broad, long scrambles | 16,384 | 100 | 100 | 100 | 54 / 7 / 39 | −1.88 |

On the 20-turn walks, 40 new solutions met the known bound, up from 36.
On the 24-turn walks, five met the bound in each run. A walk gives an
upper bound on the shortest solution, so matching its length is not
proof of optimality.

At beam width 16,384 the average fell from **59.83 to 57.95**, with
91 solutions within 64 moves, up from 80. The extended network used
48–71 moves. Picking the shorter answer per case across both runs
averaged 55.71 moves. It still lost every comparison with the archived
40.49-move normal run in the [pilot](direct444.md).

The earlier measurements in this comparison were on an H200. The reruns
used the A100. The fresh comparison above controls the GPU model as well.
Beam pruning and near ties in BF16 can change the selected paths.

## Training and search

We resumed the first experiment's larger network and its AdamW state
at step 65,536. We ran 65,536 more steps with batch size 16,384, for a
total of 2,147,483,648 training examples. Random walks can revisit states.
The seed sequence continued from the next chunk. The new step target
restarted the cosine rate at about 0.0011 after the previous run ended at
0.0002. It decayed to 0.0002 again. This tests additional training with
that schedule. It does not isolate a change in dataset size alone.

The continuation took 675.06 seconds including a short concurrent
calibration job. On the fixed validation walks the mean absolute error
in the estimated walk length fell from 3.311 to 3.275 moves. Accuracy
on the inverse of the labelled last turn rose from 39.12% to 40.27%.
These labels are generated walks. Search quality is evaluated separately.

The interruptible instance cost about $0.186 per hour including 20 GB
of storage. At the quoted rate, 26.6 minutes from allocation to release
amounts to about $0.082 excluding traffic. This is an estimate based on
elapsed time, not an invoice. Four local checkpoint copies were verified
by SHA-256 during the run, including the final checkpoint. We checked
all 56 tensors in the final inference file against the checkpoint.

For the optional search mode, the network predicts both a distance and
a distribution over moves at the current state. The score is the predicted parent
distance plus a penalty proportional to the negative log probability
of the move. We avoid separately predicting the distance at each
proposed child. The saved compute can be spent on a wider beam.

We chose a setting on the first ten positions of the original set using
the original weights. This pilot shared the GPU with training, so its
timings do not enter the fresh comparison.

| Beam | Policy weight | Solved | Mean moves |
|---:|---:|---:|---:|
| 16,384 | 0.10 | 10/10 | 71.7 |
| 16,384 | 0.25 | 10/10 | 63.6 |
| 16,384 | 1 | 10/10 | 67.5 |
| 16,384 | 2 | 10/10 | 71.7 |
| 65,536 | 0.25 | 10/10 | 58.1 |
| 65,536 | 1 | 10/10 | 59.3 |

## Reproducing the comparison

Follow the [setup](../ml/direct444/README.md) and retain the larger
pilot model in `run2` (both `weights.npz` and `resume.pt`). From the
repository root, extract the new
inputs and add them to the upload alongside the bundle and checkpoint.

```sh
sed -n '101,200p' bench/scrambles-1000.txt > target/direct444/fresh.txt
```

On a CUDA host, run the following in the extracted directory. When
resuming an interrupted continuation, use the most recent trusted
`more/resume.pt` and keep `--steps 131072`.

```sh
python learn.py --geometry geometry.json --out more --resume run2/resume.pt \
  --graph --steps 131072 --width 1024 --blocks 4 --batch 16384 --depth 40 \
  --chunk 16 --every 2048

run_direct444_search() {
  python search.py --geometry geometry.json --device cuda --branch 12 --limit 100 "$@"
}
run_direct444_search --model more/weights.npz --width 4096 --budget 64 \
  --inputs long.txt walk20.txt walk24.txt --out narrow
run_direct444_search --model more/weights.npz --width 16384 --budget 96 --inputs long.txt --out broad/long
run_direct444_search --model run2/weights.npz --width 16384 --budget 96 --inputs fresh.txt --out old/fresh
run_direct444_search --model more/weights.npz --width 16384 --budget 96 --inputs fresh.txt --out extended/fresh
run_direct444_search --model more/weights.npz --width 65536 --budget 96 --inputs fresh.txt --out parent/fresh --parent-value
```

After downloading the results to `target/spot`, from the repository root
compare both runs on the same positions. A negative mean change is better.
The `paired` counts compare lengths only where both runs found a solution.

```sh
python ml/direct444/verify.py --dir target/spot/extended --against target/spot/old \
  --inputs target/direct444/fresh.txt --limit 100
python ml/direct444/verify.py --dir target/spot/parent --against target/spot/extended \
  --inputs target/direct444/fresh.txt --limit 100
```

Each row of `direct444-spot.tsv` holds one position per comparison,
indexed from zero within each group. `before` and `after` use the same
search with the original and extended weights. `parent` uses the extended
weights and a wider beam with parent scores. `reference` holds the normal
result from the first experiment for the original long set and the archive
reference for the fresh set. Dots mark omitted runs and dashes mark misses.
The final three columns give search time in seconds. To replay all words
from the table without model weights, use the Rust CLI.

```sh
awk -F '\t' 'NR>1 {for (i=4; i<=7; i++) if ($i!="." && $i!="-") print $3 "\t" $i}' \
  bench/direct444-spot.tsv > target/spot-words.tsv
target/release/anycube verify --size 4 target/spot-words.tsv
```
