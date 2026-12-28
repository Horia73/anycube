# Scaling direct 4×4×4 search from 9 to 209 million parameters

December 28, 2026. **Normal Anycube won all 100 long comparisons.**
Each input had 100 moves. The shortest verified direct answer across
11 beam attempts averaged **47.08 OBTM**, versus **40.36** for normal
mode. The paired gap was 6.72 moves, with a 95% resampling interval
of 6.30–7.13. Both searches solved all positions. Neither result
establishes the optimal length.

[All solutions and search times](direct444-pieces.tsv) · [GPU measurements](direct444-gpus.tsv) · [Run the solver](../ml/direct444/README.md)

## Main comparison on 100-turn scrambles

At the same beam width of 65,536, the **54.1 M** model improved on the
9.0 M starting model by 2.74 moves on average (95% interval 2.08–3.44).
It gave a shorter answer on 74 positions, tied on 13 and was longer
on 13. Simply continuing to train the original architecture on fresh
walks produced longer answers on average.

| Model | GPU | Mean moves | Range | Below 50 | Mean search seconds |
|---|---|---:|---:|---:|---:|
| Seed, 9.0 M | A100 SXM4 | 53.70 | 44–62 | 8 | 0.591 |
| Control, 9.0 M | A100 SXM4 | 54.64 | 45–69 | 8 | 0.603 |
| Relations, 10.3 M | A100 PCIe | 53.58 | 46–66 | 13 | 0.712 |
| Wide, 54.1 M | H200 NVL | **50.96** | 42–61 | 32 | 0.814 |
| Scale, 208.9 M | H100 SXM | 51.53 | 42–64 | 27 | 2.429 |

The 208.9 M model looked promising on the first 24 calibration cases
(51.29 vs 52.17). On the separate long set it beat Wide on 32, tied on
26 and lost on 42. The mean change was +0.57 moves (95% interval −0.08
to +1.22). This shorter continuation provides no clear evidence of a
quality gain. Different GPUs and training budgets limit the inference
about model size. We would use Wide for the next search experiments.

## Two wider beams per model

| Model | First hold | Best of two | Below 50 after two | Cumulative seconds |
|---|---:|---:|---:|---:|
| Seed | 50.11 | 49.11 | 56 | 3.697 |
| Relations | 50.02 | 49.06 | 56 | 4.659 |
| Wide | **48.61** | **47.67** | 83 | 5.622 |

Wide saved 1.44 moves over Seed at the same two-stage settings (95%
interval 0.97–1.95). Taking the shortest of these six beams per case
gave **47.13**. The five 65,536-wide attempts together saved only
another five moves across all 100 cases. The final direct median was
47, the range was 42–51 and 92 answers were shorter than 50 moves.
Times exclude model loading, final-table construction, network transfer
and independent verification. They cannot establish a speed advantage
over the CPU solver.

In the TSV, columns with suffixes `_1` and `_2` are cumulative results
at width 262,144. The unsuffixed model columns are independent runs
at 65,536. Select the shortest word in columns 4–14, breaking ties by
column order. The `sec_*` columns are cumulative times within each run.

### Is there a 3×3×3 ending?

The neural search uses no reduction phase. **58 of 100** selected answers
end with a wide turn. The mean number of outer turns after the final
wide turn was 1.27 for direct search and 16.73 for normal mode.
The direct solutions spent 45.81 moves through the last wide turn,
compared with 23.63 for normal mode. They spent 22.18 more moves there
and saved 15.46 at the end. These counts describe the returned words.
They do not assign an internal phase to a particular move.

## What changes beyond 40 moves?

The training walks stop at 40 moves. We tested the networks separately
on 4,096 fresh walks, sampling the same trajectories at several depths up
to 100. At depth 20, Wide ranked the actual inverse of the last move first
26.81% of the time. At depth 100 this fell to **4.54%** for Wide and
**4.44%** for Scale. A uniform choice among 27 actions would match 3.70%
of the labels on average.

The mean distance predictions for Wide were 31.62, 31.85, 31.79 and 31.76
at 48, 60, 80 and 100 turns respectively. The model gives similar average
scores to these long walks. The added width did little to change that.
A long walk can reach a state with many short paths home, and reversing
its last move may be a poor first step. The diagnostic measures recovery
of the walk label. Only replayed solution lengths measure solver quality.

[All depth measurements](direct444-depth.tsv) use CPU inference with
`Walks(cube, "cpu").draw(4096, 100, 451550)` and the exported models in
evaluation mode. For each depth, `top1` and `top3` are fractions. The
latter counts targets with fewer than three strictly higher logits.
The other fields are the mean and sample standard deviation of predicted
distance and the mean entropy of the 27-way softmax in nats.

## Which spot GPU buys more training?

[Timing data](direct444-gpus.tsv) · [NVIDIA utilization definition](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)

Using the same 54.1 M training job, the H200 ran 2.33 times as fast
as the A100 PCIe. Its hourly rate was 2.80 times as high. **The A100
delivered 20% more training examples per dollar** in this comparison.
A different spot price can change that ranking.

| GPU | USD/hour | Seconds | Examples/s | Billion examples/USD | Second half examples/s | Break-even USD/hour, second half |
|---|---:|---:|---:|---:|---:|---:|
| A100 PCIe | 0.156 | 41.868 | 400,714 | **9.27** | 409,380 | 0.156 |
| H200 NVL | 0.435 | **17.948** | **934,776** | 7.73 | **975,533** | 0.371 |
| H100 SXM | 0.459 | 19.814 | 846,714 | 6.63 | 892,405 | 0.339 |
| RTX 5090 | 0.345 | 57.260 | 293,002 | 3.06 | 421,073 | 0.160 |

Each row is one interruptible host and one run. We used PyTorch 2.7.1
and NumPy 2.2.6, CUDA 12.6 for the data-centre cards and CUDA 12.8 for
the 5090. The job starts at Relations with Wide's settings, changing
`--steps` to 1024 and `--every` to 512. We measured 16,777,216 examples
in 16,384-example batches. Training time includes initialization,
data generation, model updates, validation and one intermediate save.
It excludes provisioning, file transfer and the last save.

The final column is the highest hourly rate that would match the A100's
second-half examples per dollar. We computed the second half from the
difference between the two cumulative timestamps. It includes the
intermediate save. The 5090 took 37.338 s for its first half and
19.922 s for its second. It edged past the A100 on the latter interval,
while costing more than twice as much per hour. This short run cannot
isolate the cause of the slower start. For search on the same first 24
calibration positions, the 5090 and H200 gave identical words with the
Wide model at width 65,536, averaging 2.685 and 0.848 seconds per case.

### Would filling VRAM help?

On H100 we also tried batches of 65,536 with 256 updates,
`--chunk 2 --every 128` and the same total example count. The largest
sampled GPU memory use rose from **3,955 to 10,181 MiB** while throughput
rose from 846,714 to 860,173 examples/s (**1.6%**). Power approached the
650 W limit in both trials. These are one-second samples. The difference
in speed is small enough to require replication. The larger batch also
makes four times fewer optimizer updates, so throughput alone cannot
establish an improvement in the trained model.

GPU utilization is the fraction of time at least one kernel is running.
It gives no direct measure of the fraction of peak matrix throughput
achieved. Matrix operations, training-walk generation, indexing,
sorting and duplicate checks use different parts of the device.
The reported rates measure these particular jobs.

### Rental estimate

The five experimental spot instances were destroyed after data recovery.
Quoted hourly rates including storage times elapsed rental durations
give approximately **$0.53** in total. This includes setup, training and
evaluation. Traffic and any billing adjustments are separate. No invoice
was available through the scoped API key.

## Short walks

[20 turns](direct444-pieces20.tsv) · [24 turns](direct444-pieces24.tsv)

For each of three models we first tried to solve within the scramble
length. The search used the cache and stopped at its first hit across
holds 0, 1 and 2 at width 65,536. An inverse scramble would always work,
but the search only sees stickers. The known bound need not be optimal.
A dot in a model column means no solution found within that bound.

| Length | Seed | Relations | Wide | Any of the three | Normal within bound |
|---|---:|---:|---:|---:|---:|
| 20 | 62 | 63 | 66 | **68/100** | 3/98 |
| 24 | 11 | 12 | 13 | **14/100** | 1/100 |

We also ran Wide once per position with a 96-move budget, including
cases with a short solution already recorded. This solved all 200.
The direct minimum keeps the shortest of this answer and the three
bounded answers. Normal mode is excluded from that selection.

| Walk | Paired cases | Normal | Wide alone | Direct minimum | Direct shorter / tied / longer | Mean paired change and 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| 20 | 98 | 38.21 | 29.91 | **28.53** | 67 / 3 / 28 | −9.68 [−12.17, −7.11] |
| 24 | 100 | **39.67** | 46.46 | 45.60 | 17 / 1 / 82 | +5.93 [+3.98, +7.77] |

The 20-turn rows use the [prior normal results](direct444-hybrid.md#short-scrambles-direct-search-only).
Cases 83 and 96 timed out. Including both, Wide alone averaged 29.71
and the direct minimum averaged 28.36. On the 24-turn set we ran each
normal case separately with a 60-second timeout. All returned.
`round_*` records the first successful bounded round, starting at one.
`wide_full` and `sec_wide_full` are the 96-move search and its time.

A hybrid could keep the shorter of the direct minimum and normal on
each matched case. That gives **26.15** and **37.51** respectively,
at the expense of running both methods. This is a retrospective
comparison of words. No timing advantage was measured.

## Inputs and search

* The long set consists of lines 701–800 of [the corpus](scrambles-1000.txt)
  counting from one, 100 turns each. Normal mode was rerun on each.
  Lines 417–440 and 441–464 were used to compare search settings.
  These 148 positions and the two 100-walk sets are distinct after fixing
  the DBL corner. The walk sets are reused from the pilot. Use the seed
  938437 and count 100 in `prepare.py` to recreate them.
* Only the sticker state enters the search. No baseline solutions went
  to the GPU. The search has 27 canonical moves, including wide turns,
  and a final table through depth five. Every answer is checked on the
  full 4×4×4. Beam pruning can miss shorter paths. BF16 rounding and
  top-k ties can change results across devices.
* All runs score moves from the parent, with policy weight 0.25, history
  discount 0.65 and up to 12 proposals per parent once pruning begins.
  The fixed comparison uses hold 0, width 65,536, a limit of 96 moves
  and a sorted set of visited fingerprints. The wider searches use a
  cache with one fingerprint per slot, starting from scratch at width
  262,144 in hold 0, then trying hold 1 with a tighter bound. An eviction
  can cause a revisit. The second round retains the shorter solution.
* On the second 24-case calibration set the 10.3 M model averaged
  53.92 with either visited-state implementation. With the cache,
  averaging a mirrored view improved this to 53.00 in 1.31 seconds.
  Doubling width to 131,072 gave 52.21 in 1.28 seconds. We used the
  wider single-view approach on the long set.
* Minima are calculated per row from independent runs. They cost
  multiple searches. A single call to `rounds.py` with `--also-model`
  can save work by tightening the limit across models. Its execution
  order differs from the independent runs in these tables.
* Paired intervals use 10,000 resamples of the position indices with
  replacement and NumPy `default_rng(42)`, with the 2.5th and 97.5th
  percentiles of mean differences. These describe variation across
  positions. Training seeds and hardware were not replicated.

## Training

The [replay model](direct444-hybrid.md) is the common starting point.
All new runs use fresh walks of depth 40, fused AdamW, CUDA graphs and
BF16. The four continuations use `--init`, resetting optimizer state.
The control and relations runs use the same generator settings. Growing
the network also adds training, so the results cannot isolate the effect
of parameter count alone.

| Run | Start | Width × blocks | Parameters | Seed | LR | Steps × batch | GPU |
|---|---|---:|---:|---:|---:|---:|---|
| Control | Seed | 1,024 × 4 | 9,025,564 | 771552 | 0.0007 | 32,768 × 16,384 | A100 SXM4 |
| Relations | Seed | 1,024 × 4 | 10,270,748 | 771552 | 0.0007 | 32,768 × 16,384 | A100 PCIe |
| Wide | Relations | 2,048 × 6 | 54,112,284 | 771554 | 0.00036 | 32,768 × 16,384 | H200 NVL |
| Scale | Wide | 4,096 × 6 | 208,887,836 | 771555 | 0.00016 | 16,384 × 8,192 | H100 SXM |

Relations adds 720 within-face colour comparisons and 496 comparisons
of rotations of corners and wings. The wider models copy the preceding
weights with paired perturbations and initialize any new residual blocks
as identities. See [training instructions](../ml/direct444/README.md#expand-a-model-on-a-cuda-host).
Use `--relations` on all but the control, `--every 4096`, `--chunk 8`
for the first three runs and `--chunk 16` for Scale.

## Reproduce the searches

Run [the preparation script](../ml/direct444/prepare.sh) first. Use a
CUDA host for the beam sizes below. In the directory with the extracted
bundle, models and the indicated lines of the corpus in `test.txt`, run
the following commands. Repeat with the appropriate model names.

```sh
python search.py --model wide.npz --geometry geometry.json --inputs test.txt \
  --limit 100 --device cuda --out fixed --width 65536 --parent-value \
  --budget 96 --history 0.65 --branch 12

python rounds.py --model wide.npz --geometry geometry.json --inputs test.txt \
  --out broad --cache --budget 96 --history 0.65 \
  --stage 0,262144,12,0.25 --stage 1,262144,12,0.25

for n in 20 24; do
  python rounds.py --model wide.npz --geometry geometry.json --inputs "walk$n.txt" \
    --out "bound$n" --cache --budget "$n" --first-hit --history 0.65 \
    --stage 0,65536,12,0.25 --stage 1,65536,12,0.25 --stage 2,65536,12,0.25
done
```

For the 96-move comparison on the short sets, run the first command
with `walk20.txt` or `walk24.txt` and separate output names. To replay
the published solutions using the Rust verifier from the project root,
run the following after preparation.

```sh
awk -F '\t' 'FNR > 1 {
  last = FILENAME ~ /pieces\.tsv$/ ? 14 : 7
  for (i=3; i<=last; i++) if ($i != ".") print $2 "\t" $i
}' bench/direct444-pieces{,20,24}.tsv > target/direct444/pieces-check.tsv
target/release/anycube verify --size 4 target/direct444/pieces-check.tsv
```

## Numeric checkpoint identifiers

The following SHA-256 digests identify the evaluated weights. The large
checkpoint files stay outside Git.

```text
d67010f01bccae19b634c9eaa8c277f38a7678ae8a4a6b4fed2470dcf0809092  seed.npz
6de34db151984dc81c99c09ccc07862640addc50bf0ffc47e71d9ec94cea228e  control.npz
186feb995067f380f987c16e1640d67a4e170f9fd6ab274b070932e7fd31fcbd  relations.npz
0cee569e7a27112fb02b562223a1c1ddfd0154a5d50a73604f97e71bd2747d32  wide.npz
025d1439894c38b886e7838913c2e4c64ef2e4424697954f510cf568feceae91  scale.npz
```
