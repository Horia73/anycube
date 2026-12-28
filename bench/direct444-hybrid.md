# Where direct 4×4×4 search beats normal Anycube

December 28, 2026. **The direct solver wins on short scrambles. Normal
Anycube wins on every one of the 100 long scrambles in the paired test.**
For long scrambles, keeping the normal answer and trying extra searches
saved **33 turns across 200 positions**. Randomly chosen alternatives
saved 30. The evidence supports spending more search time, with little
evidence that neural selection makes a difference at this budget.

All lengths count outer block turns (OBTM), including any proposed first
turn. These are comparisons of solution length. Timings on different
hardware and with different search budgets cannot establish a speed win.
The baseline is Anycube normal mode at `31a9fe0`. The shipped solver is
unchanged. See [setup and single-position commands](../ml/direct444/README.md).

## Short scrambles, direct search only

[14-turn solutions](direct444-short14.tsv) · [20-turn solutions](direct444-short20.tsv)

| Input set | Direct solves | Matched with normal | Normal mean | Direct mean on matched | Direct shorter / tied / longer |
|---|---:|---:|---:|---:|---:|
| 14 turns, lines 101–130 | 30/30 | 30 | 15.70 | **12.57** | 7 / 23 / 0 |
| 14 turns, lines 601–700 | 100/100 | 97 | 16.78 | **12.53** | 21 / 76 / 0 |
| 20 turns, pilot walks | 100/100 | 98 | 38.21 | **29.29** | 65 / 2 / 31 |

The table compares only positions with both answers. The 100-case
14-turn normal batch was stopped after ten minutes without emitting
per-case results. We ran each case individually with a 40-second
external cutoff. Lines 651, 669 and 676 timed out. On the 20-turn set
cases 83 and 96 exceeded 45 seconds each, then 150 seconds on a retry.
Individual runs used one Rayon thread and no internal time limit.

The missing answers cannot reverse either mean comparison. The 97
observed normal answers already total 1,628 moves, versus 1,256 direct
moves across **all 100** in that sample. The corresponding totals for
20 turns are 3,745 in 98 normal answers and 2,910 in all 100 direct
answers. This argument uses only nonnegative lengths. It makes no claim
about which solver would win the five missing pairs.

A scramble length is a known upper bound. Only the resulting sticker
array enters search. The 14-turn sets use the first 14 turns of lines
101–130 and 601–700 of [the fixed corpus](scrambles-1000.txt). The
first set is the project's [existing comparison](shorter-controls.tsv).
The archived Shorter mode averaged 14.47 there. The network improved
three of those answers and tied the other 27. The second sample was
chosen after seeing the first result.

On all 130 positions the network found an answer within 14 moves.
A single A100 beam of width 65,536 with a 64-move budget and a CPU
search with a 14-move budget matched in length on every position. The
CPU search stopped at its first hit. Width 1,024 solved 128 cases,
16,384 solved one more and 65,536 solved the last. Both used hold 0.
On line 117 the network found 14 moves where normal mode used 39.

**All 30 direct answers of 8 to 11 moves are provably shortest.**
We used the [exhaustive check](../ml/direct444/certify.py) with a shared
radius-five set from solved. For an answer of length N, enumerate all
words through N−6 moves from the input. A shorter solution would imply
a shared state. The two sets of fingerprints were disjoint in all 30
checks. All 27 canonical generators and all 24 holds were checked against
the 36 physical turns. No optimality claim applies to the longer answers.

On line 654 normal mode returned 34 moves. The following independent
check rules out any solution shorter than the network's 11 moves.

```sh
python ml/direct444/certify.py --geometry target/direct444/geometry.json \
  --scramble "Lw' Dw2 U2 F' Uw2 B' Bw' Uw' Dw Rw' U' R2 U F" \
  --solution "F' U' R2 U L Rw2 Bw2 R Bw2 B2 Uw"
```

The 20-turn set is the [pilot's fixed set](direct444.md#known-short-paths),
generated with seed 938437. Three beams of width 65,536 in holds 0, 1, 2
averaged 31.26, 30.06 and 29.10 moves cumulatively. The first budget was
64 moves. **62 of 100** final answers used at most 20 moves, including
three shorter than 20. The previous pilot reached the bound on 52 cases
with eight narrower beams and different weights. The archived run with
a soft 800 ms CPU target averaged 38.55 on all 100. Taking the better
of that answer and the new direct result gives 26.64. This is a separate
comparison from the normal runs above.

## Long scrambles, direct search only

[Solutions and cumulative timings](direct444-replay.tsv) cover lines
301–400. Each input has 100 turns. All six searches solved all 100 cases.
The first two rows are independent searches. Rows 3–6 form a new sweep.
Each later stage must improve the best solution by at least one move.

| Model and scoring | Hold | Width | Mean moves | Range | Below 50 | Seconds/cube |
|---|---:|---:|---:|---:|---:|---:|
| Previous model | 0 | 65,536 | 55.41 | 46–68 | 6 | 0.595 |
| Trained on its own solutions | 0 | 65,536 | 55.17 | 45–65 | 5 | 0.591 |
| Add discounted move costs | 0 | 65,536 | 53.56 | 43–60 | 8 | 0.571 |
| Second beam | 0 | 262,144 | 50.14 | 41–56 | 34 | 2.498 |
| Third beam | 1 | 262,144 | 48.96 | 41–54 | 56 | 4.351 |
| Fourth beam | 2 | 524,288 | **47.92** | 41–52 | 81 | 9.104 |

Training alone changed the paired mean by −0.24 moves (95% interval
−1.07 to +0.57). Keeping a discounted sum of earlier move costs at
the same beam width changed it by −1.61 (−2.40 to −0.83). The final
gap to normal mode's **40.30** was +7.62 moves (+7.21 to +8.01).
The [previous seven rounds](direct444-rounds.md) used different inputs.

The direct search has all 27 canonical moves available, subject to beam
pruning. It finishes via a lookup of at most five full-cube moves and
never calls a 3×3 solver. **68 solutions ended with a wide turn.**
There were 0.79 outer turns after the last wide turn on average, versus
16.61 for normal mode. The direct search spent 47.13 moves through
the last wide turn, versus 23.69. That extra work before the ending
more than consumed the saving at the end. Neither solver establishes
optimality on the long scrambles.

## Long scrambles with extra normal searches

[All trials, choices and compacted solutions](direct444-hybrid.tsv).
The hybrid first runs normal mode. If the answer exceeds 40 turns it
runs four extra normal searches and keeps the shortest verified answer.
The network chooses one of 23 other rotations and one of 24 reflections
by lowest estimated distance. It then proposes two first moves on
different axes by averaging probabilities across all 48 views. The
opening comes **after** the scramble. The Rust solver receives that
position and the returned answer includes the opening. The optional
`--compact` step merges compatible turns on the same axis, including
opposite wide turns related by a change of hold.

| Set | Normal | Guided | Guided compact | Random compact | Shorter / tied / longer, guided compact | Calls per method including normal |
|---|---:|---:|---:|---:|---:|---:|
| 301–400, try all four everywhere | 40.30 | 40.11 | 40.10 | 40.14 | 17 / 83 / 0 | 500 |
| 301–400, retry above 40 | 40.30 | 40.14 | 40.14 | 40.16 | 13 / 87 / 0 | 276 |
| 501–600, retry above 40 | 40.51 | 40.35 | 40.34 | 40.35 | 14 / 86 / 0 | 320 |
| Both sets, retry above 40 | 40.405 | 40.245 | **40.240** | 40.255 | 27 / 173 / 0 | 596 |

The first sample was exploratory. Keeping only the two frame trials
alongside normal averaged 40.20, keeping only the openings gave 40.19.
We chose the threshold on these results and simulated it on that sample.
The second sample ran extra searches only on the 55 selected cases.
Compaction was added after the initial analysis. It improved line 396
in the unrestricted run and line 542 in the second sample. No normal
answer shortened from compaction alone. Retaining normal guarantees
no length regressions. The cost averaged 2.98 normal calls per cube.

The random control samples the same kinds of attempts with the same
call budget. It uses seed 444019 separately for each pair of trial types
on the first set, 444029 for frames and 444030 for openings on the second.
The selective compact hybrid saved 0.165 moves per cube against normal
(95% interval 0.105 to 0.230). Against the compact random control it
won 16, tied 169 and lost 15. The difference was −0.015 moves per cube
(−0.080 to +0.050). All intervals use 10,000 paired bootstrap resamples
of positions with NumPy `default_rng(42)` and the 2.5/97.5 percentiles.
They exclude variation from retraining, selection, and new control seeds.

## Training and search settings

The [previous 9,025,564-parameter model](direct444-spot.md) solved 512
separate 100-turn training walks in 58.14 moves on average. Rust verified
all solutions. Mapping the 29,769 steps through 24 holds gave 714,456
training examples. Each transformed move was checked on both endpoint
states. None of the 430 evaluation or 16 validation inputs matched a
replay state after anchoring the DBL corner.

Using the remaining length as an exact target caused all 16 validation
searches to miss at a 96-move budget. We restarted from the seed model.
A one-sided loss only penalizes estimates above the known remaining
length of replayed paths. The policy still learns the moves. This run
used 25,165,824 examples, one eighth from replay and the rest fresh
walks. Validation on lines 401–416 averaged 53.75 versus 53.875 for
the starting model. A second training round with shorter paths and a
separate mixed-walk trial scored 54.56 and 54.69, so we kept the first
successful round.

At each pruned level the cost is the negative log probability of the
move plus 0.65 times the previous accumulated cost. The score is the
parent distance plus 0.25 times that cost. We selected this pair on
the same validation set from six combinations at budget 80. The beam
proposes up to 12 moves per parent once pruning is needed.

An interruptible A100 PCIe 80 GB ran the training and GPU searches.
The final long-scramble round shared the GPU with the short tests.
Reported times include the search and internal checks, excluding setup
and external verification. The rental lasted about 29.4 minutes at
$0.18056/hour with 20 GB storage, approximately **$0.089** before
traffic. The instance was destroyed after copying the results. Only
inference and verification ran on the Mac.

## Reproduce

Use the [setup instructions](../ml/direct444/README.md). Generate
`raw-walks.txt` with the Rust CLI and copy it and the test inputs to the
GPU with the scripts, geometry and previous model as `seed.npz`.

```sh
target/release/anycube scrambles --size 4 --count 768 --length 100 --seed 881912 > target/direct444/raw-walks.txt
sed -n '301,400p' bench/scrambles-1000.txt > target/direct444/test.txt
awk 'NR>=101 && NR<=130 || NR>=601 && NR<=700 {NF=14; print}' bench/scrambles-1000.txt > target/direct444/small.txt
```

On CUDA, the following commands reproduce the training protocol and
long search. The measured replay model has SHA-256
`d67010f01bccae19b634c9eaa8c277f38a7678ae8a4a6b4fed2470dcf0809092`.
BF16 ranking ties and hardware can change the exact answers.

```sh
python search.py --model seed.npz --geometry geometry.json --inputs raw-walks.txt \
  --limit 512 --out self0 --device cuda --width 32768 --parent-value --budget 96 --branch 12
python learn.py --geometry geometry.json --out replay2 --init seed.npz --graph \
  --steps 3072 --width 1024 --blocks 4 --batch 8192 --depth 40 --chunk 16 \
  --every 1024 --lr 0.0003 --seed 881913 --replay self0.tsv --replay-holds 24 \
  --replay-bounds --replay-divisor 8
python rounds.py --model replay2/weights.npz --geometry geometry.json --inputs test.txt \
  --out sweep --device cuda --budget 96 --history 0.65 \
  --stage 0,65536,12,0.25 --stage 0,262144,12,0.25 \
  --stage 1,262144,12,0.25 --stage 2,524288,12,0.25
```

For the 14-turn GPU test use `search.py` with `--inputs small.txt --limit 130
--budget 64 --width 65536 --branch 12 --parent-value --history 0.65`.
For the 20-turn test use `rounds.py` with `--inputs walk20.txt --budget 64
--history 0.65` and stages `0,65536,12,0.25`, `1,65536,12,0.25`, `2,65536,12,0.25`.
For each run supply the geometry, replay model and a new output path.

For the hybrid use `hybrid.py --inputs test.txt --out frames.jsonl` with
the local solver, geometry and replay model. Repeat with `--openings`
and a different output path. For each control substitute `--control SEED`
for the model argument. Use only inputs whose normal answer exceeds 40
for the second sample. The hybrid TSV stores the normal word, eight
raw trials, both compact best answers including normal, and the eight
frame indices or opening moves. For the selective comparison on the
first sample, always use the normal word when its length is at most 40.
The long direct TSV stores six answers and their times in seconds.
The shorter test files include their scrambles. A dot marks an absent
entry. Each source line or walk index is one-based.

To verify every recorded solution, including repeated answers, use
the Rust CLI from the repository root. No weights are required.

```sh
cargo build --locked --release --no-default-features --bin anycube
awk -F '\t' 'FNR>1 {
  last = FILENAME ~ /hybrid/ ? 13 : FILENAME ~ /replay/ ? 8 : FILENAME ~ /short14/ ? 6 : 7
  for (i=3; i<=last; i++) if ($i!=".") print $2 "\t" $i
}' bench/direct444-hybrid.tsv bench/direct444-replay.tsv \
   bench/direct444-short14.tsv bench/direct444-short20.tsv > target/direct444-check.tsv
target/release/anycube verify --size 4 target/direct444-check.tsv
```
