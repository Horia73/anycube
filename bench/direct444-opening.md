# Learning the opening of a 4×4 solution

The best direct search on 128 uniform development positions averaged
**43.8516 OBTM** at width 131,072. The same setup averaged
**43.7812** on 64 new uniform inputs. The earlier
[standalone hybrid](direct444-branches.md) remains ahead at **38.359375**
on the development set. Its measured mean was 7.864 seconds on an H200.
No direct run improved an individual hybrid solution on those 128
positions. The 36–37 goal remains open.

[Development solutions](direct444-opening.tsv) ·
[Fresh solutions](direct444-opening-fresh.tsv) ·
[Next-move agreement](direct444-opening-agreement.tsv) ·
[Training code](../ml/direct444/opening.py) ·
[Evaluation](../ml/direct444/opening_bench.py)

OBTM counts an outer or two-layer turn as one move, including a half turn.
Whole-cube rotations are free. All solution lengths are upper bounds for
individual positions. We have no optimality certificate for these inputs.

## What changes with more training positions?

The opening model has 5,393,693 parameters. Each row uses the same seed,
32,768 updates of 8,192 examples, a 15-turn guide, a width of 32,768
and the same late-turn rule. The three nonempty real sets are nested
by starting position. A solved suffix supplies context to some walks.
Hard examples supply move preferences. The zero row uses generated walks
throughout training, including the suffix. All rows use the same old
network after the opening. The zero row sees verified paths during
validation only, with a fixed stopping step.

| Real inputs | Teacher mean | Validation match | Development match | Solved | Mean OBTM |
|---:|---:|---:|---:|---:|---:|
| 0 | — | 48.45% | 45.53% | 128/128 | 51.984 |
| 256 | 41.082 | 47.92% | 44.41% | 128/128 | 52.125 |
| 1,024 | 41.063 | 48.84% | 44.64% | 128/128 | 51.680 |
| 3,528 | 41.039 | 49.44% | 46.08% | 128/128 | 51.711 |

Match counts the top move on eligible early states along one verified
path. The validation set has 1,515 such decisions and the development
set has 1,799. A different move can be just as good. The old network
matches 36.63% and 33.02% respectively.

* Going from zero to 3,528 real inputs saved 0.273 moves (95% interval -0.414 to 0.969, 48 wins, 32 ties and 48 losses).
* Going from 256 to 3,528 saved 0.414 moves (95% interval -0.172 to 1.000, 51 wins, 35 ties and 42 losses).
* Going from 1,024 to 3,528 saved -0.031 moves (95% interval -0.664 to 0.602, 46 wins, 39 ties and 43 losses).
* Keeping 3,528 inputs and doubling the updates to 65,536 saved 0.656 moves (95% interval 0.070 to 1.234, 46 wins, 53 ties and 29 losses).

With the same 32,768 updates we also tested the longer handoff on the
two extremes. Both of these solvers ran on the same A100 PCIe.

| Search | Solved | Mean OBTM | Best | Mean s | p95 s |
|---|---:|---:|---:|---:|---:|
| Synthetic only | 128/128 | 46.1328 | 39 | 0.350 | 0.406 |
| 3,528 inputs plus synthetic | 128/128 | 46.0781 | 39 | 0.349 | 0.407 |

Adding the 3,528 inputs to the longer handoff saved 0.055 moves (95% interval -0.547 to 0.649, 42 wins, 39 ties and 47 losses).
Keeping the same 3,528-input checkpoint and extending the handoff from
turn 15 to turn 25 saved 5.633 moves (95% interval 4.961 to 6.305, 112 wins, 9 ties and 7 losses). This is the larger
effect in these matched trials.

These paired percentile intervals use 10,000 resamples of common solved
positions with seed 42. A negative saving means a longer solution.
They cover variation across inputs for the fitted models. Each
configuration has one training seed and the comparisons are exploratory.
These runs cannot identify a minimum data requirement.

## Does a shorter demonstration help?

We took the 128 shortest paths in default-results.tsv and matched the
same starting states in n3-2000-results.tsv. The first solver gave a shorter
answer on 125 of them. Each training run used 32,768 updates and a
15-turn guide. Both networks were tested on the same 128 development positions,
all disjoint from the training set.

| Search | Solved | Mean OBTM | Best | Mean s | p95 s |
|---|---:|---:|---:|---:|---:|
| Teacher mean 42.547 | 128/128 | 52.2344 | 39 | 0.351 | 0.401 |
| Teacher mean 39.078 | 128/128 | 51.7969 | 39 | 0.347 | 0.395 |

Using the shorter set saved 0.438 moves (95% interval -0.180 to 1.047, 50 wins, 49 ties and 29 losses).
The teacher settings differ and the selection favours the first solver.
This tests two concrete sets of examples. It leaves the effect of replacing
them with certified shortest paths unknown.

## What changed in the search?

The [earlier direct search](direct444-pair.md) predicts moves and distance
to the whole solved state. The additional network sees centre equality,
opposite-colour groups, matching wing pairs and wing parity. It omits
corner identities. It estimates the next move and the two distances
through the last wide quarter turn and through the last wide turn.
Those targets describe a particular route. They can overestimate the
shortest distances. The 25-turn guide uses the opening network alone
for 15 moves and blends it with the original network over the next ten.

The search keeps the full 4×4 position throughout. With the quota active
it allows at most three wide quarter turns **after move 18**. Outer turns
and wide half turns remain available. A final exact lookup can close
a gap of up to eight moves. No separate 3×3 solver is required. Each
attempt has a 76-turn cap and a five-second deadline checked by depth.
A width limit can discard every short path, so success on these samples
gives no completeness guarantee.

### Final model on an A100 SXM4

| Search | Solved | Mean OBTM | Best | Mean s | p95 s |
|---|---:|---:|---:|---:|---:|
| Old model, three late turns | 128/128 | 60.5625 | 49 | 0.451 | 0.526 |
| New guide for 15 turns | 128/128 | 51.0547 | 39 | 0.337 | 0.393 |
| Gradual handoff through turn 25 | 128/128 | 45.5156 | 39 | 0.333 | 0.383 |
| Old model, no quota | 128/128 | 53.5469 | 46 | 0.381 | 0.430 |
| New guide for 15 turns, no quota | 128/128 | 50.8828 | 39 | 0.330 | 0.385 |

The change from the old quota solver to the gradual handoff saved
15.047 moves (95% interval 14.078 to 15.992, 128 wins, 0 ties and 0 losses). That change includes both the model and
the way it is used. Without a quota the 15-turn guide saved
2.664 moves (95% interval 1.883 to 3.438, 89 wins, 6 ties and 33 losses). Native AnyCube averaged 40.28125
on the same inputs.

### Width and repeated orientations on an A100 PCIe

| Search | Solved | Mean OBTM | Best | Mean s | p95 s |
|---|---:|---:|---:|---:|---:|
| One run at 32,768 | 128/128 | 45.5156 | 39 | 0.342 | 0.394 |
| One run at 131,072 | 128/128 | 43.8516 | 39 | 1.051 | 1.151 |
| Best of four runs at 32,768 | 128/128 | 43.8516 | 39 | 1.375 | 1.536 |

The repeated search uses orientations 0, 7, 13 and 19. Its time sums
all four attempts. Width and restarts have the same nominal slot
budget, with different measured runtimes. Widening the search saved
1.664 moves (95% interval 1.273 to 2.094, 71 wins, 56 ties and 1 loss). The first wide search and the best-of-four
differ on 78 positions. All times exclude one-time initialization and include misses.
Separate leases can differ in speed.

In separate diagnostic runs we counted how often the beam kept the exact
position on one known hybrid path. At turn 5 the old quota solver retained
6/128, the full opening guide 20/128 and
the wider guide 37/128. At turn 10 the counts were
0, 8 and 13.
Other short paths may still exist after the reference path is lost.

## Independent positions

We sampled 64 uniform inputs after freezing the full model and the
solver settings. Starting positions are disjoint under the 24 frame
changes from the training, validation and development sets in this experiment.
The Rust default solver averaged 40.390625 moves. We did not run
the H200 hybrid on these positions.

| Search | Solved | Mean OBTM | Best | Mean s | p95 s |
|---|---:|---:|---:|---:|---:|
| Old model, no quota | 64/64 | 53.7344 | 47 | 0.386 | 0.433 |
| Full guide and 32,768 slots | 64/64 | 45.7812 | 41 | 0.338 | 0.377 |
| Full guide and 131,072 slots | 64/64 | 43.7812 | 36 | 1.060 | 1.153 |

The wide search reached 36 moves on one position and finished all 64.
The change from the old unrestricted solver to the gradual handoff saved
7.953 moves (95% interval 6.766 to 9.172, 58 wins, 1 tie and 5 losses). Widening that search then saved
2.000 moves (95% interval 1.406 to 2.641, 36 wins, 26 ties and 2 losses). The wider search ran on a separate A100
PCIe lease. Each nonempty solution in both sets passed Python sticker
replay and a second check using Rust.

## Where the direct search spends moves

For each solution let Q be the index of its last wide quarter turn and W
the index of its last wide turn of any kind. Count from one and use zero
for a missing index. The three lengths below sum to the full length.
These boundaries are read from the completed solution. The direct
solver chooses moves on the full cube throughout.

| Sample | Solver | Through Q | After Q through W | After W | Total |
|---|---|---:|---:|---:|---:|
| Development, 128 | Direct, width 131,072 | 12.383 | 17.250 | 14.219 | 43.852 |
| Development, 128 | Native AnyCube | 12.305 | 11.305 | 16.672 | 40.281 |
| Development, 128 | H200 hybrid | 14.031 | 12.547 | 11.781 | 38.359 |
| Fresh, 64 | Direct, width 131,072 | 11.344 | 15.891 | 16.547 | 43.781 |
| Fresh, 64 | Native AnyCube | 12.047 | 11.531 | 16.812 | 40.391 |

On 60 of 64 fresh positions the direct solver spent more turns between
Q and W than native AnyCube. The mean excess there was 4.359 moves
(paired 95% interval 3.484 to 5.344). Earlier and later moves together
offset 0.969 of that excess. This points to a useful training target
for positions between Q and W, though the positions reached at Q
and W depend on the entire search. Improving one part may extend another.

The wide solver used no wide quarter turn after move 18 in 124 of 128
development cases and all 64 fresh cases. Four development solutions used
two. The allowance of three is a ceiling. It can affect the search even
when the winning route leaves it unused.

Recompute the means from the files inside the archive with Python.

```python
import csv
from statistics import mean

def split_word(word):
    moves = word.split()
    q = w = 0
    for i, turn in enumerate(moves, 1):
        if "w" in turn:
            w = i
            if "2" not in turn:
                q = i
    return q, w - q, len(moves) - w

for sample in ("answers", "fresh"):
    with open(f"evidence/{sample}.tsv") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    for mode in ("wide", "native", "single"):
        if mode in rows[0]:
            parts = [split_word(row[mode + "_word"]) for row in rows]
            print(sample, mode, [mean(column) for column in zip(*parts)])
```

## How many examples come from one position?

Of 4,072 checked examples, 128 are reserved for validation. A cap of 42
moves leaves 3,528 training positions with 144,787 recorded turns.
One path loses a move when expressed with canonical moves. The table
uses canonical training lengths rounded to three decimals.
Only 34 solutions use at most 38 moves. Three use 37 and none use 36.
The teacher settings and the selection policy explain these counts.
The distribution of optimal distances is still unknown.

A length-36 shortest path has 36 nonempty suffixes ending at the goal and
666 nonempty contiguous segments between its original endpoints. A shorter
connection for any segment would also shorten the entire solution. If the
full path is provably within k moves of optimal, so is each segment.
The segments are correlated, and only one has length 36. Learning from arbitrary segments requires representing both endpoints
or a suitable relative state.
For the 3,528 recorded paths there are 3,044,839 such segments before
deduplication and 21,307 of length exactly 36. Their lengths are upper
bounds, including those of the suffixes.

Using 24 orientations gives 84,672 views of the training paths.
There are 1,017,576 eligible opening decisions through the last wide
quarter turn. The old network disagrees with 641,916 of them.
Each real-data batch replays 256 disagreements. The other 7,936
examples come from reverse walks. Half of the generated prefixes use
a suffix from the bank. This mostly synthetic training mix can dilute
the effect of additional real trajectories.

The native generator produced 3,072 paths in about 364 wall seconds
with five CPU workers, averaging 41.489 moves before filtering.
At that rate 10,000 raw inputs take about 20 minutes. At the measured
7.864 s per input, 10,000 runs of the stronger hybrid take about
21.8 H200 hours. These are throughput projections for generating
solutions, excluding training, filtering and any proof of optimality.

A useful next experiment would compare the same 1,000 then 10,000
inputs with different teachers. Balance the training loss across
depths, supervise pairs of intermediate states and evaluate the final
length at a fixed search budget. Keep hard positions even when a teacher
finds only a long path. Repeating the experiment with several seeds
would help separate data effects from run-to-run variation.

## Reproduce the trials

The local archive contains the arrays, training logs, model files, raw results,
geometry, CUDA helpers and Python sources. Work in a fresh extraction. Use
Python 3.11, NumPy and PyTorch 2.7.1. GPU runs used CUDA 12.6 and
cupy-cuda12x 13.6.0 with the pip-installed NVRTC library on LD_LIBRARY_PATH.
Replaying the recorded solutions and computing the summaries requires only
CPU PyTorch and NumPy.

```sh
shasum -a 256 -c SHA256SUMS
python opening_data.py --source data/new.tsv data/default-results.tsv \
  --exclude inputs.npy --out regenerated \
  --study data/default-results.tsv data/n3-2000-results.tsv
for file in train valid t256 t1024 shorter longer
do
  cmp "bank/$file.npy" "regenerated/$file.npy"
done
python opening_report.py --runs records/core records/volume records/quality \
  records/width records/control --out replay
python opening_fresh.py --answers records/quality/new.jsonl \
  --wide records/control/new.jsonl --out replay
for file in answers.tsv agreement.tsv summary.json fresh.tsv fresh.json verify.tsv fresh-verify.tsv
do
  cmp "evidence/$file" "replay/$file"
done
anycube verify --size 4 replay/verify.tsv
anycube verify --size 4 replay/fresh-verify.tsv
```

The last two commands use the Rust binary from this repository on PATH.
The archive includes the exact new inputs and their solutions. To regenerate
similar training paths, the native run used the first 3,072 entries of
`anycube scrambles --size 4 --count 4096 --length 90 --seed 88154233`.
Run the following command per 384-row file. Use unique output names and
concatenate in input order. The blind sample came from
`cargo run --release --example sample444 -- 64 < /dev/urandom`. This draws new
inputs each time. Use blind.tsv to repeat the recorded check.

```sh
RAYON_NUM_THREADS=5 anycube bench chunk.txt --mode fast --n2 180 --k3 180 \
  --n3 120 --joint-nodes 1 --out chunk.tsv --parallel
```

### CUDA training only

Use the saved checkpoints for the audit. New training runs write to a separate
directory. All short runs stop halfway through the same 65,536-step schedule.
The full run writes both its halfway snapshot and final checkpoint. GPU kernels
and arithmetic can vary across machines.

```sh
mkdir retrained
python opening.py --train bank/train.npy --valid bank/valid.npy \
  --out retrained/full.npz --snapshot retrained/large.npz
for pair in t256:small t1024:medium shorter:shorter longer:longer
do
  python opening.py --train "bank/${pair%:*}.npy" --valid bank/valid.npy \
    --stop 32768 --out "retrained/${pair#*:}.npz"
done
python opening.py --synthetic --valid bank/valid.npy --stop 32768 \
  --out retrained/synthetic.npz
```

### CUDA solving only

Run from the archive root to evaluate the saved models. Each command that
writes a JSONL file checks any existing rows before continuing. Use empty
output directories for a new run. Timed runs receive only facelets. Each
separate diagnostic run records whether a known position was present after
turns 3 through 10. The observer supplies no moves or terminal matches.

```sh
mkdir -p again/core again/volume again/quality again/width again/control
python opening_bench.py --modes base full extended free direct --out again/core/answers.jsonl
python opening_bench.py --modes small medium large --out again/volume/answers.jsonl
python opening_bench.py --modes shorter longer --out again/quality/answers.jsonl
python opening_bench.py --modes repeat wide hold7 hold13 hold19 --out again/width/answers.jsonl
python opening_bench.py --modes synthetic synthetic25 large25 --out again/control/answers.jsonl
python opening_bench.py --inputs blind.npy --modes direct extended --out again/quality/new.jsonl
python opening_bench.py --inputs blind.npy --modes wide --out again/control/new.jsonl
trace_openings() {
  folder="$1"
  shift
  python opening_bench.py --trace targets.npy --limit 10 --modes "$@" \
    --out "again/$folder/trace.jsonl"
}
trace_openings core base full
trace_openings volume small medium large
trace_openings quality shorter longer
trace_openings width repeat wide
trace_openings control synthetic
python opening_report.py --runs again/core again/volume again/quality \
  again/width again/control --out measured
python opening_fresh.py --answers again/quality/new.jsonl \
  --wide again/control/new.jsonl --out measured
```
