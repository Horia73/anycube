# Can a 5×5 solver learn without demonstrations?

[First 64 positions](direct555-roots.tsv) · [Second 64 positions](direct555-fresh.tsv) ·
[4×4 control](direct444-synthetic.md) · [Larger cubes](endpoint-transfer.md) ·
[How to run the six models](../ml/direct444/FIVE.md)

**A six-stage neural beam trained entirely with generated walks solved all
128 hard inputs.** At width 262,144 it averaged 67.625 OBTM on the first
64 and 67.844 on the next 64. Native AnyCube normal averaged 66.953 and
66.531 respectively. The unrestricted single-network search missed all 64
positions in its first experiment. Whether an improved unrestricted
network could close that gap remains open.

The six-stage method has hand-chosen move sets, explicit intermediate
goals and a small exact finish index. Its final stage works on a reduced
cube. It learns which outer turns to explore. It calls no native 3×3
solver, native 5×5 solver or classical fallback at inference time.
The training examples require no previously solved hard scrambles.

## Unrestricted control

The direct policy sees 150 stickers and geometric features of the centres
and edges. It predicts 36 move scores, the remaining length and the
lengths through the last wide quarter turn and last wide turn. The labels
describe generated paths and can overestimate the true distance. All
36 moves remain available, subject to pruning repeated faces and imposing
an order on commuting turns. A reverse lookup covers up to four turns.
The search never receives the scramble sequence.

Each network had 5,974,311 parameters, 32,768 updates of 6,144 examples
and the same seed. The synthetic training stream includes unrestricted
walks and walks with a structured suffix. The mixed model replaces 1/16
of each batch with replay from 385 verified native words for 200 other
positions, augmented by all 24 orientations. The 641,928 replay steps
include rotations and shared suffixes. They are highly correlated.

| Model | Beam | Limit | Solved | Mean seconds per attempt |
|---|---:|---:|---:|---:|
| Synthetic | 32,768 | 128 | 0/64 | 0.865 |
| Mixed | 32,768 | 128 | 0/64 | 0.863 |

On a separate 12-case pilot both variants solved the single examples at
6, 12, 16 and 20 scramble moves. Both missed those at 24, 30, 40 and 60
and all four at 250 moves. The scramble lengths give upper bounds on
the distances. The hard-set runs never reached fully aligned centres and
edges simultaneously among the states evaluated by the networks.
No mean solution length can be estimated from these failures.

## What changed

We used the domain structure of the existing five-layer solver to define
the goals of five policies. The sixth handles the remaining outer turns.
Each predicts the cost to its own goal and a move distribution. The
search keeps complete states and checks each intermediate goal exactly.

| Policy | Moves | Task | Parameters |
|---|---:|---|---:|
| A | 36 | Place one pair of opposite centre colours on its two faces | 1,623,589 |
| B | 22 | Stage the remaining centre axes and make the wing permutation even | 1,619,493 |
| C | 24 | Split the wings into two compatible sets and check the side centres | 1,627,685 |
| P | 20 | Form the four middle-slice edges and check the side-centre orbit | 3,842,341 |
| E | 14 | Finish the centres and align every wing with its middle edge | 3,737,893 |
| Z | 18 | Solve the reduced position with outer turns | 5,276,965 |

We trained A through E for 16,384 updates each and Z for 32,768 updates
with 4,096 examples per update. Each training walk starts in a valid goal
of its stage. C and P start with randomized placements obtained through
moves that preserve their target. Z uses relative rotations of corners
and middle edges. The earlier staged runs used the original full 5×5
model to finish. Z replaces that model in the last two rows below.
Differences from the unrestricted control include more training and
structural assumptions as well as the search algorithms.

## Incremental experiments on the original positions

| Variant | Beam | Retained per boundary | Mean OBTM | Mean s |
|---|---:|---:|---:|---:|
| Finish the first reductions separately | 32,768 | 1,024 | 73.703 | 0.427 |
| One joint final beam | 32,768 | 1,024 | 73.328 | 0.346 |
| Also choose wing labels | 32,768 | 1,024 | 71.906 | 0.452 |
| Six frames and adjusted prefix weight | 65,536 | 2,048 | 70.344 | 0.747 |
| Wider beam and one more depth of collection | 131,072 | 4,096 | 69.172 | 1.372 |
| Same settings with Z | 131,072 | 4,096 | 68.297 | 1.265 |
| Wider beam with Z | 262,144 | 8,192 | 67.625 | 2.433 |

Each row solved all 64. For every position entering C, the network
evaluates all 2,048 even choices of which wing of each colour pair to
place in each half. It retains four labelings. Changing a label also
changes the target orientation of that middle edge. Six frames cover the
six axis permutations. We undo the frame before the joint finish.
At width 131,072 with Z the shortest reduction found averaged 49.891
moves. The one used by the first completed path averaged 52.313 moves.
This difference motivated a check for shorter total paths.

## Evaluation on independent positions

We used two sets of 64 random-move scrambles of length 250, with generator
seeds 12935147 and 92017031. These are long walks. We have no proof of
uniformity. The first set was used for earlier hybrid experiments and
development. Both Z configurations were fixed before testing on the second
set. All test roots, pilot roots and native training roots were checked for
duplicates up to joint rotations of stickers and colours.

| Width | Mean OBTM | Mean s | p95 s | Shorter / equal / longer vs normal |
|---|---:|---:|---:|---:|
| 131,072 | 68.3125 | 1.276 | 1.321 | 7 / 8 / 49 |
| 262,144 | 67.8438 | 2.436 | 2.500 | 9 / 8 / 47 |

At width 262,144 the excess over normal was 1.313 moves on the second
set, with a paired 95% bootstrap interval of 0.938 to 1.688. We resampled
whole inputs 10,000 times with seed 42. The uncertainty does not cover
variation across training seeds. Timings use A100 PCIe, one input at a
time, including verification and excluding one-time model and index
initialization. Native comparisons are about word lengths. They do not
establish a time or compute advantage.

### Continuing after the first hit

A later finish from a shorter reduction can cost fewer turns overall.
The optional `--refine` search saves the first solution and continues
those beam rows whose prefix and distance outside the four-turn lookup
can still improve it. On the second set at width 262,144 this reduced the
mean from 67.8438 to **67.4375** in **2.461 s** (p95 2.538 s). It shortened
20 paths and tied on 44. Against native normal, the refined solver won
13, tied 11 and lost 40. The excess was 0.906 moves with a paired 95%
interval of 0.531 to 1.266 moves. The mean length of the selected prefix
fell from 52.266 to 51.406 moves.

This is exploratory because the stopping rule was revised after the first
outputs. On the first set we tested refinement at the smaller width
131,072. It changed 68.297 to 67.984 in 1.292 s. The column `refined`
in the two files therefore uses different widths. The columns `outer`
and `double` use the same widths of 131,072 and 262,144 respectively in
both files and stop at the first successful depth.

## When does an extra neural run help?

Taking the shorter of normal and the 262,144-wide neural solve gave
66.5625 on the first set and 66.3438 on the second. On the first set,
taking the shorter of the [previous hybrid](hybrid555.md) and that neural
solve improved eight paths and reduced 66.2813 to **66.1094**. On the second set, combining normal with the refined search gave
66.2813. Each combination pays for both solvers. These comparisons do not control for
what a larger native budget could achieve.

On a local M1 Pro CPU, the same six networks at width 2,048 with four
threads solved the first 16 cases of the second set in 2.060 s each on
average (p95 2.231 s). Mean length was 76.50. This smaller search has
a different quality and speed tradeoff. No training ran on this machine.

## Reproduction

The local inference bundle is `ml/direct444/runs/direct555/Neural-5x5.zip`.
It includes the six trained networks, a standalone command, an example and
a SHA-256 manifest. The local research bundle `Cube-Research.zip` contains
the two direct checkpoints, the six specialists, the 4×4 controls, run
records, native paths, mixed training bank, training logs and split inputs.
Extract the research bundle into a clean directory and pass that directory
as `--folder` below. The Rust executable independently verifies all words.

```sh
cargo build --release --no-default-features --locked --bin anycube --example direct555
python ml/direct444/five_report.py --folder target/research --out target/audit
```

For a new CUDA run, execute the next commands inside the extracted
directory with this checkout's `ml/direct444` on `PYTHONPATH`. Use a
separate copy for training because it writes the checkpoint files.

```sh
python -m five_train
mv model.npz pure.npz
python -m five_train --native native.npy
mv model.npz mix.npz
python -m five_stage_train --stages z --steps 32768
mv stages.npz outer.npz
python -m five_stage_train
python -m five_bench --width 32768 --inputs roots.npy --out new-direct.jsonl
python -m five_relay --inputs fresh.npy --width 262144 --extra 5 --keep 8192 \
  --shared --labels 4 --frames --price 0.9 --outer --model outer.npz --out new-staged.jsonl
```

The check compares the actual physical states, checkpoint hashes and
reported lengths. Every written solution is a verified upper bound.
No finite beam here guarantees success or proves optimality.
