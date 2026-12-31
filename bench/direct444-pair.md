# Moving both endpoints and allowing three late turns on the 4×4

The direct searches did not improve any solution from the
[38.359375-move hybrid](direct444-branches.md). The previous answers range
from 37 to 40 moves. The shortest direct answer took 46.
We keep the hybrid as the stronger candidate. The goal of a 36–37
mean remains open.

[All solutions and timings](direct444-pair.tsv) ·
[Quota comparison](direct444-quotas.tsv) ·
[Search](../ml/direct444/pair_search.py) ·
[GPU runner](../ml/direct444/cuda444/pair_bench.py)

## First attempts on an A100 SXM4

One outer or two-layer turn costs one move in OBTM, including a half
turn. Reorienting the whole cube is free. The earlier hybrid took
7.864 seconds per input on an H200. Compare lengths across these
experiments. Compare times only within a table.

| Search | Solved | Mean moves on successes | Best | Mean seconds | p95 seconds |
|---|---:|---:|---:|---:|---:|
| Forward control | 128/128 | 53.547 | 46 | 0.422 | 0.475 |
| Moving endpoints | 119/128 | 58.798 | 50 | 0.523 | 0.685 |
| At most 3 late quarter turns | 128/128 | 60.5625 | 49 | 0.505 | 0.591 |

The times include failed attempts. Moving both endpoints won on 17
of the 119 common successes against forward search, tied on nine
and lost on 93. The quota search won on six, tied on six and lost
on 116 against the forward control. All three searches use the second model.
The moving-endpoint failures reached the length limit. A missed query
can have a short solution that the beam discarded.

We repeated the nine failed searches with different cube orientations. With
10 extra attempts, the paired method solved 128/128 in total
with a mean of 58.789 moves on successes. The aggregate time was
0.565 seconds per input across the first pass and retries.
These are sums of measured solve times on two spot leases and exclude
startup. The paired column retains every first-pass miss. The
paired_final and paired_total_seconds columns include retries.

## How much work do two, three and four late turns cost?

The second sweep ran all three quotas in rotating order on two more
spot A100 SXM4 leases, again with 32,768 slots. The A100 hosts can have
different throughputs. Timing comparisons between quotas use only
this sweep.

| Quota | Solved | Mean moves on successes | Mean seconds | p95 seconds |
|---:|---:|---:|---:|---:|
| 2 | 128/128 | 60.6016 | 0.484 | 0.574 |
| 3 | 128/128 | 60.5625 | 0.479 | 0.562 |
| 4 | 127/128 | 60.1339 | 0.476 | 0.563 |

On 128 common successes, increasing the quota from 2 to 3 saved 0.039 moves on average (paired 95% resampling interval -0.688 to 0.766).
On 127 common successes, increasing the quota from 3 to 4 saved 0.370 moves on average (paired 95% resampling interval -0.291 to 1.031).
The comparison uses 10,000 resamples over inputs with seed 42. A
negative saving means longer answers. Conditional comparisons can
exclude difficult cases. The three-turn quota reproduced the same
length on 128 of 128 inputs from the first experiment.
A spot interruption ended the first quota sweep after 96 positions.
The second worker resumed at case 97, completing the same three
quotas per input. The first 96 records were preserved byte for byte.

Increasing the quota from 2 to 3 shortened 51 answers, lengthened 47
and left 30 unchanged. This saved five moves over all 128 inputs.
Both intervals above contain zero. Case 39 had no answer with four
turns, so the four-turn mean omits one position.

The direct search has a width cap. Once the beam is full, allowing
more choices mostly changes which branches survive. The times do
not scale with the volume of a hypothetical exhaustive search.
No measured quota is close enough to justify scaling up this beam.
An early ranking test on diverse short paths is a better gate for
future experiments than the accuracy on short walks alone.

## What the searches actually do

The three runs receive only the same 96 colours per input at inference
time. These are the same 128 [uniform development positions](direct444-branches.md)
used in the previous search. The earlier words are available only to
the separate reporting and teacher-path diagnostic programs. The tests
below measure search behaviour on a reused set. They do not measure
performance on an untouched sample or certify optimal distances.

* The forward control moves the scrambled endpoint and keeps the solved
  target fixed. Every level allows all 27 generators up to move ordering.
* The late search uses the same fixed target. Moves 1–18 are unrestricted.
  From move 19 on it may spend at most three wide turns of ±90°.
  Outer turns and wide half turns remain legal through the last move.
  The test counts the actual returned word, including the final lookup.
* The paired search stores pairs of positions and alternately advances
  the two endpoints. It evaluates a proposed move against its own partner.
  This avoids a Cartesian product at the price of missing pairings.
  With an eight-turn connector a 36-move answer can be 14+8+14 and a
  37-move answer can be 15+8+14. A shorter connector changes the split.
  The pairing does not imply a complete search through either depth.

None of the three requires solving centres first, matching wing pairs
or solving a reduced 3×3. Each keeps at most 32,768 candidates and uses
the same policy, value function, history discount and reversal penalty.
A hit can stop a run. At the final beam depth the eight-turn lookup
can complete a word of up to 76 moves. We allowed five warm seconds
per attempt, checked between layers. Mode order rotates across inputs.
Startup, training and verification by a second program are excluded.
The earlier hybrid used a different GPU and time target.

## The constraint on late turns

For each of three axes, count the eight centres by opposite-colour pair.
The three rows and three columns of this matrix each sum to eight. We
can index it by the upper-left four entries. Also record wing permutation
parity. Outer turns and wide half turns preserve the counts up to
permuting rows. A wide quarter turn exchanges four centres between
two axes and toggles parity. Those properties also hold when the DBL
corner is re-anchored.

Start at the six possible assignments of axis labels to solved groups
with even parity. In the reverse breadth-first search allow any four
centres on each of the two axes to participate in the exchange. This
relaxation ignores the arrangement within each axis. The result is a
lower bound on the number of wide quarter turns required to finish.
We use it on successors before ranking. A mask is computed once for
each of the three possible exchanges and for a move without exchange.
The two directions on the same axis exchange the same subsets.

The table covers 2,070 combinations of counts and parity. Weighting
each row by its multinomial multiplicity and giving both wing parities
equal weight yields the following proportions. They describe the uniform
population. The network can select a different distribution.
Path volumes use the two-move rewrite rules of the [quota count](direct444-population.md)
and include all lengths through 37. The ratios concern word counts.
The lower bounds are rounded down.

| Turns allowed after 18 | Passing the count and parity filter | Mean lower bound | Relative path volume |
|---:|---:|---:|---:|
| 2 | 1.121% | 35.4417 | 1.00× |
| 3 | 43.625% | 34.9405 | 2.17× |
| 4 | 92.505% | 34.9149 | 3.52× |

### Checking prefixes from actual solutions

We stopped all 128 **unrestricted forward solutions** after their
first 18 moves, then ran the [count and parity check](../ml/direct444/pair_quota.py)
with each quota, holding those prefixes fixed. With two turns the
filter accepted 16 positions. With three it accepted 71 and with
four it accepted 127. Passing leaves open the possibility of a legal
suffix. It gives no guarantee of finding one within any given length.

For the 128 hybrid reference words, every last wide quarter turn
occurred by step 16. The exact same words satisfy every quota tested.
The quota alone cannot explain why the neural search missed these
shorter solutions. These checks use the saved
solutions only after the benchmark. The quota experiments themselves
can choose new prefixes and are free to return different solutions.

## Connecting two arbitrary states

The [model](../ml/direct444/pair_model.py) uses the positions of
identifiable pieces in the target to relabel each source corner and
wing. After this relabeling, a word matching those pieces brings them
to their usual solved colours. For each centre there are four possible
target positions of its colour. Retain all four choices. Choosing one
identity for each centre could exclude a correct answer.

The [reverse table](../ml/direct444/cuda444/radius.py) indexes paths
through six moves. A filter extends this to seven. We try zero or one
additional turn from each input pair. Only corners and wings contribute
to the lookup key. The hit kernel checks the action of the entire
connector on the 24 centre stickers before placing a candidate in the
output buffer. Python then checks the connector against the exact
target and replays the full word. Independent Rust replay checks the
returned solution in physical moves, including changes of hold.

A preliminary run that left the centre check until after the GPU hit
buffer overflowed on projected matches. We moved it into the kernel
and bounded each input chunk so even a filter accepting every probe
fits the first buffer. Preliminary runs with intermediate checkpoints
are excluded from the benchmark.

## What was trained

The first model has 10,319,900 parameters and saw 402,653,184 walk
examples. The second has 11,106,332 parameters and saw 301,989,888
examples. The training streams use the same seed. The second model
adds 768 bits testing whether a rotation that places one of 32
identifiable pieces
also places one of 24 centres in a compatible slot. For one eighth of
its batch, we substitute centres from a different example and ask the
model to score this state at least 22 with a soft penalty. This is a
training heuristic. We use no turn label on substituted examples.
The checkpoints differ in architecture, loss and training duration.

Walk lengths are 1–36. Half the walks have a fixed solved target.
The other half start at a target scrambled by 1–22 random turns.
One quarter of walks use up to three wide quarter turns in the first
16–24 moves in reverse. Training uses CUDA exclusively. For validation
we measure agreement with the walk labels. Some labels can be suboptimal.

[Teacher-path diagnostic](direct444-pair-signal.tsv) evaluates the two
saved models on states at known distances along the earlier hybrid
words. For each gap it measures first and top-three agreement with
the recorded next move. A different move might also work. The
centre penalty is the change in predicted distance when uniformly
shuffling only the 24 centre colours on the starting side.

## Where the beam departs from the hybrid

We removed the terminal lookup and repeated the first six steps of the
forward search on all 128 inputs, with CPU inference in FP32.
The quota search uses the same ranking and legality rules at these
depths. The diagnostic asks whether **any** of the 32,768
retained positions matches the state reached by the earlier hybrid
at that same step, after anchoring. It allows other words reaching
the same position. Each step is checked independently. A
position missed at one step can occur at a different depth.

| Step | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|
| Hybrid state in beam | 128 | 38 | 6 | 2 |

[Retention by input](direct444-pair-retention.tsv) ·
[CPU trace](../ml/direct444/pair_trace.py)

By step six the search retained the recorded state on 2 of the
128 inputs. This loss happens well before the quota matters. A
different prefix might also solve quickly. CPU arithmetic can change
close rankings compared to the GPU. The check covers one known
path per cube.

The second model assigns a mean penalty of 14.42 to shuffled centres
on the moving targets with eight reference moves left. The first
assigned 6.20. With 36 moves left the penalties are 1.13 and 0.66.
At that gap, top-one agreement with the reference is only 6/128
for the new paired policy. At eight moves it is 103/128. Improving
nearby matches leaves a substantial problem at the beginning.

## Reproduction

Use PyTorch 2.7.1, CUDA 12.6, CuPy 13.6.0 and NumPy on the GPU host.
The local archive includes both checkpoints and the original sticker
inputs. The archived runs use the second checkpoint for all three
searches. Run from the extracted directory. The training commands are
optional. A new measurement needs its own output path.

```sh
python -u pair_model.py --steps 49152 --seconds 520 --every 4096 --out first-new.npz
python -u pair_model.py --cross --steps 36864 --seconds 480 --every 4096 --out second-new.npz
python -u -m cuda444.pair_bench --limit 76 --seconds 5 --extra 1 --out repeat.jsonl
python -u -m cuda444.pair_bench --limit 76 --seconds 5 --extra 1 --quotas 2 3 4 --retry retry.json --out sweep-new.jsonl
python pair_report.py --reference reference.tsv --rows answers.jsonl --retries retries.jsonl --out checked.tsv --rust verify.tsv
python pair_report.py --reference reference.tsv --rows quotas.jsonl --out sweep.tsv --rust sweep-verify.tsv
python pair_quota.py --rows checked.tsv
python pair_quota.py --rows sweep.tsv --modes q2 q3 q4
python late_budget.py --geometry geometry.json --cut 18
python pair_trace.py --reference reference.tsv --out retention.tsv --count 128
python pair_signal.py --reference reference.tsv --models first.npz pair.npz --out signal.tsv
```

Checking the solutions with pair_report.py requires only NumPy.
The diagnostics use PyTorch on CPU. Run the independent verifier
from the repository root with
`target/release/anycube verify --size 4 /path/to/verify.tsv`. Check the
reported number of solved positions. A run can stop without an answer.
