# Matching 4×4 wings without an intermediate split

The four-GPU search in `11343fc` averaged **38.57 OBTM** on 100 new
100-turn scrambles. The slowest warm request took **3.603 seconds**
rounded up to the nearest millisecond. Forty solutions had at most 38
moves. The target mean of 35–38 would require at least 57 fewer moves in
the batch.

[Every scramble, both solutions, timing and worker lengths](direct444-matching.tsv)
· [Run the solver](../ml/direct444/README.md#share-the-four-second-budget-across-gpus)

| Method | Mean | 36 | 37 | 38 | 39 | 40 | 41 | 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Anycube normal | 40.40 | 0 | 0 | 3 | 7 | 39 | 49 | 2 |
| Two matching workers | 38.81 | 0 | 2 | 25 | 64 | 8 | 1 | 0 |
| Two split workers | 38.81 | 1 | 2 | 23 | 61 | 11 | 1 | 0 |
| Shortest verified answer across the four workers | 38.57 | 1 | 5 | 34 | 56 | 4 | 0 | 0 |

The two groups competed concurrently on each request. The matching
workers found shorter solutions 19 times, tied 61 times and lost 20 times.
The two middle rows measure group contributions within this run. The two
groups use the same neural network at the end. The combined answer saved
1.83 moves on average against normal mode, with 93 wins, six ties and one
loss. The paired 95% bootstrap interval for the mean saving was 1.64–2.02
moves, using 10,000 resamples of the 100 cases with NumPy seed 42. The
normal-mode run used parallel requests and supplies move counts only.

## Where the search changes

Both groups first move opposite centre colours onto the same axis.
The earlier solver next requires the wings to separate into two sets
before searching for final pairs. Matching workers omit that condition.
They track the unordered pair of locations for each edge type and the
placement of colours within each pair of opposite faces. The 48 rotations
and reflections reduce 85,750 centre positions to 2,137 representatives.

The worker tries all outer turns and three wide half turns. Its nine-turn
index and two Bloom filters can find reductions up to 13 turns from a
staged position, including two turns on the input side. The GPU checks
replayed 720 synthetic paths at depths 8 through 13 and sampled full
sticker replays at the interface with the outer-turn solver.

Each worker retains a number of reduction paths and continues from them
with outer turns. The final stage combines indexed lookups with neural
beam search. The matching workers visited 15.43 of 27 first-turn partitions
per cube on average. Together they supplied about 1.52 million candidate
endpoints per cube after local deduplication. Bounded buffers and the
time limit can drop paths. There is no optimality certificate.

## Reproduction and timing

Generate the cases with `anycube scrambles --size 4 --length 100 --count
100 --seed 9203820`. Use `--devices 4 --matching 2 --check` with the
[parallel CLI](../ml/direct444/README.md#share-the-four-second-budget-across-gpus).
The set contains no duplicates up to cube rotations and was checked
against the previous runs and development inputs. The separate Rust
sticker verifier accepted all 100 returned words and all 100 references.

A spot interruption ended the first job. We kept cases 1–49 on four
H200s and resumed with cases 50–100 on four H200 NVLs. Each position
appears once, in its original order, with the same code and settings.
All 400 worker reports reached the coordinator. Initialization, GPU
checks and warmup took 30.96 and 25.19 seconds respectively after
imports. They are excluded from the per-cube times. The wall clock
starts with the request to the loaded solver and includes dispatch,
search and sticker verification. Requests ran one at a time. The mean
was 3.394 s, median 3.341 s, p95 3.589 s and maximum 3.602052 s.
Network transport and loading a fresh process are outside that measurement.
