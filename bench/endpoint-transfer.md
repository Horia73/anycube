# Which part of a neural cube solver transfers across sizes?

[All budgets](endpoint-summary.tsv) · [Bounded retries by case](endpoint-bounded.tsv) ·
[Earlier wing decisions](endpoint-orbits.tsv) · [6×6 and 7×7](transfer67.md) ·
[8×8 and 9×9](transfer89.md)

**A small learned model improves a limited finish selection on 4×4.**
At one finish per position, it saved 0.103 OBTM relative to a table-based
estimate on 1,000 positions. Increasing the number of finishes to eight
reduced the difference to 0.018. Native normal mode still produced shorter
solutions. In the larger-cube trials, improvements from doing extra work
are easier to see than a consistent benefit from a neural ranking.

## What was transferred

Every candidate is a physical reduction to a 3×3 problem. Projecting it to
96 stickers allows us to reuse existing code for the 4×4 finish. All final
words are checked on the original cube. This experiment measures transfer
of a ranking between distributions of *the same subproblem*. A single
network that solves arbitrary sizes directly would be a different result.

The training pool contained 43,738 distinct projected states from the
first 48 of the [64 five-layer positions](hybrid555.md), using both
candidate generators. Each target is the verified cost of a six-variant
two-phase solve with a first-phase cap of 10, extended if necessary.
These are upper bounds. We held out the remaining 16 positions as groups
and checked for training overlap under simultaneous rotations of positions
and colours on every evaluation size. This is a retrospective evaluation.
The earlier experiment already used the 64 roots.

A probe enumerates up to eight shortest ways to reach a domino subgroup in
each of three frames, forward and inverse. It reads phase-two table bounds,
including one-step information. The fixed probe score takes the minimum
sampled first distance plus the strengthened bound. It gives an estimate
for choosing a continuation. A longer first phase could yield a shorter
overall path.

The learned version pools features over ways and frames. Its 12,891
parameters predict a distribution over capped costs from 14 to 24.
The stacked variant also takes the frozen finish estimate as input and
has 12,955 parameters. We average three seeds per variant. All six models
trained in 19.13 s on an A100 PCIe. The score for ranking includes the
length already spent. Stable ties keep the original candidate order.

## Choosing a single quick finish

| Size | Inputs | Prefix | Domino distance | Probe | Learned | Stacked | Native normal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,000 | 43.032 | 42.971 | 42.703 | **42.600** | 42.586 | 40.597 |
| 5 | 16 | 68.688 | 68.625 | 68.188 | 68.250 | 68.250 | 66.563 |
| 6 | 16 | 111.875 | 111.688 | 111.500 | 111.313 | 111.375 | 109.813 |
| 7 | 16 | 152.938 | 152.688 | 151.625 | 151.875 | 151.875 | 150.188 |
| 8 | 10 | 224.400 | 223.600 | 223.700 | 223.800 | 223.900 | 222.200 |
| 9 | 10 | 291.000 | 290.700 | 290.100 | 289.500 | 289.500 | 288.300 |
| 10 | 5 | 385.000 | 385.200 | 384.800 | 384.600 | 384.600 | 383.200 |

The learned score beat the probe on 114 four-layer roots, tied on 828
and lost on 58. A paired percentile bootstrap over 10,000 resamples of
the 1,000 roots gave a 95% interval of 0.061 to 0.146 moves saved.
This interval conditions on the fitted models and the chosen benchmark.
The 4×4 pool fixes the first two parts of the native path before varying
the last reduction. Comparisons among rankings hold the number of completed
finishes fixed. They do not equalize wall time. On 9,662 four-layer
candidates, computing probes in bulk took 0.43 s. Running all six ranking
models took 0.62 s and the optional frozen scorer took 1.10 s. Computing
all quick completions took 2.05 s. The stack has little appeal at this
cost without further engineering.

## Can any ranking beat the current result with these candidates?

Here every method starts with the normal solution and tries to improve it.
Each selected endpoint gets a new bounded attempt with cap 12. A miss
retains the native answer. We evaluated all 7,016 candidates on 52 inputs
of sizes 6 through 9. The rightmost column is the best obtainable by
selecting from the outputs of those particular attempts.

| Size | Native | 32 prefix | 32 domino | 32 frozen + domino | 32 learned | All |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 109.8125 | 109.6250 | 109.6875 | 109.6250 | 109.6875 | 109.5625 |
| 7 | 150.1875 | 150.0000 | 149.9375 | 149.8750 | 149.9375 | 149.8750 |
| 8 | 222.2 | 221.7 | 221.7 | 221.7 | 221.7 | 221.7 |
| 9 | 288.3 | 288.1 | 288.0 | 288.0 | 288.0 | 288.0 |

With 60–64 attempts, a simple prefix or domino order achieved the last
column on every root in the earlier trials. On sizes 10, 12, 15 and 20
the bounded attempts found no improvement. The native means were 383.2,
577, 946 and 1,754. The last three sizes each have only one example.
They test implementation coverage and cannot establish a scaling law.

## Testing earlier decisions

We reopened a wing orbit, kept up to eight alternatives, then completed
the remaining orbits for each one. The frozen opening and middle models
see a 4×4 projection of the next orbit. The projection omits middle edges
and one class of centres. These 405 complete solutions across 51 decisions
all passed replay. Two comparisons illustrate the risk of that projection.

| Reopened orbit | Sizes | Inputs | Native | Shortest local choice | Opening model | Saved vs local, 95% interval |
|---|---|---:|---:|---:|---:|---:|
| 2 | 8–10 | 25 | 280.84 | 283.96 | 283.40 | 0.56 [0.04, 1.12] |
| 3 | 9–10 | 15 | 319.93 | 323.60 | 325.07 | −1.47 [−2.33, −0.73] |

These exploratory intervals pool sizes and cover input variation only.
The opening estimate helped at one boundary and hurt at the next.
Both policies gave longer answers than the native search. One 20×20
case used 1,439 centre moves, 297 wing moves and 18 finish moves.
Even a much better finish would change little on this particular cube.

## Reproduction

The local archive `ml/direct444/runs/endpoint/Cube-Transfer.zip` contains
the model weights, grouped observations, input pools, training labels,
scores and replayable candidate paths. Extract to `target/endpoint` in
this checkout. The training command requires CUDA and uses only
`train.npz` and `endpoint.py`. The remaining commands run on CPU.
The Rust examples rely on the same search tables as the main solver.

```sh
cargo build --release --no-default-features --locked --bin anycube
cargo build --release --no-default-features --locked --example endpoint --example next_orbit --example transfer67
m=ml/direct444
d=target/endpoint
for n in 4 5 6 7 8 9 10 12 15 20
do
  python "$m/endpoint_eval.py" --data "$d" --size "$n" --out "$d/rank$n"
done
python "$m/endpoint_bound.py" --folder "$d"
python "$m/next_orbit.py" --folder "$d"
```

The quick and bounded results use different search limits. All values in
the tables are completed word lengths in outer block turn metric (OBTM).
Each legal outer block turn, including a half turn, counts once.
