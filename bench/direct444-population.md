# Mean optimal 4×4×4 distance and late wide turns

For a uniform legal 4×4×4 in OBTM the [counting lower bound](direct444-distance.md)
on the mean optimal length is **34.8942**. A new uniform sample gives a
**one-sided 99% upper confidence limit of 40.899**. The first number
comes from a deterministic count. The second has a 1% sampling error
allowance. Neither establishes that the optimal mean is 35–36.

[128 positions and verified solutions](direct444-uniform.tsv) ·
[Sampler](../examples/sample444.rs) ·
[Independent sticker replay and calculation](../ml/direct444/mean_bound.py)

## What is actually bounded?

For a fixed cube the length of any verified solution bounds its optimal
distance from above. The same applies to averages over a fixed list.
On the [GPU development set](direct444-reopen.tsv) the average optimal
distance is therefore at most 37.97, with a maximum of at most 39.
Those 100 inputs are random walks and have been used for tuning.

For a uniform population the maximum distance is also an upper bound on
the mean. We use the conservative [55-move OBTM upper bound from 2015](https://www.randelshofer.ch/rubik/virtual_cubes/revenge/instructions/4x_instructions_big.html)
as a cap. A [more recent computation](https://github.com/AnanasClassic/4x4x4-obtm-54-research)
illustrates the construction of such a bound. It combines separately
bounded stages of at most 18, 16 and 20 moves. We do not need any recent
improvement to 55 or an exact value of the diameter for this test.

## Uniform positions

We fixed the sample size at 128 and the confidence level at 99% before
drawing. The sampler uses independent uniform bytes from the operating
system, with rejection before reducing modulo each shuffle size.
It shuffles the 24 centers, 24 wings and eight corners independently.
Seven corner twists are independent and the eighth forces zero total
twist modulo three. Wing orientation follows the wing identity and slot.
Every visible center arrangement has the same number of underlying
permutations. Swapping two same-color center labels changes parity
without changing the visible state. All rotation classes have 24
representatives because the oriented corners distinguish them. This
samples the [usual position space](https://www.jaapsch.net/puzzles/cube4.htm)
uniformly under the independent random byte assumption.

All draws were made before solving. We kept every one, with no removal
of repeated or hard inputs. The 128 states happened to be distinct
modulo rotation. Native normal mode produced 5,166 turns with mean
**40.359375**. Rust checked all 128 words from the sampled facelets,
then the independent Python code applied the moves to each 96-sticker
array and checked against all 24 rotated goals.

| Solution length | 37 | 38 | 39 | 40 | 41 | 42 |
|---|---:|---:|---:|---:|---:|---:|
| Count | 1 | 1 | 13 | 55 | 52 | 6 |

## Confidence limit

Let D be the unknown optimal distance, μ its population mean, B = 55,
and Lᵢ the verified solution length for draw i. Write Xᵢ = min(B, Lᵢ).
For n independent uniform positions,

```text
0 ≤ ∏(B − Xᵢ) ≤ ∏(B − Dᵢ)
E[∏(B − Dᵢ)] = (B − μ)ⁿ
U = B − (0.01 × ∏(B − Xᵢ))^(1/n)
```

If U < μ then the product on the right of the inequality exceeds
100 times its expectation. Markov's inequality bounds the probability
of that event by 0.01. When μ = B all distances equal B almost surely
and the limit is B. No distributional model for solution lengths or
independence of solver choices is required. The implementation uses
integer arithmetic and rounds U upward to the next thousandth.

We can tighten the limit by finding shorter verified words on these
same positions. The same underlying product of optimal distances
bounds every such improvement simultaneously. Retain every draw and
the original fixed sample size. Use a separate untouched set when
measuring generalization of a solver.

## Alternative to a fixed last wide turn

The [earlier 36.8781 lower bound](direct444-distance.md) requires wide
quarter turns to end by turn 17 and every wide turn to end by 30.
The [returning paths](direct444-reopen.md) already relax that condition.
For a new search family, allow at most k wide quarter turns after
turn 17. Wide half turns remain legal to the end. No particular center
grouping, edge pairing or 3×3×3 finish is required.

| k | Lower bound on mean in this family | Upper bound on fraction solvable in ≤35 |
|---:|---:|---:|
| 0 | 36.634 | 2.15% |
| 1 | 35.850 | 14.09% |
| 2 | 35.526 | 44.70% |
| 3 | 35.018 | 92.79% |
| 4 | 34.920 | 100% |

These are necessary conditions. A lower floor does not imply the
existence of a fast algorithm or even a solution at that length.
The [count](../ml/direct444/late_budget.py) uses the 27 generators
with the DBL corner fixed. Each parallel run is ordered wide first.
Commuting parallel turns in this order can only advance a wide turn.
Merging adjacent powers of the same block cannot increase the number
of late quarter turns and cancellations shift later turns earlier.
A dynamic program over the previous generator and spent quota counts
all words surviving these pair rules. Each solving word determines one
starting position modulo rotation. The cumulative word count therefore
bounds the number of positions solved within each length from above.
We sum the corresponding lower bounds on the distance tail. These
counts use only two-move rules, a weaker test than the five-move rules
used for the older fixed cutoffs.

One experiment would keep partially grouped centers at turn 17.
An outer turn or wide half turn preserves the number of centers from
each opposite-color pair on each axis. A wide quarter turn exchanges
four centers between two axes. A reverse table can track which counts
and wing parities are compatible with the remaining turn budget.
Matching counts is a necessary filter. A full cubie match and sticker
replay still decide success. The [direct search trial](direct444-pair.md)
uses this filter with a cutoff at move 18 and quotas of two, three
and four wide quarter turns.

## Reproduction

From the repository root with the [sticker geometry](../ml/direct444/README.md#reproduce-the-input-bundle)
available, check the original sample and count the alternative families.

```sh
g=target/direct444/geometry.json
python ml/direct444/mean_bound.py --geometry "$g" --count 128 --sample bench/direct444-uniform.tsv
python ml/direct444/late_budget.py --geometry "$g"
PYTHONPATH=ml/direct444 python -m unittest test_population test_distance
cargo test --locked --no-default-features --example sample444
```

To collect a new independent sample with prebuilt normal-mode tables,
run the following once. This generates new inputs. The exact original
inputs are in the facelets column of the published TSV.

```sh
cargo build --locked --release --no-default-features --example sample444
python -c 'import os,sys; sys.stdout.buffer.write(os.urandom(65536))' > target/sample444.bin
target/release/examples/sample444 128 < target/sample444.bin > target/new444.tsv
python ml/direct444/mean_bound.py --geometry "$g" --count 128 --sample target/new444.tsv
```
