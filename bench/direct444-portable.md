# The offline 4×4×4 solver on CPUs

The [portable worker](../ml/direct444/portable/README.md) solved all
**200** long scrambles in two consecutive sets of 100 distinct inputs.
Mean length was **40.31 OBTM**, mean warm round trip **3.442 s**, maximum
**3.789 s** rounded up. These times describe the ten-core M1 Pro with
16 GiB. The goal of 36–37 and the GPU reference length remain open.

| Input set | Solved | Mean moves | Mean s | Median s | p95 s | Max s | At least 4 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Development, seed 9203820](direct444-portable.tsv) | 100 | 40.19 | 3.487 | 3.487 | 3.658 | 3.789 | 0 |
| [Separate, seed 9203821](direct444-portable-fresh.tsv) | 100 | 40.43 | 3.397 | 3.476 | 3.700 | 3.752 | 0 |

Each input is a 100-turn random walk. The second set is disjoint from
the first. We used its first 12 inputs for a preliminary timing check
before the final run. There is no paired GPU result for that set. Each
line in both files comes from one request to the final configuration,
with no choice between different runs. The Rust verifier and independent
Python sticker replay accepted all 200 words.

## What the GPU reference measures

The [eight-H200 run](direct444-ranked.md) reached **38.33** in 3.401 s
per request. [Additional searches](direct444-quarter.md) brought the
average to 37.99 after 46.72 cumulative seconds per cube. Keeping a
shorter result from another four-GPU search changed it to 37.98.
The [latest continuation](direct444-reopen.md) improved one more case,
for **37.97**. The resulting file stores 100 verified solutions. Those
lengths depend on the algorithms, candidate tables, search effort and
previous answers. Loading a checkpoint alone cannot reproduce them.

The portable executable uses the full outer checkpoint for ranking
and for a competing beam. The GPU search also uses learned priorities
for wing pairing and large specialized CUDA indexes. The local generator
uses the native joint search with an eight-turn filter. It passes
reductions of at most 26 turns to the finisher. **42 of the 100** GPU
winners use their last wide turn at 27–29. There might be equally short
alternatives within the local limits.

In an [assisted experiment](direct444-portable-assisted.tsv) we gave the
packaged Mac executable the scramble followed by just the GPU prefix,
through its last wide turn. The final outer turns were withheld. This
supplied 25.83 turns on average. The worker recovered **96 of 100** total
lengths with a mean of **38.07** including those supplied turns. The
remaining four cases cost 3, 3, 2 and 2 additional turns. Solving only
the remaining position took 0.306 s on average. Both replay checks
accepted all 100 reconstructed words. This tests the finisher in
isolation. From the scramble alone the worker matched four GPU lengths
and lost on 96, for 222 additional turns. The bottleneck is finding and
selecting competitive intermediate positions.

## End-to-end changes

Against the earlier [Mac retry](direct444-mac-retry.tsv) on the first
set the CPU worker saved 17 moves in total, with 26 improvements,
63 ties and 11 regressions. Normal Anycube measured 40.40 and the
[longer native full run](direct444-quarter.md) measured 39.71 on
these inputs. They have different search budgets.

The worker retained 546,300 distinct-within-request reductions across
the first run and 434,829 across the second. It ranks candidates using
the cost already paid and value estimates in both directions. The
earlier [generation diagnostic](direct444-mac-plan.md) produced 90,183
candidates through move 25 with a different node budget. The number of
reductions alone says little about their best possible total length.

The bounded search and the neural beam use the same learned ordering.
The separate beam reported 31 finishes on the first set and 29 on the
second. It strictly beat the bounded result zero and two times,
respectively. This comparison does not isolate the effect of ranking.
Each run used a native fallback once and returned an already verified
solution four times while a batch was still running. In those rows the
final lengths of the two branches can be blank.

The caller measured from writing a line through reading the complete
response, one request at a time. Program startup took 0.351 s and
3.627 s respectively, with prebuilt tables. Maximum resident size was
about 4.66 GiB. Timings can vary with file cache, contention and the
scheduler. A previous prototype took 5.018 s on one development case.
The worker now stops issuing late jobs inside large reduction layers
and can return a verified answer before an outstanding batch finishes.
It waits for a verified answer if necessary. There is no real-time
guarantee on other inputs or hardware.

## More time with the same weights

A [wider CPU search](direct444-portable-wide.tsv) on the first ten
development inputs retained 602,708 reductions, up from 73,926. Case 3
improved by one move and nine tied. The mean changed from **39.80 to
39.70** while average response time increased from 3.539 to **15.632 s**.
The GPU reference on these ten is 38.10. All ten longer searches passed
both replay checks. This small pilot explores a time tradeoff and does
not estimate a population gain. The archives keep the faster defaults.

To reproduce the experimental build, change the following constants
in the portable worker at `800935c` and rebuild. Keep the same weights,
all other options and the first ten inputs from seed 9203820. These
changes widen the native search. They do not implement the CUDA pairing
algorithm.

| Setting in `src/main.rs` | Portable default | Pilot |
|---|---:|---:|
| `MAX_ROOTS` | 12,500 | 100,000 |
| `BEAM_ROOTS` and outer beam width | 4,096 | 16,384 |
| `n2` and `k3` | 100,000 | 250,000 |
| `joint_nodes` for the request | 48,000,000 | 250,000,000 |
| Generator `time_limit_ms` | 2,280 | 11,200 |
| Maximum reduction length | 26 | 27 |
| Stop new search work, ms | 3,460 | 15,600 |
| Return available verified answer, ms | 3,720 | 16,000 |

## Cross-platform checks

[Recorded requests](direct444-portable-platforms.tsv) include the
8-turn direct test with a beam of 32 on Windows x64 via CrossOver,
Linux ARM64 in an Ubuntu VM, Linux x64 via QEMU in the VM and macOS
Intel via Rosetta. Each solved it in eight moves. The Windows and
Linux ARM64 executables also solved development case 1 with the
packaged tables in 40 and 43 moves. These are compatibility checks.
Native physical Windows and Linux PC timings have yet to be measured.

On Apple Silicon, the full Varied model searched the first three long
scrambles directly at width 1,024. It took 8.120, 9.691 and 7.234 s
and returned 93, 94 and 69 moves. The short case also passed. All ten
cross-platform and direct words passed both replay checks. This small
sample is for functionality. The direct mode can miss. Its 54.1 M
network was trained for unrestricted search and differs from the outer
model. The [GPU direct experiment](../ml/direct444/NO_REDUCTION.md)
used a much wider beam and a larger reverse index.

All five CPU targets returned the value and 27 logits within 0.000022
absolute error of PyTorch over seven test states for both shipped
models. The [ONNX graphs](../ml/direct444/portable/ONNX.md) passed
structural checks and ONNX Runtime CPU inference for batches of 1 and
7, within 0.000016. The optional 208,887,836 parameter Scale checkpoint
passed the same Apple Silicon and ONNX checks within 0.000010. It also
returned a verified 11-turn word on a short test. All checkpoints came
from earlier remote runs. This port required no new training or rental.

## Reproduce the CPU runs

Use the [build instructions](../ml/direct444/portable/README.md)
and an extracted full bundle. Set `worker` to the actual binary.
For the comparison script use the exported geometry. The strict gate
exits unsuccessfully when any reference length is exceeded, as here.

```sh
for seed in 9203820 9203821; do
  target/release/anycube scrambles --size 4 --length 100 --count 100 --seed "$seed" > "$seed.txt"
  python -u ml/direct444/portable/measure.py "$worker" "$seed.txt" > "$seed.jsonl"
done
python ml/direct444/mac_gate.py --geometry target/direct444/geometry.json \
  --reference bench/direct444-reopen.tsv --answers 9203820.jsonl
```

For the separate assisted control use the following inputs. The worker
receives only the scramble and the listed prefix. Add the prefix length
when comparing the reconstructed solution to its reference.

```sh
python - <<'PY' > supplied.txt
import csv
with open('bench/direct444-reopen.tsv') as f:
    for r in csv.DictReader(f, delimiter='\t'):
        print(r['scramble'], *r['solution'].split()[:int(r['last_wide'])])
PY
python -u ml/direct444/portable/measure.py "$worker" supplied.txt > assisted.jsonl
```
