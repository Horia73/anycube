# Matching 4×4×4 solution lengths on a 16 GiB Mac

See the [portable CPU results](direct444-portable.md) for the implementation,
two 100-cube measurements and the assisted comparison against 37.97.

The target is one warm request at a time on the ten-core M1 Pro.
An answer must solve all 96 stickers in **less than 4.000 seconds**,
including generation, search, synchronization and verification. The
first quality target is the [latest GPU result](direct444-reopen.tsv).
The longer-term target is a 36–37 mean. Each new solver is compared
with the same inputs, one cube at a time. Different words of equal
length are acceptable.

**Start with the search for reductions.** The current outer model
already runs on Metal. On these 100 inputs it recovered 95 reference
lengths from a single supplied reduction. The local generator reproduced
zero of those 100 reference states at the same or a lower cost. A
different reduced state can still lead to an equally short answer.

[Full Mac baseline](direct444-metal.md) · [Component measurements](direct444-mac-finish.tsv)
· [New GPU search](direct444-reopen.md) · [Measurement code](../ml/direct444/mac_finish.py)

## What runs today

The existing warm hybrid took 1.999 s on average and at most 3.258 s.
All 100 requests finished under four seconds. The 40.37 mean represents
**239 extra turns** versus the [37.98 baseline](direct444-combined.tsv)
used for the component measurements. Four lengths matched, 96 were
longer. The original process took 3.039 s to load its model and build
the CPU index after imports. Report this cold cost separately.

The [unassisted retry run](direct444-mac-retry.tsv) receives just
the scramble. All 100 solutions passed replay. It averaged **40.36**
moves in **3.364 s**, with median 3.466 s, p95 3.499 s and maximum
3.504 s rounded up. Startup took 3.036 s after imports. The native
branch solved all 100. The neural branch returned 95 words and won
five comparisons with the concurrent native branch. Five generation
timeouts used the native answer. Independent Rust replay accepted
all 295 recorded words, including the final selections.

Against the prior Metal run there were three shorter words, two
longer words and 95 ties. This is a net saving of just one turn
across the entire set, with extra latency and some dependence on
timing. Keep retries opt-in. Against the latest **37.97** GPU set,
the retry run matched four lengths and gave 96 longer solutions.
It would need
**239 fewer moves** to match that mean.
The four-second threshold passed in this sample. The length target
remains open.

## Isolate generation, selection and finishing

These diagnostics use the original 37.98 reference throughout.
Take each reference word through its last wide turn. Keep this prefix,
discard the entire tail and present the resulting position to the
finisher. The search has no access to the discarded turns. The
neural runs use a common total limit of 39. The native runs solve one
projected 3×3×3 with the full solver and a 1,800 ms soft limit on
its exact search. Projecting one sticker per paired edge, solving and
replaying the physical word on all 96 stickers are timed. Input
selection and reading the candidate file happen before the timer.
These are **conditional tests with assistance from the reference**.
They cannot be quoted as complete Mac solves.

| Supplied candidates and finish | Valid / 100 | Matched or beat length | Mean s | p95 s | Max s |
|---|---:|---:|---:|---:|---:|
| One supplied reduction, native run 1 | 100 | 100 | 0.158 | 0.610 | 2.002 |
| Same, native run 2 | 100 | 99 | 0.144 | 0.509 | 2.170 |
| One supplied reduction, Metal width 8,192 | 95 | 95 | 0.285 | 0.770 | 1.262 |
| One supplied reduction, width 2,048 and up to 24 holds | 95 | 92 | 0.301 | 2.357 | 3.464 |
| Supplied reduction mixed with native candidates, width 8,192 | 67 | 66 | 0.680 | 0.876 | 1.126 |
| Same mixture with separate retries by length | 90 | 89 | 1.039 | 3.369 | 3.532 |

Timings include failed attempts. Blank fields in the
[measurement table](direct444-mac-finish.tsv) denote misses. All
547 returned words passed independent Python and Rust sticker replay.
Case 44 took 39 moves on the first native run and 40 on the second.
The precise word and time can change with scheduling.

We generated 90,183 candidate reductions using the same native
14-million-node setting as the original Mac solver, through move 25,
with no per-case generation timeout for this diagnostic. The median
list contained 306 entries. We compared the 20 cubie coordinates in
the centre colour frame at equal or lower cost, without folding further
rotations. Of the 100 reference prefixes, 60 end after 25 and 40
end at or before 25. None of the 40 reappeared either.

When the pooled search missed, we retried one length at a time,
longest first, under the same 3.45 s deadline. It recovered **23**
additional reference lengths. Of those, 21 came from the 60 positions
where the supplied prefix was the only candidate at its depth. For the
other 40, the count rose from 27 to 29. This bias makes the full
end-to-end control particularly important.

## Memory and time budgets

The outer network has 6,379,036 parameters, about 24.3 MiB in float32.
The learned pairing priorities have 3 × 2,137 × 77 one-byte values
after loading. Most GPU memory belongs to the enumeration and lookup
tables. The following selected arrays coexist in the returning search.

| Arrays | GiB |
|---|---:|
| Centre table and three 32-bit arrays, 2²⁹ entries | 10.00 |
| Pairing data and chains, 880 million entries | 9.83 |
| Pairing bucket heads | 4.25 |
| Pairing filters for ten and eleven moves | 40.00 |
| Outer path table and filter for eight and nine moves | 48.00 |
| Subtotal before working buffers, other tables and runtime | 112.08 |

Sources are [Stage](../ml/direct444/cuda444/stage.py),
[Twin](../ml/direct444/cuda444/twin.py) and
[Radius](../ml/direct444/cuda444/radius.py). The unrestricted last-15
experiment uses a separate 10 GiB index and runs in its own process.

For the local prototype target at most **9 GiB** of peak active memory
across the solver and its workers. The four existing native files for
centres, slice, phase one and pairing total 4.55 GiB on disk. Keep
one shared mapping per file. Allow 2 GiB for working queues, 1 GiB
for inference, integer lookup and transfers, and the balance for
other tables and runtime. Measure the actual high-water mark with
memory pressure and swap. Mapped file size alone does not measure
resident memory. Avoid keeping a full CUDA filter on SSD and issuing
random reads during a solve.

The following times are proposed checkpoints, still to be demonstrated
with simultaneous load. The native fallback starts at time zero.

| Elapsed time | Work and stopping rule |
|---|---|
| 0–0.10 s | Decode the input and start the native worker with resident tables. |
| 0.10–1.40 s | Generate and score batches as they arrive. Begin checking the best candidates immediately. |
| 1.40–3.60 s | Finish selected candidates. Stop launching work that cannot finish inside the remaining budget. |
| 3.60–3.85 s | Return the shortest already verified word. Cancel outstanding work outside the response path. |
| 3.85–4.00 s | Scheduling margin. Any overrun or missing answer fails the test. |

## Implementation order and decisions

1. **Measure candidate quality before moving more kernels.** Keep the
   Rust worker alive between requests. Pass packed rows in shared memory
   and support prefixes through 29 with lengths and paths stored apart
   from the 20 cubie bytes. Record counts by length, first useful arrival,
   best known attainable total for each list and solver time. On a
   diagnostic subset, spend extra offline time finishing the retained
   rows. This distinguishes failure to generate a useful candidate from
   failure to select one. A different prefix that solves equally well
   counts as a success.
2. **Generate a broader set under a hard memory cap.** Start with the
   existing native centre tables. Carry a fixed number of candidates per
   depth and wing-cycle class, including early reductions. Compare the
   original pairing with the short returns tested on CUDA. Keep an
   additional family only when it increases the number of short complete
   solutions per second. Measure how often a candidate can still finish
   within 37 or 38, especially at depths 23–27. At 29 the allowance for
   37 is just eight outer turns.
3. **Select by total cost.** Use the compact pairing ranks ahead of
   pairing and the existing Metal value and policy after pairing. Batch
   early and late prefixes separately and reserve a small beam for each
   length. Sweep 8, 32 and 128 survivors. Record how often these lists
   retain the best available candidate. Test Rust exact search on the
   few finalists with a shared deadline, while keeping the existing
   native answer. Only count actual verified gains in the final metric.
4. **Train only if selection is the measured loss.** Generate new GPU
   traces on separate scrambles, retaining both winners and failed
   candidates. Train a compact ranker remotely to estimate the chance of
   finishing inside the remaining move budget. A timeout is a censored
   label. Compare against the frozen model at identical beam size and
   latency. No fitting runs on the Mac. A bigger model cannot recover
   branches the generator discarded.
5. **Optimize the measured bottleneck.** Profile table misses, sorting,
   synchronization, CPU contention and inference. Try fused Metal
   expansion and selection only for large batches. Compare float16
   scores and top-k overlap against float32, then replay full solves.
   Keep the faster implementation only if the length comparison passes.
   Replace blocking shutdown with cancellation and a resident watchdog.
   A fallback is included in both time and length statistics.

## Release criterion and reproduction

Use the development set for paired debugging. Freeze parameters before
a separate 100-cube run of length 100 with seed 9203821. Generate an
independent reference for those scrambles using the same GPU search
budget. Keep it outside the Mac worker. For a strict comparison,
require no longer word on any reference case, no invalid or missing
word, and every wall time below 4.000 s. Also report the mean,
median time, p95, maximum and fallback count over all requests. Repeat
three times and include a longer back-to-back run for thermal effects.
Time from the caller as well as inside the worker. A finite test
cannot guarantee a deadline on every possible input.

From the repository root with the release targets, tables, NumPy and
PyTorch with MPS support installed, run the following. The geometry
and model are the same as in the original Metal benchmark.

```sh
cargo build --release --example pool444 --bin anycube
d=ml/direct444/runs/finish
ref=bench/direct444-combined.tsv
latest=bench/direct444-reopen.tsv
target/release/anycube scrambles --size 4 --length 100 --count 100 --seed 9203820 > next.txt
target/release/examples/pool444 target/mac-pools 25 14 < next.txt
python ml/direct444/mac_finish.py --geometry "$d/geometry.json" --inputs "$ref" \
  --native target/release/anycube > native.jsonl
python ml/direct444/mac_finish.py --geometry "$d/geometry.json" --inputs "$ref" \
  --model "$d/weights.npz" --pools target/mac-pools --retry-layers > retries.jsonl
python -u ml/direct444/mac.py --geometry "$d/geometry.json" --model "$d/weights.npz" \
  --retry-layers < next.txt > mac.jsonl
python ml/direct444/mac_gate.py --geometry "$d/geometry.json" --reference "$latest" \
  --answers mac.jsonl
```

Omit `--retry-layers` on the diagnostic run to test the mixed list
once. Omit both `--pools` and `--retry-layers` for one known reduction,
optionally adding `--width 2048 --holds 24`. The
[comparison script](../ml/direct444/mac_gate.py) expects complete
unassisted worker output and returns exit code 1 if either target
is missed. The end-to-end worker sees only scrambles. The comparison script reads
the reference after that worker exits.
