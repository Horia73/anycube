# Selecting 4×4×4 paths before pairing

The best of the two paired searches averaged **38.3515625 OBTM** on the
same 128 [uniform development positions](direct444-flex.md). Changing
the search while retaining the previous network saved **11 turns**.
Adding the new location correction cost three of those turns. All 128
inputs had a solution with each configuration.

[Answers and timings](direct444-branches.tsv) ·
[Counting limit with returns](direct444-return-bound.md) ·
[Training diagnostic](direct444-spatial-filter.tsv) ·
[Replay of earlier paths](direct444-filter-replay.tsv)

## Paired results

| Search | 36 | 37 | 38 | 39 | ≥40 | Mean | Mean s | p95 s | Max s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared first pass | 1 | 5 | 19 | 94 | 9 | 38.828125 | 3.192 | 3.587 | 3.600 |
| Earlier flexible | 1 | 12 | 45 | 70 | 0 | 38.4375 | 7.675 | 7.927 | 7.989 |
| New search, old filter | 1 | 11 | 60 | 54 | 2 | 38.3515625 | 7.329 | 7.931 | 7.956 |
| New search, new filter | 1 | 10 | 58 | 58 | 1 | 38.375 | 7.352 | 7.917 | 7.956 |

| Change | Shorter | Equal | Longer | Mean moves saved | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Earlier flexible → old filter on new search | 16 | 108 | 4 | 0.08594 | 0.01563 to 0.15625 |
| Earlier flexible → new filter on new search | 15 | 107 | 6 | 0.06250 | −0.00781 to 0.13281 |
| Old → new filter on the same search | 3 | 119 | 6 | −0.02344 | −0.07031 to 0.02344 |

The new search saved moves on average while producing fewer results
of 37 or better. The matched comparison of the filters allows small
effects in either direction. The comparison with earlier flexible
search also changes depth limits, implementation and ordering. These
are observed differences on a reused development set. Intervals use
10,000 paired bootstrap resamples over positions, NumPy seed 42. A
different GPU load or order of CUDA atomics can move the time cutoff
even at fixed settings.

## What work did the filter change?

Each continuation uses the same archived first-pass word, visited
openings and measured time. The shared pass used the earlier pairing
model and a small outer-turn specialist. We charged the elapsed time of
this pass to both searches. The continuation received only input stickers,
first-pass records, tables, code and model parameters. It had no access
to later reference answers.

The [search loop](../ml/direct444/branches.py) puts untried openings
first. The staging depth is 14 or 15. The [GPU filter](../ml/direct444/cuda444/gate.py)
can discard a whole branch before the expensive wing matching probes.
At depth 15 we reconstruct just the centre coordinate and the 24 wing
locations before selecting branches and replay the full state only for
survivors. At 14 the short probes through 26 remain unfiltered. We
use cutoff 4 for the main selection and 1 for the extra probe at 28.
The old flexible search used cutoff 24 and stopped at 27. The new
order starts with reductions of lengths 26, 25, 27, 24 and 28.
Pairing keeps the [return table](direct444-reopen.md) and the finish
uses the nine-turn outer index. The algorithm is still a hybrid.

| Across 128 continuations | Old filter | New filter |
|---|---:|---:|
| Candidate evaluations | 321,958,561,048 | 318,037,921,654 |
| Passed evaluations | 6,067,453,353 | 6,119,286,432 |
| Reduction records | 4,477,412,540 | 4,706,898,457 |
| Visited opening partitions | 2,962 | 2,960 |
| Already seen on first pass | 1,204 | 1,192 |
| Improvements on previously visited openings | 1 of 56 | 3 of 53 |
| Mean staging time per cube | 1.295 s | 1.295 s |
| Mean filtering and pairing time | 2.628 s | 2.672 s |
| Mean finish time | 0.214 s | 0.192 s |

Counts include repeated paths, tests at multiple depths and candidates
which the final lookup might never reach. One cube can improve several
times. Each search visited all 27 openings including the shared pass
on 109 inputs. Both returned zero words that split and restored the
opposite-colour centre groups after first grouping them.

These two searches fit the [15/28 family](direct444-return-bound.md).
Even unlimited search within that family requires a population average
of at least 37.3128. On a different set, nine out of 17 answers of at
most 37 turns in the [earlier long search](direct444-reopen.tsv) use
words outside this family. A different word of the same length could
still exist in the family.

## Why test a smaller model?

The [earlier filter](direct444-ranked.md) reduced each branching decision
to one of 2,137 centre classes and 77 cycle shapes. Two arrangements can
have identical cycles while the two wings of an edge sit in different
slots. We trained a 109,985-parameter correction targeting exactly this
missing information. It adds 12 location lookups plus a shape bias to
the earlier score. The tables store signed 16-bit integers and the
accumulation uses 32 bits. At runtime the earlier rank rejects candidates
at or above 64 before we compute the correction. No per-branch PyTorch
call is needed.

[Training](../ml/direct444/cuda444/train_spatial.py) ran on a spot RTX
3090. The sample stream used 6,144 updates of 8,192 pairs for a total of
50,331,648 training pairs. The positive example comes from an 11-, 12-
or 13-turn pairing path. The negative randomizes the edge slots and
swaps the two locations within slots, keeping the centre class and the
cycle shape. The network has two 192-unit SiLU layers and predicts
276 unordered-pair weights and 77 offsets. The last update was logged
at 45.97 s from program setup and validation and export ended at 50.48 s.

We matched selection fractions on a separate calibration set of
1,048,576 background samples. Evaluation used another 1,048,576
background draws and 524,288 generated paths per length.

| Turns | Old background | New background | Old paths retained | New paths retained |
|---:|---:|---:|---:|---:|
| 11 | 1.578% | 1.587% | 95.421% | 97.945% |
| 12 | 1.574% | 1.596% | 93.194% | 96.370% |
| 13 | 1.570% | 1.594% | 90.718% | 94.286% |

The [archived-path check](../ml/direct444/filter_replay.py) replays
solutions from the flexible pilot, the eight-worker ranked run, the
late and quarter-turn tests, and the previous return experiment. We
selected words whose last wide quarter turn was at 14 or 15, with no
later split of the grouped centres, a last wide turn by 28 and a
nonempty filter decision. We counted a given sticker state and pair
of depths only once. The old filter retained **143 of 151**, the new
filter **149 of 151**. These paths were discovered by earlier methods,
so they are a biased sample. A path passing the gate can still lose
in a subsequent search. The paired solver test measures that end result.

## A solver that starts with stickers alone

The paired trials revisited many first moves for little gain. For a
follow-up we [removed the first-pass dependency](../ml/direct444/cuda444/fresh.py).
The solver received the 96 colour indices, geometry and the two small
pairing models. We uploaded no known answers or scrambles. The second
spot instance resumed from that run's own first 31 outputs. This
experiment still uses staging, pairing and an outer-turn finish.

1. Visit each of the 27 opening partitions at most once using the
   location filter and the 15/28 schedule above. If no incumbent
   exists after shorter attempts, try a bounded sample at 40 moves.
   Retain the best word found. This is the `early` column.
2. Spend any remaining time on distinct depth-16 partitions. Permit
   pairing through 29. Apply a cutoff of 2 for the first two probes
   and 1 for the last probe. Stream the 29-turn records directly to
   the finish before reusing the buffers. The `single` column includes
   all the time in step 1.

| From stickers | Solved | 37 | 38 | 39 | 40 | Mean | Mean s | p95 s | Max s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial sweep | 128 | 10 | 62 | 52 | 4 | 38.390625 | 5.671 | 7.921 | 7.993 |
| Including late turns | 128 | 12 | 62 | 50 | 4 | **38.359375** | 7.864 | 7.921 | 7.993 |

We finished visiting the initial 27 partitions on 101 inputs. The
remaining time was enough to start the late search on 97 inputs. We
visited **3,316 of 72,576** available late partitions and streamed
3,380,638,018 records, including repetitions. The extra stage took
2.193 seconds per input on average and saved four turns overall. The
paired 95% interval for this gain is 0.0000 to 0.0781 moves per cube.

* Cases 8 and 21 both improved from 39 to 37. Both use a wide quarter
  turn at step 16. The last wide turn is at 29 and 26 respectively.
  The two words fall outside the 15/28 family.
* Against the earlier flexible method, the solver had 21 shorter
  words, 97 ties and ten longer words. The mean saving was 0.0781
  with a paired interval of −0.0391 to 0.1875. We did not isolate the
  effect of the location model in this follow-up.
* Against native normal mode we observed 117 shorter words, 11 ties
  and no losses. The mean saving was 1.9219 with a paired interval
  of 1.7422 to 2.1016. This is a length comparison across different
  implementations and hardware.

The 16/29 family has a [mean floor of 36.9320](direct444-return-bound.md).
Our solver still needs to save **174 moves** on these 128 inputs to
average 37. Combining the shortest verified answer on each input from
all listed runs gives **38.1953125**, still 153 turns short. This
combination spends multiple search budgets. Using the fixed sample and
55-move cap in the [population calculation](direct444-population.md)
gives an updated one-sided 99% upper confidence limit of **38.803** on
the population mean optimum. Individual optimal lengths remain unknown.

For the next experiment, the key question is how to reach more of the
567 late partitions while avoiding the cost of streaming billions of
29-turn candidates. Only one of the improvements ended pairing at 29.
Comparing a selective 29-turn probe with spending the same time on more
16/28 branches would measure this tradeoff. This result gives little
reason to scale the current location model.

## Validation and timing

GPU jobs used one H200 or H200 NVL at a time. The 8 s target applies
to a warm solve, including the first pass when applicable. It excludes
table construction, warm-up, preflight checks and restarting interrupted
spot rentals. The two paired variants alternate which runs first on
successive cases. All row timings come from the corresponding GPU runs.
No training ran on the Mac. The production solver remains unchanged.

For the paired trials the GPU and NumPy preflight agreed on 65,536
staged paths across all 27 depth and threshold combinations. The
return checks recovered 256 of 256 constructed cases at each of lengths
5, 9, 10 and 11. The report verifies the identities of the inputs,
model and seed file across runs and replays each answer on the 96
stickers. Each new answer is also checked for membership in its stated
path family. The Rust verifier independently accepted **1,152 of
1,152** replays, including baseline and intermediate solutions. Some
rows reuse answers. These are 128 distinct positions, with no measured
misses. This finite experiment provides no guarantee of coverage on
other inputs or of a worst-case time limit.

## Reproduction

The local archive contains the full inputs, first-pass records, two
pairing models, CUDA sources, results, replay tools and training log.
Use these commands inside the extracted archive. Checking the recorded
answers and counting the family require Python and NumPy.

```sh
python branch_report.py --geometry geometry.json --reference reference.tsv \
  --seeds seeds.jsonl --rows results/pairs.jsonl --fresh results/fresh.jsonl \
  --save checked.tsv --rust verify.tsv
cmp checked.tsv results/verified.tsv
python return_bound.py --geometry geometry.json
```

With PyTorch installed, run the archived-path diagnostic on the CPU
using `python filter_replay.py --data .`. Replaying the Rust input from
the repository root uses
`target/release/anycube verify --size 4 /path/to/verify.tsv`.

For the GPU experiment we used PyTorch 2.7.1, CUDA 12.6 and CuPy 13.6.0.
The training command is optional. Repeating timed solves can produce
different words. The solver can report a miss when a time budget expires.

```sh
python -u -m cuda444.train_spatial --out retrained.npz
python -u -m cuda444.branches --cutoff 4 --through 28
python -u -m cuda444.fresh
python branch_report.py --geometry geometry.json --reference reference.tsv \
  --seeds seeds.jsonl --rows pairs.jsonl --fresh fresh.jsonl --save repeat.tsv
```

For a single scramble supply `--scramble` to `cuda444.fresh`. The current
worker targets long scrambles and uses large resident CUDA tables. The
small size of the neural model alone does not determine its memory
requirements.
