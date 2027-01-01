# Direct 4×4×4 search

[CPU pairing index and new 4×4 hybrid](../../bench/direct444-early.md) · [Local launcher and protocol](EARLY.md)

[Sibling cost models, 51M comparison and short finishes](../../bench/direct444-cost.md) ·
[Looped Transformer pilot and complete solution audit](../../bench/direct444-loop.md) ·
[Local desktop modes](LOCAL.md)

[Offline CPU solver for Windows, Linux and macOS](portable/README.md) ·
[Full FP32 ONNX models](portable/ONNX.md) ·
[Portable solver measurements](../../bench/direct444-portable.md)

The [paired 4×4 to 23×23 experiments](../../bench/epoch.md) compare a shared
outer search across orientations, phase boundaries on 5–7 layers, and
geometric, learned, random and fixed turn widths on larger cubes.
[Replay the archived solutions on CPU](EPOCH.md).

The [matched synthetic 4×4 control](../../bench/direct444-synthetic.md)
reaches 43.82 moves without native training trajectories. The
[direct and staged 5×5 experiments](../../bench/direct555.md) include
a [standalone six-model solver](FIVE.md), independent word checks and
two 64-position comparisons. A separate [transfer study](../../bench/endpoint-transfer.md)
measures candidate selection and earlier wing decisions up to size 20.
[Full neural solves through 20×20](../../bench/neural-n.md) and the
[standalone multi-size solver](N.md) extend the staged search to nested layers.
See also the [research plan](../../bench/cube-research.md).

The [5×5×5 transfer pilot](../../bench/hybrid555.md) combines the frozen
4×4×4 finish network with exact distances to intermediate subgroups and
compares it with equal-sized searches on the same reduction endpoints.

This opt-in experiment searches the full sticker state in OBTM. The
portable worker enables an optional eight-turn filter. The regular
Anycube build keeps the seven-turn table. The two searches can run
independently or compete on a single input. See the [H200 pilot results](../../bench/direct444.md)
for paired lengths, misses and the certified 11-move case. The
[A100 comparison](../../bench/direct444-spot.md) documents a continuation
and a wider beam with `--parent-value`. The [seven-round experiment](../../bench/direct444-rounds.md)
measures the cost of shorter solutions with the same weights on 100 further
positions. The [replay and hybrid study](../../bench/direct444-hybrid.md)
compares direct solutions on short and long inputs and tests whether the
network can pick better extra attempts for normal mode.
The [model size and GPU comparison](../../bench/direct444-pieces.md)
tests larger networks with piece information on 100-turn scrambles
and compares throughput on four GPUs using the same training job.
The [direct scoring and neural continuations study](../../bench/direct444-bridge.md)
tests a penalty for immediately reversing a move and compares five
hybrid searches with normal and full mode.
The [timed CUDA solver](../../bench/direct444-cuda.md) runs centre search,
wing pairing and the neural finish on one GPU. The [parallel search](../../bench/direct444-parallel.md)
extends the GPU tables and distributes the same request over several devices.
The [learned ranking test](../../bench/direct444-ranked.md) adds a model
before pairing, reports four- and eight-GPU results and gives Mac timings.
The [full-cube search](NO_REDUCTION.md) allows wide turns all the way to
the goal. Its two checkpoints ran on the same positions.
The [longer search](../../bench/direct444-late.md) accepts an existing
answer and tests new late wide turns. The [distance study](../../bench/direct444-distance.md)
bounds the distribution on uniform positions and measures the effect of
restricting the last wide turn.
The [quarter-turn comparison](../../bench/direct444-quarter.md) revisits
the short pairing paths, tests wider cutoffs and checks local shortcuts
in the returned words.
The [Metal benchmark](../../bench/direct444-metal.md) runs a smaller
search alongside native normal mode on a 16 GiB M1 Pro.
The [returning-path experiment](../../bench/direct444-reopen.md) permits
late wide quarter turns during wing pairing and checks the last 15
turns separately with the full move set.
The [symmetry study](../../bench/direct444-orbits.md) checks exact short
examples, the cost of a phase boundary, explicit meeting tables and
a 5×5 mean lower bound.
The [flexible search pilot](../../bench/direct444-flex.md) compares the
current GPU search and two alternatives on 128 new uniform positions.
The flexible search averaged 38.4375 OBTM both with and without a
new 54M scorer. Each GPU solution includes a move-by-move centre check.
The [branch comparison](../../bench/direct444-branches.md) selects whole
paths before pairing. A GPU run starting from facelets alone averaged
38.359375 in 7.864 s. The [count with one optional return](../../bench/direct444-return-bound.md)
gives floors of 37.3128 and 36.9320 for the 15/28 and 16/29 cutoffs.
The [two-endpoint and late-turn trial](../../bench/direct444-pair.md)
compares direct searches against this hybrid. It also measures how
often the beam keeps known short paths before the quota takes effect.
The [opening experiments](../../bench/direct444-opening.md) compare
synthetic training, up to 3,528 verified paths and two sets of solutions
for the same starting positions. A wider direct search with the new
guide averaged 43.8515625 turns on the 128 development positions.
The [phase and suffix comparison](../../bench/direct444-polish.md)
exports 10,624 exact phase-three decisions, measures downstream costs
and checks two native restarts on each direct path.
The [G2 search](../../bench/direct444-teacher.md) supplies 3,528 exact
reduction distances. The [middle specialist study](../../bench/direct444-middle.md)
compares training on those paths with training on native solutions, then
tests both guides with a direct beam and a shared outer-turn solver.
The [Mac port plan](../../bench/direct444-mac-plan.md) measures the
outer finish with known reductions and compares it with a complete
unassisted Mac run. It includes a per-request quality and latency check.

## Reproduce the input bundle

From the repository root, use a Python environment with NumPy and PyTorch.
The pilot used Python 3.11, NumPy 2.2.6 and PyTorch 2.7.1 with CUDA 12.6
on an NVIDIA H200. For local checks a CPU build of PyTorch suffices.

```sh
uv venv --python 3.12 target/learn
. target/learn/bin/activate
uv pip install 'torch>=2.7,<3' 'numpy>=2,<3'
bash ml/direct444/prepare.sh
```

This builds the Rust verifier and exports the 36 sticker permutations and
24 rotations. It runs the small tests without fitting a model. The resulting
`target/direct444/bundle.tar.gz` contains just four Python scripts, the
geometry and fixed test inputs. Upload only this bundle to an empty directory
on the GPU machine. No credentials, account files or Rust build are needed
there.

## Train on a CUDA host

```sh
tar -xzf bundle.tar.gz
python learn.py --geometry geometry.json --out run1 --steps 65536 \
  --batch 16384 --width 768 --blocks 4 --depth 40 --chunk 16 --every 2048 --graph
```

Use a separate output directory and `--width 1024` for the larger model.
Both consume 1,073,741,824 examples from the same random walk stream.
The first pilot enabled CUDA Graphs on resume after 16,384 steps. The
larger model used graphs throughout. Batch normalization remains in FP32.
The random walks and minibatches are generated directly on the GPU. CUDA
is mandatory for fitting. A run with `--seconds N` stops after the current
step and saves a checkpoint. This option does **not** release a rental.

* `train.jsonl` records settings, throughput and validation results. The
  validation labels are lengths of known walks, which are upper bounds.
  Predicting the inverse of the last turn is an auxiliary task. Neither
  metric measures optimality.
* `weights.npz` holds just numeric arrays for inference. `resume.pt` is a
  PyTorch checkpoint including optimizer state. Use `--resume run1/resume.pt`
  only with your own trusted checkpoint and the same settings. Steps are
  a total, including the resumed prefix. Keep the original step target to
  preserve the learning rate schedule.
* For an optional new training round, use `--init run1/weights.npz` and
  `--replay training.tsv` in a new directory. Each row is a training walk,
  a tab and a shorter solution. Every solution is checked before use.
  Keep all evaluation sets out of replay. The pilot used fresh walks only.
  `--replay-holds 24` maps both ends of each step through every orientation
  and verifies the transformed move. With `--replay-divisor 8`, one eighth
  of a batch comes from those examples. Use `--replay-bounds` to penalize
  only overestimates of the remaining solution length on replayed states.
  The move targets and the loss on fresh walks stay unchanged.

### Expand a model on a CUDA host

The optional `--relations` input adds 720 same-colour comparisons on
individual faces and 496 comparisons of the rotations of the 8 corners
and 24 wings. We derive the piece groups and rotations from the move
permutations. The network still predicts a distance and 27 moves on the
full cube. A checkpoint records its input format.

`--init` can add these inputs to a sticker model, keep or double its
width, and append residual blocks. New feature weights start at zero,
new blocks start as identities and paired channels use opposite weight
perturbations. This preserves the source predictions up to rounding
while allowing the copies to learn different functions. Keep the
original depth or increase it. Once enabled, keep `--relations` on
subsequent training runs. Use a new output directory for each run.

For example, expand a 1,024-wide, four-block model that already has
piece comparisons into a 54.1-million-parameter model.

```sh
python learn.py --geometry geometry.json --init relations.npz --out wide \
  --width 2048 --blocks 6 --relations --steps 32768 --batch 16384 \
  --depth 40 --chunk 8 --every 4096 --lr 0.00036 --seed 771554 --graph
```

## Solve long 4×4×4 scrambles on a resident GPU

The [timed CUDA experiment](../../bench/direct444-cuda.md) includes the
search for reductions, neural search, and sticker verification. The program
takes only a scramble as input. It never uses a bank of solutions.
It is an optional hybrid for long scrambles. The ordinary solver has no
CUDA dependency.

Run the existing input preparation once to export the sticker geometry.
The GPU needs the files in this directory (including `cuda444/*.cu`) and
`target/direct444/geometry.json`. The test host used an A100 with 40 GB,
Python 3.11, PyTorch 2.7.1+cu126, NumPy 2.2.6 and cupy-cuda12x 13.6.0.
The training command below is only needed to produce the checkpoint.
The model sees only walks of outer turns for the final search.

```sh
cd ml/direct444
geometry=../../target/direct444/geometry.json
python learn.py --geometry "$geometry" --out runs/finish \
  --width 768 --blocks 5 --batch 8192 --graph --steps 65536 \
  --seed 771557 --lr 0.002 --depth 21 --chunk 24 --every 4096 --outer-only
```

With a saved checkpoint, these commands run the integration checks and
start a persistent solver. If Python supplies the CUDA runtime, expose the
directory containing `libnvrtc.so.12` to the loader.

```sh
export LD_LIBRARY_PATH="$(python -c 'import nvidia.cuda_nvrtc as c; print(c.__path__[0])')/lib:${LD_LIBRARY_PATH:-}"
python -m cuda444.check --geometry "$geometry" --model runs/finish/weights.npz
python -m cuda444.timed --geometry "$geometry" --model runs/finish/weights.npz \
  --inputs - --out -
```

After `ready` appears on stderr, each line on stdin is a scramble. The
program writes one JSON object per line to stdout. Paths in place of
`-` read a whole batch and create a new output file. A null solution
indicates a miss, an empty solution an already solved cube. All turns
in a returned word count toward its OBTM length. The GPU search has
bounded frontiers and can produce different answers on repeated runs.
Its deadlines are soft. A single kernel can run past a time check.

For CPU inference with Rust tables and this checkpoint, build
`cargo build --release --example pool444 --bin anycube` at the repository
root. The `aim.py` tool accepts a scramble or a 96-character facelet
state. It is a separate, untimed way to explore individual positions.

## Share the four-second budget across GPUs

The [parallel benchmark](../../bench/direct444-parallel.md) uses the same
geometry and outer-turn network as the A100 experiment above. Each GPU
needs its own large tables. The tests used four and eight H200 NVL
devices with roughly 140 GiB each on a single Linux host. The number of workers changes
how many branches the search reaches. Reducing the number of devices does
not reduce the memory needed on each one.

From this directory, with the checkpoint and loader path prepared as above,
run the following command on the CUDA host.

```sh
python -m cuda444.parallel --geometry "$geometry" --model runs/finish/weights.npz \
  --devices 4 --check --inputs - --out -
```

To split a host between the two search methods, set `--matching N` to
the number of workers using the new wing index. For example, `--devices 2
--matching 1` runs one of each. The default of zero keeps the original
search on every GPU. Set both numbers equal to use only wing matching.
Both groups distribute the same 27 first moves among their own workers
and run against the same deadline. The `search` field identifies the
method in each worker report.

For matching workers an optional small network prioritizes staged
positions by centre class and the cycles of the twelve wing pairs.
Prepare its lookup tables once on a CUDA host with the following command.

```sh
python -m cuda444.train_rank --geometry "$geometry" --out ranking.npz --batches 16 --steps 1600
```

Add `--ranking ranking.npz --devices 4 --matching 2` in place of
`--devices 4` in the previous solve command. This enables 28-turn
reductions. With `--ranking ranking.npz --devices 8 --matching 6`,
six matching workers share the input and two use the split search.
With at least four ranked matching workers and sufficient time, the
program also streams 29-turn reductions to a nine-turn lookup.

For a longer request use only ranked matching workers and add
`--late-seconds 16`. The time includes the initial solve. To reuse a
previous solution, send the scramble and solution on a single line
separated by a tab. The coordinator and workers check this word and
use the time for the continuation. On these inputs the `seconds` field
counts only the additional time. See the [benchmark commands](../../bench/direct444-late.md#reproduction)
to reproduce the two separate passes.

The default continuation uses a last wide quarter turn at move 16.
Use `--quarter 17` through `--quarter 25` to try a specific later move.
The worker charges the extra leading moves to the solution length,
then joins a 16-turn centre search to the remaining wing and outer
lookups. It scores centre and wing permutations in blocks of four
moves before replaying all 96 stickers on selected candidates.
With an existing verified word, this explores only the requested
cutoff and keeps the shorter result. Without one it also runs the
initial ranked search. This is a timed sample of the search space.

For a single request that combines these searches, run the following
command in a solver directory containing the geometry and both checkpoints.

```sh
python -u continuation.py --devices 4 --probe14
```

Enter one scramble per line, optionally followed by a tab and a known
solution. The driver accepts the same file format with `--inputs`.
Without a seed, it starts with one search on the ranked workers.
The [benchmark](../../bench/direct444-quarter.md#reproduction) uses
existing words to reproduce the continuation separately.

The early branch uses `--quarter 15` to revisit reductions through
move 26, including the shorter indexed paths. The other branch uses
`--quarter 16 --pair29` and conditionally tries `--quarter 17`.
On answers still above 38, the optional `--probe14` and `--probe30`
branches run independently from the same seed. The former adds one
preserving move to prefixes staged at 14 and scans reductions at 29.
The latter accepts reductions at 30 following a wide quarter turn at 16.
Use `--quarter 14` or `--only30` respectively in `cuda444.parallel`
for either single pass. We omit the 30-turn probe above because it
added no shorter words on the 100-case evaluation.
Every pass needs all workers in matching mode
with learned rankings and a time allowance of at least four seconds.

After staging opposite centre colours the matching search retains the
two locations of each of the 12 types of wing. It allows all 18 outer turns
and three wide half turns. This removes the intermediate requirement to
separate wings into two sets. The search still uses the outer-turn solver
after finding valid reduced positions. It reuses the existing network.
The index and its filters are built once at startup. Bounded tables,
truncated chains and deadlines make this an incomplete search.

The optional `--check` replays paths and cross-checks the suffix tables
on the first GPU in each group before warmup. Wait for `ready` on stderr, then send one
line per scramble. For a batch, give paths to `--inputs` and `--out`.
The output must be a new file. The coordinator times each request separately
and checks the shortest word on the input stickers. A worker can report a
verified answer while it continues looking for a shorter one. The coordinator
waits up to 3.78 seconds for updates. A null worker row means that its final
report missed that cutoff. A null solution means no verified answer arrived.
These are best-effort deadlines and assume a warm process.

## Solve one position

Run in the extracted directory, or use paths to the same files locally.
CPU inference is available with `--device cpu`. A wide beam can be slow on CPU.

```sh
python search.py --geometry geometry.json --model run1/weights.npz \
  --scramble "R Fw D R2 Bw' U R Fw2 D F U2" --width 4096 --branch 12 --budget 64
```

Use `--state` with 96 stickers in URFDLB order for a physical position.
Add `--anycube /path/to/anycube` to also run the installed normal solver
and print the shorter verified word. It may build its regular tables on
first use. Without that option a miss exits with an error. On success
stdout holds the solution and stderr holds diagnostics.

### Direct CPU search for short scrambles

With the replay model, a budget of 14 and three increasing beam widths,
the following search solved all 130 positions in the
[short test](../../bench/direct444-short14.tsv). It has no reduction phase.
It can miss a solution, including one within the budget. With
`--first-hit` each position stops at the first successful stage.

```sh
python rounds.py --model weights.npz --geometry geometry.json --device cpu \
  --scramble "F2 Lw Fw' L' U Lw B2 D' Lw' Uw2 Fw2 F' U' Fw2" \
  --budget 14 --history 0.65 --first-hit --stage 0,1024,12,0.25 \
  --stage 0,16384,12,0.25 --stage 0,65536,12,0.25
```

### Optional hybrid search for long scrambles

Run this example at the repository root with the replay model available.
`hybrid.py` needs the local Rust executable. It is separate from the
CUDA training bundle. Both single-position commands accept `--state`.

```sh
python ml/direct444/hybrid.py --model ml/direct444/runs/beat/weights.npz \
  --geometry target/direct444/geometry.json --anycube target/release/anycube \
  --scramble "$(sed -n '326p' bench/scrambles-1000.txt)" \
  --both --retry-above 40 --compact
```

The hybrid keeps the verified normal solution and tries four more calls
when it exceeds 40 turns. The model picks one rotation, one reflection
and two first moves on different axes. Each candidate is replayed in the
original orientation, including its opening turn. `--compact` merges
compatible turns before comparing lengths. Use `--retry-above 0` to try
all four on every unsolved cube. Omit `--both` for frames only or replace
it with `--openings` for first moves only. Extra calls take time.

## Measure and verify

```sh
python search.py --geometry geometry.json --model run1/weights.npz \
  --inputs walk12.txt walk16.txt walk20.txt walk24.txt long.txt \
  --out main1 --budget 64 --width 4096 --branch 12 --limit 100
```

Repeat with the larger model. To average predicted distances and policy
logits at each node, add `--ensemble run2/weights.npz`. For a single input
file, use a file stem such as `--out main1/long`. Multiple inputs use an
output directory. A JSONL record is written for every attempt, including
misses. TSV files hold successful scramble/solution pairs only.

Copy the output files and weights back before releasing the instance.
From the repository root, with the result files in `target/direct444/cloud/main1`:

```sh
d=target/direct444
python ml/direct444/verify.py --dir "$d/cloud/main1" --limit 100 \
  --inputs "$d/walk12.txt" "$d/walk16.txt" "$d/walk20.txt" "$d/walk24.txt" "$d/long.txt"
```

The check requires all rows, compares the solution text in both formats,
and asks Rust to replay each answer and reference on its input. The first 100 positions in
`bench/scrambles-1000.txt` have paired, pre-existing baselines from
`bench/default-results.tsv`. They enter reporting only. A shorter solution
is selected per position for the fallback mean. For walks compare the
number solved within the known bound as well as total solves. A mean over
solved cases alone can improve when a solver misses difficult cases.

Pass `--against` with the directory of a second run to compare verified
answers on the same inputs. `mean_change` is the new length minus the
previous length, averaged over cases solved by both. Negative values
indicate shorter solutions. The counts for solving only one or neither
are separate from the shorter, tied and longer counts.

```sh
python ml/direct444/verify.py --dir "$d/cloud/main2" --against "$d/cloud/main1" \
  --limit 100 --inputs "$d/walk20.txt" "$d/long.txt"
```

## How the search works

A fixed DBL corner removes the free whole-cube rotations. The search has
27 moves, including wide turns at every depth. Returning to the original
hold maps them back to ordinary OBTM notation. Moves of one axis commute,
so one order suffices. Training walks use the reverse order so that
inverse actions agree with the search mask.

The model reads 96 one-hot colours. A residual MLP predicts distance and
27 move logits jointly. At a search level we score a child by its predicted
distance minus the policy weight times the log probability of its move.
The beam keeps lower scores. The default `--branch 27` considers all
canonical moves. Smaller limits shortlist the likeliest moves per parent
once a level becomes too large. `--holds` tries different orientations with
colour relabelling and tightens the budget after a hit.

With `--parent-value`, moves are ranked from the current state's predicted
distance and the policy's log probabilities. This skips the network pass
over the proposed children. Moves with the same parent compete on policy
alone. A wider beam can spend the saved compute on more distinct states.
The default still estimates each child's distance. In both modes
`evaluated` counts scored moves, not network forward passes.
In parent scoring, `--history H` adds a fraction H of the previous
accumulated negative log probability to each move's penalty. This starts
at the first level that needs pruning. The default H is zero.

The search prunes repeated fingerprints. A collision could discard a path.
With `--cache`, each slot holds one full fingerprint. An eviction can let
a state be visited again. `--mirror` averages values and move logits with
a reflected view after mapping the moves back to their original frame.
It requires a second evaluation of each set of states.
The final table indexes all 5,303,422 canonical words through five moves,
including equivalent words. Every table hit is checked against the actual
stickers and the full answer is replayed in the original hold. This gives
an exact ending and a verified solution. Beam pruning prevents a global
optimality guarantee.

## Save improvements after every round

`rounds.py` runs one parent-scored beam per input per round. Each
`--stage` sets the hold (0–23), beam width, proposals per parent and
policy weight. Use an input file containing only scrambles, one per line.
For instance, on the GPU with the extended model, run this two-round test.

```sh
python rounds.py --model more/weights.npz --geometry geometry.json \
  --inputs walk20.txt --out sweep --budget 96 \
  --stage 0,65536,12,0.25 --stage 1,262144,12,0.25
```

A hit caps all later searches on that position at one move shorter than
the best answer. A miss retains any verified answer. Each numbered
directory contains cumulative JSONL and TSV results usable by
`verify.py`. Times and proposal counts are cumulative per position.

Add one or more `--also-model` paths to try separate beams at each
stage. Each new attempt must improve on the best result across all
previous attempts. With `--first-hit`, later models and stages skip
positions that already have a solution within the requested budget.
For example, try up to six beams on each 20-turn walk.

```sh
python rounds.py --geometry geometry.json --inputs walk20.txt --out short20 \
  --model wide.npz --also-model relations.npz --also-model seed.npz \
  --budget 20 --first-hit --history 0.65 --cache \
  --stage 0,65536,12,0.25 --stage 1,65536,12,0.25
```

Use `--rounds N` to run the first N stages of the seven-round benchmark
schedule. These examples use the [test inputs](../../bench/direct444-rounds.md#reproduce).
For a single position, replace `--inputs` and `--out` with
`--scramble` or `--state`. Each improvement is reported on stderr. The
final answer goes to stdout. These settings target a CUDA GPU.

```sh
python rounds.py --model more/weights.npz --geometry geometry.json \
  --scramble "$(head -n 1 test.txt)" --rounds 4
python rounds.py --model more/weights.npz --geometry geometry.json \
  --inputs test.txt --out sweep --rounds 7
```

After an interruption, repeat the same command with the same model,
geometry, inputs and settings. The script replays saved answers before
continuing. The final JSONL rename marks a completed round. If moving
to a new host, copy `settings.json` and the completed round directories
with their TSV and JSONL files. A different experiment needs a new output
directory.

## Test whether the policy wants to undo a move

The direct solver can use a second signal from the existing network
evaluation. For the last move into a state, take the probability `p` of
its inverse **before** masking illegal successors. With
`--reversal R --parent-value`, add `R * max(0, log(27 * p))` to the move
penalty. The policy weight scales that term and the usual negative log
probability together. `--history` discounts earlier penalties. A fresh
root has no incoming edge, and `R=0` preserves the old scoring rule.
All candidates still come from the full sticker state.

```sh
python search.py --model wide.npz --geometry geometry.json --inputs test.txt \
  --out direct --limit 100 --device cuda --cache --parent-value --width 65536 \
  --budget 96 --branch 12 --history 0.65 --policy 0.25 --reversal 0.5
```

## Continue incomplete paths in one 4×4×4 beam

The hybrid experiment accepts many partial words of different lengths.
Each word joins the beam at its actual depth. The network sees all 96
stickers and can propose wide turns throughout. Only the starting paths
come from the native solver. The example returns before its final 3×3×3
search and verifies the reduction endpoints in the input frame.

After preparing the verifier above, run these steps on the CPU host.

```sh
cargo build --locked --release --no-default-features --example prefix444
target/release/anycube scrambles --size 4 --count 100 --length 100 --seed 4440812 > test.txt
target/release/examples/prefix444 < test.txt > test.prefixes
target/release/examples/prefix444 --wide < test.txt > test.wide
target/release/examples/prefix444 --wide --extra < test.txt > test.extra
```

For CUDA training and evaluation, copy the test files,
`target/direct444/geometry.json` and the scripts `cube.py`, `learn.py`,
`search.py`, `hybrid.py` and `bridge.py` into one directory on the GPU
host. The mixed training stream starts three quarters of its walks with
14 to 24 outer moves. A wide turn follows if there is room. The other
quarter use all 27 canonical actions from the first move. Training needs
no scramble or solution files.

```sh
python learn.py --geometry geometry.json --out mixed --width 1024 --blocks 4 \
  --batch 8192 --graph --steps 49152 --seed 771556 --lr 0.0019 --depth 24 \
  --chunk 16 --every 4096 --outer-start 14 --centre-frame
python bridge.py --model mixed/weights.npz --geometry geometry.json \
  --inputs test.txt --prefixes test.prefixes --prefixes test.wide \
  --width 65536 --trim 1 --out beam/test
```

Each prefix row begins with the original 96 facelets and then a tab per
path. Repeating `--prefixes` takes the union. `--trim 1` removes the last
move of every path before deduplication. Use `--trim 0` for intact endpoints
or `--trim 0 --inverse` to search backwards from their uniform centres.
Add `--prefixes test.extra` to include reductions from one level further
out. With a live generator, `--extra` requests all three pools at once.
Replay the answers with the independent verifier after copying
`beam/test.jsonl` and `beam/test.tsv` back to the CPU host.

```sh
python ml/direct444/verify.py --dir beam --inputs test.txt --limit 100
```

For one position, the generator can run on demand. Here the smaller
width is a CPU convenience. Omit `--anycube` to see the neural continuation
alone. With it, the command tries normal mode and, if `--wide` is set,
the wider native search too. It verifies all answers and prints the
shortest. Prefix generation is repeated by the native calls.
Add `--full` to include a native full-mode answer. The optional
`--portfolio` performs four neural attempts in one process. It tries
the inverse of each intact endpoint and a forward search with one
move removed, at the requested width and then at four times that width.
Add `--extra-holds 2` to try both directions at the initial width on two
more rotations. No beam has access to a complete native answer.
For the five attempts in the benchmark, use `--portfolio --extra` with
a generator, or `--portfolio --extra-prefixes test.extra` with the two
standard prefix files. The extra paths join only the fifth attempt, a
second inverse search at four times the initial width. The `prefixes`
field in the output counts starting words in the first attempt.

```sh
python ml/direct444/bridge.py --model mixed/weights.npz \
  --geometry target/direct444/geometry.json --device cpu --width 4096 \
  --generator target/release/examples/prefix444 --wide \
  --anycube target/release/anycube --portfolio --extra --scramble "$(head -n 1 test.txt)"
```

## Certify a short solution

For a candidate of length N up to 11 OBTM, a separate exhaustive check can
rule out every shorter solution. It verifies all 36 physical moves in all
24 holds against the 27 generators and checks closure under inversion.
It includes every word, including cancellations, with no learned pruning.
For N = 11 it searches all 14,900,788 words through depth 5 from each end.
A shorter path would place a common state in both sets. Disjoint sets of
fingerprints prove the lower bound. If a collision or a real intersection
occurs the check reports an inconclusive result.

From the repository root, after preparing the geometry, run this CPU check.

```sh
python ml/direct444/certify.py --geometry target/direct444/geometry.json \
  --scramble "R Fw D R2 Bw' U R Fw2 D F U2" \
  --solution "U2 F' D' Bw2 L' D' Bw L2 U' Fw' L'"
```
