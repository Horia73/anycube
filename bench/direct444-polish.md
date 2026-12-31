# Improving 4×4 solutions at a phase boundary

A shorter reduction can make the cube take longer to solve. In case 75 the
first 13 moves are fixed. The previous reduction took 11 more moves and
left a 15-move outer finish. A shortest 10-move reduction left a 19-move
finish. The total rose from 39 to 42 OBTM.

[Phase labels](direct444-lessons.tsv) ·
[Competing endpoints](direct444-choices.tsv) ·
[Development paths](direct444-polish.tsv) ·
[Second sample](direct444-polish-fresh.tsv) ·
[Replay and label export](../ml/direct444/polish_report.py)

## How much does endpoint selection buy?

The inputs are the 1,000 existing [native solutions](default-results.tsv).
Fix each prefix through phase two. Recover the first native frame in which
the old phase-three moves are legal and end in a solvable reduced position.
Search the 17 phase-three moves in that frame. Outer U, D, F and B turns
have all powers. R, L, Uw, Rw and Fw only have half turns. The goal has
uniform centres, paired wings and a solvable 3×3. The last move into that
goal can be restricted to a wide turn because outer turns preserve it.

A known path of length L supplies an upper bound. The existing native
`phase3_length` checks smaller depths in ascending order using pruning
tables and the joint tail filter. We retain the original witness when no
shorter one exists. Each suffix of a shortest witness is itself shortest
for this phase, since a shorter suffix would contradict the root distance.
This gave **10,624 distinct labelled decisions** at 1,000 roots. Exactness
applies only to this phase, move set, start and frame. No full solution
here has a global optimality certificate.

The mean phase length fell from 10.809 to 10.624. The new path saved
one move on 181 cases and two on 2. Finishing both reductions independently
with `Effort::FAST` gave 8 shorter full solutions, 18 ties and 157 longer
ones on those 183 cases. Across all 1,000 cases the mean increased from
40.769 to 41.041. The old reductions already benefited from selection
on total solution length.

For a separate comparison we started again at the same phase roots and
used search order alone to generate competing routes. Each column below
includes the fixed prefix and the same six-variant outer search. The
first three rows reuse the same 2,855 shortest paths. Another 7,354 paths
cost one extra phase move. A cap of eight routes per depth limits work.
A route can share an endpoint with another route.

| Selection | Mean total OBTM | Difference from ranking shortest paths |
|---|---:|---:|
| First shortest witness | 41.637 | +0.615 |
| Rank up to eight shortest by total | 41.022 | 0 |
| Spend half the same finish count on paths one longer | 41.275 | +0.253 |
| Also evaluate up to eight paths one longer | 40.869 | −0.153 |

Ranking the shortest paths saved 0.615 moves on average, with a paired
95% bootstrap interval of 0.549 to 0.682. The extra depth helped on 117
cubes when added to that search. With a fixed count of finish evaluations
per cube, replacing half the shortest paths (rounded down) won 19 times
and lost 174 times. This comparison matches finish counts only. Search
and finish CPU time vary by path. Retaining the old reduction alongside
both depths lowered 40.769 to 40.704. Retaining the original complete native
answer too lowered the archived 40.597 to **40.571**, with 20 improvements.
The archived native solver uses a different finish budget.

A specialist can learn two different targets from these files. The phase
distance and one valid next move come from shortest paths. The downstream
cost comes from actually solving the reduced endpoints. Each recorded
outer length is an upper bound. Group train and evaluation splits by source
root. The 10,209 endpoint examples contain 9,662 distinct sticker states.
The 1,000 original root orbits are distinct from the 192 below. This
experiment generated examples on CPU and trained no network.

## Repairing direct neural answers

Start from the `wide_word` solution of each [opening trial](direct444-opening.md).
Keep the shortest valid answer after each attempt. All means count raw
returned turns, including turns at the cuts. A half turn costs one OBTM.

| Cumulative search | Development, 128 | Second sample, 64 |
|---|---:|---:|
| Direct neural seed | 43.8516 | 43.7813 |
| Recompute outer turns | 43.3281 | 43.0313 |
| Restart after last wide quarter turn | 42.1406 | 42.0469 |
| Also restart four moves earlier | 41.8984 | 41.8281 |
| Native reference alone | 40.2813 | 40.3906 |
| Keep shorter of native and repaired | 40.1484 | 40.2969 |

The outer search keeps the prefix through the last wide turn, tries the
fast 3×3 solver and then spends up to 200,000 exact-search nodes. The
`outer_optimal` flag certifies this fixed outer-only finish in 57 and
20 cases respectively. The two restarts use the native 4×4 fast preset
with `n2=k3=200`, `n3=120` and one million joint nodes. Both retain a
nonempty neural prefix. The second restart retreats four moves from the
current last wide quarter turn and stays before the original cut. Restarts
can change the reduction and use the classical 3×3 solver.

This hybrid shortened 92/128 and 55/64 direct paths. Both means fell by
1.9531 moves, with paired 95% intervals of 1.6406–2.2734 and
1.6250–2.2812. The intervals use 10,000 paired resamples with NumPy seed
42. These samples have been reused. The first 16 cases of the second
sample also served as an initial restart pilot. The repaired paths tied
five and beat none of the 128 standalone GPU hybrid solutions averaging
38.359375. The development and second samples stay reserved for evaluation.

Mean **added** wall time was 0.749 and 0.927 seconds per cube on the Mac
with three Rayon workers. This excludes original inference, native reference
generation and table setup. The trials shared the machine with other jobs.
Generating the complete phase and candidate tables took 110.66 seconds
using two Rayon workers. Generating only the phase labels and paired
finishes took 25.84 seconds with one worker and produced identical labels.

## Reproduce

From the repository root with native solver tables available, use Rust
and a Python environment with NumPy. The first block checks the archived
paths and writes optional training arrays. The second repeats the native
search. Runtime columns will differ across runs.

```sh
mkdir -p target
cargo run --release --no-default-features --example direct444 > target/geometry.json
python ml/direct444/polish_report.py target/geometry.json \
  --out target/phase3-labels.npz --endpoints target/phase3-endpoints.npz
```

The decision arrays hold one-based `root` IDs, 96-sticker `state` values
in the phase frame, exact `distance` and a Rust move ID `action`. The
endpoint arrays store `root`, reduced `state`, starting `phase_distance`,
`extra` and measured `outer_length`. The cost of the suffix is the sum
of those last three fields. Join TSVs by one-based case number. The
source benchmark alone uses zero-based indices.

```sh
cargo build --release --no-default-features --example lessons444 --example polish444
RAYON_NUM_THREADS=2 target/release/examples/lessons444 target/choices.tsv \
  < bench/default-results.tsv > target/lessons.tsv
for suffix in "" "-fresh"
do
  RAYON_NUM_THREADS=3 target/release/examples/polish444 \
    < "bench/direct444-opening${suffix}.tsv" > "target/polish${suffix}.tsv"
done
cargo test --release --no-default-features --example lessons444 \
  --example polish444 -- --include-ignored
```

Omit the choices filename to generate just the shortest phase labels and
paired finish costs. The report independently replays full paths on all 96
stickers and recovers the mapping between the phase and physical frames.
