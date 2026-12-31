# Hybrid search in the local app

[Mac measurements and paired solutions](../../bench/mac-hybrid.md) · [Installed version and Deep comparison](../../bench/mac-deep.md)

The local app exposes two optional hybrid settings for sizes 4 through 50.
The native `solve` command accepts them through 64. The portable inference
kernel uses Accelerate on macOS and `matrixmultiply` on other native targets.
The model is loaded once per worker. The browser-only 2×2 and 3×3 searches
and existing Fast, Normal and Shorter options are unchanged.

## Run

In **AnyCube Hybrid**, select a size, then the solver family and effort.
The desktop stores the same mode identifiers as before, so saved searches
carry over. The two Full buttons describe effort within the family.

| Solver | Rapid | Full | Shorter |
|---|---|---|---|
| Classic | Fast (`fast`), 4–7 | AnyCube Normal (`normal`) | Other turn widths (`shorter`), 4–5 |
| Neural hybrid | Rapid (`rapid`) | Deep (`deep`) | — |

From 8×8 up the classic engine uses one budget. Both hybrid budgets can
take longer than Classic Full. Deep explores a different candidate set
and can return a longer solution than Rapid. There is no timer or
four-second guarantee. The first request loads or generates the tables.
The local package includes the model, with the much larger lookup tables
kept separately. The app can reuse an existing table directory.

For command-line use, place `outer-v1.bin` next to the executable or set
`ANYCUBE_NEURAL` to its path. Run the following in a build directory with
an existing solver cache or set `ANYCUBE_TABLES` to that directory.

```sh
anycube solve --size 4 --mode rapid "Rw U2 F' R B2 Dw2"
anycube solve --size 6 --mode deep "3Uw2 Fw2 U' Rw2 3Fw2 B2 D"
anycube solve --state "$URFDLB" --mode rapid
```

The app package contains the same command-line program at
`Contents/MacOS/anycube-server` and the model at
`Contents/Resources/outer-v1.bin`. It can be installed alongside the stock
app. Its separate identifier keeps the stock app's updater from replacing
this build. Rebuild the hybrid package to update it.

## Rebuild

From the repository root, use a trained 768-wide, five-block outer
checkpoint. For the experiment we used `four/outer.npz` from the trajectory
bundle. The model file is an external artifact. There is no model download
at runtime. With the Python environment described in this directory's
[README](README.md), run

```sh
cargo build --release --locked --bin anycube
python3 ml/direct444/export_local.py /path/to/four/outer.npz target/release/outer-v1.bin
shasum -a 256 target/release/outer-v1.bin
```

The tested export has 25,159,764 bytes and SHA-256
`8a2251cb1c27f39d32aa1dcc85df9928d69115e27c21377b9ad7e2700c74c1ce`.
The exporter folds batch normalization and the fixed centre bias into the
parameters, looks up the sum of input contributions for each piece and
retains the value output and 18 legal outer-turn logits.

For a separate macOS app, supply an unused output path. The optional fourth
argument embeds the path of a local cache for the launcher. Omit it for
an archive that will be moved to another machine.

```sh
bash scripts/package-hybrid-mac.sh target/release/anycube \
  target/release/outer-v1.bin 'target/AnyCube Hybrid.app' tables
```

## Search

Every candidate pays for all moves leading to it. Rapid evaluates the
distinct final 3×3 states and their inverses in batches, combines both
value predictions with the prefix cost and a domino-subgroup distance,
then uses two-phase search on the shortlist. The first six probes use
depth 13 for phase one. Up to 56 untried roots also get depth 12.
The native worker replays the final moves on the original stickers.

* On 4×4 the centre search records where Normal would stop, then continues
  the job order. A further level of pairings also enters the shortlist.
* On 5×5 more pairings are generated from the same centre search.
* On 6×6 two different beams stage the centres, split the wings and join
  verified reverse suffixes. A local edit search adds compatible projected
  5×5 positions. An inner prefix of at most 14 moves also triggers a
  direct search, up to three physical moves from solved and four from
  the input. The solver compares complete continuation costs. It can
  lose to Normal on individual cubes because it uses a different early
  search. Normal is the fallback if the search finds no exit.
* On 7×7 the second search breaks ties differently from the first stage
  onwards. It tries more ways to start the inner pairing and ranks a
  separate pool of outer reductions.
* On larger cubes the two searches reuse the same centre work and carry
  different numbers of distinct full cubes from one wing orbit to the
  next. Both complete paths count all their moves.

Deep raises the budgets and also runs a neural beam in both directions
with an exact five-turn lookup. A wider beam can lose candidates through
pruning. The names are effort settings. Neither mode certifies optimality.

## Test and measure

```sh
export ANYCUBE_NEURAL="$PWD/target/release/outer-v1.bin"
cargo test --release --lib -- neural:: solver6::rapid solver6::variants --include-ignored
python3 ml/direct444/local_bench.py target/release/anycube target/local \
  4:40 6:20 5:18 8:6 9:6 10:4 12:3 20:2 --seed 31208100
python3 ml/direct444/local_bench.py target/release/anycube target/local \
  7:12 --seed 32140710
python3 ml/direct444/local_report.py target/local/local-*.tsv
python3 ml/direct444/local_report.py target/local/local-{4,5,6}.tsv \
  --prefix-control target/release/anycube target/local/prefix.tsv
```

The optional control uses `ANYCUBE_NEURAL_TRACE=prefix`. It preserves
the number of new and already-tried roots at each probe depth, including
the network evaluation, and uses prefix order within each group. This
tests the selection rule. It cannot measure the latency of removing the
network. `ANYCUBE_NEURAL_TRACE=1` logs the real scores' search outcomes.

The optional Mac timing test measures a stack of FP32 matrix products on
1,024 rows, with the same matrix reused within a stack to limit memory.
It excludes training, state processing, search and data transfer.

```sh
clang -O3 -Wall -Wextra -Werror ml/direct444/mac_dense.c -framework Accelerate -o target/mac_dense
target/mac_dense
```
