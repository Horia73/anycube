# Commands

| Command | What it does |
|---|---|
| `solve --size N <moves>` | solve a scramble given as moves; `--engine classic\|neural` and `--mode fast\|normal\|deep` choose the search (neural and fast from 4x4x4 up, classic and normal below) |
| `solve --state <facelets>` | solve a cube given as it looks, 6·N·N stickers in URFDLB order; the size is read from their number |
| `facelets --size N <moves>` | print the facelets of a scrambled cube |
| `scrambles --size N --count C --length L` | random-move scrambles, one per line |
| `verify --size N <file>` | check solutions; each line is `scramble<TAB>solution` |
| `row <file> --size N` | solve a scramble file of any size: mean moves and seconds on one line; `--engine` and `--mode` as for `solve`, `--out FILE` keeps the solutions |
| `bench`, `bench5`, `bench6`, `bench7 <file>` | the same for 4x4x4 to 7x7x7 with the lengths of every step |
| `benchn <file> --size N` | and for sizes from 8 up |
| `known5 --walk K --moves all\|h\|g` | 5x5x5 cubes a known number of moves from a reduced cube (or the solved one, `--base solved`; or a cube as phase C leaves it, `--base split`): what the solver finds against what exists |
| `levels5 --goal centres\|split`, `labellings5` | an experiment (`src/levels5.rs`): how many 5x5x5 cubes are d moves from staged centres or from the end of phase C, whole levels first and a few more from random descents, and what that makes of the distance of a random cube; and whether the 2,048 labellings of a cube's wings are separate chances of a short phase C. Not part of any mode; numbers in `bench/RESULTS.md` |
| `split5-beam`, `split5-data`, `split5-hybrid` | an experiment (`src/split5.rs`, `ml/split5_net.py`): a beam search with all 36 moves from a 5x5x5 cube straight to the end of phase C, on a scramble file or on cubes a known walk from it (`--walk K`); the estimate is a table of four numbers or a network (`--net`), `--see` says how far it sees, `--dump` writes what the searches found as training records; `split5-data` writes walks to train on; `split5-hybrid` lets the network choose the first `--depth` moves and the solver do the rest. Not part of any mode; numbers in `bench/RESULTS.md` |
| `centres5-dump`, `centres5-walks`, `centres5-beam` | an experiment (`src/learned5.rs`, `ml/centres5_net.py`): 5x5x5 centres staged by a beam search on a learned estimate of the distance; training data, how far a random walk really goes, and the search itself against the two centre phases. `centres5 <file> --max L` is the exact search of the centres stopped at L moves: whether a cube has a staging that short. Not part of any mode; numbers in `bench/RESULTS.md` |

The cell of one size and one search in the results table, and the whole table
for a release:

```bash
./target/release/anycube row bench/scrambles101010-20.txt --size 10 --engine neural --mode fast
```

```bash
scripts/release.py measure v0.3.0
```

A minor release takes the place of the newest column instead of adding one:

```bash
scripts/release.py measure v0.1.1 --minor
```

```bash
scripts/release.py readme
```

To make new scrambles or look at a cube:

```bash
./target/release/anycube scrambles --size 12 --count 5 --length 600
```

```bash
./target/release/anycube facelets --size 3 "U2 R' F2 L2 U2 R F L2 B' U' L' B2 R2 D2 R2 B D R D' F2 L U2 F' L2 D'"
```

The flags behind the modes of the classic engine are in [search-flags.md](search-flags.md).

## Searching across the last wide turn

```sh
anycube solve --size 5 --late-turns "Rw U Fw2 Lw B2 Dw"
anycube bench-late bench/scrambles555-200.txt --size 5 --limit 20 --out late.tsv
```

This experiment takes an ordinary solve of a 4x4x4 or 5x5x5 and reopens
several moves before its last wide turn. The replacement can break up
centres and edges. A backwards index matches the last five turns, then a
replay checks centres, edges and parity. Up to 256 distinct reduced cubes
in order of prefix length get a new two-phase finish with a first phase
of up to 11 moves. A tie keeps the ordinary answer. Every returned answer
is checked on the original stickers.

* `--seeds 4` uses up to four of the original solver's answers (1 to 8).
* `--span 8` sets both the largest cut and the longest replacement (1 to
  10). At 10 the number of forward paths grows by another factor of
  roughly 20 to 30.
* `--slack 1` permits one extra move before the new finish (0 to 10),
  still limited by the span.

Use `fast`, `normal` (default) or `full` as the base mode. Supply a
scramble or `--state` to `solve`. Use one hold and omit `--time` and
the other ending searches. The index is built once per process.

The tab-separated output of `bench-late` contains the zero-based case,
ordinary length, final length, seed count, distinct new arrivals before
the cap, elapsed ms, extra search ms and the returned moves. The timings
exclude building the index and loading the ordinary tables. Extra time
starts after the ordinary search has supplied its alternatives.

## Testing which 5x5x5 prefixes to keep

```sh
anycube bench5 bench/scrambles555-200.txt --limit 10 --audit-c 80000 --out replay.tsv 2> audit.log
```

This is an offline experiment. It first solves each position normally.
It then raises the target number of candidates after phase C from
`--c-keep` (normally 20,000) to the value of `--audit-c`. Staging and
all searches after C use the original settings. Each search completes
a group of candidates at a time, so the actual count can exceed the
target.

When the expanded solve wins, a third run uses the ordinary settings.
If the winning phase C prefix was missing, it replaces the last entry
of the ordinary pool. The solver checks that the same centre staging is
available and that the number of phase C entries stays fixed. It replays
all complete solutions on the original stickers. Use this without a
deadline or externally supplied stagings.

Each `audit-c` line on stderr gives the ordinary, expanded and replay
lengths (0 for a skipped replay), replacement flag, ordinary and expanded
pool sizes, then lengths through phase C for the first two winners.
The regular TSV contains the better of ordinary and replay, with total
time for the experiment. Choosing the prefix requires knowing the wider
answer in advance. This measures the effect of one particular selection
with hindsight and does not predict the accuracy of a learned selector.
