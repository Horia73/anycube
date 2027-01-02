# Lookup tables

Generated on first use into `tables/` (set `ANYCUBE_TABLES` to move them). The installed
program keeps them with the user's application data instead
(`~/Library/Application Support/anycube/tables` on macOS,
`~/.local/share/anycube/tables` on Linux), unless a `tables/` directory is
where it is run.

## The neural engine

It comes with its networks and needs few tables: those of the 3x3x3 below
(1.3 GB), which finish every size. Only the normal and deep modes of the 4x4x4
add 2.1 GB, made in three quarters of a minute, for the search by tables that
runs beside the network:

| File | Size | Contents |
|---|---|---|
| `pairing-centres.bin` | 1.11 GB | moves to pair the dedges and solve one pair of centres together |
| `staged-moves.bin` | 401 MB | for each way the centres can be staged the moves that lead nearer |
| `pairing.bin` | 240 MB | moves to pair the dedges |
| `staged-ways.bin` | 214 MB | the last six moves of the staging, by where they start |
| `stage-*.bin`, `phase2.bin`, `phase3-centres.bin`, `tail444-seven.bin` | 86 MB | bounds for the centres, and the last seven moves of the pairing |

On a machine with less than 7 GB of memory the network searches alone there.

Two files of one line keep what the program has measured on this machine:
`neural-pace.txt` and `layers-pace.txt`. Delete them to have it measured again.

## The 3x3x3, and the end of every larger cube

1.3 GB, made in about ten seconds:

- `sets333-900.bin` (1.07 GB): for every number of moves up to ten the
  positions, as far as opposite colours go, that are at most so many moves
  from solved. The neural engine and every deep mode finish with it too: it
  finds the best of very many reduced cubes. On a machine with less than 7 GB
  of memory it is `sets333-300.bin` (444 MB), which makes the optimal solver
  several times slower; below 3 GB the 3x3x3 is solved without it.
- `phase1-333.bin` (122 MB: the distances of the first phase of the two-phase
  search for classes of positions under 16 symmetries, the shortest ways of
  the positions within 7 moves of the subgroup and the moves that lead nearer
  from those at 8), `phase2-333.bin` (57 MB: corners and U/D edges of its
  second phase together) and `cube333.bin` (10 MB). The fast mode needs only
  these, made in five seconds.

The library also builds for `wasm32-unknown-unknown`, with the 2x2x2 and
3x3x3 solvers only. There is no file system there, so they build their
tables in memory (0.1 s and 0.7 s), and the 3x3x3 runs without
`phase2-333.bin`.

## The classic engine

The 4x4x4 set is 4.6 GB; its large files take about three minutes on 8 cores,
once.

| File | Size | Time on 8 cores | Contents |
|---|---|---|---|
| `centres-exact.bin` | 2.37 GB | 105 s | moves to stage all centres, every centre state |
| `slice-exact.bin` | 1.72 GB | 55 s | 3x3x3 distance to "no twist, no flip, slice edges in place" |
| `phase1-333.bin`, `phase2-333.bin` | 179 MB | 5 s | the two-phase search of the 3x3x3, which finishes every size |
| `pairing.bin` | 240 MB | 20 s | moves to pair the dedges in phase 3 |
| `tail444-seven.bin` | 32 MiB | on first use | seven-move phase 3 suffixes by wing permutation, centres and parity |
| nine small files | 70 MB | under 1 s | everything else, so that start-up reads instead of rebuilding |

The 2x2x2 solver needs only `cube222.bin` (3.7 MB).

The 5x5x5 solver has its own tables, 2.1 GB, generated in about a minute on
10 cores: `phase4-555-*.bin` (850 MB, phase P), `phase5-555*.bin` (600 MB,
phase E), `phase2-555.bin` (331 MB, centres), `phase3-555-sym.bin` (175 MB,
phase C, one entry per class under its 16 symmetries) and four small ones. It
also uses `stage555-bloom8.bin` (352 MiB) and the tables of the 3x3x3.
The first 64 MiB hold lower bounds for the first centre phase. Two blocked
Bloom filters (32 and 256 MiB) screen the last seven and eight moves.
Upgrading generates this file once and leaves the older 320 MiB
`stage555-near8.bin` untouched. Older builds still use that file.
`--joint` needs two more,
`centres555-x.bin` and `centres555-t.bin` (300 MB each, 100 s to generate).

The 6x6x6 and 7x7x7 solvers add about 0.7 GB (`axes-*.bin`, `stage666-*.bin`,
`stage777-*.bin`).

Sizes from 8 up need no tables of their own size: they use the ones above,
and fifteen small ones for matching rows of centres (`ring-*.bin`, 24 MB
each, half a minute to make the larger kind), which every size shares:
for the columns a step makes alike, what one axis needs over both rows,
and what one row needs on two axes together. With everything generated, for
both engines, the directory holds about 11 GB. (Twelve more of the same size
are made only if a row is not matched that way and falls back on the older
one; no cube of the test sets does.)

The normal and deep modes of the 4x4x4 add the first two and the fourth file of
the table at the top, 1.7 GB, about a minute and a half, once. Below 7 GB of
memory both do without them.

`phase1-exact.bin` (554 MB), which releases up to v0.1.0 made for the 3x3x3
step of every size, is no longer read and can be deleted.
