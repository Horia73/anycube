# Lookup tables

Generated on first use into `tables/` (set `ANYCUBE_TABLES` to move them). The installed
program keeps them with the user's application data instead
(`~/Library/Application Support/anycube/tables` on macOS,
`~/.local/share/anycube/tables` on Linux), unless a `tables/` directory is
where it is run.
An ordinary 4x4x4 search uses about 2.9 GB on disk. The `--exact` pass,
enabled by `--mode full`, also needs `slice-exact.bin` (1.72 GB).
Generating these tables takes a few minutes on eight cores.

| File | Size | Time on 8 cores | Contents |
|---|---|---|---|
| `centres-exact.bin` | 2.37 GB | 105 s | moves to stage all centres, every centre state |
| `slice-exact.bin` | 1.72 GB | 55 s | 3x3x3 distance to "no twist, no flip, slice edges in place" |
| `phase1-333.bin`, `phase2-333.bin` | 179 MB | 5 s | the two-phase search of the 3x3x3, which finishes every size |
| `pairing.bin` | 240 MB | 20 s | moves to pair the dedges in phase 3 |
| `tail444-seven.bin` | 32 MiB | on first use | seven-move phase 3 suffixes by wing permutation, centres and parity |
| `tail444-eight-256.bin` | 256 MiB | on first use with `--tail8` | optional joint test one move earlier in the 4x4x4 search |
| nine small files | 70 MB | under 1 s | everything else, so that start-up reads instead of rebuilding |

The 2x2x2 solver needs only `cube222-moves.bin` (1.84 MB). It stores the
first optimal move in four bits. Older versions used `cube222.bin` (3.7 MB).
The 3x3x3 solver needs
190 MB, made in about five seconds: `cube333.bin` (10 MB), `phase2-333.bin`
(57 MB: corners and U/D edges of its second phase together) and
`phase1-333.bin` (122 MB: the distances of its first phase for classes of
positions under 16 symmetries, the shortest ways of the positions within
7 moves of the subgroup and the moves that lead nearer from those at 8).
`--mode full` adds `slice-exact.bin`. The native exact search also
builds a 35 MB index in RAM from the first-phase table. It shares this
index across all cubes in the process.

The library also builds for `wasm32-unknown-unknown`, with the 2x2x2 and
3x3x3 solvers only. There is no file system there, so they build their
tables in memory (0.1 s and 0.7 s), and the 3x3x3 runs without
`phase2-333.bin`.

The 5x5x5 solver has its own tables, 2.1 GB, generated in about two minutes on
8 cores: `phase4-555-*.bin` (850 MB, phase P), `phase5-555*.bin` (600 MB,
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
`stage777-*.bin`). The 6x6x6 wing split index is built in memory and
shared across all cubes that use the inner 6x6x6 solver.

Sizes from 8 up need no tables of their own size: they use the ones above,
and fifteen small ones for matching rows of centres (`ring-*.bin`, 24 MB
each, half a minute to make the larger kind), which every size shares:
for the columns a step makes alike, what one axis needs over both rows,
and what one row needs on two axes together. With everything generated
the directory holds about 8.2 GB. (Twelve more of the same size are made
only if a row is not matched that way and falls back on the older one;
no cube of the test sets does.)

`phase1-exact.bin` (554 MB), which releases up to v0.1.0 made for the 3x3x3
step of every size, is no longer read and can be deleted.
