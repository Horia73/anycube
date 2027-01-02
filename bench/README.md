# Benchmarks

Mean moves and mean seconds per cube on the fixed scrambles in this
directory, on an Apple M1 Pro. Moves are counted in [OBTM](https://www.worldcubeassociation.org/regulations/#12a), the outer
block turn metric of the WCA regulations: a face turned together with any
number of layers under it is one move. [How the metrics differ](https://www.speedsolving.com/wiki/index.php/Metric).

## Against other solvers

Mean moves and, in brackets, mean seconds:

| Solver | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **anycube v0.3.0**, neural, normal | **38.8 (4.1)** | **61.7 (4.4)** | **94.6 (5.2)** | **131.0 (3.7)** | **176.9 (6.1)** | **222.9 (6.9)** | **282.7 (8.7)** |
| **anycube v0.3.0**, neural, fast (the default) | 39.2 (1.4) | 62.3 (1.6) | 96.2 (1.8) | 133.2 (1.6) | 181.2 (2.6) | 232.8 (3.0) | 288.9 (3.8) |
| **anycube v0.3.0**, classic, normal | 39.3 (1.5) | 66.6 (0.38) | 107.8 (2.2) | 151.4 (2.1) | 215.0 (1.6) | 283.4 (2.7) | 371.3 (3.2) |
| [dwalton76](https://github.com/dwalton76/rubiks-cube-NxNxN-solver), November 2026, the author's own figures | 45.2 | 73.9 | 128.3 | 178.6 | 294.8 | 355.4 | 516.4 |
| dwalton76, 2021 version, run here | 51.7 (1.6) | 79.8 (4.6) | 136.1 (43) | 194.4 (9.4) | 308.4 (15.8) | 368.0 (11.0) | 523.4 (24.8) |
| [gullicube](https://github.com/rokicki/gullicube) | 97.3 (9.8) | 166.3 (8.1) | 273.7 (8.5) | 396.3 (4.2) | 566.0 (8.9) | 703.0 (6.0) | 890.3 (10.5) |
| [Chen Shuang](https://github.com/cs0x7f) | 44.5 (0.14) | 70.6 (1.1) | | | | | |

Chen Shuang's solvers are [TPR](https://github.com/cs0x7f/TPR-4x4x4-Solver)
for the 4x4x4 and [cube555](https://github.com/cs0x7f/cube555) for the 5x5x5.
Every solver starts at the first scramble of the same file. dwalton76's
2021 version was run on fewer cubes than ours (100, 40, 10, 10, 5, 5 and 5
for sizes 4 to 10) and not above 10x10x10. The author of zuko (below) measured
the 4x4x4 of anycube v0.2.0 at 40.46 moves on 50 other cubes, where this page
had 40.55. Nobody else has reproduced the other numbers yet; a report of
different results is welcome.

dwalton76's version of November 2026
([92a9cb4](https://github.com/dwalton76/rubiks-cube-NxNxN-solver/commit/92a9cb41b))
has not been run here. The tables behind its 5x5x5 and 6x6x6 figures take
17 GB and 8.5 GB in memory and about 36 GB to build, and this machine has
16 GB. Its row is the table of its README, measured by the author on other
cubes, without times for whole solves. For the 2021 version the README and our
runs agreed to about 1%.

gullicube was run on the first 3 cubes of each size, with its own time budget
of about ten seconds. It counts in SSTM, the single slice turn metric (every
layer turned is one move), and that is what it is built to keep low; here
its solutions are counted in OBTM like the others, turns on one axis that
follow each other merged into the fewest outer block turns.

anycube on every size from 2 to 21, both engines: the
[README](../README.md#results).

## Against the newest solvers, on their own cubes

Four solvers of 2026 are far ahead of the ones above, and each has published
cubes with its solutions or can be run on ours. Each table is made on the same
cubes for both sides, and every solution, theirs and ours, was replayed on
stickers.

[rubiksolver](https://github.com/zball-bz/rubiksolver) publishes cubes, moves
and times for 4x4x4 to 13x13x13, from a Core Ultra 5 125H with eight threads;
ours are from the M1 Pro. Its program was not run here. For every size the
shortest of its published ways is taken:

| Cube | Cubes | rubiksolver | anycube, fast | anycube, normal | shorter / equal / longer |
|---|---:|---:|---:|---:|---:|
| 4x4x4 | 128 | 38.96 (6.06) | 39.23 (1.8) | 38.77 (4.4) | 40 / 71 / 17 |
| 5x5x5 | 128 | 65.25 (0.74) | 62.42 (2.0) | 61.77 (5.0) | 125 / 2 / 1 |
| 6x6x6 | 64 | 103.20 (0.47) | 96.23 (2.0) | 94.39 (6.0) | 64 / 0 / 0 |
| 7x7x7 | 64 | 141.80 (0.79) | 135.28 (1.8) | 131.22 (4.1) | 64 / 0 / 0 |
| 8x8x8 | 32 | 202.47 (0.21) | 180.50 (2.8) | 176.50 (6.4) | 32 / 0 / 0 |
| 9x9x9 | 32 | 260.91 (0.22) | 232.62 (3.5) | 226.12 (7.8) | 32 / 0 / 0 |
| 10x10x10 | 24 | 332.21 (0.41) | 293.71 (4.3) | 283.75 (9.8) | 24 / 0 / 0 |
| 11x11x11 | 16 | 410.00 (0.42) | 358.81 (5.1) | 348.00 (11.5) | 16 / 0 / 0 |
| 12x12x12 | 16 | 502.25 (0.63) | 430.19 (6.4) | 416.00 (13.9) | 16 / 0 / 0 |
| 13x13x13 | 16 | 592.81 (0.77) | 506.75 (6.8) | 489.75 (16.0) | 16 / 0 / 0 |

The last column counts cubes, normal against rubiksolver. Its other published
ways are much quicker than anycube: 69.1 moves in 0.03 seconds on the 5x5x5,
148.3 in 0.09 on the 7x7x7.

[eggg-solver](https://github.com/ArhanChaudhary/eggg-solver) solves the 4x4x4
and goes on to shorter solutions for as long as it is given. Run here with its
large tables, on the same M1 Pro and the first 50 of the same cubes, and on the
first 32 of them for the deep mode:

| Solver | Seconds | Moves, 50 cubes | Moves, 32 cubes |
|---|---:|---:|---:|
| eggg-solver | 2 | 39.27 (one not solved) | 39.26 (one not solved) |
| eggg-solver | 5 | 38.98 | 38.97 |
| eggg-solver | 10 | 38.82 | 38.84 |
| eggg-solver | 20 | 38.62 | 38.66 |
| anycube, fast | 1.8 | 39.12 | |
| anycube, normal | 4.3 | 38.68 | |
| anycube, deep | 22.5 | | 38.38 |

[zuko](https://github.com/juanAntonio14406/zuko-4x4x4-solver) v5.0 publishes
1,000 4x4x4 cubes with its solutions, 39.30 moves on average in 3.8 seconds (a
Ryzen 7 8745HS, 12 GB of memory). On the first 50 of them, where it has 39.44,
the normal speed of anycube takes 38.84 in 4.1 and 5 GB: shorter on 24 cubes,
as long on 25 and longer on one. zuko was not run here.

[egg-solver](https://github.com/ArhanChaudhary/egg-solver) finds the shortest
solution of a 3x3x3, as anycube does. Both on the M1 Pro, 100 cubes, each with
tables of about the size that it is made for:

| Solver | Tables | Seconds |
|---|---:|---:|
| egg-solver | 0.49 GB | 0.88 |
| egg-solver | 0.97 GB | 0.51 |
| egg-solver | 1.95 GB | 0.25 |
| anycube | 0.3 GB | 0.63 |
| anycube | 0.5 GB | 0.27 |
| anycube, as it comes | 0.9 GB | 0.12 |

## On an ordinary PC

A Ryzen 5 5600G (six cores) with an RTX 3060, Linux, the neural engine on the
first 8 cubes of a size, so half a move between two rows can be chance. Mean
moves and, in brackets, mean seconds:

| | Fast | Normal |
|---|---:|---:|
| 4x4x4, with the graphics card | 39.4 (1.5) | 39.0 (4.2) |
| 4x4x4, processor alone | 39.9 (1.7) | 39.4 (4.5) |
| 5x5x5, with the graphics card | 63.1 (1.9) | 61.5 (4.0) |
| 5x5x5, processor alone | 63.9 (1.9) | 62.4 (4.1) |

The searches are as wide as the machine is fast, so a slower one takes about
as long and finds slightly longer solutions. On Windows the program is built
and not yet measured.

## Reproducing

```bash
# one size: cubes, mean moves, mean seconds
./target/release/anycube row bench/scrambles101010-20.txt --size 10

# every size, recorded under a release name, then the tables written
# (--minor: the release takes the place of the newest row instead of adding one)
scripts/release.py measure v0.1.1 --minor
scripts/release.py readme
```

The other solvers' results are in `tpr-results.tsv`, `cube555-results.tsv`,
`dwalton*-results.tsv` and `gullicube*-results.tsv` (scramble and solution,
written in wide turns), cube by cube. `RESULTS.md` is the dated log of
every measurement, of what was tried and of what did not pay.
