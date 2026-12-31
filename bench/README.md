# Benchmarks

Mean moves and mean seconds per cube on the fixed scrambles in this
directory, on an Apple M1 Pro. Moves are counted in [OBTM](https://www.worldcubeassociation.org/regulations/#12a), the outer
block turn metric of the WCA regulations: a face turned together with any
number of layers under it is one move. [How the metrics differ](https://www.speedsolving.com/wiki/index.php/Metric).

[Local hybrid search on Apple Silicon](mac-hybrid.md) compares Rapid and Normal on the same long scrambles and includes a control for candidate ranking.

## Against other solvers

Moves, lower is better:

| Solver | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **anycube v0.2.0** | **40.6** | **67.3** | **107.7** | **152.3** | **227.4** | **301.4** | **393.8** |
| [dwalton76](https://github.com/dwalton76/rubiks-cube-NxNxN-solver), November 2026, his own figures | 45.2 | 73.9 | 128.3 | 178.6 | 294.8 | 355.4 | 516.4 |
| dwalton76, 2021 version, run here | 51.7 | 79.8 | 136.1 | 194.4 | 308.4 | 368.0 | 523.4 |
| [gullicube](https://github.com/rokicki/gullicube) | 97.3 | 166.3 | 273.7 | 396.3 | 566.0 | 703.0 | 890.3 |
| [Chen Shuang](https://github.com/cs0x7f) | 44.5 | 70.6 | | | | | |

Seconds, lower is better:

| Solver | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **anycube v0.2.0** | 1.8 | **0.80** | **6.7** | **3.9** | **4.3** | **4.1** | **6.7** |
| dwalton76, 2021 version | 1.6 | 4.6 | 43 | 9.4 | 15.8 | 11.0 | 24.8 |
| gullicube | 9.8 | 8.1 | 8.5 | 4.2 | 8.9 | 6.0 | 10.5 |
| Chen Shuang | **0.14** | 1.1 | | | | | |

Chen Shuang's solvers are [TPR](https://github.com/cs0x7f/TPR-4x4x4-Solver)
for the 4x4x4 and [cube555](https://github.com/cs0x7f/cube555) for the 5x5x5.
Every solver starts at the first scramble of the same file. dwalton76's
2021 version was run on fewer cubes than ours (100, 40, 10, 10, 5, 5 and 5
for sizes 4 to 10) and not above 10x10x10. Nobody else has reproduced these
numbers yet; a report of different results is welcome.

dwalton76's version of November 2026
([92a9cb4](https://github.com/dwalton76/rubiks-cube-NxNxN-solver/commit/92a9cb41b))
has not been run here. The tables behind its 5x5x5 and 6x6x6 figures take
17 GB and 8.5 GB in memory and about 36 GB to build, and this machine has
16 GB. Its row is the table of his README, measured by him on his own
cubes, and he gives no times for whole solves. For the 2021 version his
README and our runs agreed to about 1%.

gullicube was run on the first 3 cubes of each size, with its own time budget
of about ten seconds. It counts in SSTM, the single slice turn metric (every
layer turned is one move), and that is what it is built to keep low; here
its solutions are counted in OBTM like the others, turns on one axis that
follow each other merged into the fewest outer block turns.

anycube on every size from 2 to 21, with the slowest cube and the memory
of each: the [README](../README.md#results).

## Direct neural 4×4×4 experiment

[H200 pilot and verified solutions](direct444.md) compares a direct neural
search with normal mode on the same long scrambles and short walks.
The [A100 model](direct444-spot.md) and [seven rounds of search](direct444-rounds.md)
measure the effect of more training and wider beams. The
[replay and hybrid study](direct444-hybrid.md) compares direct and
normal solutions by scramble length, certifies short solutions and
tests neural selection against random alternatives at equal call counts.
The [model size and GPU comparison](direct444-pieces.md) measures direct
search on 100 further 100-turn scrambles, including a 209 M model, and
compares training cost on four types of GPU.
The [direct scoring and neural continuations study](direct444-bridge.md)
compares direct 4×4×4 search, neural beams from incomplete paths and
three native CPU searches on 100 new positions.

## Reproducing

```bash
# one size: cubes, mean moves, mean seconds, slowest cube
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
