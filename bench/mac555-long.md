# 5×5×5 on the M1 Pro

We ran the native solver sequentially on 100 new 150-turn scrambles
in each mode. The machine had a ten-core Apple M1 Pro and 16 GiB of RAM.
Each of the 300 answers passed both the benchmark sticker check and a
separate replay with `anycube verify --size 5`.
[Input, per-stage lengths, times and returned words](mac555-long.tsv)

| Mode | Mean OBTM | Mean s | Median s | p95 s | Maximum s | Under 4 s |
|---|---:|---:|---:|---:|---:|---:|
| fast | 68.74 | 0.116 | 0.114 | 0.175 | 0.260 | 100 |
| normal | 66.72 | 0.411 | 0.394 | 0.556 | 1.203 | 100 |
| full | 66.02 | 3.112 | 2.933 | 4.493 | 7.417 | 91 |

Times come from the millisecond column, with interpolated quantiles.
The first run included 57.02 seconds of table setup before measurements.
The other two loads took 0.28 seconds each. Hardware load can vary between
runs. These are random-move scrambles and measured upper bounds on solution
length. They do not establish the optimal distance distribution.

## What changes with more search

| Mode | Centres A+B | Edges C+P+E | 3×3×3 |
|---|---:|---:|---:|
| fast | 18.23 | 32.88 | 17.63 |
| normal | 17.91 | 31.72 | 17.09 |
| full | 17.86 | 31.39 | 16.77 |

Full mode saved 0.70 turns over normal for 2.70 additional seconds per
cube on average. Edge reduction accounts for about 47% of the normal-mode
word. In the 5×5×5, the two wings must agree with the middle piece of
their edge. A pair of wings can already agree with each other while both
are wrong for that middle piece. Centre staging also has to handle both
the diagonal and axial orbits of movable centres. The 4×4×4 search tables
therefore need different coordinates before they can be used here.

## Reproduction

```sh
cargo build --release --bin anycube
target/release/anycube scrambles --size 5 --count 100 --length 150 --seed 9205520 > long5.txt
for mode in fast normal full
do
  target/release/anycube bench5 long5.txt --mode "$mode" --out "$mode.tsv"
done
```
