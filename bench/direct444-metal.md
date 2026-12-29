# Four seconds per cube on an M1 Pro

All 100 timed requests finished in less than four seconds on the
ten-core M1 Pro with 16 GiB. The hybrid averaged **40.37 OBTM** and
**1.999 seconds**. The slowest request took 3.258 seconds. Loading
the network and building the six-move index took an additional
3.039 seconds once, after imports. This is a result for a warm
process, with no hard deadline guarantee.

[Solutions and timings](direct444-metal.tsv) · [Code](../ml/direct444/mac.py)
· [Native timings](direct444-ranked.md#timing-the-mac)

| Solver | Solved | Mean moves | Mean s | Median s | p95 s | Maximum s |
|---|---:|---:|---:|---:|---:|---:|
| Native normal in the earlier run | 100/100 | 40.40 | 0.709 | 0.657 | 1.218 | 1.758 |
| Native normal plus the Metal search | 100/100 | 40.37 | 1.999 | 1.931 | 2.489 | 3.258 |

## What the model contributes

For each scramble we start normal mode and a second native process
that generates short reductions. The latter uses a 14-million-node
budget and exports paths of up to 25 moves. Its wall-time limit is
2.35 seconds. The outer-turn network ranks continuations in inverse
and forward order, with up to 8,192 beam entries. The CPU handles the
path index and integer operations. The neural network runs on the
integrated GPU via PyTorch MPS. No weights were trained on the Mac.
The large CUDA tables and the H200 centre search are absent here.

The network branch produced 97 valid solutions, averaging 41.67
among those answers. On cases 14, 17 and 66 the generator timed out
and normal mode supplied the answer. Across the 97 comparisons,
the neural branch won three times, tied 21 times and lost 73 times.
All three wins saved one move each, on cases 25, 34 and 46. Native
lengths matched the earlier normal run on all 100. The hybrid kept
the shorter verified answer. The independent Rust verifier accepted
all 297 recorded words, including the final selection on every row.

The neural model has 6,379,036 parameters. In a separate warm
microbenchmark, ten evaluations of a batch of 2,048 reduced positions
had median times of 10.97 ms on Metal and 51.99 ms on three CPU threads.
Inputs were already on the relevant device. We copied the two outputs
to the CPU before stopping each timer. A full request includes many
such evaluations along with generating and scoring paths. The two
branches run concurrently, so their times overlap.

## Reproduction

Build the release targets and run from the project root on Apple
silicon with the 4×4 tables ready. The benchmark used Python 3.12,
PyTorch with MPS support and NumPy. Use the geometry and outer model
from the ranked solver archive in the two paths below.

```sh
cargo build --release --example pool444 --bin anycube
target/release/anycube scrambles --size 4 --length 100 --count 100 --seed 9203820 > next.txt
python -u ml/direct444/mac.py --geometry ml/direct444/runs/finish/geometry.json \
  --model ml/direct444/runs/finish/weights.npz < next.txt > metal.jsonl
```

With no input redirection the worker accepts a new scramble on each
line. Wait for `ready` before timing the first request. The search
checks a deadline between beam levels. The native solver has a soft
time limit and can finish later if it is the only branch still able
to return an answer. Timings include launching both native processes,
generation, neural inference, verification and waiting for normal
mode. They exclude loading Python, the one-time setup and writing JSON.
The 100 long scrambles have been used during development.
