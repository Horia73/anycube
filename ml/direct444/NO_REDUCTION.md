# A full-cube neural beam with a nine-turn lookup

This experiment searches the 96 stickers of a 4×4×4 directly. There is no
centre stage, wing pairing stage or 3×3×3 solver. The network scores each
beam layer. The reverse index permits all 27 OBTM generators, including
wide turns up to the last move. The input state and one global choice of
hold are the only information passed to each attempt.

## Run on a CUDA host

Prepare the geometry and environment described in [README.md](README.md).
Copy the Python files, the `cuda444` directory, `geometry.json`, a
full-cube checkpoint and a file with one scramble per line. The original
54.1-million-parameter [Wide model](../../bench/direct444-pieces.md) is
`runs/pieces/wide.npz` in the local experiment archive. The outer-turn
checkpoint in `runs/finish` was trained for a different search.

The following command expects the full-cube checkpoint as `wide.npz`.
Use a CUDA-enabled PyTorch build, NumPy and CuPy compatible with the
CUDA runtime. For CUDA 12.6 the existing setup uses
`cupy-cuda12x==13.6.0`.

```sh
python -u -m cuda444.direct --geometry geometry.json --model wide.npz \
  --inputs scrambles.txt --out - --width 131072 --check > direct.jsonl
```

The optional checks replay 80 walks of length zero through nine on the
full sticker model. After one warmup, `ready` and the startup time appear on
stderr. The program writes and flushes one JSON object per input. The first
attempt uses a beam of 65,536 or the requested width, whichever is smaller.
Use `--first-width` to change this. Remaining time can go to additional holds
at the requested width, with the length limit tightened after every success.

The default 3.68-second deadline is checked between beam layers. A running
kernel or verification can extend the measured time. The `seconds` field
includes applying the scramble, search, GPU synchronization and sticker
verification. It excludes startup, the initial checks, warmup and input or
output transport. Treat `solution: null` as a miss, including in the success
rate. An empty string represents an already solved cube. Replay the words
independently using the Rust verifier before reporting results.

## Reverse index

The path table joins two three-turn lists. A Bloom filter extends the
lookup by one move. At each beam depth the solver tests zero, one and two
additional unrestricted turns before the filter. A hit is resolved against
the underlying path table and replayed on all 96 stickers. The two main
arrays consume 2 GiB and 8 GiB respectively. Reserve additional memory for
the model, beam, candidate lists and runtime. Bounded buffers, finite beam
widths, hash-based pruning and the deadline preclude an optimality guarantee.

## Optional training experiment

```sh
python -u learn.py --geometry geometry.json --init wide.npz --out varied \
  --width 2048 --blocks 6 --relations --varied --steps 24576 --batch 16384 \
  --depth 40 --chunk 8 --every 4096 --lr 0.00024 --policy 0.2 \
  --seed 771633 --graph --seconds 1150
```

Half the walks use the ordinary distribution. For the other half, the
probability of a wide turn starts between 3.5% and 22.5% near solved and
increases linearly to one third. This changes the distribution of near-goal
positions while preserving both types of turn at every depth. Each training
target is an inverse move and a walk length. The length is an upper bound
on distance. Compare `--model varied/weights.npz` with `--model wide.npz` on
the same held-out inputs and record all failures.
