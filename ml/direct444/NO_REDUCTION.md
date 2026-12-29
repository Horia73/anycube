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

## Timed comparison on 100 long scrambles

Both versions ran on a single H200, one request at a time. We used the
[matching benchmark inputs](../../bench/direct444-matching.md) in the same
order for the two separate runs. Each input has 100 turns. We used
`--first-width 65536 --width 131072 --seconds 3.68 --check`. The two
runs used 11.03 and 9.38 seconds of setup and checks after imports.
The independent Rust verifier and full sticker replay accepted all 200
answers. All 200 warm requests finished in under four seconds.

| Checkpoint | Mean OBTM | Range | Mean s | p95 s | Max s |
|---|---:|---:|---:|---:|---:|
| [Wide](../../bench/direct444-unrestricted.tsv) | 48.62 | 44–55 | 3.697 | 3.718 | 3.721 |
| [Varied](../../bench/direct444-varied.tsv) | 48.34 | 42–53 | 3.702 | 3.721 | 3.723 |

Maxima are rounded up to milliseconds. The new checkpoint used 335,544,320
training examples on an A100 PCIe. The spot rental was interrupted after
the save at step 20,480 of the 24,576-step schedule above. We used that
checkpoint, with the original learning rate schedule intact.

Varied found shorter answers 39 times, tied 29 times and lost 32 times.
The mean saving of 0.28 has a paired 95% bootstrap interval of −0.17 to
0.72 moves, using 10,000 resamples of the positions with NumPy seed 42.
The experiment does not establish a reliable improvement. Neither run
reached 38 moves on any input.

For Varied, 80 words end with a wide turn. The average solution takes
47.86 turns through the last wide turn and 0.48 more afterwards.
In comparison the four-GPU search with learned priorities takes 25.24
and 13.20 turns respectively on these inputs. These are counts from
the returned words. They do not measure where an algorithm switches stages.
