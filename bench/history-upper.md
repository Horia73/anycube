# How short can the archived walks be when their history is known?

**The archived 20×20 position has a verified 987-move solution.**
Its 1,000-turn scramble is available, so reversing the scramble immediately
gives a 1,000-turn upper bound. Combining commuting turns reduces that to
993. Accounting for changes of hold saves another six turns. The analogous
witness on the single 15×15 position takes 739 moves.

The [witnesses](history-upper.tsv) use information excluded from the
[solver benchmark](neural-n.md). They establish upper bounds on the
optimal distances of those exact inputs. The optimum itself is unknown.
These witnesses are kept separate from all solver scores and training data.
One walk each on sizes 12, 15 and 20 gives no estimate of the fraction of
well-mixed 20×20 positions solvable in fewer than 1,000 turns.

## Verified history-only bounds

Lengths are means in outer block turns, counting every power as one turn.
The last column reports the range of the individual upper bounds.

| Size | Walks | Walk length | Commuting only | With changes of hold | Range |
|---|---:|---:|---:|---:|---:|
| 5×5 | 128 | 250 | 240.594 | 240.594 | 230–248 |
| 6×6 | 32 | 300 | 291.188 | 282.969 | 275–296 |
| 7×7 | 32 | 300 | 291.125 | 291.125 | 277–297 |
| 8×8 | 10 | 320 | 313.6 | 307.9 | 301–314 |
| 9×9 | 10 | 360 | 353.8 | 353.8 | 348–357 |
| 10×10 | 5 | 400 | 392 | 385.2 | 380–390 |
| 12×12 | 1 | 600 | 580 | 574 | 574 |
| 15×15 | 1 | 750 | 739 | 739 | 739 |
| 20×20 | 1 | 1,000 | 993 | 987 | 987 |

The original [sticker-only searches](neural-n.md) returned 977 neural
and 946 native turns on 15×15, and 1,917 neural and 1,754 native turns
on 20×20. Those searches had to reconstruct a route from the observed
stickers. The history supplies one route for free. Walking back along it
can save hundreds of turns on these large inputs. A long result from a
sticker-only solver therefore gives little evidence about the minimum
for these particular walks.

## Construction and verification

1. Read only the sample ID, size, mode, case and scramble from the
   [5×5](neural-five.tsv) and [larger](neural-n.tsv) archives. Check that
   reused transfer rows repeat the original walk and count each input once.
2. Reverse the moves and invert every power. In each run on a single axis,
   combine powers of the same block modulo four. Delete an empty run and
   let any newly adjacent turns on the same axis combine.
3. On an even cube, a turn of exactly half the layers from one side is
   equivalent to the same power on the opposite side followed by a
   whole-cube rotation. Carry that rotation through all subsequent moves
   by renaming their faces. Merge commuting turns again. For example,
   `3Uw 3Dw'` on a 6×6 is a free change of hold.
4. Save the shorter verified word. The [Python check](../ml/direct444/history_bounds.py)
   gives all 6N² stickers distinct labels and requires that scramble plus
   witness equal one of the 24 whole-cube orientations. The independent
   Rust CLI checks the visible stickers. Both accepted **220 of 220**.

To reproduce from the repository root using the existing Python environment
with NumPy and PyTorch, run

```sh
cargo build --release --no-default-features --locked --bin anycube
PYTHONPATH=ml/direct444 python -m unittest test_history_bounds
python ml/direct444/history_bounds.py --out target/history-upper.tsv
cmp target/history-upper.tsv bench/history-upper.tsv
```
