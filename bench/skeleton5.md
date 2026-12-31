# Lifting shorter projected words on 5×5×5

[Counts and checked words at every cut](skeleton5.tsv) ·
[Shortest final words](skeleton5-answers.tsv) · [Baseline](refine5.md)

**65.09375 → 65.078125 OBTM** on the same 64 inputs. Case 23 improved
from 66 to 65, with 63 ties. The same full word appeared from both the
two-turn and the four-turn cut at both depths. Searching deeper added
no further improvement. All 512 positive controls and all 512 checkpoint
outputs passed verification, as did the final 64 selected words.

The idea of projecting the corners and middle edges and then finding
compatible turn widths already appears in `src/lift.rs`. The existing
`improve_tail` inspects positions near the last wide turn, tries up to
37 ordinary, first-move and last-move variants per projected state and
also considers extra moves. Here `Two3::candidates` searches six variants
and collects up to 10,000 candidates with at most four shortest second
phases per first phase, using a moving four-turn slack. We keep only
strictly shorter face words and try one or two layers for each move.
There are no additional insertions.

Each run processes the same 64 previously refined words. The generator
receives only those words. It reconstructs a checkpoint by undoing the
suffix from solved, at gaps of 2, 4, 6 and 8 turns before the final wide
turn completes reduction. As a positive control it projects the known
suffix and checks that width recovery can solve the checkpoint. Each
new projected word must solve the core before width recovery. The Rust
CLI then separately checks all 150 stickers using the original scramble.

| First-phase depth | Gap | Generated | Strictly shorter | Widths found |
|---|---:|---:|---:|---:|
| 12 | 2 | 73,998 | 83 | 1 |
| 12 | 4 | 254,669 | 1,478 | 1 |
| 12 | 6 | 275,875 | 29,954 | 0 |
| 12 | 8 | 263,363 | 148,920 | 0 |
| 13 | 2 | 143,076 | 143 | 1 |
| 13 | 4 | 381,537 | 3,253 | 1 |
| 13 | 6 | 437,856 | 56,433 | 0 |
| 13 | 8 | 423,643 | 274,810 | 0 |

At depth 12, 180,435 shorter candidates gave two lifts. At depth 13,
334,639 gave two lifts. No width search exhausted its 25,000-node
allowance. The two jobs took 7.794 and 30.850 seconds of wall time for
all 64 words on a shared Apple M1 Pro with three Rayon threads.
These are incremental costs after obtaining the prior solutions.

Counts are summed per checkpoint after deduplication within that search.
The two depth runs overlap. Their counts cannot be added to infer unique
attempts. A capped parallel search can return a different candidate set
on another run. A failed lift rules out only that particular face word
at fixed length. This experiment provides no lower bound for the full cube.

## Reproduce

```sh
export RAYON_NUM_THREADS=3
cargo build --release --no-default-features --locked --example skeleton5 --bin anycube
awk -F '\t' 'NR>1 {print $NF}' bench/refine5.tsv > target/words5.txt
for depth in 12 13
do
  target/release/examples/skeleton5 "$depth" 10000 < target/words5.txt > "target/widths-$depth.tsv"
done
target/release/anycube verify --size 5 bench/skeleton5-answers.tsv
```
