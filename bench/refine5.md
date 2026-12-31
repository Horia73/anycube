# Reopening the endings of 64 verified 5×5×5 solves

[Paired lengths, timings and words](refine5.tsv) ·
[Neural benchmark](neural-n.md) · [Earlier 5×5×5 runs](direct555.md) ·
[Search implementation](../examples/refine5.rs)

**65.09375 OBTM** on the second set of 64 scrambled cubes, with every answer
checked on all 150 stickers. Normal mode averaged 66.53125. Taking the
shorter of normal and the published neural result averaged 66.00000.
The best length observed for each case remains an upper bound on its
optimal distance. The 60-move average remains 5.09375 moves away.
The returned lengths were 62 once, 63 twice, 64 on 13 cases, 65 on 24,
66 on 22 and 67 twice.

## What made a difference

The sources are 250-turn random walks from seed 92017031. They were
already used for the earlier comparisons. This is exploratory reuse
of a fixed set. Every continuation starts with a verified solution.
The search never sees an inverse-scramble answer.

| Search or selection | Mean OBTM | Additional mean seconds per case |
|---|---:|---:|
| Native normal | 66.53125 | 0.823 CPU, archived |
| Neural 262,144 and 524,288, shorter result | 66.64063 | 7.318 GPU, archived |
| Shorter of those two methods | 66.00000 | Selection only |
| Additional unrefined neural widths 131,072 and 262,144 | 66.00000 | 1.276 + 2.436 GPU, archived |
| Native search A by itself | 65.96875 | 3.089 CPU |
| Shortest source so far | 65.56250 | Selection only |
| Revisit fixed outer-turn finishes | 65.51563 | 0.883 CPU |
| Reopen the last wide turn | 65.46875 | 0.754 CPU |
| Reopen phase E | 65.46875 | 0.030 CPU |
| Search the shortest resulting prefixes more deeply | 65.34375 | 0.520 CPU |
| Native search B by itself | 65.71875 | 4.385 CPU |
| Shorter of first refinement and B | 65.17188 | Selection only |
| Refine these two words together | 65.09375 | 1.587 CPU |

The neural network supplied some complete candidate words. It was never
trained locally. This run used previously saved words for the neural
searches and normal control, and spent **11.248 seconds of new CPU work
per case** across both native searches and two rounds of refinement.
No new GPU time was rented. Reproducing all sources from scratch would
also incur the earlier costs. The archived A100 PCIe runs total 11.030
seconds per case, counting the shared refined 262,144 run once.
The earlier CPU normal timing comes from the matching 64 archived
`fresh-base.tsv` records. New timings are wall-clock measurements on a
shared M1 Pro with three Rayon threads. They exclude setup, file I/O and
the separate verification command. Cases on the second pass took between
0.299 and 20.889 seconds with a median of 0.849. Several other CPU jobs
overlapped this pass. The archived and new timings are not directly comparable.

The minimum over **all native and neural source words before refinement**
was 65.34375. The shortest native answers on each case among normal, A and B
averaged 65.56250. Against the full unrefined set
the final word was shorter on 14 and equal on 50.
Against normal it was shorter on 53 and equal on 11.
The fallback includes the prior answer, so the final word cannot get
longer. The native presets are unchanged.

The extra native search B shortened 8 of the 64 first-pass words.
The final refinement then shortened 4 of those paired selections.
Its fixed-prefix probes found 0 shorter endings, ruled out improvement on
72 and exhausted the node allowance on 45.

## Procedure

1. Match the second set of [neural outputs](neural-five.tsv) to the
   [previous words](direct555-fresh.tsv) by index, scramble and normal
   solution. The two unrefined neural runs contribute additional paths
   even when they lose the direct length comparison. Search A explores
   4,000 centre stagings and keeps up to 2,600 results in phase P. Search
   B changes the opening using 24 shortest choices of phase B per first
   stage, up to 512 inserted moves, and a 45,000-target pool at phase C.
2. Merge only commuting moves about a common axis, moving face turns
   into the outer-only finish where possible. Deduplicate identical
   reduced 3×3×3 positions by keeping a shortest prefix. The primary
   pass saw 259 distinct source words and 257 such outer positions.
3. For each fixed prefix, search the 18 outer moves for a strictly
   better total. With a one-million-node allowance the first pass found
   three shorter endings, ruled out improvement over the supplied
   threshold on 199 of those 257 positions, and exhausted its budget on
   55. These counts apply to fixed prefixes with outer-only endings.
   They cannot certify the unrestricted 5×5×5 distance.
4. Use the existing reverse index of five turns to bridge up to nine
   moves across the last wide turn. Each cut permits one extra move
   within the span. Replay and deduplicate, then try at most 192
   alternatives with first-phase depth 11. We keep only alternatives
   with room for at least 12 outer moves under the current bound. This
   heuristic can miss shorter endings.
5. For cuts 7 through 18 moves before the final wide turn, try the six
   axis frames and up to two setup moves into the last pairing phase E.
   Check the wing split, middle triples, centre axes and parity. Search E
   with a cap on total prefix cost, at most one beyond the shortest seed
   reduction and leaving at least 15 turns for the finish. This produced
   1,621 unique endpoints in the first pass after per-case deduplication
   but gave no immediate improvements at first-phase depth 11.
6. Pool the E outcomes, late-turn alternatives and original endpoints.
   Try the shortest 48 at first-phase depth 12, then six at depth 13.
   This saved eight more turns in the first pass. Their source is mixed,
   so this does not isolate a contribution from E. Repeat on the best
   resulting word and native B, using span eight and a smaller allowance
   of 300,000 nodes per fixed prefix.

## Reproduce

Run from the repository root with the usual native tables. The Python
helper needs only the standard library. The recorded GPU outputs are in
Git. The first three cases were also used to time a full-mode attempt
and a small continuation pilot. The pilots used 22.33 and 6.76 seconds of measured search time respectively,
excluding setup. Neither supplied candidate words to the reported runs.

```sh
export RAYON_NUM_THREADS=3
cargo build --release --no-default-features --locked --bin anycube --example refine5
a=target/release/anycube
h=target/release/examples/refine5
f=target/refine5
python3 bench/refine5.py prepare
"$a" bench5 "$f/fresh.txt" --mode full --p-keep 2600 --e-keep 384 --pool 320 \
  --deeper 12:100,13:10 --deep-room 18 --out "$f/native-high.tsv"
python3 bench/refine5.py join
"$h" 9 2 1000000 < "$f/all.tsv" > "$f/primary.tsv"
"$a" bench5 "$f/fresh.txt" --mode normal --staged 5000 --b-choices 24 --b-insert 512 \
  --a-budget 900000 --labellings 24 --c-keep 45000 --p-keep 2500 --e-keep 300 \
  --pool 240 --deeper 12:60,13:8 --deep-room 18 --out "$f/native-spread.tsv"
python3 bench/refine5.py revisit
"$h" 8 2 300000 < "$f/revisit.tsv" > "$f/secondary.tsv"
python3 bench/refine5.py report --out "$f/refine5.tsv"
"$a" verify --size 5 "$f/verify.tsv"
```

The CLI verified 576 of 576 rows, including all source words, the
two fresh native attempts and both refinement results. Repeated words
are included. To check only the final 64 answers from Git, use the built
CLI and the checked-in table.

```sh
awk -F '\t' 'NR>1 {print $(NF-4) "\t" $NF}' bench/refine5.tsv > target/refine5-answers.tsv
target/release/anycube verify --size 5 target/refine5-answers.tsv
```
