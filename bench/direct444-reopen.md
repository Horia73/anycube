# Restoring the centre groups during 4×4×4 wing pairing

The best verified set now averages **37.97 OBTM** on the same 100
scrambles of 100 turns. We saved one move against the
[37.98 reference](direct444-combined.tsv). Reaching a mean of 37
still requires 97 fewer moves in total.

[Solutions, times and late-turn examples](direct444-reopen.tsv) ·
[Prior comparison](direct444-quarter.md) ·
[Mac measurements and port plan](direct444-mac-plan.md)

| Stage | 36 | 37 | 38 | 39 | Mean |
|---|---:|---:|---:|---:|---:|
| Previous verified answers | 3 | 14 | 65 | 18 | 37.98 |
| Replace the last 15 turns | 3 | 14 | 65 | 18 | 37.98 |
| Keep the shortest verified answer | 3 | 14 | 66 | 17 | 37.97 |

These are continuations from known solutions. The new timings exclude
the cost of obtaining those solutions. The same development inputs
have been used repeatedly. The means describe these inputs and give
upper bounds on their average optimal length.

## What changed

The earlier search grouped opposite centre colours and then paired
wings with outer turns and wide half turns. This imposed a very early
[cutoff for wide quarter turns](direct444-distance.md). The new
[index](../ml/direct444/cuda444/returns.py) lets a block of turns
temporarily split the three centre groups, then restores each group
before the end of pairing. The method retains a reduced outer-turn
finish. It explores a subset of paths involving late wide quarter
turns. Regrouping at an earlier stage is still a constraint.

We join all 243,486 canonical starts of length four to tails of one
through five moves ending in a wide turn. The two sides agree on
the 24 centre-axis labels and wing parity. At least one wide quarter
turn must occur. The join also enforces the ordering of commuting turns.
The table stores entries for canonical centre coordinates. Entries
can share an endpoint.

| Block length | Joined paths | Additional stored paths |
|---|---:|---:|
| 5 | 1,080 | 598 |
| 6 | 33,720 | 14,870 |
| 7 | 730,296 | 253,818 |
| 8 | 14,441,160 | 4,064,523 |
| 9 | 273,622,104 | 63,406,049 |
| Total | 288,828,360 | 67,739,858 |

The old table contained 807,914,692 paths. The combined table now
holds 875,654,550. A first build ran out of reserved space. After
resizing, a test with known five-turn answers detected that inserting
long paths last could hide short paths behind the 64-entry lookup
limit. We now insert the shorter layers last. CPU and GPU counts agreed
at every depth. A separate direct sticker enumeration confirmed the
1,080 five-turn paths. On the final GPU build the checks recovered
valid returning paths on 256 of 256 constructed inputs at **each** of
5, 9, 10 and 11 turns. Other checks replayed sampled outputs of
pairing and verified their reduced states.

## Two independent searches

- **Full-cube finish.** Hold the prefix fixed and replace the last
  15 turns by at most 14. We joined forward paths through seven moves
  to a reverse index through seven, with all 27 generators available
  up to the last turn. Positive controls included wide moves. Each
  input completed 3,004,629,580 forward probes, for 300,462,958,000
  across 100 inputs. No shorter replacement was found. This says
  nothing about a solution that changes the earlier prefix.
- **Pairing.** Start from the scramble again, using the previous word
  as a bound. Group centres at 14 or 15, rank partial states, and use
  both old and returning paths. The new nine-turn paths also extend
  the ten- and eleven-turn filters. Three forward turns allow pairing
  to end as late as 29. Use the existing outer index to try to beat
  the incumbent. This pass uses learned pairing priorities. The outer
  neural model is unnecessary for this seeded table search.

Both stages ran on a single H200 NVL at a time. The suffix run
averaged 0.674 s per cube after setup. The pairing pass allowed 6 s
for a starting length of 38 or less and 18 s for 39. It took
8.078 s on average, with a median of 6.032 s, p95 of 18.040 s and
a maximum of 18.054 s. Setup with checks took 63.153 s on the final
instance. We visited 887 of 2,700 first-move partitions. A
partition can stop early. Time limits, ranking, bounded buffers and
limited probes per hash chain all restrict the search.

## Did the later moves help?

Case 65 improved from 39 to 38. Its last wide quarter turn occurs
at 15, followed by wide half turns at 23 and 29. This improvement
falls inside the old move cutoffs. The new family had **zero confirmed
wins**. We cannot attribute the shorter word to the new table.
The three lines below show the first 15 turns, the remaining 14
pairing moves and the nine outer turns.

```text
Uw' F' U' Rw' Uw F2 L' F' B' Rw2 B2 R2 Fw U2 Uw'
R2 L F2 D2 F L F' Uw2 L F2 B R' D' Fw2
B2 D' L' B' D2 B U L2 U'
```

The pairing run produced 12,408,927,005 reduction records. Of these,
140,631,471 ended in a wide quarter turn after move 17. This count omits
paths whose final wide turn is a half turn after a late quarter turn.
The longest layer is streamed before deduplication. Shorter layers
are deduplicated within each batch. Counts include repeated states
and records generated too late for their finish to run.

| Pairing ends at | Reduction records | Last turn is a late wide quarter turn | Outer moves left for 37 |
|---|---:|---:|---:|
| 21 | 1 | 0 | 16 |
| 22 | 49 | 1 | 15 |
| 23 | 1,273 | 9 | 14 |
| 24 | 22,563 | 165 | 13 |
| 25 | 389,807 | 3,651 | 12 |
| 26 | 6,403,142 | 63,200 | 11 |
| 27 | 98,732,452 | 1,030,711 | 10 |
| 28 | 1,150,494,258 | 12,599,876 | 9 |
| 29 | 11,152,883,460 | 126,933,858 | 8 |

To check that the new branch reaches complete answers, we kept one
late reduction per input. The first example seen at the longest such
depth was completed separately using native fast mode on the projected
3×3×3. All 100 examples have a wide quarter turn at move 29. Their
lengths range from 45 to 49. These are witnesses of reachability.
They were selected by depth, without looking at the cost of the
remaining outer problem. Both the Python model and the independent
Rust verifier replayed all 400 words across the starting set, suffix
attempts, pairing attempts and witnesses.

Of the 140,631,471 records ending with a late wide quarter turn,
**99.22%** ended at 28 or 29. For a solution of 37 that leaves only
nine or eight moves to finish. The next experiment should
reward paths reaching a short **total**, tracking the number of short
complete answers per GPU second for each depth. Measure earlier
reductions at 23–27 separately. The previous population bound for a
fixed 17/30 cutoff does not apply directly to this enlarged family.
The results give no proof of an unrestricted optimum.

## Reproduction

The first command prepares the verified inputs from the repository
root. Run the two Python commands separately in the solver directory
on a CUDA host, with the geometry, pairing ranking, NumPy, PyTorch
and CuPy available as in the [CUDA setup](../ml/direct444/README.md).

```sh
awk -F '\t' 'NR>1 {print $2 "\t" $8}' bench/direct444-combined.tsv > seeds.tsv
python -u -m cuda444.reopen --mode finish --inputs seeds.tsv > finish.jsonl
python -u -m cuda444.reopen --mode pairing --inputs seeds.tsv \
  --seconds 6 --hard-seconds 18 --cutoff 36 --stream 4 > pair.jsonl
```

Add `--preserving` to run a control with the original pairing index.
Time-limited runs can return different lengths. To verify the
published final answers independently, run from the project root.

```sh
cargo build --release --bin anycube
awk -F '\t' 'NR>1 {print $2 "\t" $7}' bench/direct444-reopen.tsv > solved.tsv
target/release/anycube verify --size 4 solved.tsv
```
