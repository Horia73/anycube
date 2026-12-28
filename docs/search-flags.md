# Search flags

`--mode fast`, `normal` or `full` is all most uses need; these are the flags a mode sets.

## 3x3x3

| Flag | fast | normal | full | Meaning |
|---|---|---|---|---|
| `--depth` | 12 | adaptive | adaptive, then 15 | setting a number selects a fixed first-phase depth |
| `--variants` | 6 | 6 | 6 | how many of the six variants (three axes, the cube and its inverse) are tried at that length; the shorter lengths are tried in all six |
| `--time` | | | 120000 | milliseconds the search for the optimal solution may take; past them the two-phase solution is returned |

Native normal mode first tries all six variants through depth 13.
At 18 moves or more it tries one extra quarter turn outside the domino
subgroup on each axis, searching through depth 12 from these positions.
This can change the last turn of a solution, or the first when searching
the inverse. The extra turn counts towards the limit. If the answer
still takes at least 18 moves, the ordinary search continues at depth 14
on all three axes. It also tries the inverse at that depth if the
solution still takes 19 moves or more.
At 19 moves or more the extra-turn search also tries depth 13.
Every pass keeps the previous answer on ties. The tables are the same
as before. Use `--depth 14` to repeat the previous fixed search.

Each move of fixed `--depth` takes about 13 times as long. On the 100 scrambles
of `bench/scrambles333-100.txt`:

| `--depth` | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|
| Moves | 18.84 | 18.41 | 18.13 | 17.87 |
| Seconds | 0.002 | 0.02 | 0.20 | 2.9 |

`full` asks for 15 only when the initial search has found nothing under
19 moves, and then only for a solution of 18 or fewer. That step shares
the exact search's time limit. The initial solution and loading the
tables take additional time.

For a batch, `anycube row scrambles.txt --size 3 --mode full` loads
the tables once and starts a fresh time limit on each cube. Both
`solve` and `row` report whether the solution was proved optimal.
If the time runs out first, the diagnostic gives the lower bound.

## 5x5x5

`--mode fast|normal|full` sets all of them; each can be overridden.

| Flag | fast | normal | full | Meaning |
|---|---|---|---|---|
| `--time` | 0 | 0 | 0 | milliseconds the solve aims at; 0 is no limit. With a limit the steps stop by the clock, and the same cube gives another solution on another run |
| `--staged` | 400 | 1200 | 4000 | centre stagings kept before insertions |
| `--extra` | 2 | 3 | 3 | lengths of the first centre phase searched past its shortest |
| `--a-budget` | 50000 | 250000 | 2500000 | positions each of those lengths may take from the second on; a length that does not fit is searched in part; 0 is no limit |
| `--b-choices` | 1 | 8 | 8 | distinct shortest centre continuations considered per phase-A result |
| `--b-insert` | 0 | 0 | 0 | number of short centre paths considered for an extra outer turn during B |
| `--labellings` | 8 | 16 | 16 | ways of splitting the wings tried per staging |
| `--c-keep` | 2000 | 20000 | 20000 | results phase C aims for |
| `--p-entry` | 0 | 2 | 2 | extra turns allowed between the wing split and the restricted moves of P (0, 1 or 2) |
| `--p-keep` | 300 | 700 | 2000 | results phase P aims for |
| `--e-keep` | 50 | 100 | 400 | reduced cubes aimed for |
| `--pool`, `--depth` | 30, 11 | 100, 11 | 400, 11 | reduced cubes whose 3x3x3 is searched past a quick solve, and the longest first phase of that search |
| `--deeper` | none | 12:30,13:4 | 12:100,13:24,14:4 | then a longer first phase for fewer of them: `length:count` steps; `0` for none |
| `--deep-room` | 0 | 18 | 0 | minimum moves available to tie the best total for a limited depth-13 step. Zero keeps ordering by total length |
| `--joint N` | off | off | off | also stage the centres in one step, exactly, N lengths past the shortest; minutes per cube |

Two ways of finishing the centres can take the same number of moves
and leave the wings in different places. The solver tries up to
`--b-choices` such endings per prefix, keeping up to `--staged` in
all. At equal length, each prefix gets one place before any gets a
second.

On up to `--b-insert` of the cheapest paths with a nonempty phase B,
the solver also tries one R or L turn at each distinct insertion point
in B's frame. This experiment is off by default. Try `--b-insert 128`
to add those paths to the ordinary wing search. The turn counts as
part of B. Individual solutions can get longer when the new paths
displace other candidates later in the search.

In normal mode the last step searches up to four of the shortest
reductions. A reduction is eligible if the best total so far minus
its length is at least `--deep-room`. Use `--deep-room 0` to restore
the previous normal search. On both 4x4x4 and 5x5x5, an explicit
`13:all` always searches all reductions regardless of this setting.

A split may leave fewer than four edge classes available for pairing.
`--p-entry 1` also tries U and D quarter turns in each frame. At 2,
the first 2048 splits can take any legal split-preserving move before
that turn. Each turn counts towards the total. The ordinary starts remain
in the search, but the new ones can displace them at a later cutoff.
A particular solution can get longer. Set `--p-entry 0` to compare with
direct pairing at the same centre and finishing budgets.

The centre filter visits fewer positions. A given `--a-budget` can now
sample more of each length, so the presets use smaller budgets.

## 4x4x4

| Flag | Meaning | Default |
|---|---|---|
| `--mode` | `fast`, `normal` or `full`; sets the flags below | normal |
| `--time` | soft time limit per cube, in ms; with one, the same cube gives another solution on another run | 0 (none) |
| `--n2` | joint-phase endpoints collected | 10000 |
| `--joint-nodes` | positions the joint phase may visit once it has an endpoint, in millions: what ends it | 30 |
| `--k3` | endpoints tried in phase 3 | 10000 |
| `--n3` | reductions compared by total length | 2000 |
| `--extra3` | moves past the shortest reduction to keep collecting | 1 |
| `--target4 N` | if the best solution exceeds N moves and there is room under `--n3`, try one extra reduction length and keep only a shorter solution. Requires an untimed search with the exact pass off. | off |
| `--tail8` | check the centre and wing Bloom filter eight moves before the end of phase 3 as well as seven. Generated on first use and cached as `tail444-eight-256.bin` (256 MiB). | off |
| `--first` | longest first phase of the 3x3x3 search tried for every reduction | 11 |
| `--deeper` | longer first phases for fewer reductions, in `length:count` steps (`all` for every one, `--deeper 0` for none) | 12:64,13:28 |
| `--deep-room` | for a limited depth-13 step, prefer short reductions with at least this many moves available for the 3x3x3. Zero restores ordering by total length | 17 (fast and full use 0) |
| `--split` | search phases 1 and 2 separately, as TPR does | off |
| `--n1`, `--k1` | with `--split`: phase-1 solutions enumerated and kept | 10000, 500 |
| `--exact` | node budget (millions) of the exact 3x3x3 search | 0 (off) |
| `--exact-cap` | longest 3x3x3 solution the exact search looks for | 15 |
| `--far-g` | also keep longer reductions this close to a domino subgroup | 0 (off) |

`--mode full` gives the joint phase twenty times the positions, collects
fifteen times as many endpoints and adds the exact 3x3x3 search
(`src/opt3.rs`), which scans the reductions for 3x3x3 solutions of up to 16
moves that the two-phase search missed.

No mode runs by a clock: the joint phase ends when its budget of positions
is spent, counted in a fixed order of its searches, so the same cube gives
the same solution on every run and every machine. On a slower machine a
solve takes longer and is no worse.

## Larger cubes

Normal mode uses the following settings. The flags also work with
`bench6` and `bench7`.

| Flag | 6x6x6 | 7x7x7 | Effect |
|---|---:|---:|---|
| `--p-entry` | 2 | 2 | Maximum setup turns before outer pairing, from 0 to 2 |
| `--inner-p-entry` | — | 1 | Same choice on the inner 5x5x5 |
| `--p-keep` | 6000 | 3000 | Target number of outer P results |
| `--e-keep` | 1200 | 300 | Target number of outer E results |
| `--deeper` | 12:48,13:8 | 12:30,13:4 | Extra 3x3x3 searches by depth and count |

The 6x6x6 default `--holds 0` lets one search choose among three
opposite colour pairs and three physical axes. Use `--holds 1` for
the fixed first pair and the exact first step, or 2 through 6 for
several separate holds.

For `solve` and `row` from size 8 up, `benchn` and `stagen`, the centre search
retains up to `--fan` continuations per candidate (8) and `--width`
candidates overall (16). The row searches share `--beam` states per
level (50000 in normal mode, 25000 in fast mode). An explicit
`--beam` overrides the mode. The local app and native library use
the same widths. A smaller beam can lead to different solutions,
including longer ones. These three counts must be positive. Use `--beam 100000`
to try the previous search width. Set `--axes 0` for a fixed order
(default 1 chooses the order) and `--more 0` to stop after the shortest
length (default 1 searches one extra level).

The edge search carries up to 16 distinct full cubes from one orbit to
the next.

## Projected face turns on the 4x4x4 and 5x5x5

`solve --lift` tries to shorten the ordinary solution. It works from the
stickers, whether the input is a scramble or a facelet string. A 5x5x5
turn such as `R` or `Rw` moves the corners and middle edges the same way.
The search proposes sequences on that 3x3x3 and uses the wings and centres
to decide how many layers each turn needs. It also tries pairs of turns
such as `R' Rw` that move an inner layer while leaving the 3x3x3 fixed. On
a 4x4x4 it tries several choices of virtual middle edges. Each result is
replayed on the original stickers.

`--holds N` tries the ordinary solver in N orientations, from 1 (default)
to 6, before the projected search. The reported lengths show what each
step contributed. The reduction search flags above apply to each
orientation. Searching for a new ending adds time after the reductions.

On the 4x4x4, `--last-face` tries each of the 18 outer turns at the solved
end. The fast solver searches the resulting auxiliary cube. On return,
the final face turn is expressed in the orientation that solver reached
and combined with any turn of the same face on the final axis. This works
with indistinguishable centres because an outer turn only permutes the
four centres within a face.

On the 5x5x5, `--shell4` adds another source of possible endings. Removing
the middle row and column of each face gives a real 4x4x4. The search
solves that shell, tries both sides of the axis for its wide turns and
keeps the shorter endings that also solve the middle band. This option
loads the 4x4x4 tables as well as the 5x5x5 tables.

```sh
anycube solve --size 4 --lift --holds 6 --last-face "Rw U Fw2 D' Bw R2"
anycube solve --size 5 --lift --holds 6 --shell4 "Rw U Fw2 D' Bw R2"
anycube bench-lift bench/scrambles555-200.txt --size 5 --holds 6 --shell4 --limit 30 --out lift.tsv
```

The benchmark TSV records the zero-based row, ordinary length, best length
across orientations, length after the projected 3x3x3 search, final length,
milliseconds and the final moves.

If another search has an entire sequence of faces, directions and powers,
`widths` can test it directly. It propagates each piece's possible
positions from both ends and assigns one shared width to each move. It
reports a solution, an impossible word, or an exhausted search budget.
For this example, the supplied sequence is consistent with the scramble
once the middle move turns two layers.

```sh
state=$(anycube facelets --size 5 "F2 Rw U'")
anycube widths --size 5 --state "$state" --word "U R' F2"
```

`bench-widths` measures this last step in isolation. It takes the first L
turns of each input scramble and supplies the projected inverse with every
width erased. The corresponding sticker-only benchmark is `bench-lift`.
[Measurements for both experiments](https://github.com/Horia73/anycube/blob/eee8872/bench/RESULTS.md#projected-face-turns-on-4x4x4-and-5x5x5-2026-11-17)

The interface and the native CLI offer **Shorter** on 4x4x4 and 5x5x5. Use `anycube solve --size 5 --mode shorter "Rw U Fw2"`. It starts with a normal solution, tries projected face turns with different widths, and checks the shortest answer on the input stickers. A search with no improvement returns the ordinary answer. The extra search takes time even when it saves no moves.

[Release-candidate measurements on short scrambles](../bench/RESULTS.md#shorter-mode-on-4x4x4-and-5x5x5) give the move savings and total solve time for the default Shorter settings.
