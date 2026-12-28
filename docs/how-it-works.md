# How the solvers work

The README has the short version; this is the detail, size by size.

Every solver here is a reduction solver: it turns the cube into a smaller
problem in a few phases, and each phase is searched with exact lookup tables
where they fit in memory. Three things keep the solutions short:

- **Phases are joined** where the tables allow it, so that one search does
  what two did.
- **Many candidates are kept, not one.** Each phase starts from every result
  of the phase before, and the shortest total wins, not the shortest phase.
- **Every symmetry is used**: the cube may end in any orientation and the
  phases may run along any axis.

The same cube gives the same solution on every run and on every machine.
No solver stops by a clock (unless `--time` asks for one): what ends a
search is a count of results or of positions. The searches run on all
cores, and where they are cut short the count is kept in a fixed order of
their parts (`search::InOrder`, `search::in_order_until`), not at whatever
the threads had reached.

## Any size (`src/nnn.rs`)

Some layers of a large cube, taken together, behave like a small cube: pick
a few of them symmetrically and let every layer in between follow the picked
layer next to it towards the middle. Whatever is solved in such a block of
layers stays solved when the small cube is solved, so a large cube can be
done as a sequence of small ones.

```mermaid
flowchart LR
    A["Scrambled<br/>NxNxN"] --> B["Stage the centres<br/>one axis at a time, ring by ring,<br/>each step a 6x6x6 or 7x7x7<br/>made of layers"]
    B --> C["Match the centres<br/>row by row,<br/>from the rim inwards"]
    C --> D["Pair the edges<br/>orbit by orbit,<br/>each a 5x5x5<br/>made of layers"]
    D --> E["Last orbit and 3x3x3<br/>the whole cube<br/>as a 5x5x5"]
    E --> F["Solution,<br/>checked on the<br/>sticker model"]
```

- Centres: staged one axis at a time, ring by ring from the middle
  outwards. The rows of a ring are first made each of one kind (all of
  the axis or none), two mirror orbits of oblique centres at a time, each
  step a 6x6x6 or a 7x7x7 made of layers (with the staging of those
  solvers); then the whole ring goes onto its faces in one step, as the x
  and t centres of a 5x5x5. The 6x6x6 and 7x7x7 row searches share
  their width across candidate cubes. On the second axis the last
  7x7x7 search finishes the outer ring and both wing parities together.
  On odd sizes its innermost counterpart also stages the middle ring.
  Then, row by row from the rim inwards, every
  centre is made to agree in colour with the one under it
  (`src/rings.rs`); the edge steps bring them home. A short row (three
  centres, or four or five where it is the first row to be matched) is
  matched with all its columns at once: a beam search for each of the
  eight ways the row may agree, a level at a time side by side, and from
  the states with one or two pairs of centres left an exact search of the
  last few moves, which the score of the beam cannot see.
  On sizes 8 and 9 the first such search starts from all the stagings
  retained. Each one enters at the level given by its extra moves. The
  solver picks a staging and its matching by their combined length.
  A longer row is done from its middle outwards. Its inner columns are
  first made alike, two at a time: the same pattern in the row and the
  same in the row under it, matched or not. Columns that are alike and are
  not cut apart move alike, so however many they are they are one thing to
  follow, and each step is a search of the same small size whatever the
  length of the row (a beam search, with an exact search of its last moves
  from the best states of every level). For the last three moves the
  solver looks up the shortest list of sequences that can make one pair
  of patterns agree on one axis. It checks each sequence against all
  the remaining patterns in search order.
  On even cubes the two middle columns can sometimes be made alike in
  three adjacent rows at once. Every other long row tries this in a
  beam of 6,000 states, then falls back to the usual two rows on a miss.
  Later steps leave this pair together, so the next row can skip a step.
  Finally the inner columns and the two ends are matched as a row of three.
  The row under it is
  left with its inner columns alike, which is half of every step of the
  next row. Should no matching be found, the centres are brought home one
  step at a time instead (`src/axes.rs`); no cube of the test sets needs
  that.
- Edges: orbit by orbit from the middle outwards, each a 5x5x5 whose middle
  edges are the stretch already joined (a 4x4x4 for the innermost wings of
  an even cube). A reduction that saves a move on one orbit can leave
  more work on the next. The solver carries up to 16 different full
  cubes forward, each with its move count and frame. On the last orbit
  the search compares the totals including the 3x3x3 finish.

## 3x3x3 (`src/two3.rs`, `src/first3.rs`, `src/opt3.rs`)

Kociemba's two-phase algorithm. The first phase brings the cube into the
subgroup that `U D R2 L2 F2 B2` generate (no edge flipped, no corner
twisted, the four slice edges in their slice); the second solves it with
those moves alone.

- **The first phase is taken by length.** Fast mode searches through
  depth 12 on all three axes for the cube and its inverse. Normal mode
  starts at depth 13. When the best answer still needs 18 moves or
  more, it tries a quarter turn at the opposite end of the word and
  varies the effort at depth 14 with the length still needed. The
  [search flags](search-flags.md#3x3x3) describe each pass. With an
  explicit `--depth 14`, the solver follows the fixed search on all
  six variants.
- **A way costs a few table entries.** The search follows the exact
  distance to the subgroup, so it never enters a dead end. That table has
  one row per class of positions under the sixteen symmetries that keep the
  U/D axis (35 MB; 554 MB without them). For the 850 thousand positions
  within 7 moves of the subgroup the file also holds every shortest way,
  written out: once a position is as far away as there are moves left, its
  ways are read from that list. Such positions are looked up 64 at a time,
  so that the waits for memory overlap. The 8 million positions one move
  further out have the moves that lead nearer listed. From distance
  nine with nine turns left, every next position must be at distance
  eight. A single bit in the index of those lists answers that test.
- **Most ways are turned away by the corners.** The corners' permutation
  is carried along, and the moves of the second phase it needs by itself
  are in a small table. Only for the few ways that pass is the cube put
  together and the second phase searched, with a table of the exact moves
  for corners and U/D edges together.
- The search runs on all cores and its answer does not depend on how the
  work falls on them.
- **`--mode full` seeks a proof of optimality.** It starts from the two-phase solution and
  searches every shorter length completely (`src/opt3.rs`), with the exact
  distance, along each axis, to the smaller subgroup in which the slice
  edges are also in place (1.7 GB). Showing that nothing shorter exists
  takes a fraction of the time of finding a solution of that length, so a
  good two-phase solution can save a large part of the search. If the
  time limit interrupts the proof, the solver reports the lower bound
  and returns the best solution it has.
- The exact search can also check the inverse position on all three
  axes. A position absent from both short lists needs at least eight
  moves to reach the domino subgroup. Its distance modulo three raises
  that bound to eight, nine or ten. Putting the slice edges in place
  is at least as hard, so the slice table can raise the bound again.
  When that bound equals the remaining length, the solution cannot
  start with a turn of that axis. In reverse it would be the last
  turn, which could be dropped while keeping all slice edges in place.

Every larger cube ends as a 3x3x3, many times over: its solver keeps
hundreds of reduced cubes and wants the shortest total. All of them get a
search with a short first phase, then the ones with the shortest totals a
longer one, step by step, each only for a solution that would not make the
best total longer (`Two3::finish`).

On one core in the browser (WebAssembly) the older search of `src/c3.rs`
runs instead: it stops after a number of second phases.

## 4x4x4

The phase structure started from Chen Shuang's
[TPR solver](https://github.com/cs0x7f/TPR-4x4x4-Solver) (itself based on
Tsai's 8-step method) and now has three stages:

1. **Joint phase** (all moves): stage every centre on a face of its own axis,
   bring the R/L centres into a pattern the next phase can finish, make the
   wing permutation even and the dedges pairable. This replaces TPR's phases
   1 and 2. An exact table over all 9.47 billion centre states makes the centre
   part of the search perfect. The last move is tested against the wings
   first, which rejects almost all of them without looking at the centres.
   When the four moves left must all bring the centres closer, the
   solver looks up the possible endings and checks their wing positions
   before replaying them. The lookup counts skipped prefixes so a fixed
   node budget still visits the same endpoints in the same order.
   The phase ends when it has visited 30 million positions (and has an
   endpoint) or collected 10,000 endpoints.
2. **Phase 3** (`U D F B R2 L2 Uw2 Rw2 Fw2`): pair the 12 dedges and solve the
   centres, as in TPR, with an exact table of the pairing permutation.
   With seven moves left a Bloom filter also checks whether the centres,
   parity and pairing permutation can finish together. It stores all
   canonical suffixes ending in a wide turn. A false positive only
   causes extra search. A final face turn can wait for the 3x3x3.
3. **3x3x3**: Kociemba's two-phase algorithm on the reduced cube, with an exact
   table for its first phase.

What keeps the solutions short:

- Phases 1 and 2 of TPR are searched as one phase (about 1.2 moves).
- The solver collects thousands of joint-phase endpoints and many reductions,
  and the 3x3x3 stage picks the reduction with the shortest total (about 2
  moves). The most promising reductions get a much deeper 3x3x3 search.
  In normal mode the depth-12 step ranks them by total length. At
  depth 13 the solver tries the shortest reductions first and skips
  those with fewer than 17 moves left to tie the best total. This
  heuristic can miss improvements. It always keeps the earlier answers.
- The cube has no fixed centres, so it may end in any of 24 orientations and
  the phases may run along any of 3 axes. All 18 distinct combinations are
  tried; one search serves the three axes.

## 5x5x5

- Centres (`src/stage5.rs`): the R/L centres go to the R and L faces with all
  36 moves, then an exact table puts the U/D and F/B centres on their axes.
  Several shortest paths in that table can give the edge search
  different positions at the same cost. Normal mode tries up to eight.
  With `--b-insert N` the solver tests one extra R or L face turn during
  the second phase on up to N short paths. These turns preserve the centre
  axes and wing parity. They can change the wings before the last wide
  turn, opening up different ways to split them in phase C.
  Staging all centres in one step (`src/centres5.rs`) is exact and shorter,
  15 moves against 17 on the one cube measured, but took 340 s for it.
- Edges (`src/edges5.rs`), three phases:
  - C: every pair of wings gets one wing in each half of the wing positions,
    matching the flip of its middle edge (face turns and wide half turns).
    The last four turns are looked up by tracking wings and flips
    backwards from the goal. The centre patterns are checked forward
    on each hit, preserving the order of the forward search.
  - Before P restricts the allowed moves, up to two turns can change
    which four triples are available. They preserve the wing split.
    The search charges these turns to P and also tries direct starts.
  - P builds four whole edges in the middle slice with F and B turns
    and half turns elsewhere. It uses an exact table for the twelve
    pieces involved and tables of those pieces against the centres.
    For large pools without a deadline, the first pass omits roots
    whose lower bound exceeds a trial total. If the quota is still
    open at that total, the search repeats with all the roots.
  - E: the other eight edges and all centres (U and D freely, half turns
    elsewhere), with an exact pairing table.
- The 3x3x3 that is left is solved for many reduced cubes. The shortest
  total wins. In normal mode, up to four short reductions with room
  for at least 18 more moves get a depth-13 search. The 5x5x5 stages
  inside larger solvers keep their own search budgets.
- Each step starts from every result of the step before and keeps the
  continuations that are shortest in total (`src/solver5.rs`). The edge phases
  see the cube from six sides: three choices of axis, two of the slice.

## 6x6x6 and 7x7x7

The 6x6x6 has no fixed centres. Normal mode lets the first search
choose a pair of opposite colours and an axis for that pair. The nine
starts share a beam. Each result keeps its frame so the solver can
translate the turns back to the original cube. The last centre step
distributes the shortest prefixes across
up to six beam searches. Each candidate enters at the level given by
its cost relative to the cheapest in its group. The resulting staged
cubes compete again when the solver splits the inner wings.

The split must put twelve chosen wings in the low half and leave
the R/L centres ready for the inner 4x4x4 reduction. Starting with
these two conditions, the solver works backwards through four turns
and records which first moves are possible for each position. The
34,280 entries stay in memory. Forward search still tests the oblique
centres, checks every result and visits candidate moves in order.

On 7x7x7, staging and matching each retain candidates up to two moves
past the shortest. The solver can try setup turns before pairing both
the inner and outer wings, using the same search as the 5x5x5.

On larger cubes, the search in `src/rings.rs` can match up to five
columns of a row together. It scores all turns from a position in
one pass. For the last few moves, each pair of centre patterns has
two masks of turns. When every remaining move must bring the pair
closer to its goal, only turns in the first mask are possible. With
one move to spare, the second mask also admits turns at the same
distance. The search intersects the masks for all pairs and visits
the remaining turns in their original order. These masks live only
for the row being searched.

The experiments and per-step lengths are in
`bench/RESULTS.md` (sources: `src/stage6.rs`, `src/solver6.rs`,
`src/stage7.rs`, `src/solver7.rs`, `src/search.rs`).

## Verification

Every solution is applied to the full cube model and checked before it is
returned. Beyond that:

- The 4x4x4 model gives the same facelets as TPR for every benchmark
  scramble, and TPR's solutions solve the cube in this model.
- The any-size sticker model (`src/cuben.rs`), built from geometry alone,
  agrees with the 4x4x4 model move for move.
- The 2x2x2 table reproduces the known distance distribution (maximum 11).
- The 3x3x3 domino table reproduces Kociemba's published distribution.
- The shared joint search finds the same endpoints as an unshared one.
