# How the solvers work

The README has the short version; this is the detail, size by size.

There are two engines. The **classic** one is a set of searches written by
hand over tables of exact distances, one solver for each size up to 7x7x7
and a general one above. The **neural** one puts small networks in the
place of most of those phases and tables. Both turn the cube into a smaller
problem step by step, and three things keep their solutions short:

- **Phases are joined** wherever that can be searched: by the classic engine
  where a table of the joint phase fits in memory, by the neural one where a
  network can learn it.
- **Many candidates are kept, not one.** Each phase starts from very many
  results of the phase before, and the shortest total wins, not the shortest
  phase.
- **Every symmetry is used**: the cube may end in any orientation and the
  phases may run along any axis.

With the classic engine the fast and normal modes give the same cube the
same solution on every run and on every machine, all but the normal mode of
the 3x3x3 and the 4x4x4. What ends their searches is a count of results or of
positions, not a clock (unless `--time` asks for one). The searches run on all cores,
and where they are cut short the count is kept in a fixed order of their
parts (`search::InOrder`, `search::in_order_until`), not at whatever the
threads had reached. Where a search ends with a shortest way through the
3x3x3, as that mode and every deep one do, several ways are as short and the
one that any core finds first is taken: another run gives the same length,
but not always the same moves. The normal and deep modes of the 4x4x4 take
their 1.5 and 20 seconds, so there the length may differ too.

The neural engine searches as wide as the machine is fast, so another
machine finds other solutions; and since a graphics card and the processor
round a little differently and share the work as they get on, so may another
run, now and then.

## A cube that is not far from solved (`src/direct.rs`)

All the methods below lead every cube by the same intermediate goals. That is
right for a cube turned at random and wrong for one that is a few moves from
solved: the way to the first goal takes it apart. So from 4x4x4 up, whatever
the engine, a cube is first looked at once.

What is looked at are neighbours, the stickers side by side on a face. A turn
slides two layers that touch along each other, and of all the pairs of
neighbours only those across that cut are new ones, four rows of them. On a
solved cube no pair has two colours, on one turned at random five in six have.
If fewer than nine in ten of those do, a search goes back turn by turn, with
the cubes of the fewest such pairs kept at every level, a thousand in its
first pass and eight times as many in each of the one to three further ones
that the modes allow (fewer on cubes larger than 8x8x8). What a turn leaves is
counted without making it. There is no table and no network in it, and a cube
turned at random passes it by in microseconds.

Four rows a turn also give a bound: so many pairs need so many turns at
least. Where that bound alone dropped cubes and never the width of the search,
the answer is a shortest solution, and the program says so. Measured on
scrambles of a given number of random turns in the fast mode, 100 each on the
4x4x4, 60 on 5x5x5 and 6x6x6, 40 from there to 10x10x10 and 20 or 30 on the
larger ones (every number is in `bench/RESULTS.md`):

| Cube | Nearly always found up to | Proven shortest up to about | Found in half of the cases |
|---|---:|---:|---:|
| 4x4x4 | 10 turns | 9 | 14 |
| 5x5x5 | 14 | 10 | 18 |
| 6x6x6 | 14 | 10 | 22 |
| 7x7x7 | 20 | 10 | 26 |
| 8x8x8 | 20 | 10 | 30 |
| 10x10x10 | 20 | 10 | 38 |
| 12x12x12 | 30 | 10 | 45 |
| 15x15x15 | 40 | 10 | 60 |
| 21x21x21 | 60 | 10 | 90 |

What is found has as many moves as the scramble or fewer, but for one cube in
a hundred, and takes up to half a second, a second on the largest. A cube
scrambled with more turns than that goes the way of every other one.

## The neural engine (`src/neural/`)

**What a network learns.** Which turn came last. A cube is turned at random
out of the goal of a step, and the network is shown where it ended and asked
for the last turn. There is nothing else in the training: no solutions, no
distances, no other solver. Its answer is a probability for every turn, and
undoing a likely last turn is a step towards the goal. A network takes
between ten minutes and an hour on one graphics card.

**What a network looks like.** A cube turned over as a whole is the same
problem. The layers therefore hold a copy of their channels for each of the
24 rotations of the cube (48 symmetries where the step allows mirror
images), and turning the cube only exchanges the copies. That makes the
networks small, 0.6 to 1.5 million numbers, 1.3 to 3 MB a file, and they are
part of the program. In the basis of the group's representations such a layer
falls apart into five small matrix products, which are nine times less work
than one large one (`net.rs`).

**The search** (`beam.rs`) goes turn by turn, and after every turn keeps the
most promising positions: about 46,000 in the fast mode of a 4x4x4 on an M1
Pro, 131,000 in the normal one. What makes a position promising is how many
of the random walks from the goal would pass through it: by Bayes' rule that
is what the network's answers say when they are multiplied along a path,
each over the share of its turn in all walks. A position reached in several
ways gets the mean of what the ways say, and a share of what the network
says about the position itself. The last turns are exact: a table knows
every position up to five or six turns from the goal, and all ways over it
from every position kept are listed.

**Very many goals, not one.** A search goes on after the first way to its
goal and hands over all it finds, tens of thousands of different cubes each
with the turns spent on it. A search can start from as many: some networks
have one answer more, that a position was drawn at random and is not on a
walk from the goal at all, which tells how near a start is by itself.

**The 3x3x3 at the end** is exact (`finish3.rs`, `far3.rs`). For one total
after another the whole list of reduced cubes is asked at once whether any
of them has a solution of the turns that are left, with the large sets of the
[optimal 3x3x3 solver](#3x3x3). So what comes out is the shortest total that
the list allows, if the time for this last step is enough (half a second in
the fast mode; a tenth of one does for most 5x5x5 cubes).

The steps:

| Cube | Searches | Then |
|---|---|---|
| 4x4x4 | any cube to a reduced one, in any of the 24 ways to hold it; in the normal and deep modes the long search of the classic engine at the same time | 3x3x3 |
| 5x5x5 | centres on their axes, wings with even parity; then to a reduced cube, from the 40,000 best results of the first | 3x3x3 |
| 6x6x6 and more | the middle grows until the cube turns like a 5x5x5; then the second step of the 5x5x5 | 3x3x3 |

**Two searches at once** (4x4x4, normal and deep). The network runs on the
graphics card, and the processor meanwhile does the classic engine's [long
search](#4x4x4) by tables. The two find different reduced cubes, and which of
those has a short 3x3x3 is luck, so the better of two answers is worth much
more than twice the time for one: on 128 cubes the network alone needed 39.05
moves in 3.3 s and the tables alone 39.13 in 2.5 s, both together 38.77 in
4.4 s. All reduced cubes end in one list for the last step.

**Large cubes: a middle that grows** (`middle.rs`). A large cube is not
reduced row by row. The layers in its middle are made to hold together, two of
an even cube and then three at a time, and what holds together turns as one
thick layer from then on: a 21x21x21 becomes a 19x19x19 with a thick middle,
then a 17x17x17, until it turns like a 5x5x5 and is solved as one. Of every
face such a step asks little: one colour for the block in the middle, and one
colour, whichever it is, for the short strip that each layer has between the
block and the edge. Layers further out need not agree with anything until
their turn comes, so a search is free to leave them as it finds them. Every
round has two searches:

- The centres of the block go onto faces of their own axis, with the wings of
  the middle layers in an even permutation. That is the first step of a 5x5x5,
  with its network. The block of an even cube is only two by two and needs
  none: all ways are listed.
- The block, the strips and the wings are joined (`merge.rs`). There is a
  network for the 6x6x6 and one for the 7x7x7, which have one layer between
  the face and the middle.

**Further layers need no network** (`strips.rs`). A cube from 8x8x8 up has more
layers between the face and the middle than that. But a word that was found
for one of them brings the block and the wings home whatever the others do: at
each of its turns another layer may go with the face, with the middle or its
own way, and no other layer notices. So each further layer is a small search
by itself along the word, for the turns that join its strips too, and a turn
is spent only where a layer leaves its neighbours. What leads this search is a
chance that can be worked out: if the rest of the word were filled in at
random, cheap choices more often than dear ones, how likely would two pieces
end in the same strip? That is known for all pairs of places at once, from the
end of the word backwards, and the chance of a whole position is taken for the
product over its colours. How much more often the cheap choices are taken is
settled for every word by counting: as often as still leaves enough different
ways for one of them to join the strips. The words come from several searches
side by side that begin with different turns, since what is good for one layer
may be bad for the next. On a 21x21x21 about half of all turns are spent on
such layers.

That a large cube does well to lose two layers at a time, and that the outer
layers can follow a word that was found without them, is also how zball's
[rubiksolver](https://github.com/zball-bz/rubiksolver) goes about it. The
networks, the chances and the searches are this project's own.

Between all steps go thousands of different cubes, each with the turns spent
on it so far.

**What it runs on.** On a Mac the graphics card (Metal) and the matrix unit
of the processor share every batch, in proportion to how fast they are. On
other computers a graphics card of any make through OpenCL, if there is a
driver, and the processor's vector instructions. When the program starts
the engine is checked against answers that are stored with the networks, and
its speed is measured: the width of a search follows from it, so that a
solve takes about as long on any machine and a slower one finds slightly
longer solutions.

## Any size, classic (`src/nnn.rs`)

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
  and t centres of a 5x5x5. The rings that are done often cannot tell how
  deep a turn went. So every turn keeps the widths that are all the same for
  them, and the next step that sees a difference decides: of a million cubes
  made this way its search starts from the 30,000 nearest
  (`src/staging/widths.rs`). The 6x6x6 and 7x7x7 row searches share their
  width across candidate cubes. On the second axis the last 7x7x7 search
  finishes the outer ring and both wing parities together. On odd sizes its
  innermost counterpart also stages the middle ring.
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

## 3x3x3

Every solution is a shortest one, from the normal mode on, and proven to be:
0.12 s for a random cube on an M1 Pro. The fast mode takes the first answer of
the two-phase search below, 2 ms.

**The optimal solver** (`src/shortest3.rs`, `src/far3.rs`) asks for one number
of moves after another whether there is a solution of so many.

- **Sets instead of distances.** What refuses a position is its distance to
  the subgroup in which every sticker shows its own or the opposite colour.
  Its cosets, 240 billion of them up to symmetry, are the coordinate of
  Sebastiano Tronto's H48 solver, which keeps a distance for every one of
  them or for several together. But only 1.1 billion are within ten moves,
  and a search of 17 or 18 moves asks nothing else. So for every number of
  moves up to ten there is the set of the cosets that are at most so far,
  a few marks for each in one word of a Bloom filter: about 1 GB in all,
  made in six seconds. It never refuses by mistake; the largest set lets
  six in a hundred pass that it should refuse, and those are refused a
  little later.
- **Both ends at once.** A solution of the cube read backwards solves its
  inverse, so both are asked. What the last moves before the question show
  on the inverse is the same for both quarter turns of a face and does not
  change with half turns: a third of the questions answers for all. These
  last two to four moves are taken together (`Window`), with the corners
  of 82 questions summed up at once. So to show that a cube has no solution
  of 17 moves takes 35 million looks into memory, 50 ms of all cores.
- **What one search leaves helps the next.** A half turn more changes
  nothing on the inverse, so the positions that passed there are also the
  ones where a solution of one move more can have a half turn. Looking
  behind them takes as long as the search itself and finds a third of the
  solutions of the next length; that length, looked through in full, would
  take thirteen times as long.
- **Short tries in between.** The two-phase solver is asked for a solution of
  18 moves, with first phases of one length each, before the search for 17
  and after it. With an 18 in hand the proof that there is no 17 is all that
  is left.
- **Patterns.** A cube that is the same from several sides has its solutions
  as many ways round, and one of the first moves that go over into each
  other is enough. That makes the superflip, which needs 20 moves, take 3 s
  instead of 13.

**The two-phase search** (`src/two3.rs`, `src/first3.rs`) is Kociemba's
algorithm. The first phase brings the cube into the
subgroup that `U D R2 L2 F2 B2` generate (no edge flipped, no corner
twisted, the four slice edges in their slice); the second solves it with
those moves alone.

- **The first phase is taken by length.** Every way into the subgroup of up
  to 12 moves is tried (14 on a machine with less than 3 GB of memory, which
  has no room for the sets above), along each of the three axes, for the cube
  and for its inverse. A solution of 18 moves is found when one of them
  leaves at most four moves of the second phase.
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

Every larger cube ends as a 3x3x3, many times over. The neural engine and the
deep modes ask the optimal solver about all reduced cubes at once (see above).
The other modes of the classic engine keep hundreds of reduced cubes: all of
them get a two-phase search with a short first phase, then the ones with the
shortest totals a longer one, step by step, each only for a solution that
would not make the best total longer (`Two3::finish`).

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

**The long search** (`src/solver/long.rs`) is the normal mode, for 1.5
seconds, the deep one, for 20, and what runs beside the network in the neural
engine. The steps above are then left to the fast mode, and to machines
without the memory for it. It has the same phases and looks for
as many reductions as the time allows, each with the question whether its
3x3x3 makes a shorter solution.

- The joint phase is one tree for all eighteen combinations (`src/stage4.rs`).
  The distance of the centres to the goal does not change when the cube is
  turned or mirrored or the colours change places, so a hundred million
  positions are enough, and for each the table also has the moves that lead
  nearer. The last six moves are not searched: the few sequences that can still
  stage the centres are listed by where they start, and which of them
  separate the two wings of every dedge is found with twelve operations on
  columns of bits.
- The pairing follows the exact distance of the dedges and one pair of centre
  faces together (`src/pair4.rs`).
- All endings of up to 13 moves come first, with every pairing that makes a
  reduction of up to 26 moves, then longer ones in the order of what a solution
  takes. Each length of the reduction gives about as many solutions as any
  other: one move more means thirteen times as many reductions, and a 3x3x3
  that needs one move less is thirteen times as rare.

Tables with ways to the end and with the centres in the pairing are ideas of
Arhan Chaudhary's [eggg-solver](https://github.com/ArhanChaudhary/eggg-solver).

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

On 7x7x7, staging and matching each retain candidates up to two moves
past the shortest. The solver can try setup turns before pairing both
the inner and outer wings, using the same search as the 5x5x5.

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
