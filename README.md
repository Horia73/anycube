<p align="center">
  <img src="docs/logo.svg" width="96" height="96" alt="anycube">
</p>

<h1 align="center">anycube</h1>

<p align="center">
  <b>The shortest solutions of any open-source Rubik's cube solver.</b><br>
  An NxNxN solver written in Rust:<br>
  2x2x2, 3x3x3, 4x4x4, 5x5x5, 6x6x6, 7x7x7 and every larger size.
</p>

<p align="center">
  <img src="https://img.shields.io/github/v/release/Horia73/anycube?color=2f6fde" alt="latest release">
  <img src="https://img.shields.io/badge/cubes-2x2x2_to_21x21x21-1faa59" alt="cubes 2x2x2 to 21x21x21">
  <img src="https://img.shields.io/badge/written_in-Rust-f58220" alt="written in Rust">
  <img src="https://img.shields.io/badge/licence-MIT-d92b3a" alt="licence MIT">
</p>

<p align="center">
  <a href="https://anycube.agenticweb.ro"><b>Try it in the browser</b></a> ·
  <a href="#results">Results</a> ·
  <a href="#install-local">Install local</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="bench/README.md">Benchmarks</a> ·
  <a href="#thanks">Thanks</a>
</p>

---

anycube solves a Rubik's cube of **any size**, in **seconds**, in **few
moves**.

- **Shorter than the other solvers** on every size from 4x4x4 to 13x13x13, on
  the same scrambles: see the [benchmarks](bench/README.md).
- **Two engines.** The **neural** one searches with small networks that
  learned to undo scrambles; the **classic** one with searches written by
  hand over tables of exact distances. Each is **fast**, **normal** or
  **deep**. Neural and fast is the default from 4x4x4 up. On a 4x4x4 the
  neural engine's normal and deep speeds run both searches at once.
- **Moves are counted in [OBTM](https://www.worldcubeassociation.org/regulations/#12a)**, the outer block turn metric of the
  WCA regulations (a face turned together with any number of layers under it
  is one move). [How the metrics differ](https://www.speedsolving.com/wiki/index.php/Metric).
- **Measured up to 21x21x21**, the largest cube that is mass-produced.
- **2x2x2 and 3x3x3**: the shortest solution there is, for a 3x3x3 in about a
  tenth of a second and with 1.3 GB of memory. `--mode fast` takes a few
  moves more, no time and little memory.
- **4x4x4 and 5x5x5**: turned into tens of thousands of different 3x3x3 cubes,
  of which the one with the shortest total is found exactly.
- **6x6x6 and up**: one chain for every size. Its middle grows, as the layers
  next to it are joined to it, until the cube is a 5x5x5: a 12x12x12 goes
  by way of 11, 9 and 7.
- **A cube that is not far from solved** goes straight back, in as many moves
  as it was scrambled with or fewer: up to about 10 on a 4x4x4, 14 on a 5x5x5,
  20 on an 8x8x8 and 60 on a 21x21x21.
- **On your own machine**: the networks are part of the program, 1.3 to 3 MB
  each. They run on the graphics card and the processor of a Mac, and on a PC
  on any graphics card with OpenCL or on the processor alone.
- Every solution is applied to a full model of the cube and checked before it
  is printed.

The project is young and under active work: each release gets its column in
the table below, so the progress can be followed.

## Results

Mean moves (OBTM) and, in brackets, mean seconds per cube. Of the three
speeds the table has two: **deep** is meant for a single cube, for which it
takes up to minutes.

<!-- releases:begin -->
Release **v0.3.0** (commit `13baacd`, 2027-01-02), mean moves and, in brackets, mean seconds per cube:

| Cube | Neural fast | Neural normal | Classic fast | Classic normal | Cubes |
|---|---:|---:|---:|---:|---:|
| 2x2x2 | – | – | – | 8.8 (0.00) | 100 |
| 3x3x3 | – | – | 18.8 (0.00) | 17.8 (0.14) | 100 |
| 4x4x4 | 39.2 (1.4) | 38.8 (4.1) | 41.4 (0.16) | 39.3 (1.5) | 100 |
| 5x5x5 | 62.3 (1.6) | 61.7 (4.4) | 68.6 (0.14) | 66.6 (0.38) | 100 |
| 6x6x6 | 96.2 (1.8) | 94.6 (5.2) | 110.3 (1.5) | 107.8 (2.2) | 20 |
| 7x7x7 | 133.2 (1.6) | 131.0 (3.7) | 153.3 (1.6) | 151.4 (2.1) | 20 |
| 8x8x8 | 181.2 (2.6) | 176.9 (6.1) | 215.0 (1.6) | 215.0 (1.6) | 20 |
| 9x9x9 | 232.8 (3.0) | 222.9 (6.9) | 283.4 (2.7) | 283.4 (2.7) | 20 |
| 10x10x10 | 288.9 (3.8) | 282.7 (8.7) | 371.3 (3.2) | 371.3 (3.2) | 20 |
| 11x11x11 | 355.6 (4.0) | 343.2 (10.0) | 457.8 (3.5) | 457.8 (3.5) | 5 |
| 12x12x12 | 422.2 (5.4) | 410.8 (12.9) | 568.2 (6.2) | 568.2 (6.2) | 5 |
| 13x13x13 | 496.0 (5.9) | 491.0 (14.0) | 673.8 (6.2) | 673.8 (6.2) | 5 |
| 14x14x14 | 579.0 (7.3) | 564.0 (17.5) | 789.2 (6.5) | 789.2 (6.5) | 5 |
| 15x15x15 | 668.8 (7.8) | 650.6 (18.7) | 911.8 (9.0) | 911.8 (9.0) | 5 |
| 16x16x16 | 758.6 (9.1) | 731.2 (23.4) | 1058.0 (9.9) | 1058.0 (9.9) | 5 |
| 17x17x17 | 860.4 (9.9) | 829.4 (23.4) | 1193.2 (11.5) | 1193.2 (11.5) | 5 |
| 18x18x18 | 953.2 (11.1) | 930.8 (28.5) | 1369.0 (14.5) | 1369.0 (14.5) | 5 |
| 19x19x19 | 1072.0 (12.1) | 1037.0 (29.4) | 1518.0 (16.5) | 1518.0 (16.5) | 5 |
| 20x20x20 | 1190.6 (14.5) | 1142.4 (34.6) | 1700.8 (19.1) | 1700.8 (19.1) | 5 |
| 21x21x21 | 1289.8 (14.6) | 1265.8 (35.5) | 1868.0 (19.8) | 1868.0 (19.8) | 5 |

Memory in GB at the peak of these runs, lookup tables included:

| Cube | Neural fast | Neural normal | Classic fast | Classic normal |
|---|---:|---:|---:|---:|
| 2x2x2 | – | – | – | 0.01 |
| 3x3x3 | – | – | 0.2 | 1.3 |
| 4x4x4 | 4.1 | 5.0 | 2.7 | 3.5 |
| 5x5x5 | 4.4 | 3.7 | 2.4 | 2.7 |
| 6x6x6 and 7x7x7 | 1.8 | 1.9 | 3.2 | 3.9 |
| 8x8x8 to 21x21x21 | 2.2 | 2.8 | 4.6 | 4.6 |

The default of every release, the newest first:

| Cube | **v0.3.0** | **v0.2.0** | **v0.1.1** |
|---|---:|---:|---:|
| 2x2x2 | 8.8 (0.00) | 8.8 (0.00) | 8.8 (0.00) |
| 3x3x3 | 17.8 (0.14) | 18.1 (0.26) | 18.1 (0.20) |
| 4x4x4 | 39.2 (1.4) | 40.6 (1.8) | 40.4 (2.6) |
| 5x5x5 | 62.3 (1.6) | 67.3 (0.80) | 67.3 (0.65) |
| 6x6x6 | 96.2 (1.8) | 107.7 (6.7) | 107.9 (7.5) |
| 7x7x7 | 133.2 (1.6) | 152.3 (3.9) | 152.3 (3.6) |
| 8x8x8 | 181.2 (2.6) | 227.4 (4.3) | 233.8 (12.6) |
| 9x9x9 | 232.8 (3.0) | 301.4 (4.1) | 313.9 (3.6) |
| 10x10x10 | 288.9 (3.8) | 393.8 (6.7) | 399.6 (12.8) |
| 11x11x11 | 355.6 (4.0) | 478.8 (7.0) | 509.6 (5.9) |
| 12x12x12 | 422.2 (5.4) | 587.0 (10.5) | 611.2 (20.3) |
| 13x13x13 | 496.0 (5.9) | 701.8 (13.7) | 757.6 (13.7) |
| 14x14x14 | 579.0 (7.3) | 825.6 (17.5) | 871.2 (18.9) |
| 15x15x15 | 668.8 (7.8) | 949.4 (15.7) | 1031.8 (16.8) |
| 16x16x16 | 758.6 (9.1) | 1095.6 (27.5) | 1194.8 (27.2) |
| 17x17x17 | 860.4 (9.9) | 1238.0 (23.4) | 1391.8 (33.8) |
| 18x18x18 | 953.2 (11.1) | 1412.4 (32.3) | 1534.6 (38.3) |
| 19x19x19 | 1072.0 (12.1) | 1579.4 (38.0) | 1763.0 (46.2) |
| 20x20x20 | 1190.6 (14.5) | 1760.0 (41.8) | 1922.4 (56.5) |
| 21x21x21 | 1289.8 (14.6) | 1940.2 (45.4) | 2248.2 (68.2) |
<!-- releases:end -->

Measured on an Apple M1 Pro (10 cores, 16 GB) on the fixed scrambles in
`bench/`, one cube after another, with the lookup tables already made and
nothing else running. From 8x8x8 up the classic engine has one search for
fast and normal. What the neural deep mode gives: 38.4 moves on a 4x4x4 in 22
seconds (32 cubes), 60.9 on a 5x5x5 in 28 (8 cubes), 128.0 on a 7x7x7 in 15 (6
cubes), 275.0 on a 10x10x10 in 38 (3 cubes) and 1,227 on a 21x21x21 in two and
a half minutes (one cube).

Other solvers on the same scrambles, and what an ordinary PC does:
[`bench/README.md`](bench/README.md).

<a name="install"></a>

## Install local

One command, on macOS and Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/Horia73/anycube/main/install.sh | sh
```

It fetches anycube, builds it (or takes the ready-made program of a release
when there is one for your system), puts it in `~/.local/bin` and offers to
add it to your applications, with its icon. Nothing is written outside your
own directories and nothing needs `sudo`. Building needs Rust: if it is not
installed, the installer stops and names the one command that installs it.
`--uninstall` after the same line (`... | sh -s -- --uninstall`) removes it
all.

On macOS 12 or later, the Applications entry is a native anycube window
with the solver, camera scan, and Robot mode. Use the macOS installer or run
`anycube app --install` with the new release binary to install it in
`~/Applications`. The install saves the previous canonical bundle in a
hidden backup directory under `~/Applications` and prints its path.
The separate `anycube app` and `anycube app --browser` terminal commands
retain their usual window and browser behavior.

If an older `anycube Robot.app` is installed, quit both apps, then move
the old Robot bundle out of Applications into a backup folder. Install and
open `~/Applications/anycube.app`, and replace any old Dock shortcut with
the canonical app. Keep `~/Library/Application Support/anycube` in place.
To roll back, quit the new app, move it aside, and restore the old bundle
and its shortcut from the backup.

On a Continuity Camera-compatible Mac and iPhone, use the camera picker
inside anycube and approve the camera prompt. Continuity Camera as a
webcam requires macOS Ventura 13 or later and iOS 16 or later.

On Windows, download the x64 ZIP from [GitHub Releases](https://github.com/Horia73/anycube/releases/latest),
extract it, and run `.\anycube.exe app` in PowerShell from the extracted
folder. To build from source, run `cargo build --release` in a clone.

The packaged native macOS app checks for compatible releases and asks before
downloading and restarting. See [desktop update packaging](docs/desktop-updates.md)
for supported builds. For other installations, rerun the installer or download
the newer Windows ZIP.
The installer downloads a prebuilt program when one is available for your
system and compiles from source otherwise. Compatible lookup tables are reused.

### Install the web app (PWA)

Open [anycube.agenticweb.ro](https://anycube.agenticweb.ro) in one of these
browsers. You can install it straight from the browser without Rust.

- On **iPhone or iPad** in Safari, tap **Share → Add to Home Screen** (look
  under **More** if needed). Enable **Open as Web App** if shown, then tap
  **Add**.
- On **Mac** in Safari (macOS Sonoma 14 or later), choose **File → Add to
  Dock**, then click **Add**.
- On **Windows** in Edge, choose **⋯ → More tools → Apps →
  Install this site as an app**. In Chrome, choose **⋮ → Cast, save, and share →
  Install page as app**.

The web app needs internet access to open. It solves 2×2×2 and 3×3×3 on your
device and uses the server for 4×4×4 through 7×7×7. The local solver above
runs offline.

## Usage

```bash
anycube app
```

<p align="center">
  <img src="docs/interface.png" width="800" alt="A 4x4x4 partway through its solution, with arrows showing the next turn">
</p>

That opens the interface: a cube of any size up to 50x50x50 to scramble,
paint, show to a camera or turn by hand, then solve and follow move by move.
[`app/README.md`](app/README.md) shows the other modes.

The first solve builds its lookup tables, once: a moment for 2x2x2, and ten
seconds and 1.3 GB for the 3x3x3 and for every larger cube with the neural
engine. Its normal and deep modes of the 4x4x4 need 2.1 GB more, which take
three quarters of a minute. The classic engine takes longer for it, about three
and a half minutes for 4x4x4 and one more for 5x5x5; every table of both
engines together is 11 GB ([file by file](docs/tables.md)).

On the command line, a cube is given as it looks: its stickers face by face
in the order U R F D L B, each face row by row, each sticker named by the
face its colour belongs to. That is the order Kociemba's and dwalton76's
solvers read, and the size is read from the number of stickers.

```bash
# 2x2x2
anycube solve --state BFRRDRRDUFLDUBDLUBFFULBL

# 3x3x3
anycube solve --state LFUBUFUUFUURLRRULFLRRBFURLLBBFRDDFFLDDBFLUDBDBDBDBLDRR

# 4x4x4
anycube solve --state FUDLLDRRLLBULBDULBUFFDBDRLURRDULFRFBULDRUFDDRLBBBDRUBBRBFRRFFDDBRFFDLUULFFBLRULDUFBDRFFBULURDBLU

# 5x5x5
anycube solve --state RFBBRLFBRLFLUFBFBDBRRDDLBDBRFFUBLRRFBRULDFLFFUDUDFFRBBRFDRLBFDFRUFDBUBBUBULURLLFDLDRLLLDURUBDURDFFFLUBRLULFUUUDRLFLLUFRDLRDBLDUUUBBDULDUFBRRRLBDUDRDDB

# 6x6x6
anycube solve --state FRDFLFRLDRRRDBDUDRURUFLLBBULUFDFLUULURDUBRDBUUULUDDFLLLUDLRRLLFLRLDULFFBRUURRFRFFLUFDUBRBFBFURUFRFDBDBBBDRDFRURBLLFLBBDFLLDUFFFDBLRDBBDUFRDBUDBLRBBBLBDRBRBDRFLBRLURBRBULUBLRDLDRBDUUURFUDFDFLDLBDRFUDBDFLFFFFFRLUUUBLDB

# 7x7x7
anycube solve --state LUFDFDUBLRLFFRBLUUDDFBUFUDUFBLFLRFRLRLDFUDFRDUFUFDBULUFRFLBUFRDFDFRRURDDLRLFBFDFUUULFUUDUFBDLBLLURRFBBLBLLRBBLDLUDFDDFLURRFBLFBRUUBRDBBBLLLLLBLLUDBBDBDBFRULURUFDRFDUBFDRFBDFFUULLRBBBBBDFFRLFRUFDFUDRRRRDDUBUURFBLBLFRBLLRLLFLFLDLBULULDDBBUUURFUDFUBRRRRFBRBLBRDRDRLDDRUDDBBRBBDRBDRUDLDBRDUUFDFRRUL
```

Or as the moves that scrambled it, with the size of the cube:

```bash
# 3x3x3, 25 random moves; the answer is the shortest there is, 18 moves
anycube solve --size 3 "U2 R' F2 L2 U2 R F L2 B' U' L' B2 R2 D2 R2 B D R D' F2 L U2 F' L2 D'"

# the same cube with the quick search: a few moves more, and no large table
anycube solve --size 3 "U2 R' F2 L2 U2 R F L2 B' U' L' B2 R2 D2 R2 B D R D' F2 L U2 F' L2 D'" --mode fast

# 5x5x5, 60 random moves: neural and fast, which is what a cube from 4x4x4 up gets when nothing is asked for
anycube solve --size 5 "Bw2 D2 L' F Dw R B U L2 F2 Dw L Dw2 Fw Lw' B' R' Dw Bw' D2 F Lw2 Dw R' B' Rw2 U2 Bw Uw Bw' R2 Dw Fw Dw L' Fw' Lw' Uw2 Bw Dw2 B' Dw2 Bw' L2 Dw' Bw' Lw2 Bw Lw2 U' L2 B2 Lw2 U2 R2 Uw Rw Fw' L2 Uw"

# 7x7x7, 100 random moves, with the searches written by hand
anycube solve --engine classic --size 7 "Rw2 3Uw 3Rw Uw' B2 3Uw2 3Fw2 R Fw' 3Uw' F2 D2 3Fw 3Dw2 Lw2 3Uw 3Bw' Lw2 3Uw' Rw' 3Uw2 3Lw' 3Bw' Uw' F2 Lw2 B' 3Rw Uw Fw' R' B' Lw2 U F' Dw 3Lw2 Uw2 Bw' Rw2 U R' F Uw2 B2 3Lw' Uw' Lw 3Uw' Bw2 U2 3Rw2 3Dw 3Bw' D2 3Bw Uw2 Bw2 Uw' 3Rw2 Bw U' Rw2 Fw2 3Rw Fw L2 3Fw U 3Bw L2 F Uw Rw2 Dw2 R2 3Bw Uw F 3Dw2 Fw2 3Rw Uw 3Bw Dw2 3Fw' 3Lw 3Bw Rw Uw B Rw Uw' F2 Lw' Dw B' 3Lw 3Bw U"

# the first 21x21x21 of the benchmark, 1,050 random moves (in a clone of the repository)
anycube solve --size 21 "$(sed -n 1p bench/scrambles212121-5.txt)"

# the stickers of a scrambled cube, to pass to --state
anycube facelets --size 3 "U2 R' F2 L2 U2 R F L2 B' U' L' B2 R2 D2 R2 B D R D' F2 L U2 F' L2 D'"
```

It prints the solution and, on a second line, what it took. The 4x4x4 state
above:

```text
D Uw B2 L Uw' R Fw Uw U2 F2 U2 B' Rw R B Uw2 B L' U D' F2 Rw L2 B' U2 B R2 U2 B U' R' D F D2 L2 B2 D' B2 D R2
40 moves (reduction 22, 3x3x3 18), neural engine, tables 733 ms, search 1602 ms
```

`--engine neural` or `--engine classic` and `--mode fast`, `normal` or `deep`
choose the search, as the two rows of buttons of the interface do; hold the
pointer over an **i** there to read what a choice does and what it gave on
the benchmark. The limits of the classic searches can be set one by one: see
[search flags](docs/search-flags.md).

On 4x4x4 and 5x5x5 the CLI also offers
[`solve --late-turns`](docs/commands.md#searching-across-the-last-wide-turn).
It reopens the last few moves before the reduction of a classic solution and
keeps a new ending only if it shortens the whole.

Moves are written as on any cube: `U R F D L B`, `'` for a turn the other
way, `2` for a half turn; `Rw` turns two layers and `3Rw` three.

### Cube robots

`anycube app` can drive a cube robot over a serial port; the first one is
[MultiCuber](https://github.com/Horia73/MultiCuber) (firmware 2, protocol 1,
3x3x3 to 5x5x5). The robot is found when its board is plugged in: each new
serial port is asked once what it is (the handshake only, nothing moves),
and a robot that is pulled out ends its run and its connection. It scans,
solves and turns the cube with the quickest commands under a time model of
its motors (learned as it runs, kept with the settings), each command one
the 2018 programs send in the same state, and picks the solution the robot
makes quickest, not the one with the fewest moves: the solver's own shortest
answer is always one of the candidates, timed by the same planner, so the
solution taken is never slower than it (the plan says both times). The
3x3x3's tables are loaded when `anycube app` starts, a larger cube's when a
robot is connected for it. `anycube app --robot-sim` offers a simulated robot
(port `sim`) that answers like the firmware and takes as long. The API is in
`src/app/robots.rs`; the code in `src/robot/`.

Building your own robot? The [custom robot guide](docs/custom-robots.md) covers
controller-supplied photos, app-camera scans, logical solutions, and a hardware-free emulator.

The lift decides how much the rotator turns: at its lowest raised position
(level 1) the top face alone, one more layer for each level above, the whole
cube at the top level; with the lift down the cube rests in the flipper,
which tips it over.

## How it works

Every solver here turns the cube into a smaller problem in a few phases. Each
phase starts from many results of the phase before, and the shortest total
wins. A large cube is solved as a sequence of small ones, so the same code
runs every size.

The **classic** engine searches each phase with lookup tables of exact
distances. The **neural** one joins phases that no table could hold: a small
network, which has only ever seen cubes turned at random out of the goal and
been asked which turn came last, leads a wide search back to it. It ends with
tens of thousands of different 3x3x3 cubes, and an exact search finds the one
with the shortest total. How wide it searches follows from the speed of the
machine, so a solve takes about as long everywhere and a faster machine finds
shorter solutions.

## More

- [How each solver works](docs/how-it-works.md), phase by phase
- [The interface](app/README.md): `anycube app`, its page and its local server
- [Commands](docs/commands.md) and [search flags](docs/search-flags.md)
- [Lookup tables](docs/tables.md), file by file
- [Benchmarks](bench/README.md), and [`bench/RESULTS.md`](bench/RESULTS.md):
  the dated log of what was measured, what was tried and what was dropped
- [`FINDINGS.md`](FINDINGS.md): what was learned so far, size by size

## Thanks

All code here is written for this project, but the ideas it stands on are
other people's. Thank you to:

- **[Herbert Kociemba](https://kociemba.org)**, for the
  [two-phase algorithm](https://kociemba.org/cube.htm). It solves the 3x3x3
  here and finishes every larger cube.
- **[Chen Shuang](https://github.com/cs0x7f)**, for
  [TPR](https://github.com/cs0x7f/TPR-4x4x4-Solver) (itself based on Tsai's
  8-step method) and [cube555](https://github.com/cs0x7f/cube555). The 4x4x4
  and 5x5x5 solvers here follow the way his are built.
- **[Sebastiano Tronto](https://github.com/sebastianotronto/h48)**, for H48.
  The optimal 3x3x3 solver here stands on his choice of what to keep a
  distance for.
- **[Arhan Chaudhary](https://github.com/ArhanChaudhary)**, for
  [eggg-solver](https://github.com/ArhanChaudhary/eggg-solver) and
  egg-solver. Two tables of the 4x4x4's long search follow ideas of the
  first, and both were the marks to beat.
- **[zball](https://github.com/zball-bz)**, for
  [rubiksolver](https://github.com/zball-bz/rubiksolver), which showed how
  short a large cube becomes when it loses two layers at a time and the outer
  ones follow a word that is known.
- **[dwalton76](https://github.com/dwalton76)**, for the
  [NxNxN solver](https://github.com/dwalton76/rubiks-cube-NxNxN-solver) he
  built so that his LEGO Mindstorms robots could take on bigger cubes. It is
  the inspiration for this project, and the general solver here began from
  how his works.

## Licence

MIT, see [LICENSE](LICENSE).
