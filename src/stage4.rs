//! Phases 1 and 2 of the 4x4x4 as one tree for all eighteen variants.
//!
//! `joint.rs` searches the six ways of giving the three colour pairs to the
//! three axes one after the other, each with an exact table of 2.4 GB. But the
//! search is the same for all of them: it is over when every colour pair has
//! an axis, whichever. The distance to that does not change when the cube is
//! turned or mirrored or the colours swapped, so a hundred million states are
//! enough. For each the table (400 MB) has the distance and the moves that
//! shorten it. Nine positions in ten have no move to spare and need no more
//! than that one word: their other moves are not even looked at.
//!
//! The last moves are not searched. `NEAR` moves before the end, where the
//! centres are says which sequences can still stage them, a few dozen of
//! them, and each of those brings a known set of twelve wing places into the
//! half where phase 3 wants one wing of every dedge. These sets are kept as
//! columns of bits, one row for each place: twelve exclusive ors find the
//! sequences that separate all twelve pairs, if there are any. Hardly ever
//! are there, and the rest is done with in a few nanoseconds instead of a
//! search of its own. (A table of ways to the end of this kind is described
//! in Arhan Chaudhary's eggg-solver; this is an implementation of the idea.)

use crate::ctab::{deposit, CtIndex};
use crate::cube::{compose_src, inv_move, perm_parity, skip_move, tables as cube_tables, Cube};
use crate::search::{fetch, fetch_at};
use crate::tables::*;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};

/// Moves that are listed instead of searched for.
const NEAR: usize = 6;
const HALF: usize = 6435;
const FREE: u32 = u32::MAX;
const ALL: u32 = 0xFF_FFFF;
/// Pending tests: enough that their waits for memory overlap.
const QUEUE: usize = 32;

#[derive(Clone, Copy)]
#[repr(C)]
struct Slot {
    /// The state, as the table of distances numbers them.
    row: u32,
    /// First block, and how many blocks there are for each parity of the wings.
    at: u32,
    blocks: [u32; 2],
}

/// How many there are of each in `Lists`.
const SLOTS: usize = 262_144;
const BLOCKS: usize = 288_207;
const FIRSTS: usize = 9_222_625;
const PATHS: usize = 36_214_012;

/// What the last moves are looked up in, one part after the other in one file.
struct Lists(Bytes);

impl Lists {
    const BYTES: usize = 16 * SLOTS + 96 * BLOCKS + 4 * FIRSTS + 4 * PATHS;

    /// `T` is 32-bit numbers and nothing else.
    #[inline(always)]
    fn part<T>(&self, from: usize, count: usize) -> &[T] {
        let part = &self.0[from..from + count * size_of::<T>()];
        debug_assert!(part.as_ptr() as usize % 4 == 0);
        unsafe { std::slice::from_raw_parts(part.as_ptr() as *const T, count) }
    }

    #[inline(always)]
    fn slots(&self) -> &[Slot] {
        self.part(0, SLOTS)
    }

    /// One row of 32 columns for each wing place. Where a state has four blocks for a parity, the
    /// rows for a place stand together, and so for the next four.
    #[inline(always)]
    fn blocks(&self) -> &[[u32; 24]] {
        self.part(16 * SLOTS, BLOCKS)
    }

    /// For each column, where its ways begin: most sets of places have several.
    #[inline(always)]
    fn firsts(&self) -> &[u32] {
        self.part(16 * SLOTS + 96 * BLOCKS, FIRSTS)
    }

    /// The moves of each way, five bits each, and its frame.
    #[inline(always)]
    fn paths(&self) -> &[u32] {
        self.part(16 * SLOTS + 96 * BLOCKS + 4 * FIRSTS, PATHS)
    }
}

/// A way to the end: the state it starts from and the parity of the wings there, the wing places
/// that it brings into one half (the one with the first place), and its moves and frame.
type Way = (u64, u32, u32);

/// One of the 48 symmetries. It takes a state to another; a move of the one is a move of the
/// other, after which a different symmetry may lead there, because turns of the two far layers
/// are made as turns of the near ones.
struct Turn {
    centres: [u8; 24],
    wings: [u8; 24],
    /// For each move of the image, the move that it is the image of.
    back: [u8; 27],
    after: [u8; 27],
    /// For each frame of the image, the frame that it is the image of.
    frame: [u8; 3],
}

/// An ending of the two phases: the cube is ready for the pairing of phase 3.
#[derive(Clone, Copy)]
pub(crate) struct Ending {
    /// Which of the cubes given to `Stage4::start`, and the moves that were made on it.
    pub variant: usize,
    pub len: usize,
    pub moves: [u8; 24],
    /// What phase 3 has to know of the cube: as `sigma_of`, `ct3_mask` and `ct3_parity` say it.
    pub sigma: [u8; 12],
    pub mask: u32,
    pub parity: u8,
}

/// A variant in the places of the first frame.
struct Variant {
    frame: usize,
    /// Centre places with its colours U, R and F, now.
    mask: u32,
    /// Wings that it has as the second one of their dedge.
    second: u32,
    /// Parity of its corners now and of its order of the dedges together.
    parity: u8,
}

pub struct Stage4 {
    ix: CtIndex,
    /// By rank of a mask of eight centres: its class, and the symmetry that takes it to the class's first.
    class: Vec<u32>,
    first: Vec<u32>,
    turn: Vec<[[u32; 256]; 3]>,
    /// What a set of moves of the class's first member is for a state that the symmetry takes there.
    names: Vec<[[u32; 256]; 4]>,
    /// Per state the moves that lead closer and, from bit 27 on, the distance.
    table: Bytes,
    turns: Vec<Turn>,
    lists: Lists,
    /// Per move, where it takes the wing at each place.
    dest: [[u8; 24]; 27],
    follow: [u32; 28],
    /// As `frame_ends` gives them.
    ends: Vec<(u32, u32)>,
    /// Per move, where it takes the centre at each place.
    dest_ct: [[u8; 24]; 27],
    /// For each frame, its wing place for one of the first frame, and the same for masks of centres.
    seat: Vec<[u8; 24]>,
    seats: Vec<[[u32; 256]; 3]>,
}

/// What the tree needs to know about a cube: see `joint.rs` for the variants.
pub(crate) struct Start {
    variants: Vec<Variant>,
    /// Centres of the colour pairs of the first variant's R/L and U/D axes.
    a: u32,
    b: u32,
    parity: u8,
    /// Moves to stage the centres.
    d: u8,
    wings: [u8; 24],
    /// For each axis that the two pairs may end on (R/L, U/D, F/B) and each frame, the variant.
    variant: [[[usize; 3]; 3]; 3],
}

struct Pending {
    row: u32,
    turn: u8,
    parity: u8,
    depth: u8,
    path: [u8; 24],
    wings: [u8; 24],
    at: (u32, u32),
}

struct Eve {
    a: u32,
    b: u32,
    at: (usize, usize),
    parity: u8,
    depth: u8,
    path: [u8; 24],
    wings: [u8; 24],
}

struct Ctx<'a> {
    s: &'a Stage4,
    t: &'a Tabs,
    start: &'a Start,
    late: &'a (dyn Fn() -> bool + Sync),
    each: &'a (dyn Fn(Ending) + Sync),
    /// So many moves before the end the centres could be staged, from every position.
    early: usize,
    stopped: bool,
    path: [u8; 24],
    wings: [[u8; 24]; 25],
    known: usize,
    /// Positions with `NEAR` + 1 moves to go, and tests of ones with `NEAR`.
    eve: Vec<Eve>,
    queue: Vec<Pending>,
    /// Positions and endings seen: now and then it is time to ask whether it is `late`.
    steps: u64,
}

fn place(row: u32, size: usize) -> usize {
    (row.wrapping_mul(0x9E37_79B1) >> (32 - size.ilog2())) as usize
}

impl Stage4 {
    pub fn load(t: &Tabs, frames: &[usize; 3]) -> Stage4 {
        let ct = cube_tables();
        let ix = CtIndex::new();
        // The 48 symmetries on centre places: a place is known by the layers it is in.
        let layers = |p: usize| -> [bool; 12] {
            std::array::from_fn(|l| {
                let outer = ct.ct_src[3 * (l % 6)][p] as usize != p;
                if l < 6 { outer } else { !outer && ct.ct_src[18 + 3 * (l % 6)][p] as usize != p }
            })
        };
        let all: Vec<[bool; 12]> = (0..24).map(layers).collect();
        // And on wing places, which are in two outer layers and an inner one.
        let inner: Vec<[bool; 12]> = (0..24).map(|p| std::array::from_fn(|l| {
            let outer = ct.ep_src[3 * (l % 6)][p] as usize != p;
            if l < 6 { outer } else { !outer && ct.ep_src[18 + 3 * (l % 6)][p] as usize != p }
        })).collect();
        let mut turn = Vec::new();
        let mut names = Vec::new();
        let mut turns = Vec::new();
        for axes in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            for signs in 0..8usize {
                // Faces U R F D L B: axis of each and its side.
                let face = |f: usize| axes[f % 3] + 3 * ((f / 3) ^ (signs >> (f % 3) & 1));
                let image = |all: &[[bool; 12]]| -> [u8; 24] { std::array::from_fn(|p| {
                    let mut l = [false; 12];
                    for i in 0..12 { l[face(i % 6) + i / 6 * 6] = all[p][i]; }
                    all.iter().position(|x| *x == l).unwrap() as u8
                }) };
                let to = image(&all);
                // Turns of the two far layers are those of the two near ones up to a turn of the cube.
                let even = [[0, 1, 2], [1, 2, 0], [2, 0, 1]].contains(&axes) == (signs.count_ones() % 2 == 0);
                let name: Vec<usize> = (0..27).map(|m| {
                    let to = face(m / 3 % 6) + m / 18 * 6;
                    (if to >= 9 { to - 3 } else { to }) * 3 + if even { m % 3 } else { 2 - m % 3 }
                }).collect();
                let back = std::array::from_fn(|r| name.iter().position(|&x| x == r).unwrap() as u8);
                turns.push(Turn { centres: to, wings: image(&inner), back, after: [0; 27], frame: [0; 3] });
                names.push(std::array::from_fn(|b| std::array::from_fn(|x| (0..27).filter(|&m| name[m] / 8 == b && x >> (name[m] % 8) & 1 != 0).fold(0u32, |a, m| a | 1 << m))));
                turn.push(std::array::from_fn(|b| std::array::from_fn(|x| (0..8).filter(|i| x >> i & 1 != 0).fold(0u32, |a, i| a | 1 << to[8 * b + i]))));
            }
        }
        let mut dest = [[0u8; 24]; 27];
        let mut follow = [(1u32 << 27) - 1; 28];
        for &m in &P1_MOVES {
            for (q, &p) in ct.ep_src[m as usize].iter().enumerate() { dest[m as usize][p as usize] = q as u8; }
            follow[m as usize] = P1_MOVES.iter().filter(|&&n| !skip_move(m, n)).fold(0, |a, &n| a | 1 << n);
        }
        let mut dest_ct = [[0u8; 24]; 27];
        for &m in &P1_MOVES {
            for (q, &p) in ct.ct_src[m as usize].iter().enumerate() { dest_ct[m as usize][p as usize] = q as u8; }
        }
        let after: Vec<[u8; 27]> = turns.iter().map(|x| {
            let mut after = [0; 27];
            for r in 0..27 {
                let m = x.back[r] as usize;
                after[m] = turns.iter().position(|y| (0..24).all(|p| {
                    y.centres[dest_ct[m][p] as usize] == dest_ct[r][x.centres[p] as usize] && y.wings[dest[m][p] as usize] == dest[r][x.wings[p] as usize]
                })).expect("turns of far layers are turns of near ones and of the cube") as u8;
            }
            after
        }).collect();
        let ends = Stage4::frame_ends(frames);
        for (x, after) in turns.iter_mut().zip(after) {
            x.after = after;
            x.frame = std::array::from_fn(|f| (0..3).find(|&g| {
                let low = (0..24).filter(|&p| ends[g].0 >> p & 1 != 0).fold(0u32, |a, p| a | 1 << x.wings[p]);
                low == ends[f].0 || low == ALL & !ends[f].0
            }).expect("the three frames are alike") as u8);
        }
        // A frame is a turn of the whole cube.
        let seat: Vec<[u8; 24]> = frames.iter().map(|&f| {
            let mut at = [0u8; 24];
            for (q, &p) in ct.rots[f].state.ep.iter().enumerate() { at[p as usize] = q as u8; }
            at
        }).collect();
        let seats = frames.iter().map(|&f| {
            let mut at = [0u8; 24];
            for (p, to) in at.iter_mut().enumerate() { *to = ct.rots[f].seq.iter().fold(p, |p, &m| ct.ct_src[m as usize].iter().position(|&x| x as usize == p).unwrap()) as u8; }
            std::array::from_fn(|b| std::array::from_fn(|x| (0..8).filter(|i| x >> i & 1 != 0).fold(0u32, |a, i| a | 1 << at[8 * b + i])))
        }).collect();
        let mut s = Stage4 {
            ix, class: vec![u32::MAX; 735_471], first: Vec::new(), turn, names, turns, table: Bytes::Owned(Vec::new()),
            lists: Lists(Bytes::Owned(Vec::new())), dest, follow, ends, dest_ct, seat, seats,
        };
        for r in 0..s.class.len() {
            if s.class[r] != u32::MAX { continue; }
            let id = s.first.len() as u32;
            let x = s.ix.unrank24[r];
            s.first.push(x);
            for k in 0..48 {
                let y = s.turned(k, x);
                let m = s.ix.rank_rl(y);
                if s.class[m] == u32::MAX {
                    let back = (0..48).find(|&j| s.turned(j, y) == x).unwrap();
                    s.class[m] = id << 6 | back as u32;
                }
            }
        }
        let size = s.first.len() * HALF;
        s.table = load_or_gen(&table_dir().join("staged-moves.bin"), size * 4, || s.generate(t));
        s.lists = Lists(load_or_gen(&table_dir().join("staged-ways.bin"), Lists::BYTES, || s.ways(t)));
        s
    }

    /// Reads the table through, so that no search waits for the disk.
    pub fn warm(&self) {
        self.table.touch();
        self.lists.0.touch();
    }

    #[inline(always)]
    fn turned(&self, k: usize, x: u32) -> u32 {
        let t = &self.turn[k];
        t[0][(x & 255) as usize] | t[1][(x >> 8 & 255) as usize] | t[2][(x >> 16) as usize]
    }

    #[inline(always)]
    fn row(&self, t: &Tabs, c: usize, b: u32) -> usize {
        // The two colour pairs that are left may change names.
        let r = t.ranks.rank16[self.ix.sub16(self.first[c], b)] as usize;
        c * HALF + r.min(2 * HALF - 1 - r)
    }

    /// Entry of a state, and the symmetry that leads there.
    #[inline(always)]
    fn index(&self, t: &Tabs, a: u32, b: u32) -> (usize, usize) {
        let c = self.class[self.ix.rank_rl(a)] as usize;
        (self.row(t, c >> 6, self.turned(c & 63, b)), c & 63)
    }

    #[inline(always)]
    fn fetch(&self, i: usize) {
        fetch(&self.table, 4 * i);
    }

    /// Distance, and the moves that lead closer.
    #[inline(always)]
    fn entry(&self, (i, k): (usize, usize)) -> (usize, u32) {
        let x = u32::from_le_bytes(self.table[4 * i..4 * i + 4].try_into().unwrap());
        let n = &self.names[k];
        let moves = n[0][(x & 255) as usize] | n[1][(x >> 8 & 255) as usize] | n[2][(x >> 16 & 255) as usize] | n[3][(x >> 24 & 7) as usize];
        ((x >> 27) as usize, moves)
    }

    fn generate(&self, t: &Tabs) -> Vec<u8> {
        let size = self.first.len() * HALF;
        let dist: Vec<AtomicU8> = (0..size).into_par_iter().map(|_| AtomicU8::new(255)).collect();
        // Symmetries that keep a class's first mask in place: its states have that many names.
        let same: Vec<Vec<usize>> = self.first.iter().map(|&x| (0..48).filter(|&k| self.turned(k, x) == x).collect()).collect();
        let put = |a: u32, b: u32, d: u8| -> u64 {
            let c = self.class[self.ix.rank_rl(a)] as usize;
            let b = self.turned(c & 63, b);
            same[c >> 6].iter().filter(|&&k| dist[self.row(t, c >> 6, self.turned(k, b))].compare_exchange(255, d, Relaxed, Relaxed).is_ok()).count() as u64
        };
        // Any of the three colour pairs can name the row.
        for (a, b) in [(GOAL[0], GOAL[1]), (GOAL[1], GOAL[2]), (GOAL[2], GOAL[0])] { put(a, b, 0); }
        let mut depth = 0;
        loop {
            let new: u64 = (0..size).into_par_iter().with_min_len(4096).map(|i| {
                if dist[i].load(Relaxed) != depth { return 0; }
                let a = self.first[i / HALF];
                let b = deposit(a, t.ranks.unrank16[i % HALF] as u32);
                P1_MOVES.iter().map(|&m| put(t.bp.apply(m, a), t.bp.apply(m, b), depth + 1)).sum()
            }).sum();
            depth += 1;
            eprintln!("  staging table: distance {depth:2}  {new:>10} new");
            if new == 0 { break; }
        }
        let d = |i: usize| { let d = dist[i].load(Relaxed); assert!(d < 16); d };
        (0..size).into_par_iter().with_min_len(4096).flat_map_iter(|i| {
            let a = self.first[i / HALF];
            let b = deposit(a, t.ranks.unrank16[i % HALF] as u32);
            let here = d(i);
            let closer = P1_MOVES.iter().filter(|&&m| d(self.index(t, t.bp.apply(m, a), t.bp.apply(m, b)).0) < here).fold(0u32, |a, &m| a | 1 << m);
            (closer | (here as u32) << 27).to_le_bytes()
        }).collect()
    }

    /// Per frame: the wing places that end in the low half, and the moves phase 3 leaves to this search.
    fn frame_ends(frames: &[usize; 3]) -> Vec<(u32, u32)> {
        let ct = cube_tables();
        frames.iter().map(|&frame| {
            let mut at: [u8; 24] = std::array::from_fn(|i| i as u8);
            for &m in &ct.rots[frame].seq {
                let old = at;
                for i in 0..24 { at[i] = old[ct.ep_src[m as usize][i] as usize]; }
            }
            let relabel = &ct.relabel[ct.rot_inv[frame]];
            (at[..12].iter().fold(0, |a, &p| a | 1 << p), P1_MOVES.iter().filter(|&&m| !is_p3_move(relabel[m as usize])).fold(0, |a, &m| a | 1 << m))
        }).collect()
    }

    /// Lists the sequences of `NEAR` moves that end with staged centres, by where they start.
    /// Of the states that are the same up to symmetry only one is a start, or one for each name.
    fn ways(&self, t: &Tabs) -> Vec<u8> {
        let frame = &self.ends;
        struct Before<'a> { s: &'a Stage4, t: &'a Tabs, own: u32, out: Vec<Way> }
        impl Before<'_> {
            /// `n` moves are still to be put before the ones chosen, which start with `next`.
            /// `last`: those are all turns on one axis. They can be made in any order, so none of
            /// them may be one that phase 3 makes.
            #[allow(clippy::too_many_arguments)]
            fn before(&mut self, n: usize, a: u32, b: u32, low: u32, parity: u8, next: u8, last: bool, code: u32) {
                if n == 0 {
                    let c = ALL & !(a | b);
                    for (x, y) in [(a, b), (b, c), (c, a)] {
                        let class = (self.s.class[self.s.ix.rank_rl(x)] >> 6) as usize;
                        if self.s.first[class] == x {
                            let low = if low & 1 != 0 { low } else { ALL & !low };
                            self.out.push(((self.s.row(self.t, class, y) as u64) << 1 | parity as u64, low, code));
                        }
                    }
                    return;
                }
                for &m in &P1_MOVES {
                    if skip_move(m, next) { continue; }
                    let last = last && m / 3 % 3 == next / 3 % 3;
                    if last && self.own >> m & 1 == 0 { continue; }
                    let back = inv_move(m);
                    let from = &self.s.dest[m as usize];
                    let low = (0..24).fold(0, |x, p| x | (low >> from[p] & 1) << p);
                    self.before(n - 1, self.t.bp.apply(back, a), self.t.bp.apply(back, b), low, parity ^ p2_flips_parity(m) as u8, m, last, code << 5 | m as u32);
                }
            }
        }
        let jobs: Vec<(usize, u8)> = (0..3).flat_map(|f| P1_MOVES.iter().map(move |&m| (f, m))).filter(|&(f, m)| frame[f].1 >> m & 1 != 0).collect();
        let mut all: Vec<Way> = jobs.par_iter().with_max_len(1).flat_map_iter(|&(f, m)| {
            let from = &self.dest[m as usize];
            let low = (0..24).fold(0, |x, p| x | (frame[f].0 >> from[p] & 1) << p);
            let back = inv_move(m);
            let mut w = Before { s: self, t, own: frame[f].1, out: Vec::new() };
            w.before(NEAR - 1, t.bp.apply(back, GOAL[0]), t.bp.apply(back, GOAL[1]), low, p2_flips_parity(m) as u8, m, true, (f as u32) << 5 | m as u32);
            w.out
        }).collect();
        all.par_sort_unstable();
        let starts = all.chunk_by(|a, b| a.0 >> 1 == b.0 >> 1).count();
        let mut slots = vec![Slot { row: FREE, at: 0, blocks: [0; 2] }; (2 * starts).next_power_of_two()];
        let (mut blocks, mut firsts) = (Vec::new(), Vec::new());
        let mut n = 0;
        for one in all.chunk_by(|a, b| a.0 >> 1 == b.0 >> 1) {
            let mut slot = Slot { row: (one[0].0 >> 1) as u32, at: blocks.len() as u32, blocks: [0; 2] };
            for (q, count) in slot.blocks.iter_mut().enumerate() {
                let sets: Vec<&[Way]> = one.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1).filter(|x| x[0].0 & 1 == q as u64).collect();
                *count = sets.len().div_ceil(32) as u32;
                for part in sets.chunks(32) {
                    let mut block = [0u32; 24];
                    for j in 0..32 {
                        firsts.push(n);
                        let Some(ways) = part.get(j) else { continue };
                        for (p, row) in block.iter_mut().enumerate() { *row |= (ways[0].1 >> p & 1) << j; }
                        n += ways.len() as u32;
                    }
                    blocks.push(block);
                }
                let new = blocks.len() - *count as usize;
                for four in blocks[new..].as_chunks_mut::<4>().0 {
                    let old: [[u32; 24]; 4] = std::array::from_fn(|k| four[k]);
                    for (i, x) in four.as_flattened_mut().iter_mut().enumerate() { *x = old[i % 4][i / 4]; }
                }
            }
            let mut i = place(slot.row, slots.len());
            while slots[i].row != FREE { i = (i + 1) & (slots.len() - 1); }
            slots[i] = slot;
        }
        firsts.push(n);
        assert_eq!([slots.len(), blocks.len(), firsts.len(), all.len()], [SLOTS, BLOCKS, FIRSTS, PATHS]);
        let mut out = Vec::with_capacity(Lists::BYTES);
        let mut put = |x: u32| out.extend_from_slice(&x.to_ne_bytes());
        slots.iter().for_each(|s| [s.row, s.at, s.blocks[0], s.blocks[1]].into_iter().for_each(&mut put));
        blocks.into_iter().flatten().chain(firsts).chain(all.into_iter().map(|x| x.2)).for_each(put);
        out
    }

    /// `variants`: as `Solver::variant_cubes` gives them, six for each of three frames.
    pub(crate) fn start(&self, t: &Tabs, variants: &[(Cube, usize)]) -> Start {
        let pairs = |c: &Cube| { let m = axis_masks(c); [m[2], m[0], m[1]] };
        let first = &variants[0].0;
        let [a, b, _] = pairs(first);
        let ct = cube_tables();
        let mut variant = [[[usize::MAX; 3]; 3]; 3];
        let all = variants.iter().enumerate().map(|(j, (cube, frame))| {
            // The variant's places as the first frame has them.
            let mut back = *cube;
            back.apply_seq(&crate::cube::inv_seq(&ct.rots[*frame].seq));
            let mut goal = Cube::solved();
            goal.apply_seq(&crate::cube::inv_seq(&ct.rots[*frame].seq));
            let (now, end) = (pairs(&back), pairs(&goal));
            let axis = |x: u32| GOAL.iter().position(|&g| g == end[now.iter().position(|&y| y == x).expect("the same colour pairs")]).unwrap();
            variant[axis(a)][axis(b)][j / 6] = j;
            // Its name for each wing.
            let mut names = [0u8; 24];
            for (x, y) in first.ep.iter().zip(back.ep) { names[*x as usize] = y; }
            Variant {
                frame: *frame, mask: ct3_mask(&back), second: (0..24).filter(|&i| names[i] >= 12).fold(0, |x, i| x | 1 << i),
                parity: perm_parity(&std::array::from_fn::<u8, 12, _>(|i| names[i] % 12)) ^ cube.corner_parity(),
            }
        }).collect();
        let mut wings = [0u8; 24];
        for (i, &piece) in first.ep.iter().enumerate() { wings[piece as usize] = i as u8; }
        Start { variants: all, a, b, parity: perm_parity(&first.ep), d: self.entry(self.index(t, a, b)).0 as u8, wings, variant }
    }

    /// Every ending of `depth` moves, each given to `each` by the thread that found it, until it
    /// is `late`. Face turns at the end that phase 3 could make itself are left to it. `early`
    /// leaves only the endings (most of them) whose centres could be staged so many moves before,
    /// up to `NEAR`: the others are many more positions for each ending.
    pub(crate) fn endings(&self, t: &Tabs, start: &Start, depth: usize, early: usize, late: &(dyn Fn() -> bool + Sync), each: &(dyn Fn(Ending) + Sync)) {
        if depth < start.d as usize + early { return; }
        let ctx = || Ctx {
            s: self, t, start, late, each, early, stopped: false, path: [0; 24], wings: [start.wings; 25], known: 0,
            eve: Vec::with_capacity(QUEUE), queue: Vec::with_capacity(2 * QUEUE), steps: 0,
        };
        if depth <= NEAR { return ctx().every(start.a, start.b, depth, 27, 0); }
        // Short jobs, so that the threads finish together.
        let split = (if depth < 14 { 2 } else { 3 }).min(depth - NEAR - 1);
        let mut jobs: Vec<(Vec<u8>, u32, u32, u8)> = vec![(Vec::new(), start.a, start.b, start.parity)];
        for n in 0..split {
            jobs = jobs.iter().flat_map(|(path, a, b, parity)| {
                let last = path.last().copied().unwrap_or(27);
                P1_MOVES.iter().filter(move |&&m| self.follow[last as usize] >> m & 1 != 0).filter_map(move |&m| {
                    let (a, b) = (t.bp.apply(m, *a), t.bp.apply(m, *b));
                    (self.entry(self.index(t, a, b)).0 + early < depth - n).then(|| (path.iter().copied().chain([m]).collect(), a, b, parity ^ p2_flips_parity(m) as u8))
                })
            }).collect();
        }
        let order = crate::search::mixed_order(jobs.len());
        let next = AtomicUsize::new(0);
        (0..rayon::current_num_threads()).into_par_iter().for_each(|_| {
            let mut x = ctx();
            loop {
                let job = next.fetch_add(1, Relaxed);
                if job >= jobs.len() || x.stopped || late() { break; }
                let (path, a, b, parity) = &jobs[order[job]];
                x.path[..path.len()].copy_from_slice(path);
                x.known = 0;
                x.dfs(*a, *b, self.index(t, *a, *b), *parity, depth - path.len(), path.last().copied().unwrap_or(27), path.len());
                x.before_last();
                x.test();
            }
        });
    }

    /// The ending that these moves of the first frame make in this one, if phase 3 can go on from it.
    /// They stage the centres and take one wing of every dedge to each half.
    fn ending(&self, t: &Tabs, start: &Start, path: &[u8], frame: usize) -> Option<Ending> {
        let mut wings = start.wings;
        let (mut a, mut b) = (start.a.trailing_zeros() as u8, start.b.trailing_zeros() as u8);
        let mut quarters = 0;
        for &m in path {
            wings = compose_src(&self.dest[m as usize], &wings);
            (a, b) = (self.dest_ct[m as usize][a as usize], self.dest_ct[m as usize][b as usize]);
            quarters ^= (m % 3 != 1) as u8;
        }
        // Places 0 to 7 are U/D, then F/B, R/L.
        let axis = |p: u8| [1, 2, 0][p as usize / 8];
        let variant = start.variant[axis(a)][axis(b)][frame];
        let v = &start.variants[variant];
        let (mut sigma, mut high, mut flips) = ([0u8; 12], [0u8; 12], 0);
        for i in 0..12 {
            let (p, q) = (self.seat[frame][wings[i] as usize], self.seat[frame][wings[i + 12] as usize]);
            let (low, up, piece) = if p < 12 { (p, q - 12, i) } else { (q, p - 12, i + 12) };
            (sigma[low as usize], high[up as usize]) = (up, i as u8);
            flips ^= v.second >> piece & 1;
        }
        if flips != 0 { return None; }
        let x = path.iter().fold(v.mask, |x, &m| t.bp.apply(m, x));
        let seats = &self.seats[frame];
        let mask = seats[0][(x & 255) as usize] | seats[1][(x >> 8 & 255) as usize] | seats[2][(x >> 16) as usize];
        let parity = perm_parity(&high) ^ v.parity ^ quarters;
        if t.ct3[t.ct3_index(mask, parity)] == UNREACHED { return None; }
        let ct = cube_tables();
        let relabel = &ct.relabel[ct.rot_inv[v.frame]];
        let mut moves = [0; 24];
        for (to, &m) in moves.iter_mut().zip(path) { *to = relabel[m as usize]; }
        Some(Ending { variant, len: path.len(), moves, sigma, mask, parity })
    }
}

/// R/L, U/D and F/B centre places.
const GOAL: [u32; 3] = [0xFF_0000, 0x00_00FF, 0x00_FF00];

impl Ctx<'_> {
    /// The moves worth making from a position with `rem` to go, each with where it leads.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn kids(&self, a: u32, b: u32, at: (usize, usize), rem: usize, last: u8, out: &mut [(u8, u32, u32, (usize, usize)); 27], index: bool) -> usize {
        let (s, t, rem) = (self.s, self.t, rem - self.early);
        let (d, closer) = s.entry(at);
        let tight = d == rem;
        let mut moves = s.follow[last as usize] & if tight { closer } else { u32::MAX };
        let mut n = 0;
        while moves != 0 {
            let m = moves.trailing_zeros() as u8;
            moves &= moves - 1;
            let (a, b) = (t.bp.apply(m, a), t.bp.apply(m, b));
            let i = s.index(t, a, b);
            if index || !tight { s.fetch(i.0); }
            out[n] = (m, a, b, i);
            n += 1;
        }
        if tight { return n; }
        let mut kept = 0;
        for j in 0..n {
            if s.entry(out[j].3).0 < rem { out[kept] = out[j]; kept += 1; }
        }
        kept
    }

    /// One step more.
    #[inline(always)]
    fn step(&mut self) {
        self.steps += 1;
        if self.steps.is_multiple_of(4096) && (self.late)() { self.stopped = true; }
    }

    /// Every ending of `rem` more moves, without the columns.
    fn every(&mut self, a: u32, b: u32, rem: usize, last: u8, depth: usize) {
        self.step();
        if self.stopped { return; }
        if rem > 0 {
            let mut kids = [(0u8, 0u32, 0u32, (0usize, 0usize)); 27];
            let n = self.kids(a, b, self.s.index(self.t, a, b), rem, last, &mut kids, true);
            for &(m, a, b, _) in &kids[..n] {
                self.path[depth] = m;
                self.every(a, b, rem - 1, m, depth + 1);
            }
            return;
        }
        let path = &self.path[..depth];
        // Phase 3 has no move that changes the parity of the wings.
        if path.iter().fold(self.start.parity, |x, &m| x ^ p2_flips_parity(m) as u8) != 0 { return; }
        let wings = path.iter().fold(self.start.wings, |w, &m| compose_src(&self.s.dest[m as usize], &w));
        for (frame, &(low, own)) in self.s.ends.iter().enumerate() {
            let apart = (0..12).all(|i| (low >> wings[i] ^ low >> wings[i + 12]) & 1 != 0);
            let done = path.iter().rev().take_while(|&&m| m / 3 % 3 == last / 3 % 3).all(|&m| own >> m & 1 != 0);
            if apart && done { self.s.ending(self.t, self.start, path, frame).into_iter().for_each(self.each); }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs(&mut self, a: u32, b: u32, at: (usize, usize), parity: u8, rem: usize, last: u8, depth: usize) {
        self.step();
        if self.stopped { return; }
        if rem == NEAR + 1 { return self.evening(a, b, at, parity, depth); }
        let mut kids = [(0u8, 0u32, 0u32, (0usize, 0usize)); 27];
        let n = self.kids(a, b, at, rem, last, &mut kids, true);
        for &(m, a, b, at) in &kids[..n] {
            self.path[depth] = m;
            self.known = self.known.min(depth);
            let parity = parity ^ p2_flips_parity(m) as u8;
            if rem - 1 == NEAR + 1 {
                self.step();
                self.evening(a, b, at, parity, depth + 1);
            } else {
                self.dfs(a, b, at, parity, rem - 1, m, depth + 1);
                if self.stopped { return; }
            }
        }
    }

    /// Queues a position with `NEAR` + 1 moves to go.
    #[inline(always)]
    fn evening(&mut self, a: u32, b: u32, at: (usize, usize), parity: u8, depth: usize) {
        for k in self.known..depth { self.wings[k + 1] = compose_src(&self.s.dest[self.path[k] as usize], &self.wings[k]); }
        self.known = self.known.max(depth);
        self.eve.push(Eve { a, b, at, parity, depth: depth as u8, path: self.path, wings: self.wings[depth] });
        if self.eve.len() == QUEUE { self.before_last(); }
    }

    /// The moves of the queued positions, each of which leads to a test.
    fn before_last(&mut self) {
        let (s, slots) = (self.s, self.s.lists.slots());
        let eve = std::mem::take(&mut self.eve);
        for x in &eve {
            let depth = x.depth as usize;
            let mut kids = [(0u8, 0u32, 0u32, (0usize, 0usize)); 27];
            let last = if depth > 0 { x.path[depth - 1] } else { 27 };
            let n = self.kids(x.a, x.b, x.at, NEAR + 1, last, &mut kids, false);
            for &(m, _, _, (row, turn)) in &kids[..n] {
                let (row, turn) = (row as u32, turn as u8);
                fetch_at(&slots[place(row, SLOTS)]);
                let mut path = x.path;
                path[depth] = m;
                self.queue.push(Pending { row, turn, parity: x.parity ^ p2_flips_parity(m) as u8, depth: depth as u8 + 1, path, wings: compose_src(&s.dest[m as usize], &x.wings), at: (0, 0) });
            }
            if self.queue.len() >= QUEUE { self.test(); }
        }
        self.eve = eve;
        self.eve.clear();
    }

    /// The tests that wait in the queue.
    fn test(&mut self) {
        let (s, slots, blocks) = (self.s, self.s.lists.slots(), self.s.lists.blocks());
        let mut queue = std::mem::take(&mut self.queue);
        for x in &mut queue {
            let mut i = place(x.row, SLOTS);
            while slots[i].row != x.row {
                // Some states have no way that ends well.
                if slots[i].row == FREE { break; }
                i = (i + 1) & (SLOTS - 1);
            }
            let slot = &slots[i];
            if slot.row == FREE { x.at = (0, 0); continue; }
            let from = slot.at + if x.parity == 0 { 0 } else { slot.blocks[0] };
            x.at = (from, from + slot.blocks[x.parity as usize]);
            if x.at.0 < x.at.1 {
                // The ways start from the state's image.
                x.wings = compose_src(&s.turns[x.turn as usize].wings, &x.wings);
                let b = &blocks[from as usize];
                fetch_at(&b[0]);
                fetch_at(&b[16]);
            }
        }
        for x in &queue {
            let (mut n, end) = (x.at.0 as usize, x.at.1 as usize);
            let w = x.wings.map(|p| p as usize & 31);
            while n + 4 <= end {
                let b = blocks[n..n + 4].as_flattened();
                let row = |p: usize| b[4 * p..4 * p + 4].iter().rev().fold(0u128, |a, &x| a << 32 | x as u128);
                let mut left = u128::MAX;
                for i in 0..12 {
                    left &= row(w[i]) ^ row(w[i + 12]);
                    if left == 0 { break; }
                }
                while left != 0 {
                    self.column(x, n * 32 + left.trailing_zeros() as usize);
                    left &= left - 1;
                }
                n += 4;
            }
            for n in n..end {
                let b = &blocks[n];
                let mut left = u32::MAX;
                for i in 0..12 {
                    left &= b[w[i]] ^ b[w[i + 12]];
                    if left == 0 { break; }
                }
                while left != 0 {
                    self.column(x, n * 32 + left.trailing_zeros() as usize);
                    left &= left - 1;
                }
            }
        }
        queue.clear();
        self.queue = queue;
    }

    /// A set of wing places that has one wing of every dedge: the ways that bring it there.
    fn column(&mut self, x: &Pending, j: usize) {
        let (firsts, paths) = (self.s.lists.firsts(), self.s.lists.paths());
        for &code in &paths[firsts[j] as usize..firsts[j + 1] as usize] {
            self.step();
            if self.stopped { return; }
            self.hit(x, code);
        }
    }

    /// A sequence that stages the centres and separates the wings: the rest of what phase 3 needs.
    fn hit(&mut self, x: &Pending, code: u32) {
        let mut moves = x.path;
        let depth = x.depth as usize;
        let mut turn = &self.s.turns[x.turn as usize];
        for k in 0..NEAR {
            let m = turn.back[(code >> (5 * k) & 31) as usize];
            moves[depth + k] = m;
            turn = &self.s.turns[turn.after[m as usize] as usize];
        }
        // Turns on one axis in their usual order, which the image may not have had.
        for k in depth + 1..depth + NEAR {
            let mut j = k;
            while j > depth && moves[j] / 3 % 3 == moves[j - 1] / 3 % 3 && moves[j] < moves[j - 1] { moves.swap(j, j - 1); j -= 1; }
        }
        let frame = turn.frame[(code >> (5 * NEAR)) as usize] as usize;
        if depth > 0 && skip_move(moves[depth - 1], moves[depth]) { return; }
        self.s.ending(self.t, self.start, &moves[..depth + NEAR], frame).into_iter().for_each(self.each);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::Solver;
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    fn random(seed: &mut u64) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize
    }

    /// The moves with neighbours of one axis in the usual order, in which the names of another frame may not have them.
    fn sorted(moves: &[u8]) -> Vec<u8> {
        let mut v = moves.to_vec();
        for one in v.chunk_by_mut(|a, b| a / 3 % 3 == b / 3 % 3) { one.sort_unstable(); }
        v
    }

    fn all(s: &Stage4, t: &Tabs, start: &Start, depth: usize, early: usize) -> Vec<Ending> {
        let out = Mutex::new(Vec::new());
        s.endings(t, start, depth, early, &|| false, &|e| out.lock().unwrap().push(e));
        out.into_inner().unwrap()
    }

    fn names(list: &[Ending]) -> BTreeSet<(usize, Vec<u8>)> {
        let set: BTreeSet<_> = list.iter().map(|e| (e.variant, sorted(&e.moves[..e.len]))).collect();
        assert_eq!(set.len(), list.len(), "an ending came twice");
        set
    }

    /// Whether phase 3 can go on from this cube.
    fn ready(t: &Tabs, c: &Cube) -> bool {
        let pairs = axis_masks(c);
        let home = axis_masks(&Cube::solved());
        pairs == home && edges_pairable(c) && perm_parity(&c.ep) == 0 && t.ct3[t.ct3_index(ct3_mask(c), ct3_parity(c))] != UNREACHED
    }

    #[test]
    #[ignore = "needs the tables of the 4x4x4 and the 400 MB of the long search"]
    fn endings_are_all_there_is() {
        let solver = Solver::new();
        let t = &solver.tabs;
        let frames = solver.variant_cubes(&Cube::solved());
        let s = Stage4::load(t, &[0, 6, 12].map(|i| frames[i].1));
        let mut seed = 3;
        // A few moves from ready: every sequence of each variant is tried.
        for n in 0..12 {
            let mut c = Cube::solved();
            for _ in 0..30 { c.apply(P3_MOVES[random(&mut seed) % P3_MOVES.len()]); }
            for _ in 0..n % 4 { c.apply(P1_MOVES[random(&mut seed) % 27]); }
            let variants = solver.variant_cubes(&c);
            let start = s.start(t, &variants);
            for depth in 0..4 {
                let mut want = BTreeSet::new();
                let mut front: Vec<(usize, Vec<u8>, Cube)> = variants.iter().enumerate().map(|(i, v)| (i, Vec::new(), v.0)).collect();
                for _ in 0..depth {
                    front = front.iter().flat_map(|(i, path, c)| P1_MOVES.iter().filter(|&&m| path.last().is_none_or(|&l| !skip_move(l, m))).map(|&m| {
                        let mut c = *c;
                        c.apply(m);
                        (*i, path.iter().copied().chain([m]).collect(), c)
                    })).collect();
                }
                for (i, path, c) in &front {
                    let end = path.iter().rev().take_while(|&&m| m / 3 % 3 == path[depth - 1] / 3 % 3);
                    if ready(t, c) && end.copied().all(|m| !is_p3_move(m)) { want.insert((*i, path.clone())); }
                }
                assert_eq!(names(&all(&s, t, &start, depth, 0)), want, "{depth} moves from cube {n}");
            }
        }
        // Further away: with the listed ways to the end and without, and what each ending says of its cube.
        let (mut endings, mut cubes) = (0, 0);
        while cubes < 12 {
            let c = Cube::from_moves(&(0..8 + cubes).map(|_| P1_MOVES[random(&mut seed) % 27]).collect::<Vec<u8>>());
            let variants = solver.variant_cubes(&c);
            let start = s.start(t, &variants);
            if start.d < 6 { continue; }
            cubes += 1;
            for depth in NEAR + 1..=start.d as usize + 2 {
                let list = all(&s, t, &start, depth, 0);
                let out = Mutex::new(Vec::new());
                let mut x = Ctx {
                    s: &s, t, start: &start, late: &|| false, each: &|e| out.lock().unwrap().push(e), early: 0, stopped: false,
                    path: [0; 24], wings: [start.wings; 25], known: 0, eve: Vec::new(), queue: Vec::new(), steps: 0,
                };
                x.every(start.a, start.b, depth, 27, 0);
                assert_eq!(names(&list), names(&out.into_inner().unwrap()));
                endings += list.len();
                // How many moves there are to spare, on the way to the listed ones.
                let spare = |e: &Ending| {
                    let names = &cube_tables().relabel[variants[e.variant].1];
                    let (mut a, mut b) = (start.a, start.b);
                    (0..=depth - NEAR).map(|k| {
                        if k > 0 { let m = names[e.moves[k - 1] as usize]; (a, b) = (t.bp.apply(m, a), t.bp.apply(m, b)); }
                        depth - k - s.entry(s.index(t, a, b)).0
                    }).min().unwrap()
                };
                for early in 1..=2 {
                    let some: Vec<Ending> = list.iter().filter(|e| spare(e) >= early).copied().collect();
                    assert_eq!(names(&all(&s, t, &start, depth, early)), names(&some), "{early} early");
                }
                for e in &list {
                    let mut c = variants[e.variant].0;
                    c.apply_seq(&e.moves[..e.len]);
                    assert!(ready(t, &c));
                    assert_eq!((e.sigma, e.mask, e.parity), (sigma_of(&c), ct3_mask(&c), ct3_parity(&c)));
                }
            }
        }
        assert!(endings > 100, "{endings} endings");
    }
}
