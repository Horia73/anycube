//! The last part of solving a large cube: many reduced cubes, each with the
//! moves already spent on it, and the one whose 3x3x3 solution makes the
//! smallest total.
//!
//! For one total after another, from the smallest that the bounds allow, all
//! cubes are asked together whether they have a solution of the moves that
//! are left (`far3.rs`), so the answer is the true minimum over the list.
//! Before a total that takes long the two-phase solver tries the cubes with
//! much room: it is many times quicker where it does find a solution.

use crate::c3::{C3, T3};
use crate::cube::{perm_parity, CORNER_FACELET, EDGE_FACELET};
use crate::far3::{Far3, Hunt, Node};
use crate::search::fetch_at;
use crate::shortest3::shortest;
use crate::two3::{Effort, Two3};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// The smallest total of a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Best {
    /// Moves spent before and the solution together.
    pub total: usize,
    /// Which cube of the list.
    pub index: usize,
    /// Its solution in outer moves (0..18).
    pub moves: Vec<u8>,
    /// Whether no cube of the list allows a smaller total; false when the time ran out.
    pub least: bool,
}

/// Microseconds of one core for the question whether a cube has a solution
/// of so many moves, from 10 on (measured on an M1 Pro, eight threads).
const QUESTION: [f64; 8] = [0.05, 0.3, 1.8, 14.0, 170.0, 2_300.0, 31_000.0, 410_000.0];
/// The same for each solution that there is, whatever the moves.
const ANSWER: f64 = 1_050_000.0;

/// Tries of the two-phase solver in the order of what they cost for each
/// solution they find: cubes with at least so much room (`true`) or just so
/// much, the longest first phase, and microseconds a cube.
const TRIES: [(usize, bool, usize, f64); 11] = [
    (18, true, 10, 200.0),
    (17, false, 10, 200.0),
    (18, true, 11, 1_200.0),
    (16, false, 10, 200.0),
    (17, false, 11, 1_200.0),
    (18, true, 12, 11_000.0),
    (17, false, 12, 10_000.0),
    (15, false, 10, 200.0),
    (18, true, 13, 140_000.0),
    (16, false, 12, 10_000.0),
    (17, false, 13, 130_000.0),
];

/// What `best` needs: the sets of near cosets, and the two-phase solver if there is one.
#[derive(Clone, Copy)]
pub struct Finish3<'a> {
    pub t3: &'a T3,
    pub far: &'a Far3,
    pub two: Option<&'a Two3>,
}

impl Finish3<'_> {
    /// The smallest sum of moves spent and moves to solve over `list`, on up
    /// to `threads` threads of the current pool. Cubes that face turns cannot
    /// solve (the parities of a reduced 4x4x4) are left out; none if there is
    /// no other. Past `deadline`, or when `stop` is set, the best found so far.
    pub fn best(&self, list: &[(C3, u8)], threads: usize, deadline: Option<Instant>, stop: &AtomicBool) -> Option<Best> {
        self.below(list, 0..usize::MAX, usize::MAX, threads, &|_| stop.load(Relaxed) || deadline.is_some_and(|d| Instant::now() >= d))
    }

    /// The shortest solution of one cube, and whether it is proven that there
    /// is none shorter. Past `deadline` the best found so far, which is never
    /// longer than what the two-phase solver finds in a few milliseconds.
    /// None for a cube that face turns cannot solve, or if there is no such
    /// solver and no time.
    pub fn optimal(&self, cube: &C3, deadline: Option<Instant>) -> Option<(Vec<u8>, bool)> {
        if !solvable(cube) { return None; }
        shortest(self.t3, self.far, self.two, cube, rayon::current_num_threads(), &|| deadline.is_some_and(|d| Instant::now() >= d))
    }

    /// The same for a caller who knows when it is `over` and has a solution
    /// of `known` moves already: none if no smaller total is found. Only the
    /// totals of `ask` are asked for; there may be a solution that is longer.
    /// `over` is told how many moves the best solution has more than the
    /// total that is being asked for.
    pub(crate) fn below(&self, list: &[(C3, u8)], ask: Range<usize>, known: usize, threads: usize, over: &(dyn Fn(usize) -> bool + Sync)) -> Option<Best> {
        let (trace, begun) = (std::env::var_os("CUBE3_TRACE").is_some(), Instant::now());
        let job = Job::new(self, list, threads.max(1), over);
        if trace { eprintln!("  {} of {} cubes are of use, {:.4} s", job.groups.iter().map(|g| g.1.len()).sum::<usize>(), list.len(), begun.elapsed().as_secs_f64()); }
        let mut best = if known == usize::MAX { job.first() } else { None };
        let mut tried = [0u16; 2];
        // With a solution at hand the tries are to take less than the first answer to the question does.
        let most = if known == usize::MAX { f64::INFINITY } else { ANSWER };
        let above = |b: &Option<Best>, total: usize| total < known && b.as_ref().is_none_or(|b| b.total > total);
        for total in job.least()?.max(ask.start)..known.min(ask.end) {
            job.gap.store(best.as_ref().map_or(known, |b| b.total).saturating_sub(total), Relaxed);
            let room = job.room(total);
            let time: f64 = room.iter().map(|(r, ids)| QUESTION[r.saturating_sub(10).min(7)] * ids.len() as f64).sum::<f64>().min(most);
            // One move more is tried first, in case the time ends here; what it finds is of use later if not.
            if above(&best, total + 1) { best = job.tries(total + 1, time * 0.1, &mut tried[1]).or(best); }
            if above(&best, total) { best = job.tries(total, time * 0.3, &mut tried[0]).or(best); }
            if above(&best, total) { best = job.ask(total, &room).or(best); }
            if trace {
                let rooms: Vec<(usize, usize)> = room.iter().map(|r| (r.0, r.1.len())).collect();
                eprintln!("  total {total}: best {:?} after {:.4} s, moves left and cubes {rooms:?}", best.as_ref().map(|b| b.total), begun.elapsed().as_secs_f64());
            }
            if !above(&best, total) { return best.map(|b| Best { least: true, ..b }); }
            if job.over() { break; }
            tried = [tried[1], 0];
        }
        best
    }
}

enum Work<'a> {
    Cubes(usize, &'a [u32]),
    Nodes(usize, &'a [Node]),
}

/// One call of `best`.
struct Job<'a> {
    with: &'a Finish3<'a>,
    list: &'a [(C3, u8)],
    threads: usize,
    over: &'a (dyn Fn(usize) -> bool + Sync),
    /// What the best solution has more than the total that is asked for.
    gap: AtomicUsize,
    /// What the sets say of each cube and of its inverse, four bits each.
    lows: Vec<u8>,
    /// By cost, places in the list of the cubes that are of use.
    groups: Vec<(usize, Vec<u32>)>,
}

impl<'a> Job<'a> {
    fn new(with: &'a Finish3<'a>, list: &'a [(C3, u8)], threads: usize, over: &'a (dyn Fn(usize) -> bool + Sync)) -> Job<'a> {
        let mut job = Job { with, list, threads, over, gap: AtomicUsize::new(usize::MAX), lows: Vec::new(), groups: Vec::new() };
        let parts = list.par_chunks(256);
        let each = job.share(parts.len());
        job.lows = parts.with_min_len(each).flat_map_iter(|part| job.bounds(part)).collect();
        for i in job.needless() { job.lows[i as usize] = NEVER; }
        let mut by_cost: Vec<Vec<u32>> = vec![Vec::new(); 256];
        for (i, &low) in job.lows.iter().enumerate() {
            if low != NEVER { by_cost[list[i].1 as usize].push(i as u32); }
        }
        job.groups = by_cost.into_iter().enumerate().filter(|g| !g.1.is_empty()).collect();
        job
    }

    fn over(&self) -> bool {
        (self.over)(self.gap.load(Relaxed))
    }

    /// The least that a thread should take of `n` things, so that no more than `threads` have some.
    fn share(&self, n: usize) -> usize {
        n.div_ceil(self.threads).max(1)
    }

    /// The first answer that one of the threads gets for a number below `n`.
    fn any<T: Send>(&self, n: usize, ask: impl Fn(usize) -> Option<T> + Sync) -> Option<T> {
        let (next, out) = (AtomicUsize::new(0), Mutex::new(None));
        (0..self.threads).into_par_iter().with_max_len(1).for_each(|_| loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= n || self.over() { return; }
            if let Some(x) = ask(i) {
                next.store(n, Relaxed);
                out.lock().unwrap().get_or_insert(x);
            }
        });
        out.into_inner().unwrap()
    }

    /// The bounds of some cubes as `lows` has them.
    fn bounds(&self, part: &[(C3, u8)]) -> Vec<u8> {
        let far = self.with.far;
        let at: Vec<Option<[u64; 2]>> = part.iter().map(|(c, _)| solvable(c).then(|| far.entries(&far.both(c)))).collect();
        at.into_iter().map(|at| at.map_or(NEVER, |at| { let l = at.map(|i| far.low_at(i)); l[0] | l[1] << 4 })).collect()
    }

    fn low(&self, i: u32) -> [u8; 2] {
        let x = self.lows[i as usize];
        [x & 15, x >> 4]
    }

    /// No total is smaller, say the sets.
    fn least(&self) -> Option<usize> {
        self.groups.iter().map(|g| g.0 + g.1.iter().map(|&i| self.low(i)).map(|l| l[0].max(l[1])).min().unwrap() as usize).min()
    }

    /// The cubes that may have a solution with this total, by the moves left for it, the most first.
    fn room(&self, total: usize) -> Vec<(usize, Vec<u32>)> {
        self.groups.iter().take_while(|g| g.0 <= total).map(|(cost, ids)| {
            let room = total - cost;
            (room, if room > 10 { ids.clone() } else { ids.iter().copied().filter(|&i| self.low(i).into_iter().max() <= Some(room as u8)).collect() })
        }).collect()
    }

    /// Some solution, quickly: of the cheapest cubes.
    fn first(&self) -> Option<Best> {
        let two = self.with.two?;
        let some: Vec<u32> = self.groups.iter().flat_map(|g| g.1.iter().copied()).take(16).collect();
        some.par_iter().with_min_len(self.share(some.len())).map(|&i| {
            let (cube, cost) = &self.list[i as usize];
            let moves = two.solve(self.with.t3, cube, Effort { depth: 10, variants: 6 });
            Best { total: *cost as usize + moves.len(), index: i as usize, moves, least: false }
        }).min_by_key(|b| (b.total, b.index))
    }

    /// A solution with this total from the two-phase solver, by those of
    /// `TRIES` that take up to `time`; they are marked in `tried` and not
    /// made again. Finding none proves nothing.
    fn tries(&self, total: usize, time: f64, tried: &mut u16) -> Option<Best> {
        let two = self.with.two?;
        for (k, (from, open, depth, each)) in TRIES.into_iter().enumerate() {
            let some: Vec<(usize, u32)> = self.groups.iter().filter(|g| g.0 <= total && (total - g.0 == from || open && total - g.0 > from))
                .flat_map(|g| g.1.iter().map(|&i| (total - g.0, i))).collect();
            if *tried >> k & 1 == 1 || some.is_empty() || some.len() as f64 * each > time { continue; }
            *tried |= 1 << k;
            let found = self.any(some.len(), |j| {
                let (room, i) = some[j];
                let moves = two.solve_within(self.with.t3, &self.list[i as usize].0, Effort { depth, variants: 6 }, room)?;
                Some(Best { total: total - room + moves.len(), index: i as usize, moves, least: false })
            });
            if found.is_some() { return found; }
        }
        None
    }

    /// The exact question: a solution with this total and no smaller one, if there is one.
    fn ask(&self, total: usize, room: &[(usize, Vec<u32>)]) -> Option<Best> {
        // Questions of fifteen moves and more are cut by their first moves.
        const WHOLE: usize = 14;
        let far = self.with.far;
        let (at, found) = (|i: u32| &self.list[i as usize].0, |i: u32, moves| Best { total, index: i as usize, moves, least: true });
        if let Some(&i) = room.iter().filter(|r| r.0 == 0).flat_map(|r| &r.1).find(|&&i| *at(i) == C3::identity()) {
            return Some(found(i, Vec::new()));
        }
        let cut: Vec<(usize, Vec<Node>)> = room.iter().filter(|r| r.0 > WHOLE).map(|(r, ids)| {
            let (r, mut h) = ((*r).min(20), Hunt::new(far));
            for &i in ids { h.add(&far.both(at(i)), self.low(i), r, i); }
            let to = WHOLE.max(r - 3);
            (to, h.split(to))
        }).collect();
        // First those that find the most in the same time, if there is something to find.
        let mut work: Vec<Work> = Vec::new();
        for (r, size) in [(13, 32), (14, 4), (12, 256)] {
            work.extend(room.iter().filter(|x| x.0 == r).flat_map(|x| x.1.chunks(size).map(move |i| Work::Cubes(r, i))));
        }
        work.extend(cut.iter().rev().flat_map(|(r, nodes)| nodes.chunks(4).map(|n| Work::Nodes(*r, n))));
        for (r, size) in (1..12).rev().map(|r| (r, if r == 11 { 1024 } else { 4096 })) {
            work.extend(room.iter().filter(|x| x.0 == r).flat_map(|x| x.1.chunks(size).map(move |i| Work::Cubes(r, i))));
        }
        let (next, done, out) = (AtomicUsize::new(0), AtomicBool::new(false), Mutex::new(None));
        let end = || done.load(Relaxed) || self.over();
        (0..self.threads).into_par_iter().with_max_len(1).for_each(|_| {
            let mut h = Hunt::new(far);
            while !end() {
                let w = work.get(next.fetch_add(1, Relaxed));
                match w {
                    Some(Work::Cubes(r, ids)) => for &i in *ids { h.add(&far.both(at(i)), self.low(i), *r, i); },
                    Some(Work::Nodes(r, nodes)) => h.take(nodes, *r),
                    None => {}
                }
                if let Some(f) = h.work(w.is_none(), &end) {
                    done.store(true, Relaxed);
                    out.lock().unwrap().get_or_insert(found(f.id, f.moves));
                }
                if w.is_none() { break; }
            }
        });
        out.into_inner().unwrap()
    }

    /// The cubes that another one of the list makes needless: the same cube
    /// for less, or one a turn away that costs less. A search that goes on
    /// turning faces after the cube is reduced leaves many of them.
    fn needless(&self) -> Vec<u32> {
        let (list, far) = (self.list, self.with.far);
        let size = (2 * list.len()).next_power_of_two();
        let hash = |k: &[u64; 3]| {
            let h = (k[0].wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k[1].rotate_left(32)).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ k[2];
            let h = h.wrapping_mul(0xA076_1D64_78BD_642F);
            h ^ h >> 29
        };
        // Places in the list by the cube, each with the rest of its hash.
        let each = self.share(size);
        let table: Vec<AtomicU64> = (0..size).into_par_iter().with_min_len(each).map(|_| AtomicU64::new(0)).collect();
        let key = |i: usize| far.key(&list[i].0);
        // Where the cube is, or the free place where it would be, and what is there.
        let find = |k: &[u64; 3], h: u64| {
            let mut at = h as usize & (size - 1);
            loop {
                let x = table[at].load(Relaxed);
                if x == 0 || x >> 32 == h >> 32 && key(x as u32 as usize - 1) == *k { return (at, x); }
                at = (at + 1) & (size - 1);
            }
        };
        let soon = |h: &u64| fetch_at(&table[*h as usize & (size - 1)]);
        // Puts a cube in the table; the one of two equal ones that is not needed.
        let put = |i: usize, k: &[u64; 3], h: u64| loop {
            let (at, x) = find(k, h);
            let other = (x as u32).checked_sub(1);
            if other.is_some_and(|j| (list[j as usize].1, j) < (list[i].1, i as u32)) { return Some(i as u32); }
            if table[at].compare_exchange(x, h >> 32 << 32 | (i as u64 + 1), Relaxed, Relaxed).is_ok() { return other; }
        };
        let parts = list.par_chunks(64).enumerate();
        let each = self.share(parts.len());
        let mut out: Vec<u32> = parts.with_min_len(each).flat_map_iter(|(n, part)| {
            let keys: Vec<([u64; 3], u64)> = part.iter().map(|(c, _)| far.key(c)).map(|k| (k, hash(&k))).collect();
            keys.iter().for_each(|k| soon(&k.1));
            let put = &put;
            keys.into_iter().enumerate().filter_map(move |(j, (k, h))| put(64 * n + j, &k, h))
        }).collect();
        // Nothing costs more than the dearest ones.
        let most = list.iter().map(|x| x.1).max().unwrap_or(0);
        out.par_extend(list.par_iter().with_min_len(self.share(list.len())).filter(|x| x.1 < most).flat_map_iter(|(cube, cost)| {
            let keys = far.near_keys(cube).map(|k| (k, hash(&k)));
            keys.iter().for_each(|k| soon(&k.1));
            let find = &find;
            keys.into_iter().filter_map(move |(k, h)| {
                let here = (find(&k, h).1 as u32).checked_sub(1)?;
                (list[here as usize].1 > *cost).then_some(here)
            })
        }));
        out
    }
}

/// In place of its bounds: a cube that face turns cannot solve.
const NEVER: u8 = 0xFF;

/// Whether face turns can solve it: twist, flip and the parity of both permutations.
pub fn solvable(c: &C3) -> bool {
    c.co.iter().sum::<u8>() % 3 == 0 && c.eo.iter().sum::<u8>() % 2 == 0 && perm_parity(&c.cp) == perm_parity(&c.ep)
}

/// Reads cubes from stickers: a 3x3x3, or a larger cube that is reduced to one.
pub struct Reader {
    n: usize,
    corner: [[usize; 3]; 8],
    edge: [[usize; 2]; 12],
    /// By the colours of its stickers in that order: the piece, and its orientation in bits 4 and 5.
    corners: [u8; 216],
    edges: [u8; 36],
    /// Every other sticker that must show what its neighbour does: itself, the sticker looked at.
    same: Vec<(u16, u16)>,
}

impl Reader {
    pub fn new(n: usize) -> Reader {
        assert!((3..=32).contains(&n));
        // The 4x4x4 row or column 0..4 in the larger cube.
        let mid = (n - 1) / 2;
        let to = |k: usize| [0, mid, mid, n - 1][k];
        let at = |x: u8| { let x = x as usize; x / 16 * n * n + to(x / 4 % 4) * n + to(x % 4) };
        let (mut corners, mut edges) = ([0xFF; 216], [0xFF; 36]);
        for (j, c) in CORNER_FACELET.iter().enumerate() {
            let c = c.map(|x| x as usize / 16);
            for o in 0..3 {
                // Turned by `o`, its first colour shows at the place `o`.
                let s: [usize; 3] = std::array::from_fn(|k| c[(k + 3 - o) % 3]);
                corners[s[0] * 36 + s[1] * 6 + s[2]] = (j | o << 4) as u8;
            }
        }
        for (j, e) in EDGE_FACELET.iter().enumerate() {
            edges[e[0] as usize / 16 * 6 + e[1] as usize / 16] = (j % 12 + j / 12 * 16) as u8;
        }
        let line = |k: usize| if k == 0 || k == n - 1 { k } else { mid };
        let same = (0..6 * n * n).map(|x| (x, x / (n * n) * n * n + line(x / n % n) * n + line(x % n))).filter(|(a, b)| a != b).map(|(a, b)| (a as u16, b as u16)).collect();
        Reader { n, corner: CORNER_FACELET.map(|c| c.map(at)), edge: std::array::from_fn(|i| EDGE_FACELET[i].map(at)), corners, edges, same }
    }

    /// The 3x3x3 that `stickers` stand for: colours 0 to 5, the faces in the
    /// order U R F D L B, each row by row. None if the cube is not reduced or
    /// these are not the stickers of a cube. A centre's colour names its face.
    pub fn read(&self, stickers: &[u8]) -> Option<C3> {
        let n = self.n;
        if stickers.len() != 6 * n * n || self.same.iter().any(|&(a, b)| stickers[a as usize] != stickers[b as usize]) {
            return None;
        }
        let mut face = [6u8; 8];
        for f in 0..6 { *face.get_mut(stickers[f * n * n + (n - 1) / 2 * (n + 1)] as usize)? = f as u8; }
        if face[..6].contains(&6) { return None; }
        let of = |x: usize| face[(stickers[x] & 7) as usize] as usize;
        let mut c = C3::identity();
        let (mut cs, mut es) = (0u32, 0u32);
        for i in 0..8 {
            let s = self.corner[i].map(of);
            let p = *self.corners.get(s[0] * 36 + s[1] * 6 + s[2])?;
            if p == 0xFF { return None; }
            (c.cp[i], c.co[i]) = (p & 15, p >> 4);
            cs |= 1 << c.cp[i];
        }
        for i in 0..12 {
            let s = self.edge[i].map(of);
            let p = *self.edges.get(s[0] * 6 + s[1])?;
            if p == 0xFF { return None; }
            (c.ep[i], c.eo[i]) = (p & 15, p >> 4);
            es |= 1 << c.ep[i];
        }
        (cs == 0xFF && es == 0xFFF).then_some(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::Cube;
    use crate::far3::tests::Near;

    /// A 3x3x3 after some outer moves, and its stickers 0 to 5.
    fn moved(seq: &[u8]) -> (C3, Vec<u8>) {
        let c = Cube::from_moves(seq);
        let big = c.to_facelets().into_bytes();
        let at = |x: usize| [0, 1, 3][x];
        let stickers = (0..54).map(|i| {
            let c = big[i / 9 * 16 + at(i / 3 % 3) * 4 + at(i % 3)];
            b"URFDLB".iter().position(|&x| x == c).unwrap() as u8
        }).collect();
        (C3::from_cube(&c).unwrap(), stickers)
    }

    fn random(seed: &mut u64, n: usize) -> Vec<u8> {
        (0..n).map(|_| { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((*seed >> 33) % 18) as u8 }).collect()
    }

    #[test]
    fn stickers_give_the_cube() {
        let (three, four, five) = (Reader::new(3), Reader::new(4), Reader::new(5));
        let mut seed = 5;
        for _ in 0..200 {
            let (c, s) = moved(&random(&mut seed, 30));
            assert!(solvable(&c));
            assert_eq!(three.read(&s), Some(c));
            // The same cube with its edges and centres drawn out to four and five rows.
            let wide = |n: usize| -> Vec<u8> {
                let at = |k: usize| if k == 0 { 0 } else if k == n - 1 { 2 } else { 1 };
                (0..6 * n * n).map(|i| s[i / (n * n) * 9 + at(i / n % n) * 3 + at(i % n)]).collect()
            };
            assert_eq!(four.read(&wide(4)), Some(c));
            let mut big = wide(5);
            assert_eq!(five.read(&big), Some(c));
            // An edge that is not one colour, a centre that is not, and two stickers swapped.
            big[1] = (big[1] + 1) % 6;
            assert_eq!(five.read(&big), None);
            let mut bad = s.clone();
            bad.swap(0, 2);
            assert!(bad == s || three.read(&bad).is_none_or(|x| x != c));
        }
        // Another colour on every face is the same cube.
        let (c, s) = moved(&random(&mut seed, 30));
        let names = [1u8, 3, 2, 4, 0, 5];
        assert_eq!(three.read(&s.iter().map(|&x| names[x as usize]).collect::<Vec<u8>>()), Some(c));
    }

    #[test]
    fn parities_are_left_out() {
        let mut flipped = C3::identity();
        flipped.eo[3] = 1;
        let mut swapped = C3::identity();
        swapped.ep.swap(0, 5);
        let mut twisted = C3::identity();
        twisted.co[2] = 1;
        assert!(solvable(&C3::identity()) && !solvable(&flipped) && !solvable(&swapped) && !solvable(&twisted));
        swapped.cp.swap(1, 2);
        assert!(solvable(&swapped));
    }

    #[test]
    #[ignore = "makes the sets, ten seconds of all cores and 400 MB"]
    fn the_total_is_the_smallest() {
        let t3 = T3::new();
        let (far, near) = (Far3::load(&t3, 300), Near::new());
        let (mut seed, stop) = (9, AtomicBool::new(false));
        for two in [None, Some(Two3::load(&t3))] {
            let finish = Finish3 { t3: &t3, far: &far, two: two.as_ref() };
            assert_eq!(finish.best(&[], 4, None, &stop), None);
            // One cube by itself, with time enough, without any, and one that cannot be solved.
            for len in 1..12 {
                let c = moved(&random(&mut seed, len.min(10)));
                let want = near.distance(&c.0).unwrap();
                let c = c.0;
                let home = |moves: &[u8]| moves.iter().fold(c, |c, &m| c.mul(t3.turn(m as usize))) == C3::identity();
                let (moves, proven) = finish.optimal(&c, None).unwrap();
                assert!(home(&moves) && proven && moves.len() == want && want <= len);
                if want == 0 { continue; }
                let late = finish.optimal(&c, Some(Instant::now()));
                assert_eq!(late.is_some(), two.is_some());
                // Without time it is proven only if the sets say so at once.
                assert!(late.is_none_or(|(moves, proven)| home(&moves) && moves.len() >= want && (moves.len() == want || !proven)));
            }
            for n in [1usize, 3, 40, 2000] {
                // Cubes a few moves from solved, whose distances a plain search gives.
                let mut list: Vec<(C3, u8)> = (0..n).map(|k| {
                    let len = 5 + k % 5;
                    (moved(&random(&mut seed, len)).0, (20 - len + k % 3) as u8)
                }).collect();
                // Some of them again, and some a turn further on.
                for k in 0..n / 3 {
                    let (c, cost) = list[3 * k];
                    list.push((c, cost + (k % 2) as u8));
                    list.insert(k, (c.mul(t3.turn(k % 18)), cost + 1 + (k % 2) as u8));
                }
                let want = list.iter().map(|(c, cost)| *cost as usize + near.distance(c).unwrap()).min().unwrap();
                let mut odd = C3::identity();
                odd.eo[0] = 1;
                list.insert(n / 2, (odd, 1));
                let r = finish.best(&list, 4, None, &stop).unwrap();
                assert!(r.least);
                assert_eq!((r.total, list[r.index].1 as usize + r.moves.len()), (want, want));
                let home = |r: &Best| r.moves.iter().fold(list[r.index].0, |c, &m| c.mul(t3.turn(m as usize))) == C3::identity();
                assert!(home(&r));
                // Asked for some totals only, and with a solution known.
                let ask = |totals, known| finish.below(&list, totals, known, 4, &|_| false);
                assert_eq!(ask(0..99, want), None);
                assert!(ask(0..99, want + 1).is_some_and(|r| r.total == want && r.least) && ask(want..99, 99).is_some_and(|r| r.total == want));
                assert!(ask(0..want, 99).is_none_or(|r| r.total >= want && home(&r)));
                // Told to stop it has what the two-phase solver found, if there is one, or a cube that is solved already.
                let r = finish.best(&list, 4, None, &AtomicBool::new(true));
                assert!(r.is_some() || two.is_none());
                assert!(r.is_none_or(|r| r.total >= want && r.total == list[r.index].1 as usize + r.moves.len() && home(&r)));
            }
        }
    }
}
