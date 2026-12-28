//! 3x3x3 two-phase search on all cores, by the length of the first phase.
//!
//! The search of `c3.rs` stops after a number of second phases, on one core.
//! This one takes every way into the domino subgroup of a given length,
//! for the three axes and for the cube and its inverse, shortest first, and
//! asks of each whether the rest can be done in fewer moves than the best
//! solution so far leaves. Three things make a way cheap:
//!
//! - the first phase follows the exact distance to the subgroup, so it
//!   never walks into a dead end, and once a position is as far from the
//!   subgroup as there are moves left, its shortest ways are read from a
//!   list instead of being searched for (`first3.rs`);
//! - those lists are read for 64 positions at a time, so that the waits for
//!   memory overlap instead of following one another;
//! - the corners' permutation is carried along, and its own distance turns
//!   most ways away before the cube is put together.
//!
//! The answer does not depend on how the work falls on the cores: of the
//! solutions of the shortest length the one of the earliest piece of work
//! is returned.

use crate::c3::{perm_rank, C3, G1_MOVES, N_PERM, N_SPERM, T3};
use crate::cube::{inv_seq, skip_move, tables as cube_tables};
use crate::first3::{First3, NEAR};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// How far the first phase goes: every way of fewer than `depth` moves in
/// all six variants, and those of exactly `depth` moves in the first
/// `variants` of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Effort {
    pub depth: usize,
    pub variants: usize,
}

impl Effort {
    /// A few milliseconds.
    pub const FAST: Effort = Effort { depth: 12, variants: 6 };
    /// Full fixed-depth control for the normal search.
    pub const NORMAL: Effort = Effort { depth: 14, variants: 6 };
    /// A few seconds: what `--mode full` asks for before it looks for the optimal solution.
    pub const DEEP: Effort = Effort { depth: 15, variants: 6 };
}

/// What `Two3::candidates` collects: every solution it meets of at most
/// `slack` moves more than the shortest so far, with first phases of up to
/// `depth` moves, until it has `max` of them or `deadline` passes. Each
/// first phase gives up to `phase2` second phases of its shortest length.
///
/// `seed`: the length of a solution the caller already has (the plain
/// search's). The slack then counts from it from the start, so nothing
/// longer than `seed + slack` is ever kept, and the deadline may end the
/// search with nothing. Without a seed a deadline never ends the search
/// with nothing: it goes on until it has one solution, however late that
/// is (cold tables, a slow machine).
#[derive(Clone, Copy, Debug)]
pub struct Candidates {
    pub depth: usize,
    pub slack: usize,
    pub max: usize,
    pub deadline: Option<Instant>,
    pub phase2: usize,
    pub seed: Option<usize>,
}

/// Solutions met by a search that keeps more than the best.
struct Collector {
    slack: usize,
    max: usize,
    phase2: usize,
    deadline: Option<Instant>,
    /// The caller has a solution already: the search may end with none.
    seeded: bool,
    found: Mutex<Vec<(usize, Vec<u8>)>>,
    count: AtomicUsize,
    stop: AtomicBool,
}

impl Collector {
    #[inline(always)]
    fn stopped(&self) -> bool {
        self.stop.load(Relaxed)
    }

    /// Looks at the clock: past the deadline the search stops, once there is a solution.
    fn check(&self) {
        if (self.seeded || self.count.load(Relaxed) > 0) && self.deadline.is_some_and(|d| Instant::now() >= d) {
            self.stop.store(true, Relaxed);
        }
    }

    fn push(&self, variant: usize, sol: &[u8]) {
        self.found.lock().unwrap().push((variant, sol.to_vec()));
        if self.count.fetch_add(1, Relaxed) + 1 >= self.max {
            self.stop.store(true, Relaxed);
        }
        // The first solution after the deadline ends the search at once.
        self.check();
    }
}

/// The time of a search for the best solution alone (`Two3::solve_until`).
struct Halt {
    until: Instant,
    stop: AtomicBool,
}

impl Halt {
    /// Whether the time is over (asked only once there is a solution).
    fn check(&self) -> bool {
        if !self.stop.load(Relaxed) && Instant::now() >= self.until {
            self.stop.store(true, Relaxed);
        }
        self.stop.load(Relaxed)
    }
}

pub struct Two3 {
    pub(crate) first: First3,
    /// Corner permutation under each of the 18 moves.
    cp_mv: Vec<[u16; 18]>,
    /// Moves of the second phase that the corners alone need.
    cdist: Vec<u8>,
    edge_moves: [[u8; 16]; 18],
}

const NO_MOVE: u8 = 255;

/// Moves that may follow each move in a canonical sequence; the last entry is for no move before.
fn followers() -> [u32; 19] {
    let mut out = [(1 << 18) - 1; 19];
    for last in 0..18u8 {
        out[last as usize] = (0..18u8).filter(|&m| !skip_move(last, m)).fold(0, |a, m| a | 1 << m);
    }
    out
}

#[inline(always)]
fn axis(m: u8) -> u8 {
    m / 3 % 3
}

/// A position of the first phase: twist, flip, slice, the corners'
/// permutation, its distance to the subgroup, the move that led to it and,
/// within `NEAR` of the subgroup, the moves that lead nearer and those that
/// keep the distance.
#[derive(Clone, Copy, Default)]
struct Node {
    tw: u16,
    fl: u16,
    sl: u16,
    cp: u16,
    d: u8,
    mv: u8,
    /// One move further out than `NEAR`: where the table has the position.
    sym: u8,
    key: u32,
    down: u32,
    flat: u32,
}

/// A position that is as far from the subgroup as there are moves left, and
/// near enough for its shortest ways to be listed: where the list has it,
/// and the moves that led to it.
#[derive(Clone, Copy)]
struct Arrival {
    key: u32,
    cp: u16,
    sym: u8,
    d: u8,
    depth: u8,
    path: [u8; 23],
}

/// Arrivals are looked up a lot at a time: see `Job::flush`.
const LOT: usize = 64;
/// First phases from this length on are searched on all cores.
const PARALLEL_FROM: usize = 11;

#[derive(Clone, Copy)]
struct Start {
    variant: usize,
    moves: [u8; 2],
    len: usize,
    node: Node,
}

/// Select the next reductions against the best *global* total, even if
/// the reduction that set it has too little room to be selected again.
fn finish_order(cubes: &[(usize, C3)], found: &[Vec<u8>], count: usize, room: usize) -> (Vec<usize>, usize) {
    let total = |k: usize| cubes[k].0 + found[k].len();
    let mut order: Vec<_> = (0..cubes.len()).collect();
    let best = order.iter().map(|&k| total(k)).min().unwrap_or(0);
    if room > 0 && count != usize::MAX {
        // Heuristic: an extra level rarely improves an already short
        // finish. Try the reductions with the most room first.
        order.retain(|&k| best.saturating_sub(cubes[k].0) >= room);
        order.sort_by_key(|&k| (cubes[k].0, total(k), k));
    } else {
        order.sort_by_key(|&k| (total(k), k));
    }
    order.truncate(count);
    (order, best)
}

fn orientations(t: &T3, cube: &C3, both: bool) -> Vec<(C3, usize, bool, u8)> {
    let mut variants = Vec::with_capacity(6);
    for (r, rinv, rot) in &t.frames {
        let conj = rinv.mul(cube).mul(rot);
        variants.push((conj, *r, false, NO_MOVE));
        if both {
            variants.push((conj.inverse(), *r, true, NO_MOVE));
        }
    }
    variants
}

impl Two3 {
    /// Loads the table of the first phase, building it if it is missing, and the two small
    /// tables of the corners.
    pub fn load(t: &T3) -> Two3 {
        let first = First3::load(t);
        let mut cp_mv = vec![[0u16; 18]; N_PERM];
        cp_mv.par_iter_mut().enumerate().for_each(|(p, row)| {
            let mut c = C3::identity();
            crate::c3::perm_unrank(p, &mut c.cp);
            for m in 0..18 {
                row[m] = perm_rank(&c.mul(&t.moves[m]).cp) as u16;
            }
        });
        let mut cdist = vec![u8::MAX; N_PERM];
        cdist[0] = 0;
        let mut frontier = vec![0usize];
        let mut depth = 0;
        while !frontier.is_empty() {
            depth += 1;
            let mut next = Vec::new();
            for &p in &frontier {
                for k in 0..10 {
                    let q = t.cperm_mv[p][k] as usize;
                    if cdist[q] == u8::MAX {
                        cdist[q] = depth;
                        next.push(q);
                    }
                }
            }
            frontier = next;
        }
        let edge_moves = t.moves.map(|m| {
            let mut row = [0; 16];
            row[..12].copy_from_slice(&m.ep);
            row
        });
        Two3 { first, cp_mv, cdist, edge_moves }
    }

    /// Reads the table of the first phase through, so that no search waits for the disk.
    pub fn warm(&self) {
        self.first.warm();
    }

    /// A short solution in outer moves (0..18); see `Effort` for how hard it looks.
    pub fn solve(&self, t: &T3, cube: &C3, effort: Effort) -> Vec<u8> {
        self.solve_counted(t, cube, effort).0
    }

    /// A solution of at most `max_len` moves, if this effort finds one. Unlike `solve`, which
    /// goes on past its effort until it has a solution, this stops there; and a first phase
    /// that leaves too few moves for the second is not followed, so a low limit is quick.
    pub fn solve_within(&self, t: &T3, cube: &C3, effort: Effort, max_len: usize) -> Option<Vec<u8>> {
        self.search(t, cube, effort, Some(max_len), 0, None, None).0
    }

    /// Native 3x3 normal mode. Give a short answer a smaller budget and
    /// try different last moves before paying for another full level.
    /// This heuristic may miss a shorter word that a fixed-depth solve
    /// found, particularly a 17-move inverse solution at depth 14.
    /// Returns the solution and the number of subgroup arrivals examined.
    pub fn balanced(&self, t: &T3, cube: &C3) -> (Vec<u8>, u64) {
        let (mut best, mut ways) = self.solve_counted(t, cube, Effort { depth: 13, variants: 6 });
        if best.len() >= 18 {
            let (word, count) = self.premove(t, cube, 12, 0, best.len() - 1);
            ways += count;
            if let Some(word) = word { best = word; }
        }
        if best.len() >= 18 {
            // Once we have 18 moves, distribute the remaining work over
            // all three axes in one direction. Keep both directions on
            // harder positions.
            let variants = orientations(t, cube, best.len() > 18);
            let (word, count) = self.search_variants(t, &variants, Effort::NORMAL, Some(best.len() - 1), 14, None, None);
            ways += count;
            if let Some(word) = word { best = word; }
        }
        if best.len() >= 19 {
            let (word, count) = self.premove(t, cube, 13, 13, best.len() - 1);
            ways += count;
            if let Some(word) = word { best = word; }
        }
        (best, ways)
    }

    /// Try a quarter turn outside the domino subgroup at the other
    /// end of the solution. If (m * cube) * word = I, then
    /// cube * word * m = I. Try the inverse as well so either end can
    /// take the extra turn. The bound includes that turn.
    fn premove(&self, t: &T3, cube: &C3, depth: usize, first: usize, max_len: usize) -> (Option<Vec<u8>>, u64) {
        let Some(room) = max_len.checked_sub(1) else { return (None, 0) };
        let mut variants = Vec::with_capacity(48);
        for (r, rinv, rot) in &t.frames {
            let conj = rinv.mul(cube).mul(rot);
            for (c, inverse) in [(conj, false), (conj.inverse(), true)] {
                for m in [3u8, 5, 6, 8, 12, 14, 15, 17] {
                    variants.push((t.moves[m as usize].mul(&c), *r, inverse, m));
                }
            }
        }
        let effort = Effort { depth, variants: variants.len() };
        self.search_variants(t, &variants, effort, Some(room), first, None, None)
    }

    /// Like `solve_within`, but stop at the deadline even if no solution
    /// fits. The caller already has a longer solution in hand.
    pub fn solve_within_until(
        &self, t: &T3, cube: &C3, effort: Effort, max_len: usize, until: Instant,
    ) -> Option<Vec<u8>> {
        let halt = Halt { until, stop: AtomicBool::new(false) };
        self.search(t, cube, effort, Some(max_len), 0, None, Some(&halt)).0
    }

    /// Many short solutions instead of one: for a robot, whose time for a
    /// solution is not its length, to choose among. Every way into the
    /// domino subgroup is followed on the three axes, for the cube and its
    /// inverse, shortest first, and each gives its shortest second phase if
    /// the whole is within `slack` moves of the best so far (see
    /// `Candidates`). The shortest solution found is among them. Which ones
    /// come back depends on the cores when a deadline or `max` stops the
    /// search; without either, on nothing.
    pub fn candidates(&self, t: &T3, cube: &C3, opts: Candidates) -> Vec<Vec<u8>> {
        if *cube == C3::identity() {
            return vec![Vec::new()];
        }
        let c = Collector {
            slack: opts.slack,
            max: opts.max.max(1),
            phase2: opts.phase2.max(1),
            deadline: opts.deadline,
            seeded: opts.seed.is_some(),
            found: Mutex::new(Vec::new()),
            count: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
        };
        // A seed stands as the best solution so far (a limit one below it starts the search so):
        // the slack counts from its length.
        self.search(t, cube, Effort { depth: opts.depth, variants: 6 }, opts.seed.map(|len| len.saturating_sub(1)), 0, Some(&c), None);
        let ct = cube_tables();
        let mut variants = Vec::new();
        for (r, _, _) in &t.frames {
            variants.push((*r, false));
            variants.push((*r, true));
        }
        let mut found = c.found.into_inner().unwrap();
        found.sort_by_key(|(_, s)| s.len());
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for (v, mut sol) in found {
            let (r, inverse) = variants[v];
            if inverse {
                sol = inv_seq(&sol);
            }
            for m in sol.iter_mut() {
                *m = ct.relabel[r][*m as usize];
            }
            if seen.insert(sol.clone()) {
                out.push(sol);
            }
        }
        out
    }

    /// Smallest exact distance to a domino subgroup over the three axes, or `None` if it is
    /// above `cap` on every axis.
    pub fn domino_distance(&self, t: &T3, cube: &C3, cap: u8) -> Option<u8> {
        let mut best = None;
        for (_, rinv, rot) in &t.frames {
            let (tw, fl, sl) = t.coords(&rinv.mul(cube).mul(rot));
            // The small tables give a lower bound without touching the big one.
            if t.h1(tw, fl, sl) > cap {
                continue;
            }
            let d = self.first.exact(t, tw, fl, sl);
            if d <= cap && best.is_none_or(|b| d < b) {
                best = Some(d);
            }
        }
        best
    }

    /// The 3x3x3 of many reduced cubes at once, for a solver of a larger cube that wants the
    /// shortest total of the moves already spent on a cube and the 3x3x3 after them.
    ///
    /// Every cube, given with the moves spent on it, is solved with a first phase of up to
    /// `first` moves. Then, for each step `(depth, count)`, the `count` cubes with the shortest
    /// totals so far are searched to `depth`, each only for a solution that does not make
    /// the best total longer. Past `deadline` every cube takes the first solution there is and
    /// the steps are left out. Returns a solution for every cube, in the order given: the
    /// same ones on every run (without a deadline).
    pub fn finish(
        &self,
        t: &T3,
        cubes: &[(usize, C3)],
        first: usize,
        steps: &[(usize, usize)],
        deadline: Option<std::time::Instant>,
    ) -> Vec<Vec<u8>> {
        self.finish_with_room(t, cubes, first, steps, deadline, 0)
    }

    /// As `finish`, with optional selection by remaining room at depth 13.
    pub(crate) fn finish_with_room(
        &self,
        t: &T3,
        cubes: &[(usize, C3)],
        first: usize,
        steps: &[(usize, usize)],
        deadline: Option<std::time::Instant>,
        deep_room: usize,
    ) -> Vec<Vec<u8>> {
        let late = || deadline.is_some_and(|d| std::time::Instant::now() > d);
        let quick = |c: &C3| self.solve(t, c, Effort { depth: if late() { 0 } else { first }, variants: 6 });
        let mut found: Vec<Vec<u8>> = if deadline.is_some() {
            cubes.par_iter().map(|(_, c)| quick(c)).collect()
        } else {
            // Larger cubes often reach the same 3x3x3 along several
            // reductions. The quick search depends only on that cube.
            let mut slots = std::collections::HashMap::new();
            let mut unique = Vec::new();
            let indices: Vec<_> = cubes.iter().map(|(_, c)| *slots.entry(*c).or_insert_with(|| {
                unique.push(*c);
                unique.len() - 1
            })).collect();
            let solutions: Vec<_> = unique.par_iter().map(quick).collect();
            indices.into_iter().map(|i| solutions[i].clone()).collect()
        };
        let mut searched = vec![first; cubes.len()];
        for &(depth, count) in steps {
            if late() {
                break;
            }
            let room = if depth == 13 { deep_room } else { 0 };
            let (order, incumbent) = finish_order(cubes, &found, count, room);
            let best = AtomicUsize::new(incumbent);
            let deeper: Vec<(usize, Vec<u8>)> = order
                .par_iter()
                .filter_map(|&k| {
                    let room = best.load(Relaxed).checked_sub(cubes[k].0)?;
                    // All six variants through the first depth already gave the incumbent.
                    // A tie with that incumbent cannot change this cube or the global best.
                    let limit = room.min(found[k].len().checked_sub(1)?);
                    let start = searched[k].saturating_add(1);
                    if start > depth || start > limit {
                        return None;
                    }
                    let sol = self.search(t, &cubes[k].1, Effort { depth, variants: 6 }, Some(limit), start, None, None).0?;
                    best.fetch_min(cubes[k].0 + sol.len(), Relaxed);
                    Some((k, sol))
                })
                .collect();
            // A cube was searched for a solution within the best total of
            // the moment, which depends on which cubes were through by
            // then: a solution that does not reach the best total of the
            // step was found on some runs and not on others. Only the ones
            // that reach it are found every time, and only they are kept,
            // so that the next step starts from the same cubes on every run.
            // A later bound can only tighten. For these roots, every
            // earlier phase-one length has already had that opportunity.
            for &k in &order {
                searched[k] = searched[k].max(depth);
            }
            let best = best.into_inner();
            for (k, sol) in deeper {
                if cubes[k].0 + sol.len() <= best && sol.len() < found[k].len() {
                    found[k] = sol;
                }
            }
        }
        found
    }

    /// The solution and the number of ways into the subgroup that were looked at.
    pub fn solve_counted(&self, t: &T3, cube: &C3, effort: Effort) -> (Vec<u8>, u64) {
        let (sol, ways) = self.search(t, cube, effort, None, 0, None, None);
        (sol.expect("a 3x3x3 state has a solution"), ways)
    }

    /// `solve` with a time: past `until` the search ends as soon as it has
    /// a solution (it is never left with none) and gives the shortest it
    /// has met. Returns the solution and whether the search ran to its end:
    /// if so the solution is the very one `solve` gives; if not it may be
    /// longer, and which one it is depends on the cores.
    pub fn solve_until(&self, t: &T3, cube: &C3, effort: Effort, until: Instant) -> (Vec<u8>, bool) {
        let halt = Halt { until, stop: AtomicBool::new(false) };
        let (sol, _) = self.search(t, cube, effort, None, 0, None, Some(&halt));
        (sol.expect("a 3x3x3 state has a solution"), !halt.stop.load(Relaxed))
    }

    fn search(
        &self,
        t: &T3,
        cube: &C3,
        effort: Effort,
        max_len: Option<usize>,
        first_depth: usize,
        collect: Option<&Collector>,
        halt: Option<&Halt>,
    ) -> (Option<Vec<u8>>, u64) {
        if *cube == C3::identity() {
            return (Some(Vec::new()), 0);
        }
        let variants = orientations(t, cube, true);
        self.search_variants(t, &variants, effort, max_len, first_depth, collect, halt)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_variants(
        &self,
        t: &T3,
        variants: &[(C3, usize, bool, u8)],
        effort: Effort,
        max_len: Option<usize>,
        first_depth: usize,
        collect: Option<&Collector>,
        halt: Option<&Halt>,
    ) -> (Option<Vec<u8>>, u64) {
        let ct = cube_tables();
        let follow = followers();
        // The roots, and every start two moves in: the pieces of work of the longer lengths.
        let mut roots = Vec::new();
        let mut starts = Vec::new();
        for (v, (c, _, _, _)) in variants.iter().enumerate() {
            let (tw, fl, sl) = t.coords(c);
            let d = self.first.exact(t, tw, fl, sl);
            let node = Node { tw: tw as u16, fl: fl as u16, sl: sl as u16, d, cp: perm_rank(&c.cp) as u16, ..Node::default() };
            roots.push(Start { variant: v, moves: [0; 2], len: 0, node });
            for m1 in 0..18u8 {
                let n1 = self.step(t, &node, m1);
                for m2 in (0..18u8).filter(|&m2| follow[m1 as usize] >> m2 & 1 == 1) {
                    starts.push(Start { variant: v, moves: [m1, m2], len: 2, node: self.step(t, &n1, m2) });
                }
            }
        }
        // With a limit, the search starts as if a solution one move longer were in hand, found by
        // the first piece of work: nothing of that length is taken.
        let best = AtomicU64::new(max_len.map_or(u64::MAX, |len| (len as u64 + 1) << 32));
        let out: Mutex<Option<(u64, usize, Vec<u8>)>> = Mutex::new(None);
        let mut probes = 0;
        for d1 in first_depth..=20usize {
            let found = best.load(Relaxed);
            if let Some(c) = collect {
                // Collecting: on to the effort's depth, while a phase this long can still be within the slack.
                c.check();
                if c.stopped() || found != u64::MAX && ((d1 as u64) > (found >> 32) + c.slack as u64 || d1 > effort.depth) {
                    break;
                }
            } else if found != u64::MAX && (d1 as u64 >= found >> 32 || d1 > effort.depth || halt.is_some_and(Halt::check)) {
                break;
            }
            let nv = if d1 == effort.depth { effort.variants.clamp(1, variants.len()) } else { variants.len() };
            let work: &[Start] = if d1 < 4 { &roots } else { &starts };
            let wanted = |s: &Start| s.variant < nv && s.node.d as usize <= d1 - s.len;
            let run = |scratch: &mut (Vec<Node>, Vec<Arrival>), (i, s): (usize, &Start)| {
                // A piece of work may be too short to look at the clock itself.
                if let Some(c) = collect {
                    c.check();
                    if c.stopped() {
                        return 0;
                    }
                } else if best.load(Relaxed) != u64::MAX && halt.is_some_and(Halt::check) {
                    return 0;
                }
                let mut job = Job {
                    e: self,
                    t,
                    follow: &follow,
                    variant: s.variant,
                    start: variants[s.variant].0,
                    path: [0; 40],
                    sol: [0; 40],
                    stack: &mut scratch.0,
                    arrivals: &mut scratch.1,
                    best: &best,
                    out: &out,
                    rank: (d1 as u64) << 24 | i as u64,
                    probes: 0,
                    collect,
                    halt,
                    clock: 0,
                };
                job.path[..s.len].copy_from_slice(&s.moves[..s.len]);
                let (key, sym) = self.first.key(s.node.tw as usize, s.node.fl as usize, s.node.sl as usize);
                let node = Node { mv: if s.len == 0 { NO_MOVE } else { s.moves[s.len - 1] }, ..s.node };
                job.arrive(node, key, sym, d1 - s.len, s.len);
                while let Some(n) = job.stack.pop() {
                    job.search(&n, d1 - s.len, s.len);
                }
                job.flush();
                job.probes
            };
            // The short lengths are a few hundred ways at most: not worth waking the other cores for.
            let scratch = || (Vec::new(), Vec::new());
            probes += if d1 < PARALLEL_FROM {
                let mut buffers = scratch();
                work.iter().enumerate().filter(|(_, s)| wanted(s)).map(|item| run(&mut buffers, item)).sum::<u64>()
            } else {
                work.par_iter().enumerate().filter(|(_, s)| wanted(s)).map_init(scratch, run).sum::<u64>()
            };
        }
        let Some((_, v, mut sol)) = out.into_inner().unwrap() else { return (None, probes) };
        let (_, r, inverse, premove) = variants[v];
        if premove != NO_MOVE {
            sol.push(premove);
        }
        if inverse {
            sol = inv_seq(&sol);
        }
        for m in sol.iter_mut() {
            *m = ct.relabel[r][*m as usize];
        }
        (Some(sol), probes)
    }

    /// The last phase needs only the edge permutation. The corner
    /// permutation has already followed the search and orientations are solved.
    #[inline]
    fn edges_after(&self, start: &[u8; 12], path: &[u8]) -> [u8; 12] {
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::{vld1q_u8, vqtbl1q_u8, vst1q_u8};
            let mut padded = [0; 16];
            padded[..12].copy_from_slice(start);
            // The state and every move row are 16 bytes, with 12 used lanes.
            unsafe {
                let mut ep = vld1q_u8(padded.as_ptr());
                for &m in path {
                    ep = vqtbl1q_u8(ep, vld1q_u8(self.edge_moves[m as usize].as_ptr()));
                }
                vst1q_u8(padded.as_mut_ptr(), ep);
            }
            padded[..12].try_into().unwrap()
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            path.iter().fold(*start, |ep, &m| std::array::from_fn(|i| ep[self.edge_moves[m as usize][i] as usize]))
        }
    }

    /// The position one move on.
    fn step(&self, t: &T3, n: &Node, m: u8) -> Node {
        let m = m as usize;
        let (tw, fl, sl) = (t.twist_mv[n.tw as usize][m], t.flip_mv[n.fl as usize][m], t.slice_mv[n.sl as usize][m]);
        let v = self.first.get(self.first.key(tw as usize, fl as usize, sl as usize).0);
        Node { tw, fl, sl, cp: self.cp_mv[n.cp as usize][m], d: nearer(n.d, v), ..Node::default() }
    }
}

/// The distance of a neighbour of a position at distance `d`, from its table entry (the distance modulo 3).
#[inline(always)]
fn nearer(d: u8, v: u8) -> u8 {
    d + (v + 3 - (d + 2) % 3) % 3 - 1
}

struct Job<'a> {
    e: &'a Two3,
    t: &'a T3,
    follow: &'a [u32; 19],
    variant: usize,
    start: C3,
    /// The moves that led to the position being searched.
    path: [u8; 40],
    /// A whole solution being tried: a first phase and the second after it.
    sol: [u8; 40],
    /// Positions of the first phase that wait to be searched.
    stack: &'a mut Vec<Node>,
    /// Positions whose listed ways wait to be read.
    arrivals: &'a mut Vec<Arrival>,
    /// Length, then rank, of the best solution of all jobs.
    best: &'a AtomicU64,
    out: &'a Mutex<Option<(u64, usize, Vec<u8>)>>,
    /// Length of the first phase, then the number of this piece of work.
    rank: u64,
    probes: u64,
    /// Keep every solution within the slack instead of only the best.
    collect: Option<&'a Collector>,
    /// A search for the best alone that has a time.
    halt: Option<&'a Halt>,
    /// Positions since the clock was last looked at.
    clock: u32,
}

impl Job<'_> {
    /// Whether a collecting search is over. Asked at every position of both
    /// phases, so that a deadline is kept to within a few hundred positions
    /// whatever they cost; the clock itself is read once in 256 times.
    #[inline(always)]
    fn stopped(&mut self) -> bool {
        if let Some(c) = self.collect {
            self.clock = self.clock.wrapping_add(1);
            if self.clock & 255 == 0 {
                c.check();
            }
            return c.stopped();
        }
        let Some(h) = self.halt else { return false };
        self.clock = self.clock.wrapping_add(1);
        if self.clock & 255 == 0 && self.best.load(Relaxed) != u64::MAX {
            h.check();
        }
        h.stop.load(Relaxed)
    }

    /// A position `depth` moves along the path, `key` and `sym` in the table, with `rem` moves
    /// left to arrive in. If that is exactly how far it is and its ways are listed, they are
    /// read later, with those of other positions; otherwise it waits on the stack to be searched.
    #[inline(always)]
    fn arrive(&mut self, mut n: Node, key: usize, sym: usize, rem: usize, depth: usize) {
        if n.d <= NEAR {
            if n.d as usize == rem {
                let mut path = [0u8; 23];
                if depth > 0 {
                    path[..depth - 1].copy_from_slice(&self.path[..depth - 1]);
                    path[depth - 1] = n.mv;
                }
                self.arrivals.push(Arrival { key: key as u32, cp: n.cp, sym: sym as u8, d: n.d, depth: depth as u8, path });
                if self.arrivals.len() == LOT {
                    self.flush();
                }
                return;
            }
            (n.down, n.flat) = self.e.first.near(key, sym, n.d);
        } else if n.d == NEAR + 1 {
            (n.key, n.sym) = (key as u32, sym as u8);
        }
        self.stack.push(n);
    }

    /// Every way from `n`, `depth` moves along the path, into the subgroup in exactly `rem` moves.
    fn search(&mut self, n: &Node, rem: usize, depth: usize) {
        if rem <= 1 || self.stopped() {
            // In the subgroup with a move to spare: that move would be one of the second phase's.
            return;
        }
        let (e, t) = (self.e, self.t);
        let mask = self.follow[if n.mv == NO_MOVE { 18 } else { n.mv as usize }];
        let (tws, fls, sls, cps) =
            (&t.twist_mv[n.tw as usize], &t.flip_mv[n.fl as usize], &t.slice_mv[n.sl as usize], &e.cp_mv[n.cp as usize]);
        if depth > 0 {
            self.path[depth - 1] = n.mv;
        }
        // The positions one move on that can still arrive go on the stack, above the ones waiting below.
        let base = self.stack.len();
        if n.d <= NEAR {
            // The moves are listed. With one move to spare the distance may stay; with more, any move will do.
            let mut left = mask & if rem - n.d as usize == 1 { n.down | n.flat } else { !0 };
            while left != 0 {
                let m = left.trailing_zeros() as usize;
                left &= left - 1;
                let d = n.d + 1 - (n.down >> m & 1) as u8 * 2 - (n.flat >> m & 1) as u8;
                let (key, sym) = e.first.key(tws[m] as usize, fls[m] as usize, sls[m] as usize);
                let child = Node { tw: tws[m], fl: fls[m], sl: sls[m], cp: cps[m], d, mv: m as u8, ..Node::default() };
                self.arrive(child, key, sym, rem - 1, depth + 1);
            }
        } else if n.d == NEAR + 1 && rem == n.d as usize {
            // One move further out than the lists, and every move must lead nearer: those moves are listed too.
            let mut left = mask & e.first.nearer_from_next(n.key as usize, n.sym as usize);
            while left != 0 {
                let m = left.trailing_zeros() as usize;
                left &= left - 1;
                let (key, sym) = e.first.key(tws[m] as usize, fls[m] as usize, sls[m] as usize);
                let child = Node { tw: tws[m], fl: fls[m], sl: sls[m], cp: cps[m], d: NEAR, mv: m as u8, ..Node::default() };
                self.arrive(child, key, sym, rem - 1, depth + 1);
            }
        } else if n.d == NEAR + 2 && rem == n.d as usize {
            // Every move must go one nearer. Use the membership bit
            // for the next layer, which we also need for its move list.
            // As below, look up all children before consuming the hits.
            // Zero means a miss. The key and symmetry fit in 28 + 4 bits.
            let mut found = [0u32; 18];
            let mut left = mask;
            while left != 0 {
                let m = left.trailing_zeros() as usize;
                left &= left - 1;
                let (key, sym) = e.first.key(tws[m] as usize, fls[m] as usize, sls[m] as usize);
                found[m] = ((key << 4 | sym) as u32 + 1) * (e.first.at_next(key) as u32);
            }
            let mut left = mask;
            while left != 0 {
                let m = left.trailing_zeros() as usize;
                left &= left - 1;
                if found[m] != 0 {
                    let packed = found[m] - 1;
                    self.stack.push(Node {
                        tw: tws[m], fl: fls[m], sl: sls[m], cp: cps[m], d: NEAR + 1, mv: m as u8,
                        key: packed >> 4, sym: (packed & 15) as u8, ..Node::default()
                    });
                }
            }
        } else {
            // All the table entries first: they do not depend on one another, so the processor fetches them together.
            let mut found = [0u64; 18];
            let mut left = mask;
            while left != 0 {
                let m = left.trailing_zeros() as usize;
                left &= left - 1;
                let (key, sym) = e.first.key(tws[m] as usize, fls[m] as usize, sls[m] as usize);
                found[m] = (key as u64) << 4 | sym as u64 | (e.first.get(key) as u64) << 40;
            }
            let mut left = mask;
            while left != 0 {
                let m = left.trailing_zeros() as usize;
                left &= left - 1;
                let d = nearer(n.d, (found[m] >> 40) as u8);
                if (d as usize) < rem {
                    let child = Node { tw: tws[m], fl: fls[m], sl: sls[m], cp: cps[m], d, mv: m as u8, ..Node::default() };
                    self.arrive(child, (found[m] >> 4 & 0xFFF_FFFF) as usize, (found[m] & 15) as usize, rem - 1, depth + 1);
                }
            }
        }
        for i in base..self.stack.len() {
            let child = self.stack[i];
            self.search(&child, rem - 1, depth + 1);
        }
        self.stack.truncate(base);
    }

    /// Reads the listed ways of the positions that wait for it.
    ///
    /// Each needs two places in memory that are not in the processor's cache: its entry in the
    /// list, then its ways. One position at a time would wait for each in turn; here every
    /// entry is asked for first, then every first way, and the waits overlap.
    fn flush(&mut self) {
        let first = &self.e.first;
        let n = self.arrivals.len();
        let mut ways = [(0u32, 0u32); LOT];
        let mut touched = 0;
        for a in self.arrivals.iter() {
            touched ^= first.peek(a.key as usize, a.d);
        }
        for (i, a) in self.arrivals.iter().enumerate() {
            ways[i] = first.ways(a.key as usize, a.d);
            touched ^= first.way(ways[i].0 as usize);
        }
        std::hint::black_box(touched);
        for i in 0..n {
            let a = self.arrivals[i];
            self.shortest_ways(&a, ways[i].0, ways[i].1);
        }
        self.arrivals.clear();
    }

    /// The listed ways of a position that is as far from the subgroup as there are moves left.
    ///
    /// They are written in the moves of the first member of the position's
    /// class, in canonical order there; renamed to the cube's own moves,
    /// two moves of opposite faces may stand the other way round. Each set
    /// of ways that differ only in such an order is still listed once.
    fn shortest_ways(&mut self, a: &Arrival, ways: u32, count: u32) {
        let e = self.e;
        let (d, depth) = (a.d as usize, a.depth as usize);
        let d1 = depth + d;
        let last = if depth == 0 { NO_MOVE } else { a.path[depth - 1] };
        let named = e.first.raw_moves(a.sym as usize);
        let wanted = self.wanted();
        for i in 0..count {
            let way = e.first.way((ways + i) as usize);
            if d > 0 && last != NO_MOVE {
                // The move before and the first one or two of the way, as one canonical sequence.
                let m1 = named[(way & 31) as usize];
                if skip_move(last, m1) || d > 1 && axis(last) == axis(m1) && axis(m1) == axis(named[(way >> 5 & 31) as usize]) {
                    continue;
                }
            }
            let (mut cp, mut left) = (a.cp as usize, way);
            for _ in 0..d {
                cp = e.cp_mv[cp][named[(left & 31) as usize] as usize] as usize;
                left >>= 5;
            }
            self.probes += 1;
            if d1 + e.cdist[cp] as usize > wanted {
                continue;
            }
            self.sol[..depth].copy_from_slice(&a.path[..depth]);
            let mut left = way;
            for j in depth..d1 {
                self.sol[j] = named[(left & 31) as usize];
                left >>= 5;
            }
            for j in depth + 1..d1 {
                if axis(self.sol[j - 1]) == axis(self.sol[j]) && self.sol[j - 1] > self.sol[j] {
                    self.sol.swap(j - 1, j);
                }
            }
            self.phase2_start(cp, d1, if d1 == 0 { NO_MOVE } else { self.sol[d1 - 1] });
        }
    }

    /// The longest solution that would still be an improvement.
    fn wanted(&self) -> usize {
        let best = self.best.load(Relaxed);
        if best == u64::MAX {
            return 40;
        }
        if let Some(c) = self.collect {
            return ((best >> 32) as usize + c.slack).min(40);
        }
        // Of two solutions of one length the one of the earlier piece of work is kept.
        (best >> 32) as usize - (self.rank >= best & 0xFFFF_FFFF) as usize
    }

    fn phase2_start(&mut self, cp: usize, d1: usize, last: u8) {
        if self.stopped() {
            return;
        }
        let wanted = self.wanted();
        if d1 + self.e.cdist[cp] as usize > wanted {
            return;
        }
        let t = self.t;
        let ep = self.e.edges_after(&self.start.ep, &self.sol[..d1]);
        let up = perm_rank(&ep[..8]);
        let mut s = [0u8; 4];
        for i in 0..4 {
            s[i] = ep[8 + i] - 8;
        }
        let sp = perm_rank(&s);
        let max2 = (wanted - d1).min(12);
        for d2 in t.h2(cp, up, sp) as usize..=max2 {
            if let Some(c) = self.collect {
                let mut left = c.phase2;
                if self.phase2_all(c, cp, up, sp, d2, last, d1, d1 + d2, &mut left) {
                    self.best.fetch_min(((d1 + d2) as u64) << 32, Relaxed);
                    break;
                }
                continue;
            }
            if self.phase2(cp, up, sp, d2, last, d1) {
                let key = ((d1 + d2) as u64) << 32 | self.rank;
                if self.best.fetch_min(key, Relaxed) > key {
                    let mut out = self.out.lock().unwrap();
                    if out.as_ref().is_none_or(|o| key < o.0) {
                        *out = Some((key, self.variant, self.sol[..d1 + d2].to_vec()));
                    }
                }
                break;
            }
        }
    }

    /// Like `phase2`, but every second phase of exactly `rem` moves is kept, up to `left` of them.
    #[allow(clippy::too_many_arguments)]
    fn phase2_all(&mut self, c: &Collector, cp: usize, up: usize, sp: usize, rem: usize, last: u8, depth: usize, len: usize, left: &mut usize) -> bool {
        if rem == 0 {
            if cp == 0 && up == 0 && sp == 0 {
                c.push(self.variant, &self.sol[..len]);
                *left -= 1;
                return true;
            }
            return false;
        }
        if self.stopped() {
            return false;
        }
        let t = self.t;
        let mut any = false;
        for (k, &m) in G1_MOVES.iter().enumerate() {
            if *left == 0 {
                break;
            }
            if last != NO_MOVE && skip_move(last, m) {
                continue;
            }
            let (a, b, cc) = (t.cperm_mv[cp][k] as usize, t.uperm_mv[up][k] as usize, t.sperm_mv[sp][k] as usize);
            if t.p_cs[a * N_SPERM + cc].max(t.p_us[b * N_SPERM + cc]) as usize > rem - 1 {
                continue;
            }
            if t.corners_and_edges(a, b) as usize > rem - 1 {
                continue;
            }
            self.sol[depth] = m;
            any |= self.phase2_all(c, a, b, cc, rem - 1, m, depth + 1, len, left);
        }
        any
    }

    fn phase2(&mut self, cp: usize, up: usize, sp: usize, rem: usize, last: u8, depth: usize) -> bool {
        if rem == 0 {
            return cp == 0 && up == 0 && sp == 0;
        }
        let t = self.t;
        for (k, &m) in G1_MOVES.iter().enumerate() {
            if last != NO_MOVE && skip_move(last, m) {
                continue;
            }
            let (a, b, c) = (t.cperm_mv[cp][k] as usize, t.uperm_mv[up][k] as usize, t.sperm_mv[sp][k] as usize);
            if t.p_cs[a * N_SPERM + c].max(t.p_us[b * N_SPERM + c]) as usize > rem - 1 {
                continue;
            }
            if t.corners_and_edges(a, b) as usize > rem - 1 {
                continue;
            }
            self.sol[depth] = m;
            if self.phase2(a, b, c, rem - 1, m, depth + 1) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::{parse_moves, Cube};

    #[test]
    fn room_selection_keeps_the_global_bound_and_ranks_short_reductions_first() {
        let cubes = [24, 23, 22, 23, 23].map(|n| (n, C3::identity()));
        let found = [16, 19, 21, 18, 18].map(|n| vec![0; n]);
        // The incumbent has only 16 turns left. The two 23-turn ties
        // fit exactly at the boundary, in their original order.
        assert_eq!(finish_order(&cubes, &found, 3, 17), (vec![2, 3, 4], 40));
        assert_eq!(finish_order(&cubes, &found, 2, 0), (vec![0, 3], 40));
        assert_eq!(finish_order(&cubes, &found, 2, 19), (vec![], 40));
        assert_eq!(finish_order(&cubes, &found, usize::MAX, 17), (vec![0, 3, 4, 1, 2], 40));
        assert_eq!(finish_order(&[], &[], 28, 17), (vec![], 0));
    }

    #[test]
    fn a_premove_is_returned_to_the_right_end_in_every_frame() {
        let t = T3::new();
        let two = Two3::load(&t);
        let cube = Cube::from_moves(&parse_moves("R F2 U'").unwrap());
        let c3 = C3::from_cube(&cube).unwrap();
        let effort = Effort { depth: 5, variants: 1 };
        for &(r, rinv, rot) in &t.frames {
            let conj = rinv.mul(&c3).mul(&rot);
            for (c, inverse) in [(conj, false), (conj.inverse(), true)] {
                for m in [3u8, 8, 12, 17] {
                    let variants = [(t.moves[m as usize].mul(&c), r, inverse, m)];
                    let (sol, _) = two.search_variants(&t, &variants, effort, Some(4), 0, None, None);
                    let sol = sol.unwrap();
                    let mut check = cube;
                    check.apply_seq(&sol);
                    assert!(check.is_solved());
                    assert!(sol.len() <= 5);
                }
            }
        }
        assert!(two.premove(&t, &c3, 5, 0, 2).0.is_none());
        assert_eq!(two.balanced(&t, &C3::identity()).0, Vec::<u8>::new());
    }

    #[test]
    fn balanced_uses_both_ends_and_repeats_across_pool_sizes() {
        let t = T3::new();
        let two = Two3::load(&t);
        let scr = "F2 D' U' R L2 D2 F' R L' R2 F D U D U' F2 U L2 F2 R2 B L' U L' R B' D' R' B' F R L' B2 L' D F' R2 L R2 B2 D2 B2 D2 U2 L2 R' B U D F";
        let cube = Cube::from_moves(&parse_moves(scr).unwrap());
        let c3 = C3::from_cube(&cube).unwrap();
        let run = |workers| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            pool.install(|| two.balanced(&t, &c3).0)
        };
        let sol = run(1);
        assert_eq!(sol, run(4));
        assert_eq!(sol.len(), 18);
        let mut check = cube;
        check.apply_seq(&sol);
        assert!(check.is_solved());
    }

    #[test]
    fn solves_and_is_never_longer_than_the_search_on_one_core() {
        let t = T3::new();
        let two = Two3::load(&t);
        for scr in [
            "R U R' U' F2 D L' B U2 R D' F L2 B' U",
            "F R U' B2 L D F' R2 U B D2 L' F U2 R' B L U' D F2",
            "R' U2 R' L F' L R F' L2 D R2 L R L' D' L R' B' L2 U' F' D2 R2 L D' B' L' U2 D' L' B2 F R2 F' R F L' B' D B2",
            "U",
            "R2 U2",
            "R",
            "R U",
            "",
        ] {
            let cube = Cube::from_moves(&parse_moves(scr).unwrap());
            let c3 = C3::from_cube(&cube).unwrap();
            let sol = two.solve(&t, &c3, Effort { depth: 12, variants: 6 });
            let mut c = cube;
            c.apply_seq(&sol);
            assert_eq!(c, Cube::solved(), "scramble {}", scr);
            assert!(sol.len() <= t.solve(&c3, 2_000, None).len(), "scramble {}", scr);
            // The same again: the answer does not depend on the cores.
            assert_eq!(sol, two.solve(&t, &c3, Effort { depth: 12, variants: 6 }), "scramble {}", scr);
        }
    }

    /// With a limit: the same length as without when the limit allows it, nothing when it does not.
    #[test]
    fn a_limit_is_kept() {
        let t = T3::new();
        let two = Two3::load(&t);
        let effort = Effort { depth: 12, variants: 6 };
        for scr in ["F R U' B2 L D F' R2 U B D2 L' F U2 R' B L U' D F2", "R U R' U' F2 D L' B U2 R D' F L2 B' U", "R U F"] {
            let cube = Cube::from_moves(&parse_moves(scr).unwrap());
            let c3 = C3::from_cube(&cube).unwrap();
            let free = two.solve(&t, &c3, effort);
            let same = two.solve_within(&t, &c3, effort, free.len()).expect("a solution of the length found without a limit");
            assert!(two.solve_within_until(&t, &c3, effort, free.len(), Instant::now()).is_none());
            let later = Instant::now() + std::time::Duration::from_secs(30);
            assert_eq!(two.solve_within_until(&t, &c3, effort, free.len(), later), Some(same.clone()));
            assert_eq!(same.len(), free.len(), "scramble {}", scr);
            let mut c = cube;
            c.apply_seq(&same);
            assert_eq!(c, Cube::solved(), "scramble {}", scr);
            assert!(two.solve_within(&t, &c3, effort, free.len() - 1).is_none(), "scramble {}", scr);
        }
    }

    /// Many cubes at once: every answer solves its cube, the deeper steps never make the
    /// shortest total longer, and the same comes out twice.
    #[test]
    fn many_cubes_at_once() {
        let t = T3::new();
        let two = Two3::load(&t);
        let mut seed = 7u64;
        let mut rnd = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let scrambled: Vec<Cube> = (0..40).map(|_| Cube::from_moves(&(0..30).map(|_| rnd(18) as u8).collect::<Vec<u8>>())).collect();
        let cubes: Vec<(usize, C3)> = scrambled.iter().enumerate().map(|(i, c)| (20 + i % 3, C3::from_cube(c).unwrap())).collect();
        let total = |found: &[Vec<u8>]| (0..cubes.len()).map(|k| cubes[k].0 + found[k].len()).min().unwrap();
        let quick = two.finish(&t, &cubes, 10, &[], None);
        for (k, cube) in cubes.iter().take(6).enumerate() {
            let expected = two.solve_within(&t, &cube.1, Effort { depth: 12, variants: 6 }, quick[k].len() - 1)
                .unwrap_or_else(|| quick[k].clone());
            assert_eq!(two.finish(&t, std::slice::from_ref(cube), 10, &[(12, 1)], None), vec![expected]);
        }
        let deeper = two.finish(&t, &cubes, 10, &[(12, 12), (13, 4)], None);
        for (k, sol) in deeper.iter().enumerate() {
            let mut c = scrambled[k];
            c.apply_seq(sol);
            assert_eq!(c, Cube::solved(), "cube {}", k);
            assert!(sol.len() <= quick[k].len(), "cube {}", k);
        }
        assert!(total(&deeper) <= total(&quick));
        let again = two.finish(&t, &cubes, 10, &[(12, 12), (13, 4)], None);
        assert_eq!(total(&again), total(&deeper));
        let first = |found: &[Vec<u8>]| (0..cubes.len()).find(|&k| cubes[k].0 + found[k].len() == total(found)).map(|k| found[k].clone());
        assert_eq!(first(&again), first(&deeper));
    }

    /// Random cubes, at an effort that reads the listed ways many lots at a time: every answer
    /// solves its cube, and a cube a few moves from solved is solved in no more moves than
    /// that, since every first phase that short is tried.
    #[test]
    fn random_cubes_are_solved_and_near_ones_in_no_more_moves_than_scrambled() {
        let t = T3::new();
        let two = Two3::load(&t);
        let mut seed = 2026u64;
        let mut rnd = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..60 {
            let len = if round < 40 { 1 + round % 10 } else { 30 };
            let scramble: Vec<u8> = (0..len).map(|_| rnd(18) as u8).collect();
            let cube = Cube::from_moves(&scramble);
            let sol = two.solve(&t, &C3::from_cube(&cube).unwrap(), Effort { depth: 13, variants: 6 });
            let mut c = cube;
            c.apply_seq(&sol);
            assert_eq!(c, Cube::solved(), "scramble {:?}", scramble);
            assert!(sol.len() <= len.min(20), "scramble {:?} solved in {}", scramble, sol.len());
        }
    }
}
