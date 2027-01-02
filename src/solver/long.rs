//! The long search of the 4x4x4: many more reductions to a 3x3x3 than the
//! ordinary search finds, and of each it is known whether its 3x3x3 makes a
//! shorter solution.
//!
//! The endings of the first two phases come from one tree for all variants
//! (`stage4.rs`), from each the dedges are paired in every way that makes a
//! reduction of up to `REACH` moves (`pair4.rs`), and the reductions are
//! asked for a total below the best one (`finish3.rs`). A reduction of one
//! move more has thirteen times as many others of its length, and a 3x3x3
//! that is done in one move less is thirteen times as rare: each length
//! gives about the same number of solutions, and so does each length of the
//! endings. What counts is what it takes to find them, and `STAGES` has the
//! order.
//!
//! To ask a list for a total takes about as long for each solution that is
//! there, whichever total it is (3.5 s of one core). So the search asks only
//! for the totals that it has a fair chance to reach, of all reductions, and
//! keeps the reductions for the case that it was wrong.

use super::tail::Tail;
use super::{views, variants, Params, Solution, Solver};
use crate::c3::C3;
use crate::cube::{tables as cube_tables, Cube};
use crate::far3::Far3;
use crate::finish3::{Best, Finish3};
use crate::pair4::{Pair4, Part, LONGEST};
use crate::stage4::{Ending, Stage4, Start};
use crate::tables::Tabs;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Longest reductions looked for.
const REACH: usize = LONGEST;
/// The endings of up to this many moves come first, all of them and with every pairing.
const NEAR: usize = 13;
/// Then the longer ones: their length, and how many moves before their end
/// the centres could be staged. Most of the work for a length goes into the
/// few that could not be staged earlier. In the order of what a solution
/// takes, counted on a dozen scrambles.
const STAGES: [(usize, usize); 8] = [(14, 2), (15, 2), (14, 0), (16, 3), (15, 1), (16, 2), (17, 3), (17, 2)];
/// Longer pairings than this take milliseconds each. Only the near endings
/// are continued with them, cut by their first moves for the threads to share.
const SHORT: usize = 12;
/// A reduction this short is finished at once. A well scrambled cube has none.
const EASY: usize = 20;
/// As many near endings, or reductions of one length, are enough: a cube that is nearly solved has millions.
const MANY: usize = 1 << 18;
/// A near ending is cut by its next moves into this many pairings at least, if they are long, and all of them together
/// into about so many. Only a cube that is nearly solved has more.
const PARTS: [usize; 2] = [1 << 14, 1 << 21];
/// Reductions that one thread finishes together.
const LOT: usize = 512;
/// The share of all 3x3x3 positions that are solved in up to ten moves, eleven and so on.
const SHARE: [f64; 9] = [5.8e-9, 7.7e-8, 1.01e-6, 1.33e-5, 1.75e-4, 2.29e-3, 0.0277, 0.305, 0.965];
/// What a few seconds find for most scrambles. One in five has a solution of a move less.
const USUAL: usize = 39;
/// A shorter one is likely too if the reductions from the near endings promise so many already.
const PROMISE: f64 = 0.5;

/// The tables of the long search, which the ordinary one does without: 2.5 GB
/// of files, and 0.3 GB made at every start.
pub struct LongTables {
    far: Far3,
    pair: Pair4,
    stage: Stage4,
}

impl LongTables {
    /// Takes the tables from their files, or builds them (two minutes). Not on
    /// a machine with less than 8 GB of memory, where the search would wait for the disk.
    pub fn load(solver: &Solver) -> Result<LongTables, String> {
        enough_memory()?;
        let t = LongTables { far: Far3::load(&solver.t3, crate::far3::usual()), pair: Pair4::load(&solver.tabs), stage: Stage4::load(&solver.tabs, &solver.frames) };
        solver.tail.get_or_init(|| Tail::load(&solver.tabs));
        Ok(t)
    }

    /// Reads all that the search uses once, so that it does not wait for the disk.
    pub fn warm(&self, solver: &Solver) {
        solver.two.warm();
        solver.t3.warm();
        self.far.warm();
        self.pair.warm();
        self.stage.warm();
    }
}

fn enough_memory() -> Result<(), String> {
    match crate::tables::memory().filter(|&m| m < 7 << 30) {
        Some(have) => Err(format!("the long search of the 4x4x4 needs 8 GB of memory, this machine has {:.1} GB", have as f64 / (1u64 << 30) as f64)),
        None => Ok(()),
    }
}

/// What a search reads.
#[derive(Clone, Copy)]
struct With<'a> {
    tabs: &'a Tabs,
    tail: &'a Tail,
    pair: &'a Pair4,
    stage: &'a Stage4,
    finish: Finish3<'a>,
}

/// How a reduction was made, in the moves of its variant.
#[derive(Clone, Copy)]
struct Way {
    variant: u8,
    /// Moves of the first two phases, and all of them.
    staged: u8,
    len: u8,
    moves: [u8; REACH],
}

/// Reductions: what `finish3.rs` needs of each, and how it was made.
#[derive(Default)]
struct List {
    cubes: Vec<(C3, u8)>,
    ways: Vec<Way>,
}

impl List {
    fn append(&mut self, mut other: List) {
        self.cubes.append(&mut other.cubes);
        self.ways.append(&mut other.ways);
    }

    fn shortest(&self) -> Option<usize> {
        self.cubes.iter().map(|c| c.1 as usize).min()
    }

    /// The first total that as many cubes at random would reach `PROMISE` times.
    fn promised(&self) -> Option<usize> {
        let mut count = [0usize; REACH + 1];
        for c in &self.cubes { count[c.1 as usize] += 1; }
        let hope = |total: usize| -> f64 {
            count.iter().enumerate().filter(|&(c, _)| c + 10 <= total).map(|(c, &n)| n as f64 * SHARE[(total - c - 10).min(8)]).sum()
        };
        (0..REACH + 20).find(|&total| hope(total) >= PROMISE)
    }
}

struct Search<'a> {
    with: With<'a>,
    /// The variants, each with its frame, and what the tree of endings needs to know of them.
    cubes: &'a [(Cube, usize)],
    tree: Start,
    /// Milliseconds since the start, and how many there are.
    clock: &'a (dyn Fn() -> f64 + Sync),
    end: f64,
    /// Ends the search in place of the clock.
    stop: Option<&'a AtomicBool>,
    /// All reductions are asked for the totals below this one.
    asked: AtomicUsize,
    /// Length of the best solution, and of the shortest reduction.
    least: AtomicUsize,
    shortest: AtomicUsize,
    best: Mutex<Option<Solution>>,
    /// The reductions, as long as they may have to be asked for more, and those that the search was stopped at.
    pool: Mutex<List>,
    late: Mutex<List>,
}

impl Solver {
    /// The long search for about `ms` milliseconds; the ordinary one if there
    /// are no tables for it. What it finds depends on the speed of the machine.
    pub fn solve_long(&self, cube: &Cube, tables: Option<&LongTables>, ms: u64) -> Result<Solution, String> {
        let start = Instant::now();
        let clock = || start.elapsed().as_secs_f64() * 1e3;
        let Some(t) = tables else { return self.solve(cube, &Params::default()) };
        cube.validate()?;
        let cubes = self.variant_cubes(cube);
        let finish = Finish3 { t3: &self.t3, far: &t.far, two: Some(&self.two) };
        let with = With { tabs: &self.tabs, tail: self.tail.get_or_init(|| Tail::load(&self.tabs)), pair: &t.pair, stage: &t.stage, finish };
        let x = Search::new(with, &cubes, &clock, ms as f64, USUAL + 1, None);
        x.run();
        x.more();
        let Some(best) = x.best.into_inner().unwrap() else { return self.solve(cube, &Params::default()) };
        let mut check = *cube;
        check.apply_seq(&best.moves);
        if !check.is_solved() {
            return Err("internal error: solution does not solve the cube".into());
        }
        Ok(Solution { shortest_reduction: x.shortest.into_inner(), ..best })
    }
}

impl<'a> Search<'a> {
    fn new(with: With<'a>, cubes: &'a [(Cube, usize)], clock: &'a (dyn Fn() -> f64 + Sync), end: f64, asked: usize, stop: Option<&'a AtomicBool>) -> Search<'a> {
        Search {
            with, cubes, tree: with.stage.start(with.tabs, cubes), clock, end, stop,
            asked: AtomicUsize::new(asked), least: AtomicUsize::new(usize::MAX), shortest: AtomicUsize::new(usize::MAX),
            best: Mutex::new(None), pool: Mutex::new(List::default()), late: Mutex::new(List::default()),
        }
    }

    fn run(&self) {
        let threads = rayon::current_num_threads();
        let trace = std::env::var_os("CUBE4_TRACE").is_some();
        let say = |what: &str| if trace {
            let pool = self.pool.lock().unwrap();
            let mut count = [0usize; REACH + 1];
            for c in &pool.cubes { count[c.1 as usize] += 1; }
            eprintln!("  {:6.0} ms: {what}, best {}, asked below {}, reductions from 21 moves {:?}", (self.clock)(),
                self.least.load(Relaxed) as isize, self.asked.load(Relaxed), &count[21..]);
        };
        let (mut near, mut list) = (Vec::new(), List::default());
        for len in 0..=REACH {
            // A reduction as long as a solution is of no use.
            if len >= self.least.load(Relaxed) || self.over() { return; }
            if len <= NEAR && near.len() < MANY { near.extend(self.endings(len)); }
            list.append(self.reductions(&near, len));
            if len <= EASY || len == REACH || (self.clock)() > 0.25 * self.end { self.finish(std::mem::take(&mut list), threads); }
        }
        drop(near);
        say("near endings");
        for (depth, early) in STAGES {
            if depth >= self.least.load(Relaxed) || self.over() { break; }
            self.stage(depth, early);
            say(&format!("endings of {depth} moves, {early} early"));
        }
    }

    /// If what was asked for was too much to hope for: one more, until there is a solution.
    fn more(&self) {
        let from = self.asked.swap(usize::MAX, Relaxed);
        if self.least.load(Relaxed) > from {
            let pool = std::mem::take(&mut *self.pool.lock().unwrap());
            self.ask(&pool, from, rayon::current_num_threads());
        }
    }

    /// Whether the time is up. It does not count before there is a solution. If that is longer
    /// than what was asked for, some of the time is left for the question whether there is one in
    /// between: among so many reductions there will be.
    fn over(&self) -> bool {
        if let Some(stop) = self.stop { return stop.load(Relaxed); }
        let least = self.least.load(Relaxed);
        least < usize::MAX && (self.clock)() > if least > self.asked.load(Relaxed) { 0.85 * self.end } else { self.end }
    }

    /// The longest reductions that are of use.
    fn reach(&self) -> usize {
        REACH.min(self.least.load(Relaxed) - 1)
    }

    /// The pairing that `end` leaves, if `most` moves may be enough for it.
    fn start(&self, end: &Ending, most: usize) -> Option<Part> {
        let last = if end.len > 0 { end.moves[end.len - 1] } else { 255 };
        let part = self.with.pair.start(self.with.tabs, &end.sigma, end.mask, end.parity, last);
        (part.bound() <= most).then(|| self.with.pair.settle(part)).filter(|p| p.bound() <= most)
    }

    /// The reductions that begin with `end` and go on as `part` says, until `n` counts `MANY` of them.
    fn pair(&self, end: &Ending, part: &Part, n: &AtomicUsize, out: &mut List) {
        self.with.pair.finish(self.with.tabs, self.with.tail, part, &|| self.over() || n.load(Relaxed) > MANY, &mut |pairing| {
            let len = end.len + pairing.len();
            let mut moves = [0; REACH];
            moves[..end.len].copy_from_slice(&end.moves[..end.len]);
            moves[end.len..len].copy_from_slice(pairing);
            let mut cube = self.cubes[end.variant].0;
            cube.apply_seq(&moves[..len]);
            let c3 = cube.with_home_centres().and_then(|c| C3::from_cube(&c)).expect("the phase pairs the dedges");
            out.cubes.push((c3, len as u8));
            out.ways.push(Way { variant: end.variant as u8, staged: end.len as u8, len: len as u8, moves });
            n.fetch_add(1, Relaxed);
        });
    }

    /// The endings of `depth` moves that a pairing may make a reduction of.
    fn endings(&self, depth: usize) -> Vec<(Ending, Part)> {
        let (ends, n) = (Mutex::new(Vec::new()), AtomicUsize::new(0));
        self.with.stage.endings(self.with.tabs, &self.tree, depth, 0, &|| self.over() || n.load(Relaxed) > MANY, &|end| {
            let Some(part) = self.start(&end, REACH - depth) else { return };
            ends.lock().unwrap().push((end, part));
            n.fetch_add(1, Relaxed);
        });
        ends.into_inner().unwrap()
    }

    /// The reductions of `len` moves from some endings.
    fn reductions(&self, ends: &[(Ending, Part)], len: usize) -> List {
        let n = AtomicUsize::new(0);
        let parts: Vec<(&Ending, Part)> = ends.par_iter().filter(|(end, part)| end.len + part.bound() <= len).flat_map_iter(|(end, part)| {
            let enough = if n.load(Relaxed) < PARTS[1] { PARTS[0] } else { 1 };
            let parts = self.with.pair.split(self.with.tabs, part.with(len - end.len), SHORT, enough);
            n.fetch_add(parts.len(), Relaxed);
            parts.into_iter().map(move |part| (end, part))
        }).collect();
        let n = AtomicUsize::new(0);
        parts.par_iter().with_max_len(16).fold(List::default, |mut list, (end, part)| {
            if !self.over() && n.load(Relaxed) <= MANY { self.pair(end, part, &n, &mut list); }
            list
        }).reduce(List::default, |mut a, b| { a.append(b); a })
    }

    /// The endings of one of the `STAGES`: each thread pairs the dedges of those that it finds.
    fn stage(&self, depth: usize, early: usize) {
        let lot = Mutex::new(List::default());
        self.with.stage.endings(self.with.tabs, &self.tree, depth, early, &|| self.over(), &|end| {
            let (mut list, n) = (List::default(), AtomicUsize::new(0));
            let most = SHORT.min(self.reach().saturating_sub(depth));
            let Some(part) = self.start(&end, most) else { return };
            for left in part.bound()..=most { self.pair(&end, &part.with(left), &n, &mut list); }
            if list.cubes.is_empty() { return; }
            let full = {
                let mut lot = lot.lock().unwrap();
                lot.append(list);
                if lot.cubes.len() < LOT { return; }
                std::mem::take(&mut *lot)
            };
            self.finish(full, 1);
        });
        self.finish(lot.into_inner().unwrap(), rayon::current_num_threads());
    }

    /// Asks these reductions for what all are asked for, and keeps them.
    fn finish(&self, list: List, threads: usize) {
        let Some(shortest) = list.shortest() else { return };
        self.shortest.fetch_min(shortest, Relaxed);
        if threads > 1 { if let Some(total) = list.promised() { self.asked.fetch_min(total + 1, Relaxed); } }
        self.ask(&list, 0, threads);
        if self.stop.is_some_and(|s| s.load(Relaxed)) {
            self.late.lock().unwrap().append(list);
        } else if self.least.load(Relaxed) > self.asked.load(Relaxed) {
            // Of no use once there is a solution of the next total.
            let mut pool = self.pool.lock().unwrap();
            if pool.cubes.len() < MANY { pool.append(list); }
        }
    }

    /// Looks for a solution shorter than the best by way of these reductions. There is none below `from`.
    fn ask(&self, list: &List, from: usize, threads: usize) {
        loop {
            // Another thread may find one meanwhile; then it has to be shorter than that.
            let known = self.least.load(Relaxed);
            let passed = || self.least.load(Relaxed) < known;
            let found = self.with.finish.below(&list.cubes, from..self.asked.load(Relaxed), known, threads, &|_| self.over() || passed());
            let again = passed();
            if let Some(b) = found { self.keep(list, b); }
            if !again || self.over() { return; }
        }
    }

    fn keep(&self, list: &List, found: Best) {
        let mut best = self.best.lock().unwrap();
        if found.total >= self.least.load(Relaxed) { return; }
        self.least.store(found.total, Relaxed);
        let way = &list.ways[found.index];
        *best = Some(way.solution(self.cubes[way.variant as usize].1, &found.moves));
    }
}

impl Way {
    /// The whole solution in the moves of the cube as it was given: the variant's frame and the moves of its 3x3x3.
    fn solution(&self, frame: usize, last: &[u8]) -> Solution {
        let names = &cube_tables().relabel[frame];
        Solution {
            moves: self.moves[..self.len as usize].iter().chain(last).map(|&m| names[m as usize]).collect(),
            lens: [self.staged as usize, 0, (self.len - self.staged) as usize, last.len()],
            shortest_reduction: 0,
        }
    }
}

/// The long search for a program that looks for reductions in another way at the same time, until it is stopped.
pub struct Beside {
    tabs: Tabs,
    tail: Tail,
    pair: Pair4,
    stage: Stage4,
    /// Its own threads, made for the first search.
    threads: OnceLock<rayon::ThreadPool>,
}

/// What a search beside another one found.
pub struct Found {
    /// Its best solution.
    pub best: Option<Solution>,
    /// None of its reductions has a solution that is shorter than this, but for the best one and the first `late` of them.
    pub asked: usize,
    pub late: usize,
    list: List,
}

impl Found {
    /// What no search finds.
    pub fn none() -> Found {
        Found { best: None, asked: usize::MAX, late: 0, list: List::default() }
    }

    /// The reductions: the 3x3x3 of each and the moves to it.
    pub fn cubes(&self) -> &[(C3, u8)] {
        &self.list.cubes
    }

    /// The solution by way of one of them, with the moves of its 3x3x3.
    pub fn solution(&self, index: usize, last: &[u8]) -> Solution {
        let way = &self.list.ways[index];
        way.solution(views().0[way.variant as usize / 6], last)
    }
}

impl Beside {
    /// Takes the tables from their files, or builds them. Not on a machine with less than 8 GB of memory.
    pub fn load() -> Result<Beside, String> {
        enough_memory()?;
        let tabs = Tabs::load();
        let (pair, stage, tail) = (Pair4::load(&tabs), Stage4::load(&tabs, &views().0), Tail::load(&tabs));
        Ok(Beside { tabs, tail, pair, stage, threads: OnceLock::new() })
    }

    /// Searches until it is `over`, for about `ms` milliseconds, for solutions shorter than `asked`. Where the other search runs on a
    /// graphics card this one leaves it a fifth of the processor, and gives way where it needs more; otherwise the two are equals.
    pub fn search(&self, cube: &Cube, finish: Finish3, asked: usize, ms: f64, over: &AtomicBool, card: bool) -> Result<Found, String> {
        cube.validate()?;
        let (cubes, begun) = (variants(cube), Instant::now());
        let clock = || begun.elapsed().as_secs_f64() * 1e3;
        let with = With { tabs: &self.tabs, tail: &self.tail, pair: &self.pair, stage: &self.stage, finish };
        let threads = self.threads.get_or_init(|| {
            let all = rayon::current_num_threads();
            let own = if card { (all - all.div_ceil(5)).max(1) } else { all };
            let pool = rayon::ThreadPoolBuilder::new().num_threads(own).start_handler(move |_| if card { crate::clock::give_way() });
            pool.build().expect("a program can have more threads")
        });
        threads.install(|| {
            let x = Search::new(with, &cubes, &clock, ms, asked, Some(over));
            x.run();
            let mut list = x.late.into_inner().unwrap();
            let late = list.cubes.len();
            list.append(x.pool.into_inner().unwrap());
            Ok(Found { best: x.best.into_inner().unwrap(), asked: x.asked.into_inner(), late, list })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c3::T3;
    use crate::cube::inv_seq;

    fn random(seed: &mut u64) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize
    }

    #[test]
    fn totals_that_are_promised() {
        // Nearly every 3x3x3 is solved in 18 moves; of those after 26 moves it takes many.
        let list = |n: usize, len: u8| List { cubes: vec![(C3::identity(), len); n], ways: Vec::new() };
        assert_eq!(list(0, 20).promised(), None);
        assert_eq!(list(1, 20).promised(), Some(38));
        assert_eq!(list(200_000, 26).promised(), Some(39));
    }

    #[test]
    #[ignore = "needs the tables of the 4x4x4 and 2.5 GB of the long search"]
    fn long_solutions() {
        let solver = Solver::new();
        let tables = LongTables::load(&solver).unwrap();
        let solve = |c: &Cube, ms| {
            let r = solver.solve_long(c, Some(&tables), ms).unwrap();
            let mut d = *c;
            d.apply_seq(&r.moves);
            assert!(d.is_solved() && r.lens.iter().sum::<usize>() == r.moves.len());
            r
        };
        assert!(solve(&Cube::solved(), 1000).moves.is_empty());
        let mut seed = 8;
        for n in 1..25 {
            let seq: Vec<u8> = (0..n.min(6) + n / 20 * 40).map(|_| (random(&mut seed) % 36) as u8).collect();
            let c = Cube::from_moves(&inv_seq(&seq));
            let r = solve(&c, 300);
            assert!(r.moves.len() <= seq.len().min(45), "{} moves for {seq:?}", r.moves.len());
            if n % 8 == 0 {
                // Without its tables the ordinary search.
                let (a, b) = (solver.solve_long(&c, None, 300).unwrap(), solver.solve(&c, &Params::default()).unwrap());
                assert_eq!(a.moves, b.moves);
            }
        }
    }

    /// Its solution, and those by way of its other reduced cubes, solve the cube as it was given.
    #[test]
    #[ignore = "needs the tables of the 4x4x4 and 2.5 GB of the long search"]
    fn a_search_beside_another() {
        let (beside, t3) = (Beside::load().unwrap(), T3::new());
        let (far, mut seed) = (Far3::load(&t3, crate::far3::usual()), 5);
        let finish = Finish3 { t3: &t3, far: &far, two: None };
        for (turns, ms) in [(1, 50), (4, 100), (9, 200), (60, 500), (60, 1500)] {
            let seq: Vec<u8> = (0..turns).map(|_| (random(&mut seed) % 36) as u8).collect();
            let (c, over) = (Cube::from_moves(&seq), AtomicBool::new(false));
            let found = std::thread::scope(|s| {
                let search = s.spawn(|| beside.search(&c, finish, 39, ms as f64, &over, false));
                std::thread::sleep(std::time::Duration::from_millis(ms));
                over.store(true, Relaxed);
                search.join().unwrap().unwrap()
            });
            let solves = |s: &Solution| {
                let mut d = c;
                d.apply_seq(&s.moves);
                d.is_solved() && s.lens.iter().sum::<usize>() == s.moves.len()
            };
            assert!(found.best.as_ref().is_none_or(|b| solves(b) && b.moves.len() < 39));
            assert!(turns > 9 || found.best.as_ref().is_some_and(|b| b.moves.len() <= turns));
            assert!(found.late <= found.cubes().len());
            let every = (found.cubes().len() / 50).max(1);
            for (i, (small, cost)) in found.cubes().iter().enumerate().step_by(every) {
                let s = found.solution(i, &t3.solve(small, 1, None));
                assert!(solves(&s) && s.moves.len() - s.lens[3] == *cost as usize);
            }
        }
    }
}
