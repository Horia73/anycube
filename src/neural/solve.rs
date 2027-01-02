//! Whole cubes by the neural engine: the networks that come with the
//! program, and searches as wide as the time for a solve allows on this
//! machine.
//!
//! No clock stops a search. Its width follows from how many states a second
//! the engine of this machine gets through and its processor keeps up with,
//! in steps of half a doubling. The best speeds seen so far are kept beside
//! the tables, so that the widths of a machine are the same from start to
//! start, also when it is busy.

use super::beam::Trace;
use super::chain::Said;
use super::five::{self, Five};
use super::four::{self, Four};
use super::middle::{self, Middle};
use super::net::Net;
use super::strips::{self, Strips};
use super::Engine;
use crate::c3::{C3, T3};
use crate::c5::Cube5;
use crate::clock::cpu_ms;
use crate::cube::Cube;
use crate::cuben::Geometry;
use crate::finish3::{Best, Finish3};
use crate::solver::{Beside, Found};
use crate::tables::table_dir;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const AXES: &[u8] = include_bytes!("nets/axes5.net");
const RING: &[u8] = include_bytes!("nets/ring5.net");
const HALVES: &[u8] = include_bytes!("nets/halves4.net");

/// The middle layers of a 6x6x6 and of a 7x7x7 made to hold together, which is a step for every cube of an even and of an odd size.
const MERGE: [(usize, &[u8]); 2] = [(6, include_bytes!("nets/merge6.net")), (7, include_bytes!("nets/merge7.net"))];

/// How long to look.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Effort {
    Fast,
    Normal,
    Deep,
}

impl Effort {
    /// Seconds the searches aim at, and the most the 3x3x3 at the end may take.
    fn seconds(self) -> [f64; 2] {
        match self {
            Effort::Fast => [0.9, 0.5],
            Effort::Normal => [3.9, 1.2],
            Effort::Deep => [24.0, 4.0],
        }
    }

    /// For a cube of 6x6x6 or more: how many times what a normal solve looks at, and the same for the 3x3x3.
    fn large(self) -> [f64; 2] {
        match self {
            Effort::Fast => [0.25, 0.25],
            Effort::Normal => [1.0, 0.5],
            Effort::Deep => [6.0, 4.0],
        }
    }
}

/// What is left of the states that the network of the 4x4x4 would be asked about when the long search by tables runs at the same time:
/// with a graphics card, which then works alone, and without one, when the two share the processor.
const SHARE: [f64; 2] = [0.67, 0.5];
/// That search looks for solutions shorter than this from the start. Most cubes get one of this length from the network.
const SHORTER: usize = 39;

/// What an Apple M1 Pro gets through, where a normal solve of a large cube is as wide as `middle::Effort::of` says: states a second of the
/// network of the 4x4x4, and of the searches for further layers.
const MODEL: [f64; 2] = [1_060_000.0, 98_000_000.0];

#[derive(Clone, Debug)]
pub struct Solution {
    /// In the numbering of `cuben::Geometry`.
    pub moves: Vec<usize>,
    /// Its steps and the turns of each.
    pub parts: Vec<(&'static str, usize)>,
    /// States the network was asked about.
    pub asked: usize,
    /// Seconds of the searches, and of the 3x3x3.
    pub seconds: [f64; 2],
}

impl Solution {
    fn of(moves: Vec<usize>, said: Said) -> Solution {
        let (whole, last) = (said.steps.iter().map(|s| s.seconds).sum::<f64>(), said.steps.last().map_or(0.0, |s| s.seconds));
        Solution { moves, parts: said.parts(), asked: said.asked, seconds: [whole - last, last] }
    }
}

/// The sizes that the networks of the program solve: all but the two that are solved without them.
pub fn knows(size: usize) -> bool {
    size >= 4
}

/// A solver and the widest level its engines have room for.
type Ready<T> = Mutex<Option<(usize, T)>>;

/// The neural solvers, each made when it is first needed.
#[derive(Default)]
pub struct Neural {
    four: Ready<Four>,
    five: Ready<Five>,
    /// With the networks that the sizes asked for so far need.
    middle: Mutex<Option<Middle>>,
    /// The long search of the 4x4x4 by tables, if this machine has the memory for it.
    beside: OnceLock<Option<Beside>>,
    /// States a second that the engine of this machine gets through, whether it has a graphics card, and the states that its processor
    /// does in searches for further layers, each measured once.
    pace: Mutex<Option<(f64, bool)>>,
    own: OnceLock<f64>,
}

impl Neural {
    /// What the solver of a size needs, for widths up to those of `effort`.
    pub fn load(&self, size: usize, effort: Effort) -> Result<(), String> {
        match size {
            4 => self.with_four(effort, |_, _, _| Ok(())),
            5 => self.with_five(effort, |_, _| Ok(())),
            6.. => self.with_middle(size, effort, |_, _| Ok(())),
            _ => Err(format!("there is no network for the {size}x{size}x{size}")),
        }
    }

    /// A solution of a cube given as stickers, colours 0 to 5 in the order U R F D L B.
    pub fn solve(&self, size: usize, f: &[u8], effort: Effort, finish: &Finish3) -> Result<Solution, String> {
        let solved = self.solve_once(size, f, effort, finish);
        // A graphics card can be lost on the way, as when its driver is exchanged: then once more, with what this machine has now.
        if solved.is_err() && self.let_go(size) { self.solve_once(size, f, effort, finish) } else { solved }
    }

    /// Forgets the solver of a size if an engine of it no longer answers, and how fast that was.
    fn let_go(&self, size: usize) -> bool {
        fn lost<S>(ready: &Mutex<Option<S>>, is_lost: impl Fn(&S) -> bool) -> bool {
            let mut ready = ready.lock().unwrap_or_else(|x| x.into_inner());
            let lost = ready.as_ref().is_some_and(is_lost);
            if lost {
                *ready = None;
            }
            lost
        }
        let lost = match size {
            4 => lost(&self.four, |r| r.1.is_lost()),
            5 => lost(&self.five, |r| r.1.is_lost()),
            _ => lost(&self.middle, Middle::is_lost),
        };
        if lost {
            *self.pace.lock().unwrap_or_else(|x| x.into_inner()) = None;
        }
        lost
    }

    fn solve_once(&self, size: usize, f: &[u8], effort: Effort, finish: &Finish3) -> Result<Solution, String> {
        match size {
            4 => self.with_four(effort, |four, e, beside| solve4(four, e, beside, f, effort, finish)),
            5 => self.with_five(effort, |five, e| solve5(five, e, &at_home(5, f), effort, finish)),
            6.. => self.with_middle(size, effort, |middle, e| {
                let f = if size % 2 == 1 { at_home(size, f) } else { f.to_vec() };
                let (moves, said) = middle.solve(&Geometry::new(size), &f, e, finish)?;
                strips::clear();
                Ok(Solution::of(moves, said))
            }),
            _ => Err(format!("there is no network for the {size}x{size}x{size}")),
        }
    }

    /// States a second that the engine of this machine gets through, and whether it has a graphics card.
    fn engine(&self) -> Result<(f64, bool), String> {
        let mut pace = self.pace.lock().unwrap_or_else(|x| x.into_inner());
        if pace.is_none() {
            let engine = Engine::open(&Net::read(HALVES)?, 1 << 15)?;
            *pace = Some((best_seen(&table_dir().join("neural-pace.txt"), &engine.name(), engine.speed()?), engine.has_card()));
        }
        Ok(pace.unwrap())
    }

    /// States a second that the searches of a cube may ask the networks about.
    fn pace(&self, size: usize) -> Result<f64, String> {
        // `ANYCUBE_PACE` says it instead of measuring.
        if let Some(p) = std::env::var("ANYCUBE_PACE").ok().and_then(|p| p.parse::<f64>().ok()).filter(|p| *p > 0.0) {
            return Ok(p);
        }
        Ok(self.engine()?.0.min(follows(size)))
    }

    /// The long search of the 4x4x4 by tables, for a solve that has the time for it and a machine with the memory.
    fn beside(&self, effort: Effort) -> Option<&Beside> {
        if effort == Effort::Fast {
            return None;
        }
        self.beside.get_or_init(|| Beside::load().map_err(|e| eprintln!("{e}; the network searches alone")).ok()).as_ref()
    }

    /// How many states the searches of a 4x4x4 or a 5x5x5 may ask about.
    fn states(&self, size: usize, effort: Effort) -> Result<f64, String> {
        Ok(self.pace(size)? * effort.seconds()[0])
    }

    /// States a second that the processor gets through in the searches for further layers.
    fn own(&self) -> f64 {
        *self.own.get_or_init(|| best_seen(&table_dir().join("layers-pace.txt"), &format!("{} threads", rayon::current_num_threads()), Strips::new(true).speed()))
    }

    fn with_four<T>(&self, effort: Effort, work: impl FnOnce(&Four, &four::Effort, Option<&Beside>) -> Result<T, String>) -> Result<T, String> {
        let beside = self.beside(effort);
        let share = if beside.is_none() { 1.0 } else { SHARE[!self.engine()?.1 as usize] };
        let e = four::Effort::of(share * self.states(4, effort)?);
        let mut ready = self.four.lock().unwrap_or_else(|x| x.into_inner());
        if ready.as_ref().is_none_or(|r| r.0 < e.width) {
            let net = Net::read(HALVES)?;
            let engine = Engine::open(&net, e.width + 64)?;
            *ready = Some((e.width, match ready.take() {
                Some((_, four)) => four.with(engine),
                None => Four::new(&net, engine, 6),
            }));
        }
        work(&ready.as_ref().unwrap().1, &e, beside)
    }

    fn with_five<T>(&self, effort: Effort, work: impl FnOnce(&Five, &five::Effort) -> Result<T, String>) -> Result<T, String> {
        let e = five::Effort::of(self.states(5, effort)?);
        let room = e.axes_width.max(e.widest_ring());
        let mut ready = self.five.lock().unwrap_or_else(|x| x.into_inner());
        if ready.as_ref().is_none_or(|r| r.0 < room) {
            let (axes, ring) = (Net::read(AXES)?, Net::read(RING)?);
            let engines = [Engine::open(&axes, room + 64)?, Engine::open(&ring, room + e.starts)?];
            *ready = Some((room, match ready.take() {
                Some((_, five)) => five.with(engines),
                None => Five::new(&axes, &ring, engines),
            }));
        }
        work(&ready.as_ref().unwrap().1, &e)
    }

    fn with_middle<T>(&self, size: usize, effort: Effort, work: impl FnOnce(&Middle, &middle::Effort) -> Result<T, String>) -> Result<T, String> {
        let [more, last] = effort.large();
        let own = if size < 8 { 1.0 } else { self.own() / MODEL[1] };
        let e = middle::Effort::of(size, more * self.pace(size)? / MODEL[0], more * own, last);
        let mut ready = self.middle.lock().unwrap_or_else(|x| x.into_inner());
        if ready.as_ref().is_none_or(|m| !m.has_room(&e)) {
            let (axes, ring) = (Net::read(AXES)?, Net::read(RING)?);
            *ready = Some(match ready.take() {
                Some(middle) => middle.wider(&axes, &ring, &e)?,
                None => Middle::new(&axes, &ring, &e)?,
            });
        }
        let middle = ready.as_mut().unwrap();
        for (n, net) in MERGE {
            // An even cube becomes an odd one with its first step.
            if (n == 7 && size >= 7 || n % 2 == size % 2) && !middle.knows(n) {
                middle.learn(&Net::read(net)?)?;
            }
        }
        work(middle, &e)
    }
}

/// The most states a second that something got through on this machine with this version of the program: `now`, or what `file` has kept.
fn best_seen(file: &Path, engine: &str, now: f64) -> f64 {
    let key = concat!(" v", env!("CARGO_PKG_VERSION"), " ").to_string() + engine;
    let kept = std::fs::read_to_string(file).ok().and_then(|t| t.trim_end().strip_suffix(&key)?.parse::<f64>().ok());
    if kept.is_none_or(|k| k < now) {
        // Where nothing can be written the speed is measured at every start.
        let _ = std::fs::write(file, format!("{now:.0}{key}\n"));
    }
    kept.map_or(now, |k| k.max(now))
}

/// States a second that the rest of a search keeps up with: what the processor does with every state, beside an engine that is faster.
/// Measured with an RTX 3060 on the six cores of a Ryzen 5 5600G.
fn follows(size: usize) -> f64 {
    // Two threads of an x86 processor mostly share a core.
    let cores = rayon::current_num_threads() as f64 * if cfg!(target_arch = "x86_64") { 0.55 } else { 1.0 };
    cores * match size {
        4 => 140_000.0,
        5 => 170_000.0,
        _ => 250_000.0,
    }
}

/// The same cube in the colours of the faces its middles are on. No sticker moves.
fn at_home(n: usize, f: &[u8]) -> Vec<u8> {
    let mut name = [0u8; 6];
    for face in 0..6 {
        name[f[face * n * n + n * n / 2] as usize] = face as u8;
    }
    f.iter().map(|&c| name[c as usize]).collect()
}

/// The best whole solution over the reduced cubes, with what the processor does in so many seconds when it has nothing else to do.
/// On a busy machine that takes longer, and so it does until there is a solution with one move more than all that is ruled out; but not
/// more than four times as long.
pub(super) fn last(list: &[(C3, u8)], seconds: f64, finish: &Finish3) -> Result<Best, String> {
    shorter(list, 0..usize::MAX, usize::MAX, seconds, finish).ok_or_else(|| "no reduced cube that turns of the faces solve".into())
}

/// The same for a caller who has a solution of `known` moves: none if there is no shorter one. Only the totals of `ask` are asked for.
fn shorter(list: &[(C3, u8)], ask: Range<usize>, known: usize, seconds: f64, finish: &Finish3) -> Option<Best> {
    let (threads, begun, spent) = (rayon::current_num_threads(), Instant::now(), cpu_ms());
    let over = move |gap: usize| {
        let t = begun.elapsed().as_secs_f64();
        t >= seconds && (t >= 4.0 * seconds || gap < 2 && (cpu_ms() - spent) / 1e3 >= 0.8 * seconds * threads as f64)
    };
    finish.below(list, ask, known, threads, &over)
}

/// Set when it goes, however that comes about.
struct Ends<'a>(&'a AtomicBool);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

/// The search with the network and, if there are two, the long one by tables at the same time. They find different reduced cubes, and
/// which of those has a short 3x3x3 is luck: together they have about the luck of a network search of four times the width.
fn solve4(four: &Four, e: &four::Effort, beside: Option<&Beside>, f: &[u8], effort: Effort, finish: &Finish3) -> Result<Solution, String> {
    let ([time, more], begun, mut trace, over) = (effort.seconds(), Instant::now(), Trace::default(), AtomicBool::new(false));
    let cube = Cube::from_facelets(&Geometry::new(4).to_string(f))?;
    four.busy(beside.is_some());
    let (ours, found) = std::thread::scope(|s| {
        let other = beside.map(|b| s.spawn(|| b.search(&cube, *finish, SHORTER, 1e3 * time, &over, four.has_card())));
        let ends = Ends(&over);
        let ours = four.reduce(f, e, &mut trace);
        drop(ends);
        // A search that failed has found nothing.
        (ours, other.map_or_else(Found::none, |o| o.join().ok().and_then(Result::ok).unwrap_or_else(Found::none)))
    });
    let ((paths, all), searched) = (ours?, begun.elapsed().as_secs_f64());
    let mut known = found.best.as_ref().map_or(usize::MAX, |b| b.moves.len());
    let (late, rest) = found.cubes().split_at(found.late);
    let mut list: Vec<_> = all.iter().map(|r| (r.small, r.cost)).chain(late.iter().copied()).collect();
    // The other search has asked the rest of its reduced cubes for the totals below `asked`.
    let mut best = shorter(&list, 0..found.asked, known, more, finish);
    known = best.as_ref().map_or(known, |b| b.total);
    if known > found.asked {
        list.extend(rest);
        best = shorter(&list, found.asked..known, known, more, finish).or(best);
    }
    let (moves, front) = match (best, &found.best) {
        (Some(b), _) if b.index < all.len() => {
            let word = four.word(&all[b.index], &paths);
            let front = word.len();
            (word.into_iter().chain(b.moves.iter().map(|&m| m as usize)).collect(), front)
        }
        (Some(b), _) => of_tables(&found.solution(b.index - all.len(), &b.moves)),
        (None, Some(b)) => of_tables(b),
        (None, None) => return Err("no reduced cube that turns of the faces solve".into()),
    };
    let parts = vec![("reduction", front), ("3x3x3", moves.len() - front)];
    Ok(Solution { moves, parts, asked: trace.asked, seconds: [searched, begun.elapsed().as_secs_f64() - searched] })
}

/// The moves of a solution of the other search, and how many of them reduce the cube.
fn of_tables(s: &crate::solver::Solution) -> (Vec<usize>, usize) {
    (s.moves.iter().map(|&m| m as usize).collect(), s.moves.len() - s.lens[3])
}

fn solve5(five: &Five, e: &five::Effort, f: &[u8], effort: Effort, finish: &Finish3) -> Result<Solution, String> {
    let t3: &T3 = finish.t3;
    let odd = Cube5::from_facelets(f)?.c4.wing_parity() == 1;
    let (begun, mut traces) = (Instant::now(), [Trace::default(), Trace::default()]);
    let (first, begins) = five.first(f, odd, e, t3, &mut traces[0])?;
    let (second, all) = five.second(&begins, e, t3, &mut traces[1])?;
    let searched = begun.elapsed().as_secs_f64();
    let list: Vec<_> = all.iter().map(|r| (r.small, r.cost)).collect();
    let best = last(&list, effort.seconds()[1], finish)?;
    let chosen = &all[best.index];
    let mut moves = five.word(chosen, &first, &second);
    let front = first[chosen.first as usize].length as usize;
    let parts = vec![("centres on their axes", front), ("reduction", moves.len() - front), ("3x3x3", best.moves.len())];
    moves.extend(best.moves.iter().map(|&m| m as usize));
    Ok(Solution { moves, parts, asked: traces[0].asked + traces[1].asked, seconds: [searched, begun.elapsed().as_secs_f64() - searched] })
}

/// A width in steps of half a doubling.
pub(super) fn step(width: f64) -> usize {
    (2f64.powf((width.max(1024.0).log2() * 2.0).round() / 2.0) / 64.0).round() as usize * 64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_best_speed_is_kept() {
        let file = std::env::temp_dir().join(format!("anycube-pace-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&file);
        assert_eq!(best_seen(&file, "a card", 500_000.0), 500_000.0);
        assert_eq!(best_seen(&file, "a card", 400_000.0), 500_000.0);
        assert_eq!(best_seen(&file, "a card", 600_000.0), 600_000.0);
        // Another engine says nothing about this one.
        assert_eq!(best_seen(&file, "a processor", 300_000.0), 300_000.0);
        std::fs::remove_file(&file).unwrap();
    }

    #[test]
    fn widths_come_in_steps() {
        assert_eq!(step(131_072.0), 131_072);
        assert_eq!(step(140_000.0), 131_072);
        assert_eq!(step(180_000.0), 185_344);
        assert_eq!(step(3.0), 1024);
    }

    #[test]
    fn colours_follow_the_middles() {
        // A cube turned as a whole: every face has one colour, but not its own.
        let f: Vec<u8> = [3u8, 1, 5, 0, 4, 2].iter().flat_map(|&c| [c; 25]).collect();
        let home: Vec<u8> = (0..6u8).flat_map(|c| [c; 25]).collect();
        assert_eq!(at_home(5, &f), home);
    }

    /// The network alone and with the search by tables, from cubes that are nearly solved to cubes turned at random.
    #[test]
    #[ignore = "needs the tables of the 4x4x4, and 2.5 GB of its long search"]
    fn a_4x4x4_in_both_ways() {
        let (t3, neural, g) = (T3::new(), Neural::default(), Geometry::new(4));
        let far = crate::far3::Far3::load(&t3, crate::far3::usual());
        let finish = Finish3 { t3: &t3, far: &far, two: None };
        for turns in [1, 2, 3, 5, 8, 11, 60] {
            let mut f = g.solved();
            g.apply_seq(&mut f, &(0..turns).map(|i| (i * i * 31 + i * 17 + turns) % g.move_count()).collect::<Vec<_>>());
            for effort in [Effort::Fast, Effort::Normal] {
                let s = neural.solve(4, &f, effort, &finish).unwrap();
                let mut after = f.clone();
                g.apply_seq(&mut after, &s.moves);
                assert!(g.is_solved(&after) && s.parts.iter().map(|p| p.1).sum::<usize>() == s.moves.len());
                assert!(s.moves.len() <= turns.min(43), "{} moves for {turns} turns", s.moves.len());
            }
        }
    }

    /// Cubes that some step of the way finds nearly or wholly done: the searches are then as wide as they get while there is little to look at.
    #[test]
    #[ignore = "needs the tables of the 3x3x3, and minutes without a graphics card"]
    fn easy_cubes() {
        let (t3, neural) = (T3::new(), Neural::default());
        let far = crate::far3::Far3::load(&t3, crate::far3::usual());
        let finish = Finish3 { t3: &t3, far: &far, two: None };
        let solve = |n: usize, word: &[usize], effort: Effort| {
            let (g, mut f) = (Geometry::new(n), Geometry::new(n).solved());
            g.apply_seq(&mut f, word);
            let s = neural.solve(n, &f, effort, &finish).unwrap_or_else(|e| panic!("size {n}, {word:?}: {e}"));
            g.apply_seq(&mut f, &s.moves);
            assert!(g.is_solved(&f) && s.parts.iter().map(|p| p.1).sum::<usize>() == s.moves.len(), "size {n}, {word:?}");
            s.moves.len()
        };
        for n in 5..=9 {
            for turns in 1..=12 {
                let word: Vec<usize> = (0..turns).map(|i| (i * i * 31 + i * 17 + turns) % (18 * (n / 2))).collect();
                let length = solve(n, &word, Effort::Fast);
                // No longer than a cube turned at random.
                assert!(length <= [70, 105, 145, 190, 245][n - 5], "size {n}: {length} moves for {word:?}");
            }
            // Turns of the faces alone: every step before the 3x3x3 has nothing to do.
            assert!(solve(n, &[3, 7, 9, 13], Effort::Normal) <= 4);
        }
        // The middles of the faces are done, and the rest is not.
        let word = Geometry::new(5).parse_moves("Rw2 U Fw2 R Uw2 F Rw2 U R Fw2 D Lw2").unwrap();
        for effort in [Effort::Fast, Effort::Normal, Effort::Deep] {
            assert!(solve(5, &word, effort) < 50);
        }
    }

    #[test]
    fn the_networks_of_the_program_can_be_read() {
        for (bytes, answers) in [(AXES, 36), (RING, 25), (HALVES, 27)] {
            assert_eq!(Net::read(bytes).unwrap().shape[4], answers);
        }
        for (n, bytes) in MERGE {
            assert_eq!(Net::read(bytes).unwrap().get("merge").shorts(), [n as u16]);
        }
    }
}
