//! Cubes of 6x6x6 and up by a middle that grows: the layers in the middle
//! are made to hold together, two of an even cube and then three at a time,
//! until the cube turns like a 5x5x5 with a thick middle. That is solved as
//! every 5x5x5 is.
//!
//! A layer that is part of the middle is never seen again, and the layers
//! further out need not agree with anything until their turn comes, so a
//! search is free to leave them as it finds them. Each round has two steps:
//! the centres of the block in the middle of every face onto their axes with
//! the wings of the middle layers even, which is the first step of a 5x5x5
//! (of a 4x4x4 if the cube is even), and then `merge.rs`. That has networks
//! for one layer between the face and the middle. The layers that a larger
//! cube has besides follow on the word found for one of them (`strips.rs`).

use super::beam::{Near, Search, Settings, Tails, Trace, LONGEST};
use super::chain::{different, number, trail, widths, Chain, Done, End, Said, Word, DEAREST};
use super::five::{self, Five};
use super::maps::Maps;
use super::merge::{Merge, Mixed};
use super::net::Net;
use super::puzzle::{fold, Axes, AxesState, Book, Puzzle, KEYS};
use super::solve::{last, step};
use super::strips::{Passes, Pieces, Plan, Strips, Way};
use super::Engine;
use crate::cube::Cube;
use crate::cuben::Geometry;
use crate::finish3::Finish3;
use rayon::prelude::*;
use std::time::Instant;

/// The four centres in the middle of every face of an even cube onto faces of one axis, whichever it is, with the wings of the two middle
/// layers in an even permutation: small enough to do without a network.
struct Block {
    book: Book,
    maps: Maps,
    turns: Vec<(u8, bool)>,
}

/// The places whose centre belongs on the second axis, those of the third, and whether the wings are odd.
#[derive(Clone, Copy, Default, PartialEq)]
struct Placed {
    planes: [u32; 2],
    odd: bool,
}

/// The stickers of the 24 centres of a 4x4x4, axis by axis.
fn four() -> [usize; 24] {
    std::array::from_fn(|k| [0, 3, 1, 4, 2, 5][k / 4] * 16 + [5, 6, 9, 10][k % 4])
}

impl Block {
    fn new() -> Block {
        let (g, at) = (Geometry::new(4), four());
        let moves: Vec<[u8; 3]> = (0..27u8).map(|m| [m / 3 % 6, m / 18 + 1, m % 3 + 1]).collect();
        let (book, mut maps) = (Book::plain(moves), Maps::default());
        let turns = (0..book.count())
            .map(|m| {
                let from = g.move_src(book.named(m as u8));
                let [_, layers, power] = book.moves[m];
                (maps.number(std::array::from_fn(|k| at.iter().position(|&x| x == from[at[k]] as usize).expect("centres stay centres") as u8)), layers == 2 && power != 2)
            })
            .collect();
        Block { book, maps, turns }
    }

    /// The state of the stickers of a 4x4x4.
    fn read(f: &[u8]) -> Result<Placed, String> {
        let at = four();
        let plane = |q: u8| at.iter().enumerate().fold(0, |a, (k, &s)| a | ((f[s] % 3 == q) as u32) << k);
        Ok(Placed { planes: [plane(1), plane(2)], odd: Cube::from_facelets(&Geometry::new(4).to_string(f))?.wing_parity() == 1 })
    }
}

impl Puzzle for Block {
    type State = Placed;
    type Word = [u8; LONGEST];
    const BLANK: Self::Word = [0; LONGEST];

    fn book(&self) -> &Book {
        &self.book
    }

    fn step(&self, s: &Placed, m: usize) -> Placed {
        let (map, odd) = self.turns[m];
        Placed { planes: self.maps.of(map, s.planes), odd: s.odd ^ odd }
    }

    fn hash(s: &Placed) -> u64 {
        fold(s.planes[0] as u64 ^ (s.odd as u64) << 30 ^ KEYS[0], s.planes[1] as u64 ^ KEYS[1])
    }

    fn goals(&self) -> Vec<Placed> {
        let eight = |q: usize| 0xFFu32 << (8 * q);
        (0..3).flat_map(|a| (0..3).filter(move |&b| b != a).map(move |b| Placed { planes: [eight(a), eight(b)], odd: false })).collect()
    }

    fn is_goal(&self, s: &Placed) -> bool {
        !s.odd && self.goals().iter().any(|g| g.planes == s.planes)
    }

    fn show(&self, _: &Placed, _: &mut [u32]) {
        unreachable!("there is no network for this step")
    }

    /// Turns of the faces change nothing about a goal.
    fn idle(&self, m: [u8; 3], next: [u8; 3]) -> bool {
        m[0] % 3 == next[0] % 3 && (m[1] == 1 || m[2] == 2)
    }

    fn state(&self, _: &[u8]) -> Placed {
        unreachable!("there is no network for this step")
    }
}

/// The widest level: the network of every step has room for its states, and every core for those of a search of its own.
const WIDEST: usize = 131_072;

/// How further layers are done: where words are looked for, and how the layers follow on them.
#[derive(Clone, Copy, Debug)]
pub struct Further {
    /// States kept on a level of the search for words, in so many searches side by side, for words that differ.
    pub words: usize,
    pub parts: usize,
    pub strips: Passes,
}

/// How hard to look.
#[derive(Clone, Debug)]
pub struct Effort {
    /// States kept on a level: for a block on its axes, for the middle layers of a 6x6x6 or 7x7x7, and for the wings of the last 5x5x5.
    pub block: usize,
    pub join: usize,
    pub ring: usize,
    /// For an even cube and for an odd one, by the layers it has more than those: one, two, and any more.
    pub further: [[Further; 3]; 2],
    /// Cubes that a step begins from: with turns of different widths, and as they come out of the one before.
    pub tries: usize,
    pub starts: usize,
    /// Ways of every length taken from a search, and levels searched after the first with a solution.
    pub ways: usize,
    pub slack: [usize; 2],
    pub over: f32,
    pub mix: f32,
    /// Seconds for the 3x3x3.
    pub last: f64,
}

impl Effort {
    /// For a cube of size `n`: so many times the states that the networks are asked about, and that the processor looks at for further layers,
    /// in a normal solve on an M1 Pro.
    pub fn of(n: usize, net: f64, own: f64, last: f64) -> Effort {
        // A 6x6x6 is little work.
        let wide = |width: f64| step(width * if n == 6 { 2.0 * net } else { net }).min(WIDEST);
        // A search for every core that is as fast as any.
        let keep = if rayon::current_num_threads() < 14 { 8 } else { 16 };
        // Each core needs up to 250 MB for the widest of these.
        let more = |width: f64| Passes { keep, width: step(width * own * 8.0 / keep as f64).min(WIDEST), many: 8 };
        let of = |words: f64, parts: usize, strips: Passes| Further { words: wide(words).max(4096), parts, strips };
        Effort {
            block: wide(16_384.0).max(8192),
            join: wide(if n == 6 { 32_768.0 } else { 16_384.0 }),
            ring: wide(16_384.0),
            further: [
                [of(32_768.0, 4, more(32_768.0)), of(16_384.0, 4, more(32_768.0)), of(8192.0, 8, more(65_536.0))],
                [of(16_384.0, 4, more(32_768.0)), of(16_384.0, 4, more(16_384.0)), of(8192.0, 8, more(32_768.0))],
            ],
            tries: (2 * wide(16_384.0)).min(65_536),
            starts: 16_384,
            ways: 400_000,
            slack: [2, 3],
            over: 1.35,
            mix: 0.4,
            last,
        }
    }

    fn further(&self, n: usize, layers: usize) -> &Further {
        &self.further[n % 2][layers.min(3) - 1]
    }

    /// States that an engine is asked about at once.
    fn room(&self) -> usize {
        let words = self.further.iter().flatten().map(|f| f.words).max().unwrap_or(0);
        self.block.max(self.join).max(self.ring).max(words) + self.tries.max(self.starts) + 64
    }

    /// The last 5x5x5, from the cubes the chain ends with.
    fn five(&self) -> five::Effort {
        five::Effort {
            axes_width: self.block,
            ring_width: self.ring,
            starts: self.starts,
            ways: [self.ways, 6 * self.ring],
            slack: [self.slack[0], 5],
            over: [self.over; 2],
            mix: [self.mix; 2],
            side: [0.0; 2],
            sight: 0.0,
            ramp: [1.0; 2],
            full: [0; 2],
            begin: 20,
        }
    }
}

/// The middle layers of a 6x6x6 or a 7x7x7, with a network.
struct Join {
    puzzle: Merge,
    engine: Engine,
}

pub struct Middle {
    room: usize,
    block: (Block, Near),
    five: Five,
    /// Stickers of the movable centres of a 5x5x5 in the order of the network's cells.
    centres: Vec<usize>,
    joins: Vec<Join>,
    /// Strips of further layers, of even cubes and of odd ones.
    strips: [Strips; 2],
}

/// The cubes that the steps so far end with, each as the one of size `n` with a thick middle that it stands for, in the order of the chain.
struct Inside {
    g: Geometry,
    cubes: Vec<Vec<u8>>,
}

impl Inside {
    fn n(&self) -> usize {
        self.g.n
    }

    /// The same after a step. Turns have the widths they have on the whole cube.
    fn after(&self, ends: &[End]) -> Inside {
        let cubes = ends.par_iter().with_min_len(16).map(|e| {
            let mut f = self.cubes[e.parent as usize].clone();
            e.turns.iter().for_each(|&m| self.g.apply(&mut f, m as usize));
            f
        });
        Inside { g: Geometry::new(self.g.n), cubes: cubes.collect() }
    }

    /// Without the layers that now hold together, but for one in their place.
    fn joined(&self) -> Inside {
        let n = self.n();
        let layers: Vec<usize> = (0..n / 2 - 1).chain([n / 2]).chain(n / 2 + 1 + n % 2..n).collect();
        Inside { g: Geometry::new(layers.len()), cubes: self.cubes.par_iter().with_min_len(64).map(|f| self.g.sub_facelets(f, &layers)).collect() }
    }

    /// The cheapest of every kind of cube that `read` tells apart: with its cost and its number.
    fn starts<S: Send>(&self, costs: &[u8], read: impl Fn(&[u8]) -> Option<(u64, S)> + Sync) -> Vec<(u64, u8, u32, S)> {
        let mut all: Vec<(u64, u8, u32, S)> = self.cubes.par_iter().enumerate().with_min_len(64).filter_map(|(i, f)| read(f).map(|(h, s)| (h, costs[i], i as u32, s))).collect();
        all.par_sort_unstable_by_key(|x| (x.0, x.1, x.2));
        all.dedup_by_key(|x| x.0);
        all
    }
}

impl Middle {
    /// The 5x5x5 and the blocks; `learn` adds the joining of middle layers, for the sizes 6 and 7.
    pub fn new(axes: &Net, ring: &Net, e: &Effort) -> Result<Middle, String> {
        let block = Block::new();
        Ok(Middle {
            room: e.room(),
            block: (Block::new(), Near::new(&block, 5)),
            five: Five::new(axes, ring, [Engine::open(axes, e.room())?, Engine::open(ring, e.room())?]),
            centres: axes.get("centre").shorts().iter().map(|&x| x as usize).collect(),
            joins: Vec::new(),
            strips: [Strips::new(false), Strips::new(true)],
        })
    }

    pub fn learn(&mut self, net: &Net) -> Result<(), String> {
        self.joins.push(Join { puzzle: Merge::new(net), engine: Engine::open(net, self.room)? });
        Ok(())
    }

    /// The same with room for what `e` asks for, and without the networks that were learned.
    pub fn wider(self, axes: &Net, ring: &Net, e: &Effort) -> Result<Middle, String> {
        Ok(Middle { room: e.room(), five: self.five.with([Engine::open(axes, e.room())?, Engine::open(ring, e.room())?]), joins: Vec::new(), ..self })
    }

    /// Whether an engine no longer answers.
    pub fn is_lost(&self) -> bool {
        self.five.is_lost() || self.joins.iter().any(|j| j.engine.is_lost())
    }

    /// Whether the engines have room for what `e` asks for.
    pub fn has_room(&self, e: &Effort) -> bool {
        self.room >= e.room()
    }

    /// Whether there is a network for the middle layers of a cube of size `n`.
    pub fn knows(&self, n: usize) -> bool {
        self.joins.iter().any(|j| j.puzzle.n == n)
    }

    /// The middle of a cube grown until the cube turns like a 5x5x5: the ways there, and the 5x5x5 that each leaves.
    fn grown(&self, g: &Geometry, f: &[u8], e: &Effort, said: &mut Said, mut lap: impl FnMut(&mut Said, usize, usize)) -> Result<(Chain, Inside), String> {
        let (mut chain, mut inside) = (Chain::new(), Inside { g: Geometry::new(g.n), cubes: vec![f.to_vec()] });
        while inside.n() > 5 {
            let n = inside.n();
            if n > 7 {
                inside = self.further(&inside, &mut chain, e, said)?;
            } else {
                inside = if n == 6 { self.block(&inside, &mut chain, e)? } else { self.axes(&inside, &mut chain, e, e.tries, said)? };
                let (low, ends) = self.join(&inside, &chain.costs(), [e.join, 1], 0, e, said)?;
                inside = self.taken(&inside, &mut chain, ends, low, "joined");
            }
            inside = inside.joined();
            lap(said, n, chain.least);
        }
        Ok((chain, inside))
    }

    /// Solves a cube given by its stickers (faces U R F D L B, row by row), with the middles at home if it has any.
    pub fn solve(&self, g: &Geometry, f: &[u8], e: &Effort, finish: &Finish3) -> Result<(Vec<usize>, Said), String> {
        let (mut said, mut clock) = (Said::default(), Instant::now());
        let mut lap = |said: &mut Said, what: &'static str, size: usize, turns: usize| {
            said.steps.push(Done { what, size, turns, seconds: clock.elapsed().as_secs_f64() });
            clock = Instant::now();
        };
        let (mut chain, mut inside) = self.grown(g, f, e, &mut said, |said, n, turns| lap(said, "middle", n, turns))?;
        inside = self.axes(&inside, &mut chain, e, e.starts, &mut said)?;
        lap(&mut said, "centres on their axes", 5, chain.least);
        let costs = chain.costs();
        let begins = inside.cubes.par_iter().enumerate().with_min_len(64).filter_map(|(i, f)| self.five.begin(f, costs[i], i as u32)).collect();
        let mut trace = Trace::default();
        let (paths, all) = self.five.second(&Five::cheapest(begins, usize::MAX), &e.five(), finish.t3, &mut trace)?;
        said.asked += trace.asked;
        let found = clock.elapsed().as_secs_f64();
        let list: Vec<_> = all.iter().map(|r| (r.small, r.cost)).collect();
        let best = last(&list, e.last, finish)?;
        let end = &all[best.index];
        let mut turns = chain.word(end.first as usize);
        turns.extend(paths[end.second as usize].turns().iter().map(|&m| self.five.ring.book().named(m)));
        said.steps.push(Done { what: "reduction", size: 5, turns: turns.len(), seconds: found });
        turns.extend(best.moves.iter().map(|&m| m as usize));
        said.steps.push(Done { what: "3x3x3", size: 3, turns: turns.len(), seconds: clock.elapsed().as_secs_f64() - found });
        let mut y = f.to_vec();
        g.apply_seq(&mut y, &turns);
        if g.is_solved(&y) { Ok((turns, said)) } else { Err("the turns found do not solve the cube".into()) }
    }

    /// The block of an even cube, which nothing has been done for yet.
    fn block(&self, inside: &Inside, chain: &mut Chain, e: &Effort) -> Result<Inside, String> {
        let (low, words) = self.by_block(inside)?;
        Ok(self.taken(inside, chain, widths(&words, inside.n() / 2 - 1, e.tries), low, &format!("block, {} ways", words.len())))
    }

    /// All the short ways for it.
    fn by_block(&self, inside: &Inside) -> Result<(usize, Vec<Word>), String> {
        let (n, (puzzle, near)) = (inside.n(), &self.block);
        let start = Block::read(&inside.g.sub_facelets(&inside.cubes[0], &[0, n / 2 - 1, n / 2, n - 1]))?;
        let ways = Tails { puzzle, near }.ways(start, 3, 4);
        let low = ways.iter().map(Vec::len).min().ok_or("no way for the block")?;
        let mut words: Vec<Word> = ways.iter().map(|w| ((w.len() - low) as u8, 0, w.iter().map(|&m| puzzle.book.moves[m as usize]).collect())).collect();
        words.sort_by_key(|w| w.0);
        Ok((low, words))
    }

    /// The block of an odd cube, from all the cubes that the chain ends with, and at most so many cubes after it.
    fn axes(&self, inside: &Inside, chain: &mut Chain, e: &Effort, most: usize, said: &mut Said) -> Result<Inside, String> {
        let (low, words) = self.by_axes(inside, &chain.costs(), e, most, said)?;
        Ok(self.taken(inside, chain, widths(&words, inside.n() / 2 - 1, most), low, &format!("block, {} ways", words.len())))
    }

    /// At most `most` ways for it, from cubes with such costs.
    fn by_axes(&self, inside: &Inside, costs: &[u8], e: &Effort, most: usize, said: &mut Said) -> Result<(usize, Vec<Word>), String> {
        let (n, puzzle, five) = (inside.n(), &self.five.axes, Geometry::new(5));
        let h = n / 2;
        let layers = [0, h - 1, h, h + 1, n - 1];
        let starts = inside.starts(costs, |f| {
            let x = five.reframe(&inside.g.sub_facelets(f, &layers), &[]);
            let mut raw = [0u8; 146];
            self.centres.iter().enumerate().for_each(|(k, &s)| raw[48 * (x[s] % 3) as usize + k] = 1);
            let odd = Cube::from_facelets(&Geometry::new(4).to_string(&five.sub_facelets(&x, &[0, 1, 3, 4]))).is_ok_and(|c| c.wing_parity() == 1);
            raw[144 + odd as usize] = 1;
            let x = puzzle.state(&raw);
            Some((Axes::hash(&x), x))
        });
        let list: Vec<(AxesState, u8)> = starts.iter().map(|x| (x.3, x.1)).collect();
        let set = Settings { parts: 1, width: e.block, ramp: 1.0, full: 0, over: e.over, mix: e.mix, side: 0.0, sight: 0.0, begin: 0, least: 0, slack: e.slack[0], limit: e.ways };
        let mut trace = Trace::default();
        let paths = Search { puzzle, near: &self.five.axes_near, engine: &self.five.axes_engine }.run(&list, &set, &mut trace)?;
        said.asked += trace.asked;
        let low = paths.iter().map(|p| p.cost).min().ok_or("no way for the block")?;
        say(|| format!("{n}: {} starts, ways {:?}, {:.2?} s", list.len(), trace.ways, trace.clock));
        let moves = &puzzle.book().moves;
        let word = |p: &super::beam::Path| (p.cost - low, starts[p.start as usize].2, p.turns().iter().map(|&m| moves[m as usize]).collect());
        Ok((low as usize, different(&paths, most, |p| trail(p, moves)).iter().map(|&i| word(&paths[i as usize])).collect()))
    }

    /// Ways to make the middle layers of 6x6x6 or 7x7x7 cubes with such costs hold together: by searches of so many states a level, all
    /// together, and so many of them. `least`: the turns that a way has to have.
    fn join(&self, inside: &Inside, costs: &[u8], [width, parts]: [usize; 2], least: usize, e: &Effort, said: &mut Said) -> Result<(usize, Vec<End>), String> {
        let (n, odd) = (inside.n(), inside.n() % 2 == 1);
        let Join { puzzle, engine } = self.joins.iter().find(|j| j.puzzle.n == n).ok_or("no network for the middle layers of this size")?;
        let starts = inside.starts(costs, |f| {
            let x = if odd { puzzle.read(&inside.g.reframe(f, &[])) } else { puzzle.read(f) }?;
            Some((Merge::hash(&x), x))
        });
        let list: Vec<(Mixed, u8)> = starts.iter().map(|x| (x.3, x.1)).collect();
        let (mut trace, mut paths) = (Trace::default(), Vec::new());
        // A narrow search can lose its way. If what a state says itself weighs more or less it takes another one.
        for mix in [1.0, 0.75, 1.25, 0.5].map(|x| x * e.mix) {
            let set = Settings { parts, width, ramp: 1.0, full: 0, over: e.over, mix, side: 0.0, sight: 0.0, begin: 0, least, slack: e.slack[1], limit: e.ways };
            paths = Search { puzzle, near: &Near::none(), engine }.run(&list, &set, &mut trace)?;
            if !paths.is_empty() {
                break;
            }
            say(|| format!("{n}: no way with a share of {mix}"));
        }
        said.asked += trace.asked;
        let low = paths.iter().map(|p| p.cost).min().ok_or("no way for the middle layers")?;
        say(|| format!("{n}: {} starts, ways {:?}, {:.2?} s", list.len(), trace.ways, trace.clock));
        let moves = &puzzle.book().moves;
        // Of every search as many as of the others.
        let mut left = vec![e.starts / parts; parts];
        let mut some = different(&paths, usize::MAX, |p| trail(p, moves));
        some.retain(|&i| {
            let left = &mut left[paths[i as usize].start as usize % parts];
            let keep = *left > 0;
            *left -= keep as usize;
            keep
        });
        let end = |&i: &u32| {
            let p = &paths[i as usize];
            let turn = |&m: &u8| { let [face, width, power] = moves[m as usize].map(usize::from); number(face, width, power) };
            End { cost: p.cost - low, parent: starts[p.start as usize].2, turns: p.turns().iter().map(turn).collect() }
        };
        Ok((low as usize, some.par_iter().with_min_len(256).map(end).collect()))
    }

    /// Both steps for a cube with more layers between the face and the middle than a network knows: the middle with one of them, whichever is
    /// best, and the others on the word found.
    fn further(&self, inside: &Inside, chain: &mut Chain, e: &Effort, said: &mut Said) -> Result<Inside, String> {
        let (n, h) = (inside.n(), inside.n() / 2);
        let (small, between, strips) = (Geometry::new(6 + n % 2), 1..h - 1, &self.strips[n % 2]);
        let how = e.further(n, between.len() - 1);
        let (costs, most) = (chain.costs(), e.tries.min(2 * how.words) / between.len());
        let (_, mut words) = if n % 2 == 0 { self.by_block(inside)? } else { self.by_axes(inside, &costs, e, most, said)? };
        words.truncate(most);
        // For every layer the cube that it makes with the face and the middle, after each of these words.
        let begun: Vec<(usize, End)> = between.clone().flat_map(|k| widths(&words, 2, most).into_iter().map(move |e| (k, e))).collect();
        let cubes = begun.par_iter().with_min_len(64).map(|(k, e)| {
            let layers: Vec<usize> = [0, *k].into_iter().chain(h - 1..=h + n % 2).chain([n - 1 - k, n - 1]).collect();
            let mut f = inside.g.sub_facelets(&inside.cubes[e.parent as usize], &layers);
            e.turns.iter().for_each(|&m| small.apply(&mut f, m as usize));
            f
        });
        let (small, spent): (Inside, Vec<u8>) = (Inside { cubes: cubes.collect(), g: small }, begun.iter().map(|b| b.1.cost).collect());
        // The words of both steps as what the layers do, and the strips of the cubes they begin from.
        let of: Vec<Vec<Pieces>> = inside.cubes.iter().map(|f| between.clone().map(|k| Strips::read(f, n, k)).collect()).collect();
        let turn = |&m: &u16| [m / 3 % 6, m / 18 + 1, m % 3 + 1].map(|x| x as u8);
        let mut ways: Vec<(usize, Way)> = Vec::new();
        // On a cube that is nearly solved the shortest words may leave the other layers too few chances: then longer ones.
        for least in [0, 30, 50, 70] {
            let (_, ends) = self.join(&small, &spent, [how.words, how.parts], least, e, said)?;
            let mut words: Vec<Way> = ends.par_iter().with_min_len(64).map(|end| {
                let (k, before) = &begun[end.parent as usize];
                Way { base: before.parent, spent: costs[before.parent as usize] as usize, plan: Plan::new(h, *k, before.turns.iter().chain(end.turns.iter()).map(turn)) }
            }).collect();
            words.par_sort_by_cached_key(|w| (w.base, w.plan.key(), w.plan.cost()));
            words.dedup_by_key(|w| (w.base, w.plan.key()));
            say(|| format!("{n}: {} different words, from {} turns", words.len(), words.iter().map(|w| w.spent + w.plan.cost()).min().unwrap_or(0)));
            ways = strips.fill(words, &of, &how.strips).into_iter().map(|w| (w.spent + w.plan.cost(), w)).collect();
            if !ways.is_empty() {
                break;
            }
        }
        let low = ways.iter().map(|w| w.0).min().ok_or("no way for the further layers")?;
        let ends = ways.iter().filter(|w| w.0 < low + DEAREST).map(|(cost, w)| End { cost: (cost - low) as u8, parent: w.base, turns: w.plan.turns() }).collect();
        Ok(self.taken(inside, chain, ends, low, "joined with further layers"))
    }

    /// The cubes after a step, which goes to the end of the chain.
    fn taken(&self, inside: &Inside, chain: &mut Chain, ends: Vec<End>, low: usize, what: &str) -> Inside {
        let next = inside.after(&ends);
        chain.add(ends, low);
        say(|| format!("{}: {what}, {} cubes, {} turns so far", inside.n(), next.cubes.len(), chain.least));
        next
    }
}

/// Says what a step came to, if it is asked for.
fn say(what: impl FnOnce() -> String) {
    if std::env::var_os("CUBEN_TRACE").is_some() {
        eprintln!("  {}", what());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cube after random turns of any width.
    fn mixed(n: usize, turns: usize, seed: u64) -> Vec<u8> {
        let g = Geometry::new(n);
        let (mut f, mut x) = (g.solved(), seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        for _ in 0..turns {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            g.apply(&mut f, (x >> 33) as usize % g.move_count());
        }
        f
    }

    #[test]
    fn the_block_of_an_even_cube_comes_onto_its_axes() {
        let puzzle = Block::new();
        let near = Near::new(&puzzle, 4);
        let g = Geometry::new(4);
        for seed in 1..4 {
            let f = mixed(4, 60, seed);
            let start = Block::read(&f).unwrap();
            let ways = Tails { puzzle: &puzzle, near: &near }.ways(start, 1, 5);
            assert!(!ways.is_empty());
            let least = ways.iter().map(Vec::len).min().unwrap();
            for w in &ways {
                assert!(w.len() <= least + 1);
                let mut y = f.clone();
                g.apply_seq(&mut y, &w.iter().map(|&m| puzzle.book.named(m)).collect::<Vec<usize>>());
                let end = Block::read(&y).unwrap();
                // Both faces of an axis show the two colours of one axis, whichever it is.
                let axis = |k: usize| four()[8 * k..8 * k + 8].iter().map(|&s| y[s] % 3).collect::<Vec<u8>>();
                assert!((0..3).all(|k| axis(k).iter().all(|&c| c == axis(k)[0])) && !end.odd);
            }
            // None is there twice.
            let mut all = ways.clone();
            all.sort();
            all.dedup();
            assert_eq!(all.len(), ways.len());
        }
    }

    #[test]
    fn the_middle_grows_until_a_cube_turns_like_a_5x5x5() {
        let net = |bytes: &[u8]| Net::read(bytes).unwrap();
        let (axes, ring) = (net(include_bytes!("nets/axes5.net")), net(include_bytes!("nets/ring5.net")));
        let strips = Passes { keep: 4, width: 1024, many: 2 };
        let e = Effort { block: 1024, join: 4096, ring: 1024, further: [[Further { words: 2048, parts: 2, strips }; 3]; 2], tries: 1024, starts: 512, ways: 10_000, ..Effort::of(8, 0.1, 0.1, 0.0) };
        let mut middle = Middle::new(&axes, &ring, &e).unwrap();
        middle.learn(&net(include_bytes!("nets/merge6.net"))).unwrap();
        middle.learn(&net(include_bytes!("nets/merge7.net"))).unwrap();
        for n in [6, 8, 11] {
            let (g, f, mut sizes) = (Geometry::new(n), mixed(n, 40 * n, n as u64), Vec::new());
            let f = if n % 2 == 1 { g.reframe(&f, &[]) } else { f };
            let (chain, inside) = middle.grown(&g, &f, &e, &mut Said::default(), |_, n, _| sizes.push(n)).unwrap();
            assert_eq!(sizes, [vec![n], (7..n).rev().filter(|k| k % 2 == 1).collect()].concat());
            let costs = chain.costs();
            assert!(!costs.is_empty() && costs.len() == inside.cubes.len() && costs.contains(&0));
            for (i, x) in inside.cubes.iter().enumerate().step_by(1 + costs.len() / 20) {
                let word = chain.word(i);
                assert_eq!(word.len(), chain.least + costs[i] as usize);
                let mut y = f.clone();
                g.apply_seq(&mut y, &word);
                // Whichever layer of the middle is looked at, the cube is the same.
                assert!((2..n - 2).all(|m| g.sub_facelets(&y, &[0, 1, m, n - 2, n - 1]) == *x));
            }
        }
    }
}
