//! The 4x4x4 in one search and an ending: from anything to very many
//! different reduced cubes, and the best of them solved as a 3x3x3.

use super::beam::{Near, Path, Search, Settings, Trace};
use super::net::Net;
use super::puzzle::{small_hash, Halves, HalvesState, Puzzle};
use super::Engine;
use crate::c3::C3;
use crate::cuben::Geometry;
use crate::finish3::{solvable, Reader};
use rayon::prelude::*;

pub struct Four {
    halves: Halves,
    near: Near,
    engine: Engine,
    /// For every slot of a wing its sticker and the other one, and the stickers of the centres.
    wings: [(usize, usize); 24],
    centres: [usize; 24],
    /// Where every sticker comes from, by turn.
    from: Vec<[u8; 96]>,
    reader: Reader,
}

/// A reduced cube: the turns to it, by the number of their path, and the 3x3x3 it leaves.
#[derive(Clone, Copy)]
pub struct Reduced {
    pub cost: u8,
    pub path: u32,
    pub small: C3,
}

/// How hard to look.
#[derive(Clone, Debug)]
pub struct Effort {
    pub width: usize,
    /// Levels searched after the first with a reduced cube.
    pub slack: usize,
    /// Ways of every length taken.
    pub ways: usize,
    pub over: f32,
    pub mix: f32,
    pub side: f32,
    /// How much narrower each level is than the next, before the one of so many turns.
    pub ramp: f32,
    pub full: usize,
}

impl Effort {
    /// As wide as so many states asked about allow.
    pub fn of(states: f64) -> Effort {
        // About sixteen levels are full, up to the last with a reduced cube that may be of use. The rest is for what the processor does.
        Effort { width: super::solve::step(states / 22.0), slack: 4, ways: 1_000_000, over: 1.35, mix: 0.5, side: 0.5, ramp: 1.0, full: 0 }
    }
}

impl Four {
    /// The same with another engine.
    pub fn with(self, engine: Engine) -> Four {
        Four { engine, ..self }
    }

    /// `depth`: how many of the last turns the table of states near a reduced cube covers.
    pub fn new(net: &Net, engine: Engine, depth: usize) -> Four {
        let geometry = Geometry::new(4);
        let halves = Halves::new(net);
        let from: Vec<[u8; 96]> = (0..halves.book().count())
            .map(|m| {
                let src = geometry.move_src(halves.book().named(m as u8));
                std::array::from_fn(|i| src[i] as u8)
            })
            .collect();
        // The turns that move a sticker: the same for both stickers of a wing, and for no others.
        let moved = |x: usize| from.iter().enumerate().fold(0u32, |a, (m, f)| a | ((f[x] as usize != x) as u32) << m);
        let wings: [(usize, usize); 24] = std::array::from_fn(|k| {
            let a = net.get("wing").shorts()[k] as usize;
            (a, (0..96).find(|&x| x != a && moved(x) == moved(a)).expect("a wing has two stickers"))
        });
        let near = Near::new(&halves, depth);
        Four {
            near,
            engine,
            wings,
            centres: std::array::from_fn(|k| net.get("centre").shorts()[k] as usize),
            from,
            reader: Reader::new(4),
            halves,
        }
    }

    /// The state of a cube given as 96 stickers, colours 0 to 5 in the order U R F D L B, held in any way.
    pub fn state(&self, f: &[u8]) -> Result<HalvesState, String> {
        let own: [(u8, u8); 24] = self.wings.map(|(a, b)| (f[a], f[b]));
        let mut x = [0u8; 49];
        for (a, &(p, q)) in own.iter().enumerate() {
            // The partner shows the same two colours the other way round.
            x[a] = own.iter().position(|&o| o == (q, p)).ok_or("the wings are not those of a cube")? as u8;
        }
        for (k, &c) in self.centres.iter().enumerate() {
            x[24 + k] = f[c];
        }
        // The parity against the solved cube, where the sticker of every wing shows its face.
        let home: [(u8, u8); 24] = self.wings.map(|(a, b)| ((a / 16) as u8, (b / 16) as u8));
        let at = own.map(|o| home.iter().position(|&h| h == o));
        if at.iter().any(Option::is_none) {
            return Err("the wings are not those of a cube".into());
        }
        let odd = (0..24).flat_map(|i| (i + 1..24).map(move |j| (i, j))).filter(|&(i, j)| at[i] > at[j]).count() % 2;
        x[48] = odd as u8;
        Ok(self.halves.state(&x))
    }

    /// Reduced cubes, the cheapest way to every different 3x3x3 that turns of the faces can solve, shortest first.
    pub fn reduce(&self, f: &[u8], e: &Effort, trace: &mut Trace) -> Result<(Vec<Path>, Vec<Reduced>), String> {
        // Half of all reduced cubes cannot be solved by turns of the faces. If the given one is of those, or near one, others are further away.
        let mut found = (Vec::new(), Vec::new());
        for more in [0, 6, 12, 18] {
            found = self.reduce_to(f, &Effort { slack: e.slack + more, ..e.clone() }, trace)?;
            if !found.1.is_empty() {
                break;
            }
        }
        Ok(found)
    }

    fn reduce_to(&self, f: &[u8], e: &Effort, trace: &mut Trace) -> Result<(Vec<Path>, Vec<Reduced>), String> {
        let search = Search { puzzle: &self.halves, near: &self.near, engine: &self.engine };
        let set = Settings { parts: 1, width: e.width, ramp: e.ramp, full: e.full, over: e.over, mix: e.mix, side: e.side, sight: 0.0, begin: 16, least: 0, slack: e.slack, limit: e.ways };
        let paths = search.run(&[(self.state(f)?, 0)], &set, trace)?;
        let start: [u8; 96] = f.try_into().map_err(|_| "not a 4x4x4")?;
        if std::env::var_os("CUBEN_TRACE").is_some() {
            let by = paths.par_iter().fold(std::collections::BTreeMap::<u8, [usize; 2]>::new, |mut by, p| {
                let end = p.turns().iter().fold(start, |x, &m| self.from[m as usize].map(|k| x[k as usize % 96]));
                let n = by.entry(p.cost).or_default();
                n[1] += 1;
                n[0] += self.reader.read(&end).is_some_and(|c| solvable(&c)) as usize;
                by
            }).reduce(std::collections::BTreeMap::new, |mut a, b| { b.into_iter().for_each(|(k, v)| { let n = a.entry(k).or_default(); n[0] += v[0]; n[1] += v[1]; }); a });
            eprintln!("  solvable of all, by cost: {by:?}");
        }
        let mut all: Vec<(u64, Reduced)> = paths
            .par_iter()
            .enumerate()
            .with_min_len(256)
            .filter_map(|(i, p)| {
                let end = p.turns().iter().fold(start, |x, &m| self.from[m as usize].map(|k| x[k as usize % 96]));
                let small = self.reader.read(&end)?;
                solvable(&small).then(|| (small_hash(&small), Reduced { cost: p.cost, path: i as u32, small }))
            })
            .collect();
        all.par_sort_unstable_by_key(|x| (x.0, x.1.cost, x.1.path));
        all.dedup_by_key(|x| x.0);
        let mut all: Vec<Reduced> = all.into_iter().map(|x| x.1).collect();
        all.par_sort_unstable_by_key(|x| (x.cost, x.path));
        Ok((paths, all))
    }

    /// Whether the processor has other work than the network from now on.
    pub fn busy(&self, yes: bool) {
        self.engine.busy(yes);
    }

    /// Whether a graphics card works on the network.
    pub fn has_card(&self) -> bool {
        self.engine.has_card()
    }

    /// Whether the engine no longer answers.
    pub fn is_lost(&self) -> bool {
        self.engine.is_lost()
    }

    /// The turns to a reduced cube, in the numbering of `cuben::Geometry`.
    pub fn word(&self, r: &Reduced, paths: &[Path]) -> Vec<usize> {
        paths[r.path as usize].turns().iter().map(|&m| self.halves.book().named(m)).collect()
    }
}
