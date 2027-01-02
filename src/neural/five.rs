//! The 5x5x5 in two searches and an ending: all centres on their axes with an
//! even permutation of the wings, then reduced, then the best of very many
//! different reduced cubes solved as a 3x3x3.

use super::beam::{Near, Path, Search, Settings, Trace, LONGEST};
use super::net::Net;
use super::puzzle::{small_hash, Axes, AxesState, Puzzle, Ring, RingState};
use super::Engine;
use crate::c3::{C3, T3};
use crate::cube::Cube;
use crate::cuben::Geometry;
use crate::finish3::solvable;
use rayon::prelude::*;

/// What a turn does to the slots of the wings, to the sides of the middle edges, and to the movable centres.
struct Turn {
    wings: [u8; 24],
    sides: [u8; 24],
    centres: [u8; 48],
    /// The turn of the 3x3x3 made of corners, middle edges and middles.
    small: u8,
}

/// The pieces of a 5x5x5 that the second step looks at: a wing and a side of a middle edge that belong beside each other have the same
/// code, and a centre is whether it shows U, R or F.
#[derive(Clone, Copy)]
struct Pieces {
    wings: [u8; 24],
    sides: [u8; 24],
    centres: u64,
    small: C3,
}

pub struct Five {
    pub axes: Axes,
    pub ring: Ring,
    pub(super) axes_near: Near,
    ring_near: Near,
    pub(super) axes_engine: Engine,
    ring_engine: Engine,
    /// Stickers of the slots: the one that names a wing and its other one, the same for the sides, and the centres.
    places: [Vec<usize>; 5],
    turns: Vec<Turn>,
    geometry: Geometry,
}

/// A reduced cube: the turns to it, by the first step and by the second, and the 3x3x3 it leaves.
#[derive(Clone, Copy)]
pub struct Reduced {
    pub cost: u8,
    pub first: u32,
    pub second: u32,
    pub small: C3,
}

/// How hard to look.
#[derive(Clone, Debug)]
pub struct Effort {
    pub axes_width: usize,
    pub ring_width: usize,
    /// First steps taken into the second one.
    pub starts: usize,
    /// Ways of every length taken from each search.
    pub ways: [usize; 2],
    pub slack: [usize; 2],
    pub over: [f32; 2],
    pub mix: [f32; 2],
    pub side: [f32; 2],
    pub sight: f32,
    /// How much narrower each level is than the next, before the one of so many turns.
    pub ramp: [f32; 2],
    pub full: [usize; 2],
    /// Turns of the shortest reduced cube that is looked for.
    pub begin: usize,
}

impl Effort {
    /// As wide as so many states asked about allow.
    pub fn of(states: f64) -> Effort {
        // For every state of the widest level of the first step the two are asked about 30.
        let axes = super::solve::step(states / 30.0);
        Effort {
            axes_width: axes,
            ring_width: axes * 3 / 8,
            starts: 40_000,
            ways: [1_000_000, 400_000],
            slack: [2, 5],
            over: [1.35; 2],
            mix: [0.4; 2],
            side: [0.0; 2],
            sight: 0.0,
            ramp: [1.0, 0.95],
            full: [0, 44],
            begin: 40,
        }
    }

    /// The widest level of the second step.
    pub fn widest_ring(&self) -> usize {
        (self.ring_width as f32 * self.ramp[1].powi(-(self.full[1] as i32 - 15))) as usize
    }
}

impl Five {
    /// The same with other engines.
    pub fn with(self, engines: [Engine; 2]) -> Five {
        let [axes_engine, ring_engine] = engines;
        Five { axes_engine, ring_engine, ..self }
    }

    /// Whether an engine no longer answers.
    pub fn is_lost(&self) -> bool {
        self.axes_engine.is_lost() || self.ring_engine.is_lost()
    }

    pub fn new(axes: &Net, ring: &Net, engines: [Engine; 2]) -> Five {
        let geometry = Geometry::new(5);
        let list = |name: &str| -> Vec<usize> { ring.get(name).shorts().iter().map(|&x| x as usize).collect() };
        let places = ["wing", "wing2", "side", "side2", "centre"].map(list);
        let (axes, ring) = (Axes::new(axes), Ring::new(ring));
        let turns = (0..36)
            .map(|m| {
                let from = geometry.move_src(m);
                let slots = |at: &[usize]| at.iter().map(|&x| at.iter().position(|&y| y == from[x] as usize).expect("turns keep the slots") as u8).collect::<Vec<u8>>();
                Turn {
                    wings: slots(&places[0]).try_into().unwrap(),
                    sides: slots(&places[2]).try_into().unwrap(),
                    centres: slots(&places[4]).try_into().unwrap(),
                    small: (m % 18) as u8,
                }
            })
            .collect();
        let (axes_near, ring_near) = (Near::new(&axes, 5), Near::new(&ring, 6));
        let [axes_engine, ring_engine] = engines;
        Five { axes, ring, axes_near, ring_near, axes_engine, ring_engine, places, turns, geometry }
    }

    /// The pieces of a cube given as stickers whose middles are at home.
    fn pieces(&self, f: &[u8]) -> Result<Pieces, String> {
        let code = |a: &[usize], b: &[usize]| std::array::from_fn(|k| f[a[k]] * 6 + f[b[k]]);
        let small = Cube::from_small_facelets(&self.geometry.to_string(&self.geometry.sub_facelets(f, &[0, 2, 4])))?;
        Ok(Pieces {
            wings: code(&self.places[0], &self.places[1]),
            sides: code(&self.places[2], &self.places[3]),
            centres: self.places[4].iter().enumerate().fold(0, |a, (k, &c)| a | ((f[c] < 3) as u64) << k),
            small: C3::from_cube(&small).ok_or("the corners and middle edges are not a 3x3x3")?,
        })
    }

    fn turned(&self, p: &Pieces, t3: &T3, turns: impl Iterator<Item = usize>) -> Pieces {
        let mut p = *p;
        for m in turns {
            let t = &self.turns[m];
            p.wings = std::array::from_fn(|k| p.wings[t.wings[k] as usize]);
            p.sides = std::array::from_fn(|k| p.sides[t.sides[k] as usize]);
            p.centres = (0..48).fold(0, |a, k| a | (p.centres >> t.centres[k] & 1) << k);
            p.small = p.small.mul(t3.turn(t.small as usize));
        }
        p
    }

    /// The state of the second step: which side every wing belongs beside.
    fn ring_state(p: &Pieces) -> RingState {
        let mut at = [0u8; 36];
        for (v, &c) in p.sides.iter().enumerate() {
            at[c as usize] = v as u8;
        }
        RingState { wings: p.wings.map(|c| at[c as usize]), centres: p.centres }
    }

    fn axes_state(&self, f: &[u8], odd: bool) -> AxesState {
        let mut x = [0u8; 146];
        for (k, &c) in self.places[4].iter().enumerate() {
            x[48 * (f[c] % 3) as usize + k] = 1;
        }
        x[144 + odd as usize] = 1;
        self.axes.state(&x)
    }

    /// First steps of a cube with its middles at home, the cheapest to every different state of the second step, shortest first.
    pub fn first(&self, f: &[u8], odd: bool, e: &Effort, t3: &T3, trace: &mut Trace) -> Result<(Vec<Path>, Vec<Begin>), String> {
        let search = Search { puzzle: &self.axes, near: &self.axes_near, engine: &self.axes_engine };
        let set = Settings { parts: 1, width: e.axes_width, ramp: e.ramp[0], full: e.full[0], over: e.over[0], mix: e.mix[0], side: e.side[0], sight: 0.0, begin: 14, least: 0, slack: e.slack[0], limit: e.ways[0] };
        let paths = search.run(&[(self.axes_state(f, odd), 0)], &set, trace)?;
        let from = self.pieces(f)?;
        let words: Vec<(u8, Vec<usize>)> = paths.iter().map(|p| (p.cost, p.turns().iter().map(|&m| self.axes.book().named(m)).collect())).collect();
        Ok((paths, self.begins(&from, &words, e.starts, t3)))
    }

    /// The different states that first steps lead to, each with the cheapest of them.
    fn begins(&self, from: &Pieces, words: &[(u8, Vec<usize>)], most: usize, t3: &T3) -> Vec<Begin> {
        let all = words.par_iter().enumerate().with_min_len(256).map(|(i, (cost, word))| {
            let p = self.turned(from, t3, word.iter().copied());
            Begin { cost: *cost, path: i as u32, state: Five::ring_state(&p), small: p.small }
        });
        Five::cheapest(all.collect(), most)
    }

    /// One of every state, the cheapest first: two ways to a state may leave different corners, but that says nothing about the next step.
    pub(super) fn cheapest(mut all: Vec<Begin>, most: usize) -> Vec<Begin> {
        all.par_sort_unstable_by_key(|b| (Ring::hash(&b.state), b.cost, b.path));
        all.dedup_by_key(|b| Ring::hash(&b.state));
        all.par_sort_unstable_by_key(|b| (b.cost, b.path));
        all.truncate(most);
        all
    }

    /// A cube given as stickers whose first step is done, if turns can solve it: as the second step begins from it. Its middles may be on
    /// any faces.
    pub(super) fn begin(&self, f: &[u8], cost: u8, path: u32) -> Option<Begin> {
        let p = self.pieces(&self.geometry.reframe(f, &[])).ok()?;
        solvable(&p.small).then(|| Begin { cost, path, state: Five::ring_state(&p), small: p.small })
    }

    /// Reduced cubes from the first steps, the cheapest way to every different 3x3x3, shortest first.
    pub fn second(&self, begins: &[Begin], e: &Effort, t3: &T3, trace: &mut Trace) -> Result<(Vec<Path>, Vec<Reduced>), String> {
        let search = Search { puzzle: &self.ring, near: &self.ring_near, engine: &self.ring_engine };
        let set = Settings { parts: 1, width: e.ring_width, ramp: e.ramp[1], full: e.full[1], over: e.over[1], mix: e.mix[1], side: e.side[1], sight: e.sight, begin: e.begin, least: 0, slack: e.slack[1], limit: e.ways[1] };
        let starts: Vec<(RingState, u8)> = begins.iter().map(|b| (b.state, b.cost)).collect();
        let paths = search.run(&starts, &set, trace)?;
        let small: Vec<u8> = (0..self.ring.book().count()).map(|m| self.turns[self.ring.book().named(m as u8)].small).collect();
        let mut all: Vec<(u64, Reduced)> = paths
            .par_iter()
            .enumerate()
            .with_min_len(256)
            .map(|(i, p)| {
                let c = p.turns().iter().fold(begins[p.start as usize].small, |c, &m| c.mul(t3.turn(small[m as usize] as usize)));
                (small_hash(&c), Reduced { cost: p.cost, first: begins[p.start as usize].path, second: i as u32, small: c })
            })
            .collect();
        all.par_sort_unstable_by_key(|x| (x.0, x.1.cost, x.1.second));
        all.dedup_by_key(|x| x.0);
        let mut all: Vec<Reduced> = all.into_iter().map(|x| x.1).collect();
        all.par_sort_unstable_by_key(|x| (x.cost, x.second));
        Ok((paths, all))
    }

    /// The turns to a reduced cube, in the numbering of `cuben::Geometry`.
    pub fn word(&self, r: &Reduced, first: &[Path], second: &[Path]) -> Vec<usize> {
        let (a, b) = (self.axes.book(), self.ring.book());
        let front = first[r.first as usize].turns().iter().map(|&m| a.named(m));
        front.chain(second[r.second as usize].turns().iter().map(|&m| b.named(m))).collect()
    }
}

/// A state for the second step, the turns spent on it, and the 3x3x3 of its corners and middle edges.
#[derive(Clone, Copy)]
pub struct Begin {
    pub cost: u8,
    pub path: u32,
    pub state: RingState,
    pub small: C3,
}

/// Mean length of the best whole solution if the 3x3x3 left by every reduced cube is as far from solved as one drawn at random.
pub fn expected(costs: impl Iterator<Item = u8>) -> f64 {
    const POSITIONS: [f64; 21] = [
        1.0, 18.0, 243.0, 3240.0, 43239.0, 574908.0, 7618438.0, 100803036.0, 1332343288.0, 17596479795.0, 232248063316.0, 3063288809012.0,
        40374425656248.0, 531653418284628.0, 6989320578825358.0, 91365146187124313.0, 1.1e18, 1.2e19, 2.9e19, 1.5e18, 4.9e8,
    ];
    let mut count = [0u32; 128];
    costs.for_each(|c| count[c as usize] += 1);
    let low = count.iter().position(|&n| n > 0).unwrap_or(0);
    let within = |k: usize| (POSITIONS[..=k.min(20)].iter().sum::<f64>() / 4.3252e19).min(1.0 - 1e-12);
    let (mut mean, mut before) = (0.0, 1.0);
    for total in low..low + 22 {
        let none: f64 = (low..=total).map(|c| count[c] as f64 * (-within(total - c)).ln_1p()).sum();
        mean += total as f64 * (before - none.exp());
        before = none.exp();
    }
    mean
}

const _: () = assert!(LONGEST >= 48);
