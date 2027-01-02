//! Turns whose width is free.
//!
//! The rings of centres are brought onto their axes from the middle
//! outwards, and the rows of a ring formed from its middle to its ends. What
//! is done does not see how deep every turn goes:
//!
//! - a turn that does not reach a ring is the same turn for it, and for the
//!   rings inside it, whatever its width;
//! - while a ring is done, half turns of any depth leave it done, and on the
//!   first axis so do all turns about that axis. In the step that forms the
//!   places `b` of the rows of ring `a`, such a turn that reaches the ring
//!   but not the places `b` may be as deep as just before them: it is the
//!   same for these and for those nearer the middle of the row.
//!
//! So every turn keeps the range of widths that are the same for all that is
//! done, and only the next step that sees a difference decides. Every turn
//! that is open then doubles the cubes that the step can begin from, at no
//! cost, and its search starts from those that look nearest to its end.
//!
//! On the second axis a turn may not take the centres of the first one off
//! their faces: only half turns are free, and the turns about that axis.

use super::{Cand, Staging, Step};
use crate::cuben::Geometry;
use crate::nnn::SolverN;
use crate::{stage6, stage7};
use rayon::prelude::*;

/// A turn and the widths that are all the same for what is done.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Turn {
    /// Face (URFDLB) x 3 + power.
    turn: u8,
    least: u8,
    most: u8,
}

impl Turn {
    /// A turn of a step: `small` as the small cube of the step has it, whose turns are `depths` layers deep on the cube. `done`: the
    /// rings further in are done just before it (a step may take them apart for a while).
    pub(super) fn new(small: u8, step: &Step, depths: &[usize], pass: usize, done: bool) -> Turn {
        let (turn, class) = (small % 18, small as usize / 18);
        let least = depths[class] as u8;
        // R and L are the faces of the first axis.
        let (half, about) = (turn % 3 == 1, turn / 3 % 3 == 1);
        let rows = !matches!(step, Step::Faces(..));
        let most = match class {
            0 if pass == 0 || half || about => step.ring() as u8,
            1 if rows && done && (half || pass == 0 && about) => depths[2] as u8 - 1,
            _ => least,
        };
        Turn { turn, least, most }
    }

    /// The turn of the cube, as narrow as it may be.
    pub(super) fn named(self) -> usize {
        self.turn as usize + 18 * (self.least as usize - 1)
    }

    /// Whether a step that sees a difference between turns of up to `cut` layers and deeper ones has a choice.
    fn open(self, cut: usize) -> bool {
        (self.least as usize..self.most as usize).contains(&cut)
    }

    fn decided(self, cut: usize, deeper: bool) -> Turn {
        if deeper { Turn { least: cut as u8 + 1, ..self } } else { Turn { most: cut as u8, ..self } }
    }
}

/// A cube to begin a step from: the one carried that it is made of, and which of its last open turns go deeper (bit 0: the last).
pub(super) struct Start {
    pub(super) cand: usize,
    pub(super) deeper: u32,
}

/// The turns of a word with the widths decided for a step: (its cuts, which of the open turns go deeper).
pub(super) fn decided(word: &[Turn], cuts: [usize; 2], deeper: u32) -> Vec<Turn> {
    let mut out = word.to_vec();
    let mut bits = deeper;
    for t in out.iter_mut().rev() {
        if let Some(cut) = cuts.into_iter().find(|&c| t.open(c)) {
            *t = t.decided(cut, bits & 1 == 1);
            bits >>= 1;
        }
    }
    out
}

/// Where a turn takes the 24 places of an orbit, as a map of masks by bytes.
struct Mover([[u32; 256]; 3]);

impl Mover {
    fn new(g: &Geometry, at: &[usize; 24], m: usize) -> Mover {
        let from = g.move_src(m);
        let source: [usize; 24] = std::array::from_fn(|i| at.iter().position(|&s| s == from[at[i]] as usize).expect("an orbit is closed under turns"));
        Mover(std::array::from_fn(|b| {
            std::array::from_fn(|v| source.iter().enumerate().filter(|(_, &s)| s / 8 == b && v >> (s % 8) & 1 == 1).fold(0, |x, (i, _)| x | 1 << i))
        }))
    }

    #[inline(always)]
    fn of(&self, x: u32) -> u32 {
        self.0[0][(x & 255) as usize] | self.0[1][(x >> 8 & 255) as usize] | self.0[2][(x >> 16) as usize]
    }
}

/// The patterns of the orbits that a step makes rows of.
type Masks = [u32; 3];

/// The most open turns of a cube that are tried.
const MOST: usize = 22;

impl SolverN {
    /// Of all the cubes that the open turns allow, those that look nearest to the end of a step: what each is made of, and the small cube
    /// of the step with the turns that it is behind. Nothing if no turn is open.
    pub(super) fn starts(&self, g: &Geometry, cands: &[Cand], step: &Step, pass: usize, p: &Staging) -> Option<(Vec<Start>, Vec<(Vec<u8>, usize)>)> {
        let (layers, orbits): (&[usize], Vec<&[usize; 24]>) = match step {
            Step::Faces(..) => return None,
            Step::Rows6(layers, _) => (layers, [stage6::OBL_A, stage6::OBL_B].map(|o| &self.six.s6.orbits[o].facelet).into()),
            Step::Rows7(layers, _) => (layers, [stage7::OBL_A, stage7::T_OUT, stage7::OBL_B].map(|o| &self.s7.orbits[o].facelet).into()),
        };
        let (cuts, axis) = (step.cuts(), if pass == 0 { 1 } else { 0 });
        let cut = |t: Turn| cuts.into_iter().find(|&c| t.open(c));
        let each = (p.free / cands.len()).max(1).ilog2() as usize;
        let open: Vec<usize> = cands.iter().map(|c| c.word.iter().filter(|&&t| cut(t).is_some()).count()).collect();
        if open.iter().all(|&f| f == 0) {
            return None;
        }
        // The stickers of the orbits on the whole cube. The middle layer of the small cube stands for the two middle ones of an even
        // cube, whose centres are of the same kind by now: the places of one orbit are taken from both.
        let (k, n) = (layers.len(), g.n);
        let whole: Vec<[usize; 24]> = orbits
            .iter()
            .map(|o| {
                o.map(|s| {
                    let (r, c) = (layers[s / k % k], layers[s % k]);
                    let (r, c) = if k == 7 && s / k % k == 3 && s % k < 3 { (n - 1 - r, c) } else if k == 7 && s % k == 3 && s / k % k > 3 { (r, n - 1 - c) } else { (r, c) };
                    s / (k * k) * n * n + r * n + c
                })
            })
            .collect();
        // What the turns do to them, once for every turn there is.
        let ways = |t: Turn| cut(t).map_or([t; 2], |c| [false, true].map(|deeper| t.decided(c, deeper))).map(Turn::named);
        let mut used: Vec<usize> = cands.iter().flat_map(|c| &c.word).flat_map(|&t| ways(t)).collect();
        used.sort_unstable();
        used.dedup();
        let movers: Vec<Vec<Mover>> = used.par_iter().map(|&m| whole.iter().map(|at| Mover::new(g, at, m)).collect()).collect();
        let go = |x: &Masks, m: usize| -> Masks {
            let t = &movers[used.binary_search(&m).unwrap()];
            std::array::from_fn(|i| if i < t.len() { t[i].of(x[i]) } else { 0 })
        };
        let first = |c: &Cand| -> Masks {
            std::array::from_fn(|k| whole.get(k).map_or(0, |at| at.iter().enumerate().fold(0, |x, (i, &s)| x | ((c.base[s] % 3 == axis) as u32) << i)))
        };
        let least = cands.iter().map(Cand::len).min()?;
        // For every cube the small cube as it is, and how near all its ways look, each with the numbers of the turns that go deeper.
        type Tried = (Vec<u8>, Vec<(u32, u32)>);
        let tried: Vec<Tried> = cands
            .par_iter()
            .zip(&open)
            .map(|(c, &open)| {
                let sub = g.sub_facelets(&c.f, layers);
                let guess: Box<dyn Fn(&Masks) -> u32> = match step {
                    Step::Rows6(..) => Box::new(self.six.s6.guess(pass, &sub)),
                    _ => Box::new(self.s7.guess(&self.six.outer.stage, pass, layers[1] > 1, &sub)),
                };
                // The turns up to the first one that is tried both ways, then all ways of the others.
                let (mut x, mut left, mut at) = (first(c), open, 0);
                while at < c.word.len() && left > each.min(MOST) {
                    left -= cut(c.word[at]).is_some() as usize;
                    x = go(&x, ways(c.word[at])[0]);
                    at += 1;
                }
                let mut all = vec![(0u32, x)];
                for &t in &c.word[at..] {
                    let [a, b] = ways(t);
                    if cut(t).is_some() {
                        all = all.iter().flat_map(|(bits, x)| [(bits << 1, go(x, a)), (bits << 1 | 1, go(x, b))]).collect();
                    } else {
                        all.iter_mut().for_each(|(_, x)| *x = go(x, a));
                    }
                }
                let late = (c.len() - least) as u32;
                (sub, all.iter().map(|(bits, x)| (guess(x) + late * 64, *bits)).collect())
            })
            .collect();
        let mut best: Vec<(u32, usize, u32)> = tried.iter().enumerate().flat_map(|(i, t)| t.1.iter().map(move |&(score, bits)| (score, i, bits))).collect();
        if best.len() > p.roots {
            best.select_nth_unstable(p.roots);
            best.truncate(p.roots);
        }
        best.par_sort_unstable();
        let small = best
            .par_iter()
            .map(|&(_, i, bits)| {
                let (c, mut f) = (&cands[i], tried[i].0.clone());
                let x = decided(&c.word, cuts, bits).iter().fold(first(c), |x, t| go(&x, t.named()));
                // Whether a centre is of the axis is all that the step looks at.
                for (x, at) in x.iter().zip(&orbits) {
                    at.iter().enumerate().for_each(|(i, &s)| f[s] = if x >> i & 1 == 1 { axis } else { 2 });
                }
                (f, c.len() - least)
            })
            .collect();
        Some((best.iter().map(|&(_, cand, deeper)| Start { cand, deeper }).collect(), small))
    }
}
