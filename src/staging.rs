//! Staging the centres of a cube of any size: every centre onto a face of
//! its own axis, several candidates at a time.
//!
//! The steps are the ones `nnn` describes: ring by ring from the middle
//! outwards, the rows of a ring formed two orbits at a time (each a 6x6x6
//! or a 7x7x7 made of layers), then the ring onto its faces as the x and t
//! centres of a 5x5x5; first for one axis, then for the other two.
//!
//! What the 7x7x7 solver learnt about its own staging is applied here:
//!
//! - Several cubes are carried from step to step, and after each step the
//!   ones shortest in total go on. A step whose result is a move longer may
//!   leave the next one two moves less to do.
//! - A step that is a beam search is one search from all the cubes carried
//!   (`search::beam_roots`), not one search for each: the cubes share the
//!   width of the beam and it goes to the ones that turn out well. Carrying
//!   more cubes then costs next to nothing in those steps.
//! - Which axis is staged first is not fixed. The cube starts as three
//!   candidates, one for each axis, and when the first axis is done every
//!   candidate goes on with either of the other two. On the 7x7x7 this
//!   choice, made inside the searches, was worth more than a move.

mod widths;

use crate::cuben::Geometry;
use crate::nnn::SolverN;
use crate::orbits::CentreOrbit;
use rayon::prelude::*;
use std::sync::Arc;
use widths::Turn;

/// How wide the staging of a large cube goes.
#[derive(Clone, Debug)]
pub struct Staging {
    /// Cubes carried from step to step, and how many continuations of each stay.
    pub width: usize,
    pub fan: usize,
    /// States per level of the beam searches.
    pub beam: usize,
    /// Whether the order of the axes is chosen.
    pub axes: bool,
    /// How many lengths beyond the shortest a beam search of a step gives
    /// its results for. With none, only the cubes that reach the shortest
    /// total go on, and on some steps that is one cube of the sixteen.
    pub more: usize,
    /// Cubes tried for the first step of a ring by choosing the widths of
    /// turns that are free (`widths`), none for the widths as they are, and
    /// how many of them the search of the step starts from.
    pub free: usize,
    pub roots: usize,
}

impl Staging {
    pub fn normal() -> Staging {
        Staging { width: 16, fan: 8, beam: 50_000, axes: true, more: 1, free: 0, roots: 0 }
    }

    /// With free widths and many more cubes carried along.
    pub fn free() -> Staging {
        Staging { width: 256, fan: 128, free: 1_000_000, roots: 30_000, ..Staging::normal() }
    }

    /// One cube, one axis order: the staging as it was before candidates.
    pub fn single() -> Staging {
        Staging { width: 1, fan: 1, beam: 20_000, axes: false, more: 0, free: 0, roots: 0 }
    }
}

/// A cube part of the way through its staging, as its frame sees it, and
/// its moves so far: up to the axis that is being staged in the moves of the
/// cube the staging started from, and since then in those of this frame.
#[derive(Clone)]
struct Cand {
    f: Vec<u8>,
    moves: Vec<usize>,
    word: Vec<Turn>,
    /// The cube as this axis was begun.
    base: Arc<Vec<u8>>,
    /// The move of the cube the staging started from for each move of this frame.
    to_start: Vec<usize>,
}

impl Cand {
    fn new(f: Vec<u8>, moves: Vec<usize>, to_start: Vec<usize>) -> Cand {
        Cand { base: Arc::new(f.clone()), f, moves, word: Vec::new(), to_start }
    }

    fn len(&self) -> usize {
        self.moves.len() + self.word.len()
    }

    /// All the moves in those of the cube the staging started from.
    fn whole(&self) -> Vec<usize> {
        self.moves.iter().copied().chain(self.word.iter().map(|t| self.to_start[t.named()])).collect()
    }
}

/// One step: a small cube made of some layers, and how deep its turns reach in ours.
enum Step {
    /// A ring onto its faces, as the x and t centres of a 5x5x5.
    Faces([usize; 5], [usize; 2]),
    /// Rows formed where the two obliques of a pair have no layer between them: a 6x6x6.
    Rows6([usize; 6], [usize; 3]),
    /// Rows formed, as a 7x7x7.
    Rows7([usize; 7], [usize; 3]),
}

impl Step {
    /// The ring of centres that the step works on, counted from the rim.
    fn ring(&self) -> usize {
        match self {
            Step::Faces(layers, _) => layers[1],
            Step::Rows6(layers, _) => layers[1],
            Step::Rows7(layers, _) => layers[1],
        }
    }

    /// The layers that the step tells apart: a turn that goes deeper than one of them is not the same as one that does not.
    fn cuts(&self) -> [usize; 2] {
        match self {
            Step::Faces(layers, _) => [layers[1]; 2],
            Step::Rows6(layers, _) => [layers[1], layers[2]],
            Step::Rows7(layers, _) => [layers[1], layers[2]],
        }
    }
}

/// The cube turned as a whole (0 = x, 1 = y, 2 = z). With `own`, the
/// colours get the names of the faces the turn takes them to, so that a
/// centre that belonged on a face of its own colour's axis before still
/// does: the same puzzle seen from another side. (The names come from the
/// turn, not from the cube: part of the way through a staging no cell of a
/// face can be relied on to show that face's colour.)
fn seen(g: &Geometry, f: &[u8], turns: &[usize], own: bool) -> Vec<u8> {
    let turned = g.turned(f, turns);
    if !own {
        return turned;
    }
    let (nn, key) = (g.n * g.n, g.turned(&g.solved(), turns));
    let mut name = [0u8; 6];
    for face in 0..6 {
        name[key[face * nn] as usize] = face as u8;
    }
    turned.iter().map(|&c| name[c as usize]).collect()
}

fn mask(o: &CentreOrbit, f: &[u8], axis: u8) -> u32 {
    let col = o.colours(f);
    (0..24).fold(0u32, |m, i| m | ((col[i] % 3 == axis) as u32) << i)
}

/// Whether the centres of ring `a` of the axes that are staged by now are on their faces and no others are.
fn on_faces(g: &Geometry, f: &[u8], a: usize, pass: usize) -> bool {
    let (n, last) = (g.n, g.n - 1);
    let same = |face: usize, r: usize, c: usize| {
        let axis = f[face * n * n + r * n + c] as usize % 3;
        axis == face % 3 || pass == 0 && axis != 1 && face % 3 != 1
    };
    (0..6).all(|face| (a..=last - a).all(|k| same(face, a, k) && same(face, last - a, k) && same(face, k, a) && same(face, k, last - a)))
}

/// True if on every face the centres are all of the two colours of one
/// axis, and no two pairs of faces share an axis.
pub fn is_staged(g: &Geometry, f: &[u8]) -> bool {
    let n = g.n;
    let axis_of = |face: usize| {
        let mut axes = (1..n - 1).flat_map(|r| (1..n - 1).map(move |c| f[face * n * n + r * n + c] % 3));
        let first = axes.next()?;
        axes.all(|a| a == first).then_some(first)
    };
    let axes: Vec<Option<u8>> = (0..6).map(axis_of).collect();
    axes.iter().all(Option::is_some) && (0..3).all(|k| axes[k] == axes[k + 3]) && axes[0] != axes[1] && axes[1] != axes[2] && axes[0] != axes[2]
}

impl SolverN {
    /// The staging of a whole cube as given (`stage_centres`): an odd cube
    /// onto the faces of the centres' own colours.
    pub fn stage(&self, g: &Geometry, f: &[u8]) -> Result<Vec<usize>, String> {
        Ok(self.stage_centres(g, f, g.n % 2 == 1, &self.staging)?.swap_remove(0))
    }

    /// Nonempty list of stagings in the moves of the original cube,
    /// shortest first. The first matching may use several of them.
    ///
    /// `own`: the centres go onto the faces of their own colours' axes, as
    /// they must where the cube says which colour belongs on which face
    /// (the middle of an odd cube, the solved innermost centres of an even
    /// one). Otherwise (an even cube with nothing solved yet) any colour
    /// axis may end on any pair of faces, and the cube is held accordingly
    /// afterwards.
    pub(crate) fn stage_centres(&self, g: &Geometry, f: &[u8], own: bool, p: &Staging) -> Result<Vec<Vec<usize>>, String> {
        let n = g.n;
        let trace = std::env::var_os("CUBEN_TRACE").is_some();
        let (odd, half, last) = (n % 2 == 1, n / 2, n - 1);
        let (first, mid) = if odd { (half - 1, half) } else { (half - 1, half - 1) };
        let mut steps = Vec::new();
        if odd {
            steps.push(Step::Faces([0, half - 1, half, half + 1, last], [1, half]));
        }
        for a in (1..first).rev() {
            for b in (a + 1..=first).rev() {
                let depths = [1, a + 1, b + 1];
                match !odd && b == first {
                    true => steps.push(Step::Rows6([0, a, b, last - b, last - a, last], depths)),
                    false => steps.push(Step::Rows7([0, a, b, mid, last - b, last - a, last], depths)),
                }
            }
            steps.push(Step::Faces([0, a, mid, last - a, last], [1, a + 1]));
        }
        let start = |turns: &[usize]| Cand::new(seen(g, f, turns, own), Vec::new(), g.frame_moves(turns));
        let mut cands = match p.axes {
            true => vec![start(&[]), start(&[1]), start(&[2])],
            false => vec![start(&[])],
        };
        for pass in 0..2 {
            for c in cands.iter_mut().filter(|_| pass == 1) {
                *c = Cand::new(std::mem::take(&mut c.f), c.whole(), std::mem::take(&mut c.to_start));
            }
            if pass == 1 && p.axes {
                // Either of the other two axes may come second.
                let quarter = g.frame_moves(&[0]);
                let other: Vec<Cand> = cands
                    .iter()
                    .map(|c| Cand::new(seen(g, &c.f, &[0], own), c.moves.clone(), quarter.iter().map(|&m| c.to_start[m]).collect()))
                    .collect();
                cands.extend(other);
            }
            // On the second axis the first Rows7 already places the
            // innermost x and t centres on odd cubes. The last Rows7
            // places the outer ring too (finish_rows), including both
            // wing parities. Size six has no Rows7 and keeps both steps.
            let steps = if pass == 1 && n >= 7 {
                &steps[usize::from(odd)..steps.len() - 1]
            } else {
                &steps[..]
            };
            for (number, step) in steps.iter().enumerate() {
                cands = self.advance(g, cands, step, pass, p)?;
                if trace {
                    let least = cands.iter().map(Cand::len).min().unwrap_or(0);
                    let lens: Vec<String> = (least..least + 4).map(|l| cands.iter().filter(|c| c.len() == l).count().to_string()).collect();
                    eprintln!("  staging, axis {}, step {} of {}: {least} moves; of this length and the next: {}", pass + 1, number + 1, steps.len(), lens.join(" "));
                }
            }
        }
        if cands.is_empty() {
            return Err("no staging found".to_string());
        }
        Ok(cands.iter().map(Cand::whole).collect())
    }

    /// One step for all the cubes carried: the continuations shortest in total.
    fn advance(&self, g: &Geometry, cands: Vec<Cand>, step: &Step, pass: usize, p: &Staging) -> Result<Vec<Cand>, String> {
        let stage5 = &self.six.outer.stage;
        let least = cands.iter().map(Cand::len).min().unwrap_or(0);
        // Evenly from all the solutions of an exact search, so that they differ from the first move on.
        let thin = |mut sols: Vec<Vec<u8>>| {
            if sols.len() > p.fan {
                let all = sols.len();
                sols = (0..p.fan).map(|i| std::mem::take(&mut sols[i * all / p.fan])).collect();
            }
            sols
        };
        // Cubes with the widths of earlier turns chosen for this step.
        let starts = (p.free > 0).then(|| self.starts(g, &cands, step, pass, p)).flatten();
        let begin = |layers: &[usize]| -> Vec<(Vec<u8>, usize)> {
            match &starts {
                Some((_, subs)) => subs.clone(),
                None => cands.iter().map(|c| (g.sub_facelets(&c.f, layers), c.len() - least)).collect(),
            }
        };
        // (the cube continued, moves of the small cube).
        let (found, depths): (Vec<(usize, Vec<u8>)>, &[usize]) = match step {
            Step::Faces(layers, depths) => {
                let (x5, t5) = (&self.orbits5[0], &self.orbits5[1]);
                let found = cands
                    .par_iter()
                    .enumerate()
                    .flat_map_iter(|(i, c)| {
                        let sub = g.sub_facelets(&c.f, layers);
                        let sols = match pass {
                            0 => thin(stage5.phase_a(mask(x5, &sub, 1), mask(t5, &sub, 1), 0, p.fan, None)),
                            _ => {
                                // Deeper rings can still change parity. Let
                                // both outcomes compete on total length.
                                let (x, t) = (mask(x5, &sub, 0), mask(t5, &sub, 0));
                                vec![stage5.phase_b(x, t, false), stage5.phase_b(x, t, true)]
                            }
                        };
                        sols.into_iter().map(move |sol| (i, sol))
                    })
                    .collect();
                (found, &depths[..])
            }
            Step::Rows6(layers, depths) => {
                let found = self.six.s6.rows(pass, &begin(layers), p.beam, p.fan * cands.len(), p.more);
                (found, &depths[..])
            }
            Step::Rows7(layers, depths) => {
                let subs = begin(layers);
                // The wings of the third layer of the small cube end in an
                // even permutation, which the edge steps need: fixing it
                // there costs about ten moves an orbit, here one or two.
                // Only the step of the outermost ring has to see to it: the
                // quarter turns of any step that comes later for a ring
                // further in change it again.
                let free = depths[1] > 2;
                // A beam that finds nothing is rare; a wider one then does.
                let found = [(1, 0), (10, 1), (50, 2)]
                    .iter()
                    .map(|&(times, salt)| {
                        let cap = p.fan * cands.len();
                        if pass == 1 && *depths == [1, 2, 3] {
                            self.s7.finish_rows(stage5, &subs, p.beam * times, cap, salt, p.more)
                        } else {
                            self.s7.rows(stage5, pass, &subs, p.beam * times, cap, salt, free, p.more)
                        }
                    })
                    .find(|found| !found.is_empty())
                    .unwrap_or_default();
                (found, &depths[..])
            }
        };
        if found.is_empty() {
            return Err(format!("no staging found for a step {} layers deep", depths[depths.len() - 1]));
        }
        let mut next: Vec<(usize, Cand)> = found
            .par_iter()
            .map(|(i, sol)| {
                let (from, deeper) = starts.as_ref().map_or((*i, 0), |s| (s.0[*i].cand, s.0[*i].deeper));
                let mut c = cands[from].clone();
                if starts.is_some() {
                    c.word = widths::decided(&c.word, step.cuts(), deeper);
                    c.f = c.base.to_vec();
                    c.word.iter().for_each(|t| g.apply(&mut c.f, t.named()));
                }
                for &m in sol {
                    let turn = Turn::new(m, step, depths, pass, on_faces(g, &c.f, step.cuts()[1], pass));
                    g.apply(&mut c.f, turn.named());
                    c.word.push(turn);
                }
                (from, c)
            })
            .collect();
        // Of the continuations of one cube the `fan` shortest stay, then the `width` shortest of all.
        next.sort_by(|x, y| (x.0, x.1.len()).cmp(&(y.0, y.1.len())));
        let mut run = (usize::MAX, 0);
        next.retain(|x| {
            if x.0 != run.0 {
                run = (x.0, 0);
            }
            run.1 += 1;
            run.1 <= p.fan
        });
        let mut next: Vec<Cand> = next.into_iter().map(|x| x.1).collect();
        next.sort_by(|x, y| (x.len(), &x.f).cmp(&(y.len(), &y.f)));
        next.dedup_by(|x, y| x.f == y.f);
        next.truncate(p.width);
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "uses the cached native 4x4 to 7x7 tables"]
    fn staged_rows_keep_both_outer_wing_permutations_even() {
        let solver = SolverN::load();
        for n in [7, 8, 9, 10, 13] {
            let g = Geometry::new(n);
            let mut f = g.solved();
            let mut seed = n as u64;
            for _ in 0..(50 * n) {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                g.apply(&mut f, (seed >> 33) as usize % g.move_count());
            }
            // The widths of turns may be left open for the steps that follow.
            for p in [Staging::normal(), Staging::free()] {
                let found = solver.stage_centres(&g, &f, n % 2 == 1, &p).unwrap();
                for moves in &found {
                    let mut f = f.clone();
                    g.apply_seq(&mut f, moves);
                    assert!(is_staged(&g, &f), "size {n}");
                    for wing in [1, 2] {
                        let sub = g.sub_facelets(&f, &[0, wing, n - 1 - wing, n - 1]);
                        let cube = crate::cube::Cube::from_facelets(&g.to_string(&sub)).unwrap();
                        assert_eq!(cube.wing_parity(), 0, "size {n}, wing {wing}");
                    }
                }
            }
        }
    }
}
