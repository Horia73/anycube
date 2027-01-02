//! 5x5x5, the whole solve: the centres are staged, the edges are reduced in
//! three phases, and what is left is solved as a 3x3x3.
//!
//! The centres are staged in two phases. Staging them in one step with all
//! moves is shorter but takes minutes; it runs only on request.
//!
//! Every step keeps many results, and the next one continues the ones that
//! are shortest in total. The edge phases also look at the cube from six
//! sides: any of the three axes can be the one the wings are split along,
//! and either of the other two can be the one whose faces turn freely while
//! the first four edges are built.

use crate::two3::Two3;
use crate::c3::C3;
use crate::c5::{tables5, Cube5};
use crate::centres5::{Budget, Centres5};
use crate::edges5::{is_reduced, Edges5, Limits, Start};
#[cfg(not(target_arch = "wasm32"))]
use crate::{far3::Far3, finish3::Finish3};
use crate::stage5::{Stage5, Staged};
use rayon::prelude::*;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// The longest first phase of the quick 3x3x3 solve that every reduced cube gets.
pub(crate) const QUICK: usize = 10;

/// For `Params5::deep_room`.
pub const EXACT: usize = usize::MAX;

/// How wide the search goes.
#[derive(Clone, Debug)]
pub struct Params5 {
    /// Centre stagings kept, and how many moves past the shortest first
    /// phase they may come from.
    pub staged: usize,
    pub stage_extra: usize,
    /// Positions the first centre phase may visit at each length past its
    /// shortest and the next; 0 for no limit. A length that does not fit
    /// is searched in part.
    pub stage_budget: u64,
    /// Number of distinct shortest phase-B continuations per phase-A result.
    pub b_choices: usize,
    /// Try an extra outer turn during phase B on this many of the cheapest stagings.
    pub b_insert: usize,
    /// Stage the centres in one step as well, searching this many lengths
    /// past the shortest staging. Exact but takes minutes; off in every mode.
    pub joint_extra: Option<usize>,
    /// Labellings (which wing of each pair goes to which half) tried per staging.
    pub labellings: usize,
    /// Extra turns allowed between splitting the wings and phase P (0, 1 or 2).
    pub p_entry: usize,
    /// Results each edge phase aims for before the next one starts.
    pub c_keep: usize,
    pub p_keep: usize,
    pub e_keep: usize,
    /// Reduced cubes whose 3x3x3 gets the full effort, after a quick solve
    /// of all of them, and that effort: the longest first phase of the
    /// two-phase search that is tried. Then, step by step, a longer first
    /// phase for fewer of them: (length, how many).
    pub pool: usize,
    pub depth: usize,
    pub deeper: Vec<(usize, usize)>,
    /// For a limited depth-13 step, prefer short reductions with at least
    /// this much room for the 3x3x3. Zero keeps the usual total-length order.
    /// `EXACT`: instead of all that, the least total that any of the reduced
    /// cubes allows (`finish3`), which takes longer.
    pub deep_room: usize,
    /// Time the solve aims at, in milliseconds; 0 for no limit. Each step
    /// stops widening when its share is used up, but always finishes.
    pub time_ms: u64,
}

impl Params5 {
    /// Under a second per cube.
    pub fn fast() -> Params5 {
        Params5 {
            staged: 400,
            stage_extra: 2,
            stage_budget: 50_000,
            b_choices: 1,
            b_insert: 0,
            joint_extra: None,
            labellings: 8,
            p_entry: 0,
            c_keep: 2000,
            p_keep: 300,
            e_keep: 50,
            pool: 30,
            depth: 11,
            deeper: Vec::new(),
            deep_room: 0,
            time_ms: 0,
        }
    }

    /// Under a second per cube on most, two on the slowest. No clock in any
    /// mode: the same cube gives the same solution however busy the machine is.
    pub fn normal() -> Params5 {
        Params5 {
            staged: 1200,
            stage_extra: 3,
            stage_budget: 250_000,
            b_choices: 8,
            b_insert: 0,
            joint_extra: None,
            labellings: 16,
            p_entry: 2,
            c_keep: 20000,
            p_keep: 700,
            e_keep: 100,
            pool: 100,
            depth: 11,
            deeper: vec![(12, 30), (13, 4)],
            deep_room: 18,
            time_ms: 0,
        }
    }

    /// For a single cube. The shortest reductions come from centres staged in
    /// more ways and in one more move than the shortest; with ten times as
    /// many the rest of the search is made wide enough to take them all. Wider
    /// still, or the cube held in other ways as well, found nothing shorter.
    pub fn deep() -> Params5 {
        Params5 {
            staged: 20_000, stage_extra: 4, stage_budget: 5_000_000, labellings: 48, p_entry: 4,
            c_keep: 200_000, p_keep: 10_000, e_keep: 3000, deep_room: EXACT, ..Self::normal()
        }
    }

    /// The edge search used as a step of larger cubes has its own cost
    /// trade-off. Keep its original P roots and finishing effort.
    pub(crate) fn embedded() -> Params5 {
        Params5 { b_choices: 1, b_insert: 0, p_entry: 0, deep_room: 0, deeper: vec![(12, 30), (13, 8)], ..Self::normal() }
    }

    /// As long as it takes.
    pub fn full() -> Params5 {
        Params5 {
            staged: 4000,
            stage_extra: 3,
            stage_budget: 2_500_000,
            b_choices: 8,
            b_insert: 0,
            joint_extra: None,
            labellings: 16,
            p_entry: 2,
            c_keep: 20000,
            p_keep: 2000,
            e_keep: 400,
            pool: 400,
            depth: 11,
            deeper: vec![(12, 100), (13, 24), (14, 4)],
            deep_room: 0,
            time_ms: 0,
        }
    }
}

impl Params5 {
    /// The steps of the 3x3x3 after the quick solve: (length of first phase, how many cubes).
    pub fn steps(&self) -> Vec<(usize, usize)> {
        std::iter::once((self.depth, self.pool)).chain(self.deeper.iter().copied()).collect()
    }
}

impl Default for Params5 {
    fn default() -> Params5 {
        Params5::normal()
    }
}

/// A solution in the moves of the 5x5x5 (`face * 3 + power`, wide faces from 18).
pub struct Solution5 {
    pub moves: Vec<u8>,
    /// Moves per step: both centre phases, the three edge phases, the 3x3x3.
    pub lens: [usize; 6],
}

/// The cube seen from another side.
struct Frame {
    turns: Vec<usize>,
    /// Move of the original cube for each move of this frame, and back.
    to_orig: Vec<u8>,
    from_orig: Vec<u8>,
}

/// A solution so far, in the moves of the original cube.
#[derive(Clone)]
struct Partial {
    moves: Vec<u8>,
    frame: usize,
    /// Length after each finished step.
    ends: Vec<usize>,
    /// Which of the cubes given this continues.
    root: usize,
    /// Index of the shared centre staging this path continues.
    stage: usize,
}

mod audit;
pub use audit::Audit;

enum Study<'a> {
    #[cfg(not(target_arch = "wasm32"))]
    Orbits(&'a mut Vec<(usize, Vec<u8>)>),
    Alternatives(&'a mut Vec<Vec<u8>>),
    AfterC(&'a mut audit::Pool),
}

pub struct Solver5 {
    pub stage: Stage5,
    centres: OnceLock<Centres5>,
    pub edges: Edges5,
    /// The 3x3x3 search that finishes a reduced cube.
    pub two: Two3,
    /// The bounds of the exact finish, for whoever asks first.
    #[cfg(not(target_arch = "wasm32"))]
    far: OnceLock<Far3>,
    frames: Vec<Frame>,
}

/// Phase B ignores the colours within the axis finished by A. Turning
/// either outer face on that axis preserves the B coordinates and wing
/// parity, but can change the wing split available to phase C.
fn inserted_stagings(staged: &[(usize, Staged)], cubes: &[(Vec<u8>, usize)], limit: usize) -> Vec<(usize, Staged)> {
    let mut starts: Vec<_> = staged.iter().filter(|(_, s)| s.len_a < s.moves.len()).collect();
    if cubes.len() > 1 {
        starts.sort_by_key(|(root, s)| cubes[*root].1 + s.moves.len());
    }
    let mut extra = Vec::new();
    for (root, s) in starts.into_iter().take(limit) {
        // Only a wide quarter turn can reach B's goal from a non-goal.
        // Its axis tells us where R/L went in this staging's frame.
        let last = *s.moves.last().unwrap();
        debug_assert!(last >= 18 && last % 3 != 1);
        let axis = last / 3 % 3;
        for i in s.len_a..s.moves.len() {
            // Insert only before a non-commuting move. Otherwise the turn
            // can be slid to the right, possibly all the way into phase C.
            if s.moves[i] / 3 % 3 == axis {
                continue;
            }
            for m in [0, 1, 2, 9, 10, 11].map(|d| d + 3 * axis) {
                if i > 0 && crate::cube::skip_move(s.moves[i - 1], m) {
                    continue;
                }
                let mut moves = Vec::with_capacity(s.moves.len() + 1);
                moves.extend_from_slice(&s.moves[..i]);
                moves.push(m);
                moves.extend_from_slice(&s.moves[i..]);
                extra.push((*root, Staged { moves, len_a: s.len_a }));
            }
        }
    }
    extra
}

impl Solver5 {
    pub fn load() -> Solver5 {
        let stage = Stage5::load();
        let edges = Edges5::load();
        let two = Two3::load(&edges.t3);
        let g = &tables5().geometry;
        // Three choices of the axis the wings are split along, each with the
        // cube as it is or turned a quarter about that axis.
        let mut frames = Vec::new();
        for axis in [vec![], vec![0, 1], vec![0, 1, 0, 1]] {
            for quarter in [false, true] {
                let mut turns: Vec<usize> = axis.clone();
                if quarter {
                    turns.push(0);
                }
                let to_orig: Vec<u8> = g.frame_moves(&turns).into_iter().map(|m| m as u8).collect();
                let mut from_orig = vec![0u8; to_orig.len()];
                for (m, &o) in to_orig.iter().enumerate() {
                    from_orig[o as usize] = m as u8;
                }
                frames.push(Frame { turns, to_orig, from_orig });
            }
        }
        Solver5 {
            stage, centres: OnceLock::new(), edges, two, frames,
            #[cfg(not(target_arch = "wasm32"))]
            far: OnceLock::new(),
        }
    }

    /// Solves a cube given as 150 facelets (faces U R F D L B, row by row).
    pub fn solve(&self, facelets: &[u8], p: &Params5) -> Result<Solution5, String> {
        self.solve_any(&[(facelets.to_vec(), 0)], p).map(|x| x.1)
    }

    /// Loads the sets of the exact finish, 1 GB that is shared by all who use them.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_deep(&self) {
        self.far.get_or_init(|| Far3::load(&self.edges.t3, crate::far3::usual()));
    }

    /// Of reduced cubes, each with the moves spent on it, the one with the
    /// least total: which, and the shortest solution of its 3x3x3.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn least(&self, left: &[(usize, C3)]) -> Option<(usize, Vec<u8>)> {
        self.load_deep();
        let first = left.iter().map(|x| x.0).min()?;
        let list: Vec<(C3, u8)> = left.iter().map(|x| (x.1, (x.0 - first).min(200) as u8)).collect();
        let finish = Finish3 { t3: &self.edges.t3, far: self.far.get()?, two: Some(&self.two) };
        let best = finish.best(&list, rayon::current_num_threads(), None, &std::sync::atomic::AtomicBool::new(false))?;
        Some((best.index, best.moves))
    }

    /// Solves whichever of several cubes gives the shortest total, each
    /// given as 150 facelets and the number of moves already spent on it:
    /// (which cube, its solution). For callers that reach a 5x5x5 in many
    /// ways, such as the larger cubes: every step here chooses among all of
    /// them by total length.
    pub fn solve_any(&self, cubes: &[(Vec<u8>, usize)], p: &Params5) -> Result<(usize, Solution5), String> {
        self.run(cubes, p, true, None, None)
    }

    /// Experiment (`learned5`): as `solve`, with centre stagings found
    /// elsewhere offered next to the solver's own, or alone with `only`.
    pub fn solve_from(&self, facelets: &[u8], p: &Params5, given: &[Vec<u8>], only: bool) -> Result<Solution5, String> {
        self.run(&[(facelets.to_vec(), 0)], p, true, Some((given, only)), None).map(|x| x.1)
    }

    /// The shortest reduction found: centres solved and edges whole, the
    /// 3x3x3 left as it comes. For callers that go on from there themselves.
    pub fn reduce(&self, facelets: &[u8], p: &Params5) -> Result<Vec<u8>, String> {
        self.run(&[(facelets.to_vec(), 0)], p, false, None, None).map(|x| x.1.moves)
    }

    /// Return reductions in total-cost order with their source indices.
    /// The caller can distinguish full cubes that project to the same 5x5x5.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn reduce_orbits(&self, cubes: &[(Vec<u8>, usize)], p: &Params5) -> Result<Vec<(usize, Vec<u8>)>, String> {
        let mut out = Vec::new();
        self.run(cubes, p, false, None, Some(Study::Orbits(&mut out)))?;
        Ok(out)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn solve_with_alternatives(
        &self, facelets: &[u8], p: &Params5, alternatives: &mut Vec<Vec<u8>>,
    ) -> Result<Solution5, String> {
        self.run(&[(facelets.to_vec(), 0)], p, true, None, Some(Study::Alternatives(alternatives))).map(|x| x.1)
    }

    fn run(
        &self,
        cubes: &[(Vec<u8>, usize)],
        p: &Params5,
        finish: bool,
        given: Option<(&[Vec<u8>], bool)>,
        mut study: Option<Study>,
    ) -> Result<(usize, Solution5), String> {
        let g = &tables5().geometry;
        let t0 = Instant::now();
        let until = |share: f64| (p.time_ms > 0).then(|| t0 + Duration::from_secs_f64(p.time_ms as f64 * share / 1e3));
        let roots: Vec<Vec<Cube5>> = cubes
            .iter()
            .map(|(facelets, _)| {
                self.frames.iter().map(|f| Cube5::from_facelets(&g.reframe(facelets, &f.turns))).collect::<Result<_, _>>()
            })
            .collect::<Result<_, String>>()?;
        let limits = |keep: usize, per_node: usize, share: f64| Limits {
            keep,
            cap: keep * 8,
            per_node,
            deadline: until(share),
            // Even when late, leave the next step something to choose from.
            floor: (keep / 8).clamp(4, 64),
        };
        // Continues each start's partial solution with what a phase found.
        let extend = |from: &[Partial], quarters: usize, found: Vec<crate::edges5::Found>| -> Vec<Partial> {
            found
                .into_iter()
                .map(|f| {
                    let base = &from[f.start / quarters];
                    let frame = base.frame + f.start % quarters;
                    let to_orig = &self.frames[frame].to_orig;
                    let moves: Vec<u8> =
                        base.moves.iter().copied().chain(f.moves.iter().map(|&m| to_orig[m as usize])).collect();
                    let mut ends = base.ends.clone();
                    ends.push(moves.len());
                    Partial { moves, frame, ends, root: base.root, stage: base.stage }
                })
                .collect()
        };
        let trace = std::env::var_os("CUBE5_TRACE").is_some();
        let mut clock = (Instant::now(), crate::clock::cpu_ms());
        let mut lap = |what: &str, n: usize, best: usize| {
            if trace {
                let (wall, cpu) = (clock.0.elapsed().as_secs_f64() * 1e3, crate::clock::cpu_ms() - clock.1);
                eprintln!("  {:8} {:6} results, shortest {:2}, {:5.0} ms, {:6.0} ms of processor", what, n, best, wall, cpu);
            }
            clock = (Instant::now(), crate::clock::cpu_ms());
        };
        let shortest = |x: &[Partial]| x.iter().map(|p| p.moves.len()).min().unwrap_or(0);
        // Centres, of every cube: (cube, staging).
        let per_cube = (p.staged / cubes.len()).max(8);
        let mut staged: Vec<(usize, Staged)> = Vec::new();
        for (root, (facelets, _)) in cubes.iter().enumerate() {
            let found = self.stage.stage_with_choices(
                facelets, p.stage_extra, 100_000, (per_cube, p.b_choices), p.stage_budget, until(0.15),
            )?;
            staged.extend(found.into_iter().map(|s| (root, s)));
        }
        lap("centres", staged.len(), staged.iter().map(|s| s.1.moves.len()).min().unwrap_or(0));
        if let (Some(extra), 1) = (p.joint_extra, cubes.len()) {
            // In one step: only stagings no longer than the two-phase ones are of use.
            let budget = Budget {
                max_len: staged.first().map_or(30, |s| s.1.moves.len()),
                extra,
                cap: p.staged * 4,
                deadline: None,
            };
            let joint = self.centres.get_or_init(Centres5::load).stage(&roots[0][0], &budget);
            lap("in one", joint.len(), joint.first().map_or(0, |s| s.len()));
            let mut all: Vec<(usize, Staged)> =
                joint.into_iter().map(|moves| (0, Staged { len_a: moves.len(), moves })).collect();
            all.append(&mut staged);
            all.sort_by_key(|s| s.1.moves.len());
            all.truncate(p.staged);
            staged = all;
        }
        if let Some((given, only)) = given {
            let mut all: Vec<(usize, Staged)> =
                given.iter().map(|moves| (0, Staged { len_a: moves.len(), moves: moves.clone() })).collect();
            if !only {
                all.append(&mut staged);
            }
            all.sort_by_key(|s| s.1.moves.len());
            all.truncate(p.staged);
            staged = all;
            lap("given", staged.len(), staged.first().map_or(0, |s| s.1.moves.len()));
        }
        if p.b_insert > 0 {
            let extra = inserted_stagings(&staged, cubes, p.b_insert);
            lap("insert", extra.len(), extra.first().map_or(0, |s| s.1.moves.len()));
            staged.extend(extra);
        }
        // Thousands of edge candidates continue the same centre paths in
        // two frames per axis. Play each shared prefix once in each frame.
        let staged_cubes: Vec<[Cube5; 6]> = staged.par_iter().map(|(root, stage)| {
            std::array::from_fn(|frame| {
                let mut c = roots[*root][frame];
                for &m in &stage.moves {
                    c.apply(self.frames[frame].from_orig[m as usize]);
                }
                c
            })
        }).collect();
        let start_in = |x: &Partial, frame: usize| {
            let map = &self.frames[frame].from_orig;
            let mut cube = staged_cubes[x.stage][frame];
            for &m in &x.moves[x.ends[1]..] {
                cube.apply(map[m as usize]);
            }
            Start { cube, cost: cubes[x.root].1 + x.moves.len(), last: x.moves.last().map_or(255, |&m| map[m as usize]) }
        };
        let starts_of = |from: &[Partial], quarters: usize| -> Vec<Start> {
            from.par_iter().flat_map_iter(|x| (0..quarters).map(|q| start_in(x, x.frame + q))).collect()
        };
        // Phase C, along each axis.
        let from: Vec<Partial> = staged
            .iter()
            .enumerate()
            .flat_map(|(stage, (root, s))| {
                (0..3).map(move |axis| Partial {
                    stage,
                    moves: s.moves.clone(),
                    frame: 2 * axis,
                    ends: vec![s.len_a, s.moves.len()],
                    root: *root,
                })
            })
            .collect();
        // Phase P needs four edge classes with no piece in its slice. The
        // shortest results of phase C can all be alike and offer none; then
        // phase C is asked for more.
        let mut c_keep = p.c_keep;
        let after_p = loop {
            let found = self.edges.phase_c(&starts_of(&from, 1), p.labellings, &limits(c_keep, 10, 0.4));
            let mut after_c = extend(&from, 1, found);
            if let Some(Study::AfterC(pool)) = &mut study {
                pool.select(&mut after_c, &staged)?;
            }
            lap("phase C", after_c.len(), shortest(&after_c));
            // Phase P, with either of the two other axes turning freely.
            let found = self.edges.phase_p_with_entries(&starts_of(&after_c, 2), &limits(p.p_keep, 10, 0.7), p.p_entry);
            let after_p = extend(&after_c, 2, found);
            lap("phase P", after_p.len(), shortest(&after_p));
            if !after_p.is_empty() || after_c.is_empty() || c_keep >= p.c_keep * 512 {
                break after_p;
            }
            c_keep *= 8;
        };
        // Phase E.
        let found = self.edges.phase_e(&starts_of(&after_p, 1), &limits(p.e_keep, 2, 0.9));
        let reduced = extend(&after_p, 1, found);
        lap("phase E", reduced.len(), shortest(&reduced));
        if !finish {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(Study::Orbits(list)) = &mut study {
                list.extend(reduced.iter().map(|x| (x.root, x.moves.clone())));
                list.sort_by_key(|(i, m)| cubes[*i].1 + m.len());
            }
            return match reduced.iter().min_by_key(|x| cubes[x.root].1 + x.moves.len()) {
                Some(x) => {
                    let e = &x.ends;
                    let lens = [e[0], e[1] - e[0], e[2] - e[1], e[3] - e[2], e[4] - e[3], 0];
                    Ok((x.root, Solution5 { moves: x.moves.clone(), lens }))
                }
                None if p.time_ms == 0 => Err("no reduction found".to_string()),
                None => self.run(cubes, &Params5 { time_ms: 0, ..p.clone() }, finish, given, study),
            };
        }
        // The 3x3x3 that is left.
        // A quick solve of every one, then the full effort on the most promising.
        let left: Vec<(usize, C3)> = reduced
            .par_iter()
            .map(|x| {
                let cube = start_in(x, x.frame).cube;
                debug_assert!(is_reduced(&cube));
                (cubes[x.root].1 + x.moves.len(), C3 { cp: cube.c4.cp, co: cube.c4.co, ep: cube.mid.ep, eo: cube.mid.eo })
            })
            .collect();
        #[cfg(not(target_arch = "wasm32"))]
        let exactly = if p.deep_room == EXACT { self.least(&left) } else { None };
        #[cfg(target_arch = "wasm32")]
        let exactly: Option<(usize, Vec<u8>)> = None;
        let found = match &exactly {
            Some(_) => Vec::new(),
            None => self.two.finish_with_room(&self.edges.t3, &left, QUICK, &p.steps(), None, p.deep_room),
        };
        if trace && exactly.is_none() {
            let mut by: std::collections::BTreeMap<(usize, usize), usize> = std::collections::BTreeMap::new();
            for (k, sol) in found.iter().enumerate() {
                *by.entry((left[k].0, sol.len())).or_insert(0) += 1;
            }
            let roots: std::collections::BTreeSet<usize> = reduced.iter().map(|x| x.root).collect();
            eprintln!("  reductions from {} cubes; (moves before the 3x3x3, 3x3x3) -> count: {:?}", roots.len(), by);
        }
        let best = match exactly {
            Some((k, moves)) => Some((left[k].0 + moves.len(), &reduced[k], moves)),
            None => (0..found.len())
                .min_by_key(|&k| (left[k].0 + found[k].len(), k))
                .map(|k| (left[k].0 + found[k].len(), &reduced[k], found[k].clone())),
        };
        let Some((_, x, sol3)) = best else {
            // A step cut short by the clock left the next one nothing to work with.
            return match p.time_ms {
                0 => Err("no reduction found".to_string()),
                _ => self.run(cubes, &Params5 { time_ms: 0, ..p.clone() }, finish, given, study),
            };
        };
        lap("3x3x3", 1, cubes[x.root].1 + x.moves.len() + sol3.len());
        let assemble = |x: &Partial, end: &[u8]| {
            let map = &self.frames[x.frame].to_orig;
            x.moves.iter().copied().chain(end.iter().map(|&m| map[m as usize])).collect::<Vec<u8>>()
        };
        if let Some(Study::AfterC(pool)) = &mut study {
            pool.record(x);
        }
        if let Some(Study::Alternatives(alts)) = study {
            let mut order: Vec<_> = (0..reduced.len()).collect();
            order.sort_by_key(|&k| (left[k].0 + found[k].len(), left[k].0));
            alts.extend(order.into_iter().take(8).map(|k| assemble(&reduced[k], &found[k])));
        }
        let moves = assemble(x, &sol3);
        let e = &x.ends;
        let lens = [e[0], e[1] - e[0], e[2] - e[1], e[3] - e[2], e[4] - e[3], sol3.len()];
        Ok((x.root, Solution5 { moves, lens }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::inv_seq;

    #[test]
    fn inserting_an_outer_turn_preserves_staging_in_every_frame() {
        for face in 0..6 {
            let axis = face % 3;
            let u = 3 * ((axis + 1) % 3);
            let f = 3 * ((axis + 2) % 3);
            let wide = 18 + 3 * face;
            let path = vec![f, u, wide, u, f, wide + 2];
            let mut start = Cube5::solved();
            start.apply_seq(&inv_seq(&path));
            let staged = [(0, Staged { moves: path.clone(), len_a: 1 })];
            let extra = inserted_stagings(&staged, &[(vec![], 0)], 1);
            // Before the first U and the last F. A wide turn followed by
            // an outer turn on its own axis would be in the wrong order.
            assert_eq!(extra.len(), 12);
            for (root, s) in extra {
                assert_eq!(root, 0);
                assert_eq!(s.len_a, 1);
                assert_eq!(s.moves[0], path[0]);
                assert_eq!(s.moves.len(), path.len() + 1);
                let mut end = start;
                end.apply_seq(&s.moves);
                assert!(Stage5::is_staged(&end));
                assert_ne!(end.c4.ep, Cube5::solved().c4.ep);
            }
        }
    }

    #[test]
    fn insertion_budget_goes_to_the_cheapest_nonempty_b() {
        let staged = [
            (0, Staged { moves: vec![0, 21], len_a: 0 }),
            (1, Staged { moves: vec![0], len_a: 1 }),
            (1, Staged { moves: vec![6, 0, 21], len_a: 1 }),
        ];
        let roots = [(vec![], 3), (vec![], 0)];
        assert!(inserted_stagings(&staged, &roots, 0).is_empty());
        assert!(inserted_stagings(&staged[1..2], &roots, 1).is_empty());
        let extra = inserted_stagings(&staged, &roots, 1);
        assert_eq!(extra.len(), 6);
        assert!(extra.iter().all(|(root, s)| *root == 1 && s.len_a == 1));
    }
}
