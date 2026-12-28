//! Exact 3x3x3 search with a length limit: finds the shortest solution of at
//! most `max_len` moves, or proves there is none. IDA* whose lower bound is
//! the exact distance, along each of the three axes, to the subgroup with
//! untwisted corners, unflipped edges and the four slice edges in place.

use crate::big2::Big2;
use crate::c3::{C3, T3};
use crate::cube::{inv_move, skip_move, tables as cube_tables};
use crate::first3::First3;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering::Relaxed};
use std::time::Instant;

pub struct Opt3<'a> {
    t: &'a T3,
    big: &'a Big2,
    /// Per axis: the move seen from that axis' frame.
    axis_move: [[u8; 18]; 3],
    /// Outer turns that leave the slice subgroup unchanged in each frame.
    in_slice: [u32; 3],
    inverse: Option<(&'a First3, &'static [u8])>,
}

pub enum Outcome {
    Solved(Vec<u8>),
    /// No solution of at most `max_len` moves exists.
    None,
    /// The node budget ran out first.
    Aborted,
}

const BATCH: u64 = 1 << 12;

struct Ctx<'a> {
    o: &'a Opt3<'a>,
    root: C3,
    path: [u8; 32],
    nodes: u64,
    budget: &'a AtomicI64,
    aborted: bool,
    /// Set by another thread that found a solution, or checked against a deadline.
    stop: Option<&'a AtomicBool>,
    deadline: Option<Instant>,
}

impl<'a> Opt3<'a> {
    pub fn new(t: &'a T3, big: &'a Big2) -> Opt3<'a> {
        let ct = cube_tables();
        let mut axis_move = [[0u8; 18]; 3];
        for (a, (r, _, _)) in t.frames.iter().enumerate() {
            for m in 0..18 {
                axis_move[a][m] = ct.relabel[ct.rot_inv[*r]][m];
                assert!(axis_move[a][m] < 18);
            }
        }
        let in_slice = axis_move.map(|moves| {
            moves.iter().enumerate().fold(0, |mask, (m, &turn)| {
                if matches!(turn, 0..=2 | 9..=11) { mask | (1 << m) } else { mask }
            })
        });
        Opt3 { t, big, axis_move, in_slice, inverse: None }
    }

    /// Use the existing two-phase table to test the inverse of each
    /// position too. The derived 35 MB index is shared across searches.
    pub fn with_inverse(mut self, two: &'a crate::two3::Two3) -> Self {
        self.inverse = Some((&two.first, two.first.inverse_bounds()));
        self
    }

    fn advance_inverse(&self, rev: &[C3; 3], m: u8) -> [C3; 3] {
        std::array::from_fn(|a| {
            let k = inv_move(self.axis_move[a][m as usize]);
            self.t.moves[k as usize].mul(&rev[a])
        })
    }

    /// The slice subgroup is contained in the domino subgroup. Round
    /// its lower bound up to the residue from the exact slice table.
    /// At a tight bound, a move along that axis cannot start a solution.
    /// Its inverse would be the last turn of the reversed solution and
    /// removing that turn would already leave the slice subgroup solved.
    #[inline]
    fn inverse_moves(&self, rev: &[C3; 3], rem: usize) -> u32 {
        let Some((first, bounds)) = self.inverse else { return u32::MAX };
        let mut probes = [(0, 0); 3];
        for (a, c) in rev.iter().enumerate() {
            let (tw, fl, ss) = (c.twist(), c.flip(), self.big.ss(self.t, c));
            let index = self.big.index(tw, fl, ss);
            self.big.prefetch(index);
            let key = first.key(tw, fl, ss / 24).0;
            crate::search::fetch(bounds, key >> 2);
            probes[a] = (key, index);
        }
        let mut allowed = (1 << 18) - 1;
        for (a, (key, index)) in probes.into_iter().enumerate() {
            let code = (bounds[key >> 2] >> (2 * (key & 3))) & 3;
            let lo = [9u8, 10, 8, 0][code as usize];
            let d = (lo + (self.big.get(index) + 3 - lo % 3) % 3) as usize;
            if d > rem { return 0; }
            if d == rem {
                allowed &= !self.in_slice[a];
            }
        }
        allowed
    }

    /// Coordinates and exact distances of `cube` along the three axes.
    pub fn prepare(&self, cube: &C3) -> Root {
        let mut st = [[0u16; 3]; 3];
        let mut d = [0u8; 3];
        let mut rev = [C3::identity(); 3];
        for (a, (_, rinv, rot)) in self.t.frames.iter().enumerate() {
            let c = rinv.mul(cube).mul(rot);
            rev[a] = c.inverse();
            let (tw, fl, ss) = (c.twist(), c.flip(), self.big.ss(self.t, &c));
            st[a] = [tw as u16, fl as u16, ss as u16];
            d[a] = self.big.exact(self.t, tw, fl, ss);
        }
        Root { cube: *cube, st, d, rev }
    }

    /// One move from a node, without pruning.
    #[inline(always)]
    fn step(&self, st: &[u16; 3], axis: usize, m: u8) -> ([u16; 3], usize) {
        let mm = self.axis_move[axis][m as usize] as usize;
        let c = [
            self.t.twist_mv[st[0] as usize][mm],
            self.t.flip_mv[st[1] as usize][mm],
            self.big.ss_mv[st[2] as usize][mm],
        ];
        let index = self.big.index(c[0] as usize, c[1] as usize, c[2] as usize);
        (c, index)
    }

    fn child(&self, st: &[[u16; 3]; 3], d: &[u8; 3], m: u8) -> ([[u16; 3]; 3], [u8; 3]) {
        let mut nst = [[0u16; 3]; 3];
        let mut nd = [0u8; 3];
        for a in 0..3 {
            let (c, index) = self.step(&st[a], a, m);
            nd[a] = neighbour(d[a], self.big.get(index));
            nst[a] = c;
        }
        (nst, nd)
    }

    /// The optimal solution, searched on all cores, length by length, until `deadline`.
    ///
    /// `known` is the length of a solution the caller already has (21 if it has none): only
    /// shorter ones are looked for. If none is found and `proven_lower_bound` comes back as
    /// `known`, the caller's solution is optimal.
    pub fn solve_optimal(&self, root: &Root, deadline: Instant, known: usize) -> Optimal {
        if root.cube == C3::identity() {
            return Optimal { solution: Some(Vec::new()), proven_lower_bound: 0 };
        }
        let budget = AtomicI64::new(i64::MAX);
        let mut lower = root.lower_bound().max(1);
        for len in lower..known {
            if Instant::now() >= deadline {
                break;
            }
            // Split the search two moves deep; the first piece to find a solution stops the rest.
            let mut jobs = Vec::new();
            for m1 in 0..18u8 {
                let (s1, d1) = self.child(&root.st, &root.d, m1);
                if bound(&d1) > len - 1 {
                    continue;
                }
                if len == 1 {
                    jobs.push((vec![m1], s1, d1));
                    continue;
                }
                for m2 in 0..18u8 {
                    if skip_move(m1, m2) {
                        continue;
                    }
                    let (s2, d2) = self.child(&s1, &d1, m2);
                    if bound(&d2) <= len - 2 {
                        jobs.push((vec![m1, m2], s2, d2));
                    }
                }
            }
            let stop = AtomicBool::new(false);
            let found = jobs.par_iter().find_map_any(|(prefix, st, d)| {
                let mut ctx = Ctx {
                    o: self,
                    root: root.cube,
                    path: [0; 32],
                    nodes: 0,
                    budget: &budget,
                    aborted: false,
                    stop: Some(&stop),
                    deadline: Some(deadline),
                };
                ctx.path[..prefix.len()].copy_from_slice(prefix);
                let rem = len - prefix.len();
                let hit = if rem == 0 {
                    ctx.solved(len)
                } else {
                    let rev = prefix.iter().fold(root.rev, |r, &m| self.advance_inverse(&r, m));
                    ctx.dfs(st, d, &rev, rem, prefix[prefix.len() - 1], prefix.len())
                };
                if hit {
                    stop.store(true, Relaxed);
                    Some(ctx.path[..len].to_vec())
                } else {
                    None
                }
            });
            if found.is_some() {
                return Optimal { solution: found, proven_lower_bound: len };
            }
            if Instant::now() > deadline {
                break;
            }
            lower = len + 1;
        }
        Optimal { solution: None, proven_lower_bound: lower }
    }

    /// Shortest solution with `min_len..=max_len` moves, assuming none is shorter than `min_len`.
    /// `budget` is a shared node allowance; the search aborts when it is used up.
    pub fn solve(&self, root: &Root, min_len: usize, max_len: usize, budget: &AtomicI64) -> Outcome {
        if root.cube == C3::identity() {
            return Outcome::Solved(Vec::new());
        }
        let mut ctx = Ctx {
            o: self,
            root: root.cube,
            path: [0; 32],
            nodes: 0,
            budget,
            aborted: false,
            stop: None,
            deadline: None,
        };
        for len in root.lower_bound().max(min_len).max(1)..=max_len.min(31) {
            if ctx.dfs(&root.st, &root.d, &root.rev, len, 255, 0) {
                return Outcome::Solved(ctx.path[..len].to_vec());
            }
            if ctx.aborted {
                return Outcome::Aborted;
            }
        }
        Outcome::None
    }
}

/// Result of `Opt3::solve_optimal`.
pub struct Optimal {
    /// The shortest solution, if one was found before the deadline.
    pub solution: Option<Vec<u8>>,
    /// Every shorter length than this was searched completely without a solution.
    pub proven_lower_bound: usize,
}

pub struct Root {
    cube: C3,
    st: [[u16; 3]; 3],
    d: [u8; 3],
    rev: [C3; 3],
}

impl Root {
    /// Lower bound on the solution length.
    pub fn lower_bound(&self) -> usize {
        bound(&self.d)
    }
}

/// If all three distances are equal and non-zero, one more move is needed:
/// the last move would have to leave the domino subgroup of none of the axes.
#[inline(always)]
fn bound(d: &[u8; 3]) -> usize {
    let m = d[0].max(d[1]).max(d[2]) as usize;
    if d[0] == d[1] && d[1] == d[2] && d[0] != 0 {
        m + 1
    } else {
        m
    }
}

// A neighbour is at distance d-1, d or d+1. The table says which, modulo 3.
#[inline(always)]
fn neighbour(d: u8, value: u8) -> u8 {
    d + (value + 3 - (d + 2) % 3) % 3 - 1
}

impl Ctx<'_> {
    fn dfs(&mut self, st: &[[u16; 3]; 3], d: &[u8; 3], rev: &[C3; 3], rem: usize, last: u8, depth: usize) -> bool {
        let big = self.o.big;
        let limit = (rem - 1) as u8;
        let allowed = if (6..=11).contains(&rem) { self.o.inverse_moves(rev, rem) } else { u32::MAX };
        if allowed == 0 { return false; }
        // The largest distance rejects the most moves. Overlap its
        // independent reads, then pay for the other axes only on hits.
        let mut axes = [0, 1, 2];
        if d[axes[0]] < d[axes[1]] { axes.swap(0, 1); }
        if d[axes[1]] < d[axes[2]] { axes.swap(1, 2); }
        if d[axes[0]] < d[axes[1]] { axes.swap(0, 1); }
        let first = axes[0];
        let mut children = [(0u8, [0u16; 3], 0usize); 18];
        let mut count = 0;
        for m in 0..18u8 {
            if allowed >> m & 1 == 0 || last != 255 && skip_move(last, m) {
                continue;
            }
            let (c, index) = self.o.step(&st[first], first, m);
            big.prefetch(index);
            children[count] = (m, c, index);
            count += 1;
        }
        'moves: for &(m, c, index) in &children[..count] {
            let distance = neighbour(d[first], big.get(index));
            if distance > limit {
                continue;
            }
            let mut nst = [[0u16; 3]; 3];
            let mut nd = [0u8; 3];
            nst[first] = c;
            nd[first] = distance;
            for a in [axes[1], axes[2]] {
                let (c, index) = self.o.step(&st[a], a, m);
                nd[a] = neighbour(d[a], big.get(index));
                if nd[a] > limit {
                    continue 'moves;
                }
                nst[a] = c;
            }
            if bound(&nd) > rem - 1 {
                continue;
            }
            self.nodes += 1;
            if self.nodes % BATCH == 0
                && (self.budget.fetch_sub(BATCH as i64, Relaxed) < 0
                    || self.stop.is_some_and(|s| s.load(Relaxed))
                    || self.deadline.is_some_and(|d| Instant::now() > d))
            {
                self.aborted = true;
                return false;
            }
            self.path[depth] = m;
            if rem == 1 {
                if self.solved(depth + 1) {
                    return true;
                }
                continue;
            }
            let next;
            let child = if self.o.inverse.is_some() && rem > 6 {
                next = self.o.advance_inverse(rev, m);
                &next
            } else {
                rev
            };
            if self.dfs(&nst, &nd, child, rem - 1, m, depth + 1) {
                return true;
            }
            if self.aborted {
                return false;
            }
        }
        false
    }

    fn solved(&self, len: usize) -> bool {
        let mut c = self.root;
        for &m in &self.path[..len] {
            c = c.mul(&self.o.t.moves[m as usize]);
        }
        c == C3::identity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::{parse_moves, Cube};

    #[test]
    #[ignore = "uses the cached native 3x3 and 1.7 GB slice tables"]
    fn inverse_bounds_allow_every_known_solution_and_match_short_proofs() {
        let t = T3::new();
        let big = Big2::load(&t);
        let two = crate::two3::Two3::load(&t);
        let plain = Opt3::new(&t, &big);
        let fast = Opt3::new(&t, &big).with_inverse(&two);
        let budget = AtomicI64::new(i64::MAX);
        let mut seed = 8941u64;
        for i in 0..512 {
            let mut c = C3::identity();
            let mut last = 255;
            let mut path = vec![];
            while path.len() < 12 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let m = ((seed >> 32) % 18) as u8;
                if last != 255 && skip_move(last, m) { continue; }
                path.push(m);
                c = c.mul(&t.moves[m as usize]);
                last = m;
            }
            let root = fast.prepare(&c);
            let mut rev = root.rev;
            for rem in (1..=path.len()).rev() {
                let m = inv_move(path[rem - 1]);
                assert_ne!(fast.inverse_moves(&rev, rem) & (1 << m), 0);
                rev = fast.advance_inverse(&rev, m);
                c = c.mul(&t.moves[m as usize]);
                for (a, (_, rinv, rot)) in t.frames.iter().enumerate() {
                    assert_eq!(rev[a], rinv.mul(&c).mul(rot).inverse());
                }
            }
            if i < 64 {
                let Outcome::Solved(w) = plain.solve(&root, 0, 12, &budget) else { panic!() };
                let Outcome::Solved(v) = fast.solve(&root, 0, 12, &budget) else { panic!() };
                assert_eq!(v, w);
                assert!(matches!(fast.solve(&root, 0, w.len() - 1, &budget), Outcome::None));
                let until = Instant::now() + std::time::Duration::from_secs(30);
                let proof = fast.solve_optimal(&root, until, w.len());
                assert!(proof.solution.is_none());
                assert_eq!(proof.proven_lower_bound, w.len());
            }
        }
    }

    #[test]
    fn distance_modulo_three_recovers_each_neighbour() {
        for d in 1u8..=20 {
            for next in d - 1..=d + 1 {
                assert_eq!(neighbour(d, next % 3), next);
            }
        }
        assert_eq!(neighbour(0, 0), 0);
        assert_eq!(neighbour(0, 1), 1);
    }

    #[test]
    #[ignore = "needs the 1.7 GB slice table"]
    fn finds_optimal_solutions() {
        let t = T3::new();
        let big = Big2::load(&t);
        let o = Opt3::new(&t, &big);
        let budget = AtomicI64::new(i64::MAX);
        for (scr, opt) in [("U", 1), ("R U R' U'", 4), ("F R U' B2 L D F' R2 U B D2", 11)] {
            let cube = Cube::from_moves(&parse_moves(scr).unwrap());
            let c3 = C3::from_cube(&cube).unwrap();
            let root = o.prepare(&c3);
            match o.solve(&root, 0, 20, &budget) {
                Outcome::Solved(sol) => {
                    let mut c = cube;
                    c.apply_seq(&sol);
                    assert_eq!(c, Cube::solved());
                    assert_eq!(sol.len(), opt, "{}", scr);
                }
                _ => panic!("no solution for {}", scr),
            }
            assert!(matches!(o.solve(&root, 0, opt - 1, &budget), Outcome::None));
        }
    }

    /// With a solution in hand only shorter ones are looked for: a longer one is beaten, the
    /// optimal one is shown to be optimal.
    #[test]
    #[ignore = "needs the 1.7 GB slice table"]
    fn a_known_solution_is_beaten_or_proven() {
        let t = T3::new();
        let big = Big2::load(&t);
        let o = Opt3::new(&t, &big);
        let far = Instant::now() + std::time::Duration::from_secs(600);
        for (scr, opt) in [("R U R' U'", 4), ("F R U' B2 L D F' R2 U B D2", 11)] {
            let cube = Cube::from_moves(&parse_moves(scr).unwrap());
            let root = o.prepare(&C3::from_cube(&cube).unwrap());
            let expired = o.solve_optimal(&root, Instant::now(), opt + 2);
            assert!(expired.solution.is_none());
            assert_eq!(expired.proven_lower_bound, root.lower_bound().max(1));
            let found = o.solve_optimal(&root, far, opt + 2);
            assert_eq!(found.solution.map(|s| s.len()), Some(opt), "{}", scr);
            let proven = o.solve_optimal(&root, far, opt);
            assert!(proven.solution.is_none() && proven.proven_lower_bound == opt, "{}", scr);
        }
    }
}
