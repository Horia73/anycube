//! Try one more reduction length when the ordinary answer misses the goal.
//! Only a shorter total can replace the answer already in hand.
use super::{P2Cand, Params, Solver};
use crate::c3::C3;
use crate::tables::{ct3_mask, ct3_parity, sigma_of};
use crate::two3::Effort;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub(super) struct Hit {
    pub endpoint: usize,
    pub phase3: Vec<u8>,
    pub cube: C3,
    pub end: Vec<u8>,
}

impl Solver {
    pub(super) fn long_finish(
        &self,
        found: &[P2Cand],
        seen: &mut HashSet<C3>,
        level: u8,
        incumbent: usize,
        p: &Params,
    ) -> Option<Hit> {
        let room = incumbent.checked_sub(level as usize + 1)?;
        let wanted = p.target4.saturating_sub(level as usize);
        // Long cuts produce thousands of reductions. Skip the expensive
        // endpoints when only a particularly short finish would help.
        let cap = if wanted >= 14 { 13 } else { 12 };
        let parts: Vec<_> = found
            .par_iter()
            .enumerate()
            .filter(|(_, c)| c.value <= level && level - c.len12 <= cap)
            .map(|(i, c)| {
                let mut out = Vec::new();
                let last = c.moves.last().copied().unwrap_or(255);
                self.dfs3(
                    &sigma_of(&c.cube),
                    ct3_mask(&c.cube),
                    ct3_parity(&c.cube),
                    (level - c.len12) as usize,
                    last,
                    0,
                    &mut [0; 64],
                    i,
                    &mut out,
                    p.n3,
                );
                out
            })
            .collect();
        let roots: Vec<_> = parts
            .into_iter()
            .flatten()
            .filter_map(|(i, moves)| {
                let mut cube = found[i].cube;
                cube.apply_seq(&moves);
                let c3 = C3::from_cube(&cube.with_home_centres()?)?;
                seen.insert(c3).then_some((i, moves, c3))
            })
            .take(p.n3)
            .collect();
        // Going one move deeper costs about an order of magnitude.
        let max_depth = match roots.len() {
            0..=48 => 12,
            49..=700 => 11,
            _ => 10,
        };
        let depth = wanted.saturating_sub(3).clamp(9, max_depth).min(room);
        let best = AtomicUsize::new(room);
        let (_, i, end) = roots
            .par_iter()
            .enumerate()
            .filter_map(|(i, (_, _, c))| {
                let cap = best.load(Relaxed);
                let sol = self
                    .two
                    .solve_within(&self.t3, c, Effort { depth, variants: 6 }, cap)?;
                best.fetch_min(sol.len(), Relaxed);
                Some((sol.len(), i, sol))
            })
            .min_by_key(|&(len, i, _)| (len, i))?;
        let (endpoint, phase3, cube) = roots.into_iter().nth(i)?;
        Some(Hit {
            endpoint,
            phase3,
            cube,
            end,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::cube::{parse_moves, Cube};
    use crate::solver::{Params, Solver};

    #[test]
    #[ignore = "uses the cached native 4x4 tables"]
    fn target4_preserves_or_improves_the_existing_solution() {
        let solver = Solver::new();
        let p = Params {
            joint_nodes: 2_000_000,
            first333: 9,
            deeper333: vec![],
            extra3: 0,
            n3: 64,
            ..Params::default()
        };
        for s in std::fs::read_to_string("bench/scrambles-1000.txt")
            .unwrap()
            .lines()
            .take(3)
        {
            let cube = Cube::from_moves(&parse_moves(s).unwrap());
            let seed = solver.solve(&cube, &p).unwrap();
            let accept = Params {
                target4: seed.moves.len(),
                ..p.clone()
            };
            assert_eq!(seed.moves, solver.solve(&cube, &accept).unwrap().moves);
            let improve = Params {
                target4: seed.moves.len() - 1,
                ..p.clone()
            };
            let answer = solver.solve(&cube, &improve).unwrap();
            assert!(answer.moves.len() <= seed.moves.len());
            if answer.moves.len() == seed.moves.len() {
                assert_eq!(answer.moves, seed.moves);
            }
            assert_eq!(answer.moves.len(), answer.lens.iter().sum::<usize>());
            let mut check = cube;
            check.apply_seq(&answer.moves);
            assert!(check.is_solved());
        }
    }
}
