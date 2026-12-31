//! Retrospective width choices on the next row of centres.
use super::{Cand, Geometry, SolverN, Step};
use rayon::prelude::*;

impl SolverN {
    /// An alternative to stage() for larger cubes. The same row searches
    /// admit further starting states with no additional turns in the prefix.
    pub fn stage_with_cuts(
        &self,
        g: &Geometry,
        f: &[u8],
        variants: usize,
    ) -> Result<Vec<usize>, String> {
        if g.n < 8 || f.len() != 6 * g.n * g.n || variants > 256 {
            return Err("expected N >= 8, 6N² facelets and at most 256 cuts".into());
        }
        let mut routes =
            self.stage_observed(g, f, g.n % 2 == 1, &self.staging, variants, |_, _, _| {})?;
        let path = routes.swap_remove(0);
        let mut end = f.to_vec();
        g.apply_seq(&mut end, &path);
        if !super::is_staged(g, &end) {
            return Err("expanded staging did not preserve the axes".into());
        }
        Ok(path)
    }
}

fn core(g: &Geometry, f: &[u8], a: usize, pass: usize) -> bool {
    let n = g.n;
    let range = a + 1..n - a - 1;
    (0..6).all(|face| {
        range.clone().all(|i| {
            range.clone().all(|j| {
                let c = f[(face * n + i) * n + j] as usize % 3;
                if pass == 0 {
                    (c == 1) == (face % 3 == 1)
                } else {
                    c == face % 3
                }
            })
        })
    })
}

fn variants_for(
    g: &Geometry,
    c: &Cand,
    pair: (usize, usize),
    pass: usize,
    floor: usize,
    trials: usize,
) -> Vec<Cand> {
    let (a, b) = pair;
    let first = b == g.n / 2 - 1;
    // At the start of a new row widen outer turns up to a. Within
    // the row, width a+1 may reach the next, uncommitted column b.
    // None of the already matched columns deeper than b changes.
    let (from, to) = if first { (0, a) } else { (a, b) };
    let mut local = vec![0; g.move_count()];
    for (m, &actual) in c.to_start.iter().enumerate() {
        local[actual] = m;
    }
    let cut = floor.max(c.moves.len().saturating_sub(40));
    let mut word: Vec<_> = c.moves.iter().skip(cut).map(|&m| local[m]).collect();
    let choices: Vec<_> = word
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| {
            let allowed =
                (first && pass == 0) || m % 3 == 1 || ((first || pass == 0) && m / 3 % 3 == 1);
            (m / 18 == from && allowed).then_some(i)
        })
        .collect();
    if choices.is_empty() {
        return vec![];
    }
    let start = choices[0];
    let mut x = c.f.clone();
    for &m in word[start..].iter().rev() {
        g.apply(&mut x, m / 3 * 3 + 2 - m % 3);
    }
    let limit = 1u64 << choices.len();
    let delta = 18 * (to - from);
    let mut result = Vec::new();
    let mut used = std::collections::BTreeSet::new();
    for t in 1..=trials.min(limit as usize - 1) {
        let mask = if limit <= trials as u64 + 1 {
            t as u64
        } else {
            // Include the last few single changes. Spread all other
            // patterns over the complete history, deterministically.
            if t <= 4 && t <= choices.len() {
                1 << (choices.len() - t)
            } else {
                (t as u64).wrapping_mul(0x9e3779b97f4a7c15) & (limit - 1)
            }
        };
        for (bit, &pos) in choices.iter().enumerate() {
            word[pos] = local[c.moves[cut + pos]] + if mask & (1 << bit) != 0 { delta } else { 0 };
        }
        let mut f = x.clone();
        g.apply_seq(&mut f, &word[start..]);
        if !first && !core(g, &f, a, pass) {
            continue;
        }
        // Deduplicate equivalent starts on the obliques being targeted.
        let mut stamp = 0u64;
        for face in 0..6 {
            for i in [a, g.n - 1 - a] {
                for j in [b, g.n - 1 - b] {
                    for (r, s) in [(i, j), (j, i)] {
                        stamp = (stamp << 1)
                            | u64::from(f[(face * g.n + r) * g.n + s] % 3 == 1 - pass as u8);
                    }
                }
            }
        }
        if !used.insert(stamp) || f == c.f {
            continue;
        }
        let mut moves = c.moves[..cut].to_vec();
        moves.extend(word.iter().map(|&m| c.to_start[m]));
        result.push(Cand {
            f,
            moves,
            to_start: c.to_start.clone(),
        });
    }
    result
}

pub(super) fn extend(
    g: &Geometry,
    pool: &mut Vec<Cand>,
    step: &Step,
    pass: usize,
    floor: usize,
    trials: usize,
) {
    let d = match step {
        Step::Rows6(_, d) | Step::Rows7(_, d) => d,
        _ => return,
    };
    let extra: Vec<_> = pool
        .par_iter()
        .flat_map_iter(|c| variants_for(g, c, (d[1] - 1, d[2] - 1), pass, floor, trials))
        .collect();
    pool.extend(extra);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::staging::seen;

    #[test]
    fn recut_prefixes_keep_their_length_and_replay_in_original_frame() {
        for n in [8, 9, 20, 32] {
            let g = Geometry::new(n);
            let mut initial = g.solved();
            let hold = [1, 0];
            let to_start = g.frame_moves(&hold);
            let mut local = seen(&g, &initial, &hold, true);
            let mut moves = Vec::new();
            for m in [0, 4, 8, 2, 13, 7, 10] {
                g.apply(&mut local, m);
                moves.push(to_start[m]);
            }
            let cand = Cand {
                f: local,
                moves,
                to_start,
            };
            let variants = variants_for(&g, &cand, (1, n / 2 - 1), 0, 0, 48);
            assert!(!variants.is_empty());
            for other in variants {
                assert_eq!(other.moves.len(), cand.moves.len());
                let mut x = initial.clone();
                g.apply_seq(&mut x, &other.moves);
                assert_eq!(seen(&g, &x, &hold, true), other.f);
                assert!(core(&g, &other.f, 1, 0));
            }
            g.apply_seq(&mut initial, &cand.moves);
            assert_eq!(seen(&g, &initial, &hold, true), cand.f);
        }
    }

    #[test]
    #[ignore = "loads the 4-7 solver tables"]
    fn staging_is_legal_and_zero_cuts_match_the_classic_solver() {
        let solver = SolverN::load();
        for n in [8, 9, 10] {
            let g = Geometry::new(n);
            let mut x = g.solved();
            let mut seed = n as u64;
            for _ in 0..n * 50 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                g.apply(&mut x, (seed >> 33) as usize % g.move_count());
            }
            let zero = solver.stage_with_cuts(&g, &x, 0).unwrap();
            assert_eq!(solver.stage(&g, &x).unwrap().len(), zero.len());
            let words = solver.stage_with_cuts(&g, &x, 16).unwrap();
            g.apply_seq(&mut x, &words);
            assert!(super::super::is_staged(&g, &x));
            for k in 1..n / 2 {
                let sub = g.sub_facelets(&x, &[0, k, n - 1 - k, n - 1]);
                let cube = crate::cube::Cube::from_facelets(&g.to_string(&sub)).unwrap();
                assert_eq!(cube.wing_parity(), 0);
            }
        }
    }
}
