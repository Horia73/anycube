//! Reopen a protected block when it is representable by the next row search.
use super::{recut, Cand, Geometry, SolverN, Step};
use rayon::prelude::*;

impl SolverN {
    /// Stage with cuts and legal deletions or changes of width in older turns.
    ///
    /// The original starts remain available. As in `stage_with_cuts`, `variants`
    /// controls the additional widening masks (0..=256). Even with zero masks,
    /// each start can admit single edits of recent turns. This is a separate
    /// search, so beam truncation can return a longer prefix than either
    /// `stage` or `stage_with_cuts`.
    pub fn stage_with_splices(
        &self,
        g: &Geometry,
        f: &[u8],
        variants: usize,
    ) -> Result<Vec<usize>, String> {
        if g.n < 8 || f.len() != 6 * g.n * g.n || variants > 256 {
            return Err("expected N >= 8, 6N² facelets and at most 256 cuts".into());
        }
        let mut routes = self.stage_expanded(
            g,
            f,
            g.n % 2 == 1,
            &self.staging,
            |pool, step, pass, floor| {
                let d = match step {
                    Step::Rows6(_, d) | Step::Rows7(_, d) => d,
                    _ => return,
                };
                let (a, b) = (d[1] - 1, d[2] - 1);
                let extra: Vec<_> = pool
                    .par_iter()
                    .flat_map_iter(|c| edits(g, c, a, b, pass, floor))
                    .collect();
                if variants > 0 {
                    recut::extend(g, pool, step, pass, floor, variants);
                }
                pool.extend(extra);
            },
            |_, _, _| {},
        )?;
        let path = routes.swap_remove(0);
        let mut end = f.to_vec();
        g.apply_seq(&mut end, &path);
        if !super::is_staged(g, &end) {
            return Err("splice did not preserve the axes".into());
        }
        for k in 1..g.n / 2 {
            let sub = g.sub_facelets(&end, &[0, k, g.n - 1 - k, g.n - 1]);
            let cube = crate::cube::Cube::from_facelets(&g.to_string(&sub))?;
            if cube.wing_parity() != 0 {
                return Err(format!("splice left odd wing orbit {k}"));
            }
        }
        Ok(path)
    }
}

/// The next row search acts on widths 1, a+1 and b+1. For the completed
/// middle of strip a, all cells must still agree on the active axis. On
/// pass 0 also require the inner block to keep its LR allocation. On pass
/// 1 the solver can solve the projected inner X and T centres again. Regions
/// acted on as one by the next search must agree with their representative.
/// The middle itself stays on its axis. When b is the innermost even layer,
/// there is no middle and we conservatively anchor one inner corner instead.
fn valid(f: &[u8], n: usize, a: usize, b: usize, pass: usize) -> bool {
    let last = n - 1;
    let mid = n / 2;
    let group = |i: usize| {
        if i <= b {
            b
        } else if i >= last - b {
            last - b
        } else {
            mid
        }
    };
    (0..6).all(|face| {
        let at = |i: usize, j: usize| f[(face * n + i) * n + j] % 3;
        let axis = 1 - pass as u8;
        for i in [a, last - a] {
            for j in b + 1..last - b {
                if (at(i, j) == axis) != (at(i, mid) == axis)
                    || (at(j, i) == axis) != (at(mid, i) == axis)
                {
                    return false;
                }
            }
        }
        for i in a + 1..last - a {
            for j in a + 1..last - a {
                let c = at(i, j);
                if pass == 0 {
                    if (c == 1) != (face % 3 == 1) {
                        return false;
                    }
                } else {
                    let (r, s) = (group(i), group(j));
                    let target = if r == mid && s == mid {
                        face as u8 % 3
                    } else {
                        at(r, s)
                    };
                    if c != target {
                        return false;
                    }
                }
            }
        }
        true
    })
}

/// Change one paid turn or remove it outright. Work in the local frame,
/// retaining the actual physical path for replay. Undo the suffix just once.
fn edits(g: &Geometry, c: &Cand, a: usize, b: usize, pass: usize, floor: usize) -> Vec<Cand> {
    let mut out = vec![];
    let mut local = vec![0; g.move_count()];
    for (i, &m) in c.to_start.iter().enumerate() {
        local[m] = i;
    }
    let mut x = c.f.clone();
    let mut suffix = vec![];
    for i in (floor.max(c.moves.len().saturating_sub(14))..c.moves.len()).rev() {
        let m = local[c.moves[i]];
        g.apply(&mut x, m / 3 * 3 + 2 - m % 3);
        for depth in [None, Some(a), Some(b)] {
            if depth == Some(m / 18) {
                continue;
            }
            // The second pass already preserves LR. Never introduce a
            // quarter turn of a non-LR inner layer. On the outermost ring,
            // changing a deep quarter turn would also invalidate a wing
            // parity that the remaining stages can no longer repair.
            if pass == 1 && m % 3 != 1 {
                if a == 1 && m / 18 > b {
                    continue;
                }
                if m / 3 % 3 != 1 && depth.is_some() {
                    continue;
                }
            }
            let mut f = x.clone();
            let alt = depth.map(|d| d * 18 + m % 18);
            if let Some(t) = alt {
                g.apply(&mut f, t);
            }
            for &t in suffix.iter().rev() {
                g.apply(&mut f, t);
            }
            if !valid(&f, g.n, a, b, pass) {
                continue;
            }
            let mut moves = c.moves.clone();
            if let Some(t) = alt {
                moves[i] = c.to_start[t];
            } else {
                moves.remove(i);
            }
            out.push(Cand {
                moves,
                f,
                to_start: c.to_start.clone(),
            });
        }
        suffix.push(m);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::staging::seen;

    #[test]
    fn protected_rows_and_blocks_must_still_agree() {
        for n in [10, 11, 20] {
            let g = Geometry::new(n);
            let mut x = g.solved();
            // The R turn changes all centres of one projected block at once.
            // Their relation is represented by a single cell of the small cube.
            g.apply(&mut x, 3 * 18 + 3);
            assert!(valid(&x, n, 1, 3, 1));
            let bad = |idx: usize, pass: usize| {
                let mut y = x.clone();
                y[idx] = if pass == 0 { 1 } else { 2 };
                assert!(!valid(&y, n, 1, 3, pass));
            };
            for pass in 0..=1 {
                bad(n + 4, pass);
                bad(4 * n + 4, pass);
            }
            // Break the uniformity of the changed block.
            x[2 * n + n - 3] = 0;
            assert!(!valid(&x, n, 1, 3, 1));
        }
    }

    #[test]
    fn deleted_and_recut_turns_replay_in_original_frame() {
        for n in [8, 9, 20] {
            let g = Geometry::new(n);
            let frame = [2, 1];
            let to_start = g.frame_moves(&frame);
            let initial = g.solved();
            let mut f = seen(&g, &initial, &frame, true);
            let local = [0, 4, 8, 2, 13, 7, 10];
            g.apply_seq(&mut f, &local);
            let moves = local.iter().map(|&m| to_start[m]).collect();
            let c = Cand { f, moves, to_start };
            let alternatives = edits(&g, &c, 1, n / 2 - 1, 0, 1);
            assert!(alternatives.iter().any(|a| a.moves.len() < c.moves.len()));
            assert!(alternatives.iter().any(|a| a.moves.len() == c.moves.len()));
            assert!(edits(&g, &c, 1, n / 2 - 1, 0, c.moves.len()).is_empty());
            for alt in alternatives {
                assert_eq!(alt.moves[0], c.moves[0]);
                let mut x = initial.clone();
                g.apply_seq(&mut x, &alt.moves);
                assert_eq!(alt.f, seen(&g, &x, &frame, true));
            }
        }
    }

    #[test]
    #[ignore = "uses the cached native 4x4 to 7x7 tables"]
    fn full_prefix_replays_and_keeps_wings_even() {
        let solver = SolverN::load();
        for n in [8, 9, 12] {
            let g = Geometry::new(n);
            let mut f = g.solved();
            let mut seed = n as u64;
            for _ in 0..(50 * n) {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                g.apply(&mut f, (seed >> 33) as usize % g.move_count());
            }
            let path = solver.stage_with_splices(&g, &f, 16).unwrap();
            g.apply_seq(&mut f, &path);
            assert!(super::super::is_staged(&g, &f));
            for k in 1..n / 2 {
                let sub = g.sub_facelets(&f, &[0, k, n - 1 - k, n - 1]);
                let cube = crate::cube::Cube::from_facelets(&g.to_string(&sub)).unwrap();
                assert_eq!(cube.wing_parity(), 0);
            }
        }
    }
}
