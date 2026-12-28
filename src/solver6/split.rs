//! Possible first turns of the last few moves of an inner wing split.
//! The next phase must be able to finish the R/L centres of the same
//! inner cube. Searching backwards from both conditions discards many
//! paths which can split the wings alone.
use super::{Inner6, Solver, LOW_HALF};
use crate::cube::inv_move;
use std::collections::HashMap;

const DEPTH: usize = 4;

pub(super) struct SplitMask {
    next: Vec<[u8; 256]>,
    levels: Vec<HashMap<u32, u32>>,
}

impl SplitMask {
    pub(super) fn new(inner: &Inner6, solver: &Solver) -> Self {
        // A step-2 turn keeps each axis staged. The high byte of the
        // inner centre mask therefore moves independently of the rest.
        let step = |m, x: u32| solver.tabs.bp.apply(m, x << 16) >> 16;
        let next = inner
            .inner2
            .iter()
            .map(|&m| std::array::from_fn(|x| step(m, x as u32) as u8))
            .collect();
        assert!(inner.inner2.len() <= 32);
        let mut frontier: Vec<_> = (0..256u32)
            .filter(|&x| solver.rl_ok[x as usize])
            .map(|x| LOW_HALF << 8 | x)
            .collect();
        let mut levels = Vec::new();
        for _ in 0..DEPTH {
            let mut moves = HashMap::new();
            for &key in &frontier {
                for (i, &m) in inner.inner2.iter().enumerate() {
                    let back = inv_move(m);
                    let wings = inner.wings.apply(back, key >> 8);
                    let rl = step(back, key & 255);
                    *moves.entry(wings << 8 | rl).or_default() |= 1u32 << i;
                }
            }
            frontier = moves.keys().copied().collect();
            levels.push(moves);
        }
        Self { next, levels }
    }

    #[inline]
    pub(super) fn step(&self, i: usize, rl: u8) -> u8 {
        self.next[i][rl as usize]
    }

    #[inline]
    pub(super) fn moves(&self, wings: u32, rl: u8, rem: usize) -> u32 {
        // Ignore move order and the obliques while building the index.
        // The caller still checks both, and validates every actual leaf.
        if rem > DEPTH {
            return u32::MAX;
        }
        let key = wings << 8 | rl as u32;
        self.levels[rem - 1].get(&key).copied().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver6::{ct3_mask, ct3_parity, Solver6};

    #[test]
    #[ignore = "uses the cached native 4x4 to 6x6 tables"]
    fn ordered_splits_match_sticker_replay() {
        let s = Solver6::load();
        let g = &s.s6.g;
        let filter = SplitMask::new(&s.inner, &s.solver4);
        assert_eq!(
            filter.levels.iter().map(|l| l.len()).collect::<Vec<_>>(),
            [36, 384, 3800, 30060]
        );
        let mut seed = 81450u64;
        let mut f = g.solved();
        for i in 0..8 {
            for _ in 0..12 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let k = (seed >> 32) as usize % s.inner.moves2.len();
                g.apply(&mut f, s.inner.moves2[k] as usize);
            }
            let c = s.inner_cube(&f);
            let x = (ct3_mask(&c) >> 16) as u8;
            for (k, &m) in s.inner.moves2.iter().enumerate() {
                let mut projected = c;
                projected.apply(s.inner.inner2[k]);
                let worked = s.inner_cube(&s.apply(&f, &[m]));
                assert_eq!(projected, worked);
                assert_eq!(filter.step(k, x), (ct3_mask(&worked) >> 16) as u8);
            }
            let accept = |p: &[u8]| {
                let result = s.inner_cube(&s.apply(&f, p));
                let t = &s.solver4.tabs;
                t.ct3[t.ct3_index(ct3_mask(&result), ct3_parity(&result))]
                    != crate::tables::UNREACHED
            };
            let matched = i % 2 == 0;
            let plain = s.inner.split(&s.s6, &f, &c.ep, matched, 16, 64, &accept);
            let pruned = s.inner.split_with(
                &s.s6,
                &f,
                &c.ep,
                matched,
                16,
                64,
                &|p| s.suits(c, p),
                Some((&filter, x)),
            );
            assert!(!plain.is_empty());
            assert_eq!(plain, pruned);
        }
    }
}
