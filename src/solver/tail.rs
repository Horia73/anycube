//! Blocked Bloom filters for phase 3 with exactly seven or eight moves to go.
//! Independent wing and centre bounds both allow many states that cannot
//! finish together. Enumerate legal suffixes backwards, starting with a
//! wide half turn (a final face turn is left to the 3x3x3). A collision can
//! only cost a little more search. The normal goal test still decides.
//!
//! Reversing a move leaves its face index alone, so the canonical order
//! test just needs its two arguments swapped. Do not constrain the move
//! across the boundary between the prefix and this suffix.

use crate::cube::skip_move;
use crate::tables::{
    load_or_gen, p3_flips_parity, sigma_move, sigma_rank, table_dir, Bytes, Tabs, P3_MOVES,
};

use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(super) const DEPTH: usize = 7;

pub(super) struct Tail {
    bytes: Bytes,
    bits: u32,
}

impl Tail {
    pub(super) fn load(tabs: &Tabs) -> Self {
        Self::build(tabs, DEPTH, 22, "tail444-seven.bin")
    }

    pub(super) fn eight(tabs: &Tabs) -> Self {
        Self::build(tabs, DEPTH + 1, 25, "tail444-eight-256.bin")
    }

    fn build(tabs: &Tabs, depth: usize, bits: u32, file: &str) -> Self {
        let len = 1usize << bits;
        let bytes = load_or_gen(&table_dir().join(file), len * 8, || {
            let words: Vec<_> = (0..len).map(|_| AtomicU64::new(0)).collect();
            let sg = std::array::from_fn(|i| i as u8);
            Self::visit(tabs, &words, &sg, 0x0f0f0f, 0, 255, depth);
            words.into_iter().flat_map(|w| w.into_inner().to_le_bytes()).collect()
        });
        Self { bytes, bits }
    }

    fn visit(
        t: &Tabs,
        words: &[AtomicU64],
        sg: &[u8; 12],
        mask: u32,
        parity: u8,
        last: u8,
        rem: usize,
    ) {
        if rem == 0 {
            let (i, m) = Self::address(sigma_rank(sg), mask, parity, words.len().ilog2());
            words[i].fetch_or(m, Relaxed);
            return;
        }
        let child = |(k, &m): (usize, &u8)| {
            if (last == 255 && m < 18) || (last != 255 && skip_move(m, last)) {
                return;
            }
            let child = sigma_move(&t.pl[k], &t.phinv[k], sg);
            Self::visit(
                t,
                words,
                &child,
                t.bp.apply(m, mask),
                parity ^ u8::from(p3_flips_parity(m)),
                m,
                rem - 1,
            );
        };
        // The small table is initialized lazily within a search worker.
        // Only the larger table, built before solving, needs parallelism.
        if rem > 5 && words.len() > (1 << 22) {
            P3_MOVES.par_iter().enumerate().for_each(child);
        } else {
            P3_MOVES.iter().enumerate().for_each(child);
        }
    }

    #[inline(always)]
    fn address(rank: usize, mask: u32, parity: u8, bits: u32) -> (usize, u64) {
        // Each goal of gen_ct3 differs from 0x0f0f0f by complementing
        // two whole axis bytes. Phase 3 never moves centres between axes,
        // so normalize the first bit of each of the first two bytes to 0.
        let canon = mask ^ (0xff00ff * (mask & 1)) ^ (0xffff00 * ((mask >> 8) & 1));
        let key = (rank as u64) << 25 | (parity as u64) << 24 | canon as u64;
        let h = (key ^ (key >> 21)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (
            (h >> (64 - bits)) as usize,
            (1u64 << (h & 63)) | (1u64 << (h >> 6 & 63)) | (1u64 << (h >> 12 & 63)),
        )
    }

    #[inline(always)]
    pub(super) fn fetch(&self, rank: usize, mask: u32, parity: u8) {
        let (i, _) = Self::address(rank, mask, parity, self.bits);
        crate::search::fetch(&self.bytes, i * 8);
    }

    #[inline(always)]
    pub(super) fn contains(&self, rank: usize, mask: u32, parity: u8) -> bool {
        let (i, m) = Self::address(rank, mask, parity, self.bits);
        u64::from_le_bytes(self.bytes[i * 8..i * 8 + 8].try_into().unwrap()) & m == m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::{inv_seq, tables};
    use crate::tables::{ct3_mask, ct3_parity, sigma_of};

    #[test]
    fn equivalent_goal_orientations_share_an_address() {
        let mask = 0x5a_96_3c;
        for complement in [0x00_ffff, 0xff_00ff, 0xffff_00] {
            for parity in [0, 1] {
                assert_eq!(
                    Tail::address(98_765_432, mask, parity, 25),
                    Tail::address(98_765_432, mask ^ complement, parity, 25)
                );
            }
        }
    }

    #[test]
    #[ignore = "uses the cached native 4x4 tables"]
    fn legal_suffixes_into_all_four_orientations_survive() {
        let tabs = Tabs::load();
        check_suffixes(&Tail::load(&tabs), DEPTH);
        check_suffixes(&Tail::eight(&tabs), DEPTH + 1);
    }

    fn check_suffixes(tail: &Tail, depth: usize) {
        let mut goals = 0;
        let mut seed = 1234567u32;
        for rotation in &tables().rots {
            let ct = &rotation.state.ct;
            if ct[0] % 3 != 0 || ct[8] % 3 != 2 || ct[16] % 3 != 1 {
                continue;
            }
            goals += 1;
            for _ in 0..256 {
                let mut suffix = Vec::new();
                while suffix.len() < depth {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let m = P3_MOVES[seed as usize % P3_MOVES.len()];
                    if suffix.len() + 1 == depth && m < 18 {
                        continue;
                    }
                    if !suffix.last().is_some_and(|&last| skip_move(last, m)) {
                        suffix.push(m);
                    }
                }
                let mut cube = rotation.state;
                for m in inv_seq(&suffix) {
                    cube.apply(m);
                }
                assert!(tail.contains(
                    sigma_rank(&sigma_of(&cube)),
                    ct3_mask(&cube),
                    ct3_parity(&cube)
                ));
            }
        }
        assert_eq!(goals, 4);
    }
}
