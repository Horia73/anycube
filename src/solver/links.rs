//! Optional index for pairing with 9–11 turns left. Each record answers
//! all 17 wing-distance tests, including the three wide half turns. This
//! replaces a batch of independent lookups in the 228 MiB distance table.
//! The remaining centre and joint tests are unchanged.
use crate::tables::{
    load_or_gen, sigma_move, sigma_rank, sigma_unrank, table_dir, Bytes, Tabs, N_SIGMA, P3_MOVES,
};
use rayon::prelude::*;

pub(super) struct Links(Bytes);

const STRIDE: usize = 5;
const MOVES: usize = P3_MOVES.len();
const ALL: u32 = (1 << MOVES) - 1;

fn encode(distances: [u8; MOVES]) -> [u8; STRIDE] {
    let mut bits = 0u64;
    for (k, d) in distances.into_iter().enumerate() {
        // Codes 0,1,2,3 stand for ≤8, 9, 10, ≥11. One bit plane per digit.
        let code = u64::from(d.saturating_sub(8).min(3));
        bits |= (code & 1) << k | (code >> 1) << (MOVES + k);
    }
    bits.to_le_bytes()[..STRIDE].try_into().unwrap()
}

#[inline(always)]
fn decode(bits: u64, rem: usize) -> u32 {
    let (a, b) = (bits as u32, (bits >> MOVES) as u32);
    ALL & match rem {
        9 => !(a | b),
        10 => !b,
        11 => !(a & b),
        _ => unreachable!(),
    }
}

impl Links {
    pub(super) fn load(t: &Tabs) -> Self {
        let data = load_or_gen(
            &table_dir().join("pair-next-444-v1.bin"),
            N_SIGMA * STRIDE + 3,
            || {
                let mut bytes = vec![0u8; N_SIGMA * STRIDE + 3];
                bytes
                    .par_chunks_exact_mut(STRIDE)
                    .enumerate()
                    .with_min_len(2048)
                    .for_each(|(i, slot)| {
                        let sg = sigma_unrank(i);
                        let keys: [usize; MOVES] = std::array::from_fn(|k| {
                            let rank = sigma_rank(&sigma_move(&t.pl[k], &t.phinv[k], &sg));
                            crate::search::fetch(&t.sigma, rank);
                            rank
                        });
                        slot.copy_from_slice(&encode(keys.map(|j| t.sigma[j])));
                    });
                bytes
            },
        );
        Self(data)
    }

    #[inline(always)]
    pub(super) fn allowed(&self, rank: usize, rem: usize) -> u32 {
        // Three padding bytes also make an eight-byte read valid at the last record.
        let a = rank * STRIDE;
        let bits = u64::from_le_bytes(self.0[a..a + 8].try_into().unwrap());
        decode(bits, rem)
    }

    #[inline(always)]
    pub(super) fn prefetch(&self, rank: usize) {
        crate::search::fetch(&self.0, rank * STRIDE);
    }
}

impl super::Solver {
    /// Enable all-move wing distance masks. The 1.12 GiB index is built
    /// on the first request and can be reused by subsequent processes.
    pub fn index_pairing(&mut self) {
        self.links.get_or_insert_with(|| Links::load(&self.tabs));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thresholds_do_not_alias_neighbouring_entries() {
        for shift in 0..MOVES {
            let digits = std::array::from_fn(|k| ((k + shift) % MOVES) as u8);
            let mut bytes = [0xff; 8];
            bytes[..STRIDE].copy_from_slice(&encode(digits));
            for rem in 9..=11 {
                let actual = decode(u64::from_le_bytes(bytes), rem);
                for (i, d) in digits.into_iter().enumerate() {
                    assert_eq!((actual >> i) & 1 != 0, (d as usize) < rem);
                }
                assert_eq!(actual & !ALL, 0);
            }
        }
    }

    #[test]
    #[ignore = "uses the cached pairing index"]
    fn stored_masks_match_distances() {
        let t = Tabs::load();
        let masks = Links::load(&t);
        for i in (0..N_SIGMA).step_by(7919).chain([N_SIGMA - 1]) {
            let sg = sigma_unrank(i);
            for rem in 9..=11 {
                let mask = masks.allowed(i, rem);
                for k in 0..MOVES {
                    let n = sigma_rank(&sigma_move(&t.pl[k], &t.phinv[k], &sg));
                    assert_eq!((mask >> k) & 1 != 0, (t.sigma[n] as usize) < rem);
                }
            }
        }
    }
}
