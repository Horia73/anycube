//! 6x6x6, first part: every centre onto a face of its own axis, and both
//! wing orbits into even permutations.
//!
//! The four centre orbits are the inner x centres, the outer x centres and
//! the two mirror orbits of oblique centres. An oblique and its mate (the
//! oblique next to it across the middle of a row) move as one piece under
//! 1- and 2-layer turns, like the t centre of a 5x5x5; only 3-layer turns
//! separate mates. Three steps, each keeping what the ones before achieved:
//!
//! 1. R/L inner x centres onto R and L, and R/L obliques into pairs (every
//!    oblique next to a mate of its own axis), with all 54 moves;
//! 2. R/L outer x centres and oblique pairs onto R and L with 1- and
//!    2-layer turns: phase A of the 5x5x5;
//! 3. everything of U/D in one beam search: inner x centres onto U and D,
//!    inner wings even, obliques into pairs, and what phase B of the 5x5x5
//!    does (outer x centres and oblique pairs onto U and D, outer wings
//!    even). The score adds the exact tables of the parts. As two searches,
//!    one after the other, this took 17.3 moves; together 15.8.

use crate::cube::{compose_src, inv_move, Cube};
use crate::cuben::Geometry;
use crate::orbits::{centre_orbits, CentreOrbit};
use crate::stage5::Stage5;
use crate::tables::{gen_stage, load_or_gen, load_or_gen_quiet, table_dir, BitPerm, Bytes, MaskMoves, Ranks};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

const GOAL_RL: u32 = 0xFF_0000;
const GOAL_UD: u32 = 0x00_00FF;
const N_UD: usize = 12870;
const FAR: u8 = 255;
/// States per level of the beam search of step 3.
const UD_BEAM: usize = 20_000;

/// Orbit indices, in the order `centre_orbits` lists them for a 6x6x6.
pub const X_OUT: usize = 0;
pub const OBL_A: usize = 1;
pub const OBL_B: usize = 2;
pub const X_IN: usize = 3;

/// True if move `cur` need not be tried after `prev`: the same face and depth
/// again, or a turn about the same axis that could have come first.
#[inline(always)]
pub fn skip54(prev: u8, cur: u8) -> bool {
    let (a, b) = (prev / 3, cur / 3);
    a == b || (a % 3 == b % 3 && a > b)
}

/// Move numbers: `face * 3 + power` for faces U R F D L B, plus 18 per extra layer.
fn moves_where(keep: impl Fn(usize, usize, usize) -> bool) -> Vec<u8> {
    (0..54u8).filter(|&m| keep(m as usize / 3 % 6, m as usize / 18 + 1, m as usize % 3)).collect()
}

#[derive(Clone, Copy)]
struct Suffix {
    moves: [u8; 3],
    /// Only these positions can start with different colours in the two
    /// oblique orbits and end with the colours paired.
    may_differ: u32,
}

#[derive(Default)]
struct SuffixGroup {
    paths: Vec<Suffix>,
    /// In a large bucket, the paths in each block that can repair each slot.
    by_slot: Vec<[u64; 24]>,
}

impl SuffixGroup {
    fn index(&mut self) {
        self.paths.sort_unstable_by_key(|s| s.moves);
        if self.paths.len() > 64 {
            self.by_slot = self.paths.chunks(64).map(|block| {
                let mut slots = [0; 24];
                for (j, suffix) in block.iter().enumerate() {
                    let mut mask = suffix.may_differ;
                    while mask != 0 {
                        slots[mask.trailing_zeros() as usize] |= 1 << j;
                        mask &= mask - 1;
                    }
                }
                slots
            }).collect();
        }
    }

    fn visit(&self, mismatch: u32, mut visit: impl FnMut(&Suffix) -> bool) -> bool {
        if self.by_slot.is_empty() || mismatch == 0 {
            return self.paths.iter().any(|s| mismatch & !s.may_differ == 0 && visit(s));
        }
        for (block, slots) in self.paths.chunks(64).zip(&self.by_slot) {
            let mut live = u64::MAX >> (64 - block.len());
            let mut mask = mismatch;
            while mask != 0 && live != 0 {
                live &= slots[mask.trailing_zeros() as usize];
                mask &= mask - 1;
            }
            while live != 0 {
                if visit(&block[live.trailing_zeros() as usize]) {
                    return true;
                }
                live &= live - 1;
            }
        }
        false
    }
}

/// Index the last one, two and three moves of the first staging step by
/// the exact inner-centre mask that each sequence brings home.
fn staging_suffixes(orbits: &[CentreOrbit], inner: &BitPerm) -> [HashMap<u32, SuffixGroup>; 3] {
    let mut tables: [HashMap<u32, SuffixGroup>; 3] = std::array::from_fn(|_| HashMap::new());
    let identity = std::array::from_fn(|i| i as u8);
    let mut level = vec![(GOAL_RL, identity, identity, [255; 3])];
    for (depth, table) in tables.iter_mut().enumerate() {
        let mut deeper = Vec::new();
        for (x, a, b, tail) in level {
            for m in 0..54u8 {
                if tail[0] != 255 && skip54(m, tail[0]) {
                    continue;
                }
                let x = inner.apply(inv_move(m), x);
                let a = compose_src(&orbits[OBL_A].src[m as usize], &a);
                let b = compose_src(&orbits[OBL_B].src[m as usize], &b);
                let mut may_differ = 0;
                for (&i, &j) in a.iter().zip(&b) {
                    if i != j {
                        may_differ |= 1 << i;
                    }
                }
                // This suffix preserves the entire goal set. Taking it
                // would already have reached the goal at an earlier step.
                if x == GOAL_RL && may_differ == 0 {
                    continue;
                }
                let moves = [m, tail[0], tail[1]];
                table.entry(x).or_default().paths.push(Suffix { moves, may_differ });
                if depth < 2 {
                    deeper.push((x, a, b, moves));
                }
            }
        }
        for candidates in table.values_mut() {
            candidates.index();
        }
        level = deeper;
    }
    tables
}

/// The index has already checked the final inner centres. Keep the paths
/// that pair both obliques and reach the goal for the first time at the end.
fn completes_staging(perms: &[BitPerm], [mut x, mut a, mut b]: [u32; 3], moves: &[u8]) -> bool {
    for (i, &m) in moves.iter().enumerate() {
        a = perms[OBL_A].apply(m, a);
        b = perms[OBL_B].apply(m, b);
        if i + 1 == moves.len() {
            return a == b;
        }
        x = perms[X_IN].apply(m, x);
        if x == GOAL_RL && a == b {
            return false;
        }
    }
    false
}

pub struct Stage6 {
    pub g: Geometry,
    pub orbits: Vec<CentreOrbit>,
    pub perms: Vec<BitPerm>,
    mask_moves: [MaskMoves; 3],
    followers: [u64; 54],
    suffixes: [HashMap<u32, SuffixGroup>; 3],
    ranks: Ranks,
    /// Step 1: moves until the R/L inner x centres are on R and L, by mask,
    /// and a lower bound on the moves that pair the obliques, by the mask of
    /// places where an oblique and its mate differ.
    in_rl: Bytes,
    unpaired: Bytes,
    /// Step 3: its moves; exact moves for (U/D inner x centres among 16
    /// places, inner wing parity); exact moves to pair the U/D obliques of
    /// both orbits among 16 places each.
    m3: Vec<u8>,
    in_ud_mv: Vec<Vec<u16>>,
    in_ud: Vec<u8>,
    obl_ud_mv: [Vec<Vec<u16>>; 2],
    obl_ud: Bytes,
    /// The U/D outer x centres among 16 places under the moves of step 3.
    out_ud_mv: Vec<Vec<u16>>,
}

/// How wide the staging goes.
#[derive(Clone, Copy, Debug)]
pub struct Wide {
    /// Results of step 1 carried on, ways each of them is continued in
    /// step 2, and stagings returned.
    pub width: usize,
    /// Results of step 2 taken into step 3, the shortest first. Step 3 is
    /// where the candidates differ most (by up to five moves), so it pays
    /// to try many of them there.
    pub fan: usize,
    /// States per level of the beam search of step 3.
    pub beam: usize,
    /// Results asked of step 1. Many of them are the same cube reached by
    /// other moves (half of them, on the cubes counted), and only different
    /// cubes are carried on, so asking for more than `width` fills the width.
    pub first: usize,
}

impl Wide {
    /// As many candidates into step 3 as stagings wanted, with the usual beam.
    pub fn plain(width: usize) -> Wide {
        Wide { width, fan: width, beam: UD_BEAM, first: width }
    }
}

/// A staging: the moves and how many each step took.
#[derive(Clone)]
pub struct Staged6 {
    pub moves: Vec<u8>,
    pub lens: [usize; 3],
}

impl Stage6 {
    pub fn load() -> Stage6 {
        let g = Geometry::new(6);
        let orbits = centre_orbits(&g);
        assert_eq!(orbits.len(), 4);
        let perms: Vec<BitPerm> = orbits.iter().map(|o| BitPerm::from_src(&o.src)).collect();
        let ranks = Ranks::new();
        let dir = table_dir();
        let side = |f: usize| f != 1 && f != 4;

        let all: Vec<u8> = (0..54).collect();
        let in_rl = load_or_gen_quiet(&dir.join("stage666-1.bin"), 1 << 24, &|| gen_stage(&perms[X_IN], GOAL_RL, &all));
        let unpaired =
            load_or_gen(&dir.join("stage666-1-pairs.bin"), 1 << 24, || gen_unpaired(&orbits[OBL_A], &orbits[OBL_B], &perms[OBL_A]));

        let table = |o: usize, moves: &[u8]| -> Vec<Vec<u16>> {
            (0..N_UD)
                .map(|r| {
                    moves
                        .iter()
                        .map(|&m| {
                            let y = perms[o].apply(m, ranks.unrank16[r] as u32);
                            assert!(y < 1 << 16, "these moves keep the R/L centres in place");
                            ranks.rank16[y as usize]
                        })
                        .collect()
                })
                .collect()
        };
        // Step 3: U F D B face turns, turns of R and L of two or three layers,
        // half turns of two or three layers of the rest.
        let m3 = moves_where(|f, layers, power| match layers {
            1 => side(f),
            _ => !side(f) || power == 1,
        });
        let in_ud_mv = table(X_IN, &m3);
        let goal = ranks.rank16[GOAL_UD as usize] as usize;
        let mut in_ud = vec![FAR; N_UD * 2];
        in_ud[goal * 2] = 0;
        let mut frontier = vec![goal * 2];
        let mut depth = 0;
        while !frontier.is_empty() {
            let mut next = Vec::new();
            for &s in &frontier {
                for (k, &m) in m3.iter().enumerate() {
                    let t = in_ud_mv[s / 2][k] as usize * 2 + (s % 2 ^ flips_inner(m) as usize);
                    if in_ud[t] == FAR {
                        in_ud[t] = depth + 1;
                        next.push(t);
                    }
                }
            }
            frontier = next;
            depth += 1;
        }
        assert!(in_ud.iter().all(|&d| d != FAR), "step 3 reaches every state");

        let obl_ud_mv = [table(OBL_A, &m3), table(OBL_B, &m3)];
        let obl_ud = load_or_gen(&dir.join("stage666-3-pairs.bin"), N_UD * N_UD, || {
            let dist: Vec<AtomicU8> = (0..N_UD * N_UD).into_par_iter().map(|_| AtomicU8::new(FAR)).collect();
            // Mates have the same number, so paired means the two orbits look alike.
            for a in 0..N_UD {
                dist[a * N_UD + a].store(0, Relaxed);
            }
            for depth in 0..FAR - 1 {
                let n: u64 = (0..N_UD)
                    .into_par_iter()
                    .map(|a| {
                        let mut new = 0;
                        for b in 0..N_UD {
                            if dist[a * N_UD + b].load(Relaxed) != depth {
                                continue;
                            }
                            for k in 0..m3.len() {
                                let j = obl_ud_mv[0][a][k] as usize * N_UD + obl_ud_mv[1][b][k] as usize;
                                if dist[j].load(Relaxed) == FAR
                                    && dist[j].compare_exchange(FAR, depth + 1, Relaxed, Relaxed).is_ok()
                                {
                                    new += 1;
                                }
                            }
                        }
                        new
                    })
                    .sum();
                eprintln!("  6x6x6 step 3 pairing table: depth {:2}  {:>10} new", depth + 1, n);
                if n == 0 {
                    break;
                }
            }
            let mut v = std::mem::ManuallyDrop::new(dist);
            // AtomicU8 has the same layout as u8.
            unsafe { Vec::from_raw_parts(v.as_mut_ptr() as *mut u8, v.len(), v.capacity()) }
        });
        let out_ud_mv = table(X_OUT, &m3);
        let mask_moves = [X_IN, OBL_A, OBL_B].map(|o| MaskMoves::new(&perms[o]));
        let followers = std::array::from_fn(|m| (0..54).filter(|&k| !skip54(m as u8, k)).fold(0, |mask, k| mask | (1u64 << k)));
        let suffixes = staging_suffixes(&orbits, &perms[X_IN]);
        Stage6 { g, orbits, perms, mask_moves, followers, suffixes, ranks, in_rl, unpaired, m3, in_ud_mv, in_ud, obl_ud_mv, obl_ud, out_ud_mv }
    }

    /// Positions of the centres of one axis colour pair (0 U/D, 1 R/L, 2 F/B) in an orbit.
    pub fn mask(&self, orbit: usize, facelets: &[u8], axis: u8) -> u32 {
        let col = self.orbits[orbit].colours(facelets);
        (0..24).fold(0, |m, i| m | ((col[i] % 3 == axis) as u32) << i)
    }

    /// Parity of the permutation of the wings in the given layers (inner: 2 and 3; outer: 1 and 4).
    fn wings_odd(&self, facelets: &[u8], layers: [usize; 4]) -> bool {
        let sub = self.g.to_string(&self.g.sub_facelets(facelets, &layers));
        Cube::from_facelets(&sub).expect("four layers of a 6x6x6 form a 4x4x4").wing_parity() == 1
    }

    pub fn is_staged(&self, facelets: &[u8]) -> bool {
        (0..4).all(|o| self.mask(o, facelets, 1) == GOAL_RL && self.mask(o, facelets, 0) == GOAL_UD)
            && !self.wings_odd(facelets, [0, 2, 3, 5])
            && !self.wings_odd(facelets, [0, 1, 4, 5])
    }

    /// The best stagings found, shortest first. `width` candidates are
    /// carried from step to step, each continued in up to `width` ways.
    pub fn stage(&self, s5: &Stage5, facelets: &[u8], width: usize) -> Vec<Staged6> {
        self.stage_wide(s5, facelets, &Wide::plain(width), 0..3)
    }

    /// Some of the steps only (0 and 1 do the R/L centres, 2 the rest), from
    /// a cube on which the ones before them are done. For the larger cubes,
    /// which stage one axis on all their layers before the next.
    pub fn stage_steps(&self, s5: &Stage5, facelets: &[u8], width: usize, steps: std::ops::Range<usize>) -> Vec<Staged6> {
        self.stage_wide(s5, facelets, &Wide::plain(width), steps)
    }

    /// `stage_steps` with the widths of the steps given one by one.
    pub fn stage_wide(&self, s5: &Stage5, facelets: &[u8], wide: &Wide, steps: std::ops::Range<usize>) -> Vec<Staged6> {
        let start = Staged6 { moves: Vec::new(), lens: [0; 3] };
        self.stage_from(s5, vec![(start, facelets.to_vec(), 0)], wide, steps).into_iter().map(|c| c.0).collect()
    }

    /// On a 6x6x6 any opposite colour pair can go to any physical
    /// axis. Carry the coordinate frame through the three centre steps,
    /// then undo the rotation on both the moves and the resulting cube.
    /// The independent renaming of colours leaves physical moves alone.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn stage_colours(&self, s5: &Stage5, f: &[u8], wide: &Wide) -> Vec<(Vec<u8>, Vec<u8>)> {
        let frames: [&[usize]; 3] = [&[], &[1], &[2]];
        let mut cubes = Vec::new();
        for turns in self.g.holds().iter().take(3) {
            let map = self.g.frame_moves(turns);
            let mut name = [0; 6];
            for i in 0..6 {
                name[map[3 * i] / 3] = i as u8;
            }
            let renamed: Vec<_> = f.iter().map(|&c| name[c as usize]).collect();
            for frame in frames {
                cubes.push((self.g.turned(&renamed, frame), 0));
            }
        }
        let paths = self.rows(0, &cubes, 80_000, wide.first.max(wide.width).saturating_mul(8), 1);
        let mut starts = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (root, moves) in paths {
            let mut cube = cubes[root].0.clone();
            for &m in &moves {
                self.g.apply(&mut cube, m as usize);
            }
            if seen.insert(cube.clone()) {
                starts.push((Staged6 { lens: [moves.len(), 0, 0], moves }, cube, root % frames.len()));
            }
        }
        // Rank by the prefix plus a bound for the outer R/L centres.
        starts.sort_by_cached_key(|(st, cube, _)| {
            let ahead = s5.a_close(self.mask(X_OUT, cube, 1), self.mask(OBL_A, cube, 1));
            (st.moves.len() + ahead as usize, st.moves.len())
        });
        starts.truncate(wide.width);
        self.stage_from(s5, starts, wide, 1..3).into_iter().map(|(st, cube, frame)| {
            let turns = frames[frame];
            let map = self.g.frame_moves(turns);
            let moves = st.moves.into_iter().map(|m| map[m as usize] as u8).collect();
            // Each frame is the identity or one quarter turn. Its inverse
            // also renames colours so the next phase sees staged axes.
            (moves, self.g.held(&cube, &turns.repeat(3)))
        }).collect()
    }

    fn stage_from(
        &self, s5: &Stage5, mut cands: Vec<(Staged6, Vec<u8>, usize)>, wide: &Wide, steps: std::ops::Range<usize>,
    ) -> Vec<(Staged6, Vec<u8>, usize)> {
        let width = wide.width;
        let whole = steps.end == 3;
        for step in steps {
            let t0 = crate::clock::cpu_ms();
            // The moves each candidate is continued with.
            let found: Vec<Vec<Vec<u8>>> = if step == 2 {
                // Share a beam among several candidates. One beam for
                // everything can lose most of the distinct stagings the
                // next step needs. Distribute the shortest prefixes evenly
                // across six independent searches.
                let groups = cands.len().min(6);
                let found: Vec<_> = (0..groups).into_par_iter().map(|j| {
                    let least = cands[j].0.moves.len();
                    let roots: Vec<_> = cands.iter().skip(j).step_by(groups)
                        .map(|(c, f, _)| (self.root34(f), c.moves.len() - least)).collect();
                    self.step3(s5, &roots, width, wide.beam)
                }).collect();
                let mut by_root = vec![Vec::new(); cands.len()];
                for (j, paths) in found.into_iter().enumerate() {
                    for (i, path) in paths {
                        by_root[j + i * groups].push(path);
                    }
                }
                by_root
            } else {
                let cap = if step == 0 { wide.first.max(width) } else { width };
                cands.par_iter().map(|(_, f, _)| self.step(s5, step, f, cap)).collect()
            };
            let mut next: Vec<(Staged6, Vec<u8>, usize)> = cands
                .par_iter()
                .zip(found)
                .flat_map_iter(|((c, f, frame), sols)| {
                    sols.into_iter().map(move |sol| {
                        let mut f2 = f.clone();
                        self.g.apply_seq(&mut f2, &sol.iter().map(|&m| m as usize).collect::<Vec<_>>());
                        let mut c2 = c.clone();
                        c2.lens[step] = sol.len();
                        c2.moves.extend(sol);
                        (c2, f2, *frame)
                    })
                })
                .collect();
            next.sort_by_key(|c| c.0.moves.len());
            // The same cube reached by other moves is one candidate, not
            // several: of the results of a step a third to a half were
            // copies, and every copy took the place of another cube.
            let all = next.len();
            let mut seen = std::collections::HashSet::new();
            next.retain(|c| seen.insert(c.1.clone()));
            if std::env::var_os("CUBE6_TRACE").is_some() {
                eprintln!(
                    "    staging step {}: {} results from {} starts, {} different cubes, lengths {:?}, {:.0} ms of processor",
                    step + 1,
                    all,
                    cands.len(),
                    next.len(),
                    next.iter().take(8).map(|c| c.0.lens[step]).collect::<Vec<_>>(),
                    crate::clock::cpu_ms() - t0
                );
            }
            next.truncate(if step == 1 { wide.fan.max(width) } else { width });
            cands = next;
        }
        debug_assert!(!whole || cands.iter().all(|c| self.is_staged(&c.1)));
        cands
    }

    /// One search for all ways into a pair of rows in a larger even cube.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn rows(&self, pass: usize, cubes: &[(Vec<u8>, usize)], beam: usize, cap: usize, more: usize) -> Vec<(usize, Vec<u8>)> {
        let retry = |search: &dyn Fn(usize, u32) -> Vec<(usize, Vec<u8>)>| {
            [(1, 0), (4, 1), (16, 2)].into_iter().map(|(times, salt)| search(beam * times, salt))
                .find(|found| !found.is_empty()).unwrap_or_default()
        };
        if pass == 0 {
            let roots: Vec<_> = cubes.par_iter().with_min_len(64).map(|(f, late)| {
                ([X_IN, OBL_A, OBL_B].map(|o| self.mask(o, f, 1)), *late)
            }).collect();
            let problem = PairRl { s: self, moves: std::array::from_fn(|i| i as u8) };
            let score = |n: &[u32; 3]| self.in_rl[n[0] as usize] as u32 + self.unpaired[(n[1] ^ n[2]) as usize] as u32;
            retry(&|width, salt| crate::search::beam_roots(&problem, &roots, score, width, cap, 40, salt, &|_| true, more))
        } else {
            let roots: Vec<_> = cubes.par_iter().with_min_len(64).map(|(f, late)| (self.pair_root(f), *late)).collect();
            let score = |n: &Node34| self.in_ud[n.x as usize * 2 + n.odd as usize] as u32 + self.obl_ud[n.a as usize * N_UD + n.b as usize] as u32;
            retry(&|width, salt| crate::search::beam_roots(&PairUd { s: self }, &roots, score, width, cap, 40, salt, &|_| true, more))
        }
    }

    /// How near a cube looks to the end of `rows`, in sixty-fourths of a
    /// move, by the patterns of the two oblique orbits; everything else is
    /// as it is in the cube given.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn guess<'a>(&'a self, pass: usize, f: &[u8]) -> impl Fn(&[u32; 3]) -> u32 + 'a {
        let inner = match pass {
            0 => self.in_rl[self.mask(X_IN, f, 1) as usize],
            _ => { let n = self.pair_root(f); self.in_ud[n.x as usize * 2 + n.odd as usize] }
        };
        let rank = |x: u32| self.ranks.rank16[x as usize] as usize;
        move |x| match pass {
            0 => 64 * (inner as u32 + self.unpaired[(x[0] ^ x[1]) as usize] as u32),
            // Not quite two of its points to a move.
            _ => 36 * (inner as u32 + self.obl_ud[rank(x[0]) * N_UD + rank(x[1])] as u32),
        }
    }

    fn pair_root(&self, f: &[u8]) -> Node34 {
        let rank = |o: usize| self.ranks.rank16[self.mask(o, f, 0) as usize];
        Node34 { x: rank(X_IN), a: rank(OBL_A), b: rank(OBL_B), o: 0, odd: self.wings_odd(f, [0, 2, 3, 5]) as u8 }
    }

    /// Step 3 without the part that is phase B of the 5x5x5: the U/D inner
    /// x centres onto U and D, the inner wings even, the U/D obliques into
    /// pairs, wherever those pairs then are. For the larger cubes, which
    /// bring a whole row of centres onto its faces at once.
    pub fn pair_ud(&self, f: &[u8], cap: usize) -> Vec<Vec<u8>> {
        let root = self.pair_root(f);
        let p = PairUd { s: self };
        let score =
            |n: &Node34| self.in_ud[n.x as usize * 2 + n.odd as usize] as u32 + self.obl_ud[n.a as usize * N_UD + n.b as usize] as u32;
        [(1, 0), (8, 1), (64, 2)]
            .iter()
            .map(|&(times, salt)| crate::search::beam_again(&p, &root, score, UD_BEAM * times, cap, 40, salt))
            .find(|found| !found.is_empty())
            .unwrap_or_default()
    }

    /// Solutions of step 1 or 2 from a cube on which the earlier steps are done.
    fn step(&self, s5: &Stage5, step: usize, f: &[u8], cap: usize) -> Vec<Vec<u8>> {
        match step {
            0 => self.step1([self.mask(X_IN, f, 1), self.mask(OBL_A, f, 1), self.mask(OBL_B, f, 1)], cap),
            1 => {
                let mut sols = s5.phase_a(self.mask(X_OUT, f, 1), self.mask(OBL_A, f, 1), 0, cap, None);
                sols.truncate(cap);
                sols
            }
            _ => unreachable!("step 3 goes by the pattern of the centres"),
        }
    }

    /// What step 3 sees of a cube on which steps 1 and 2 are done.
    fn root34(&self, f: &[u8]) -> Node34 {
        let rank = |o: usize| self.ranks.rank16[self.mask(o, f, 0) as usize];
        Node34 {
            x: rank(X_IN),
            a: rank(OBL_A),
            b: rank(OBL_B),
            o: rank(X_OUT),
            odd: self.wings_odd(f, [0, 2, 3, 5]) as u8 | (self.wings_odd(f, [0, 1, 4, 5]) as u8) << 1,
        }
    }

    /// Step 3 (steps 3 and 4 of old in one search).
    fn step3(&self, s5: &Stage5, roots: &[(Node34, usize)], cap: usize, beam: usize) -> Vec<(usize, Vec<u8>)> {
        // In half moves: the inner x centres, the pairing, and phase B
        // of the 5x5x5 as each of the two oblique orbits would have it.
        let p = Step34 { s: self, s5 };
        let score = |n: &Node34| {
            let (x, a, b, o) = (n.x as usize, n.a as usize, n.b as usize, n.o as usize);
            2 * self.in_ud[x * 2 + (n.odd & 1) as usize] as u32
                + 2 * self.obl_ud[a * N_UD + b] as u32
                + s5.b_dist(o, a, n.odd & 2 != 0) as u32
                + s5.b_dist(o, b, n.odd & 2 != 0) as u32
        };
        // A beam that finds nothing is rare; a wider one then does.
        [(1, 0), (8, 1), (64, 2)]
            .iter()
            .map(|&(times, salt)| crate::search::beam_roots(&p, roots, score, beam * times, cap.saturating_mul(8), 40, salt, &|_| true, 2))
            .find(|found| !found.is_empty())
            .unwrap_or_default()
    }

    #[inline(always)]
    fn h1(&self, n: &[u32; 3]) -> usize {
        self.in_rl[n[0] as usize].max(self.unpaired[(n[1] ^ n[2]) as usize]) as usize
    }

    /// Step 1: the shortest ways (up to `cap`) to bring the R/L inner x
    /// centres onto R and L and to pair the R/L obliques.
    fn step1(&self, root: [u32; 3], cap: usize) -> Vec<Vec<u8>> {
        let h = self.h1(&root);
        if h == 0 {
            return vec![Vec::new()];
        }
        // The searches below every two first moves, in a mixed order: the
        // first `cap` solutions in that order are the same every run, and
        // differ from the first move on.
        let firsts: Vec<(u8, u8)> = (0..54u8).flat_map(|m| (0..54u8).filter(move |&m2| !skip54(m, m2)).map(move |m2| (m, m2))).collect();
        let mixed = crate::search::mixed_order(firsts.len());
        for depth in h..=h + 14 {
            let found = match depth {
                1 => crate::search::InOrder::run(54, cap, |job, order| {
                    let mut run = Run1 { s: self, job, order, out: Vec::new(), path: [0; 32] };
                    run.dfs(&root, job as u8, depth, 0);
                    run.out
                }),
                _ => crate::search::InOrder::run(firsts.len(), cap, |job, order| {
                    let (m, m2) = firsts[mixed[job]];
                    let next = [self.perms[X_IN].apply(m, root[0]), self.perms[OBL_A].apply(m, root[1]), self.perms[OBL_B].apply(m, root[2])];
                    // As `Run1::enter` judges a state with moves to spare.
                    if self.h1(&next) > depth - 1 || (next[0] == GOAL_RL && next[1] == next[2]) {
                        return Vec::new();
                    }
                    let mut run = Run1 { s: self, job, order, out: Vec::new(), path: [0; 32] };
                    run.path[0] = m;
                    run.dfs(&next, m2, depth - 1, 1);
                    run.out
                }),
            };
            if !found.is_empty() {
                return found;
            }
        }
        Vec::new()
    }
}

/// A lower bound on the moves that pair the obliques of one axis, from the
/// set of places where an oblique and its mate differ (one is of the axis,
/// the other is not). Turns of one or two layers move mates together, so
/// they only move that set around. A 3-layer turn brings new mates together
/// at eight places; here it is allowed to leave those eight in any state,
/// which can only make the count too small.
fn gen_unpaired(a: &CentreOrbit, b: &CentreOrbit, perm: &BitPerm) -> Vec<u8> {
    // Per 3-layer move: the eight places, and where the other sixteen come from.
    let deep: Vec<(u32, [u8; 24])> = (36..54)
        .map(|m| {
            let touched = (0..24).filter(|&i| a.src[m][i] != b.src[m][i]).fold(0u32, |x, i| x | 1 << i);
            assert_eq!(touched.count_ones(), 8);
            (touched, a.src[m])
        })
        .collect();
    let dist: Vec<AtomicU8> = (0..1usize << 24).into_par_iter().map(|_| AtomicU8::new(FAR)).collect();
    dist[0].store(0, Relaxed);
    let set = |x: usize, v: u8| dist[x].load(Relaxed) == FAR && dist[x].compare_exchange(FAR, v, Relaxed, Relaxed).is_ok();
    for depth in 0..20u8 {
        let n: u64 = (0..1u32 << 24)
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|d| {
                if dist[d as usize].load(Relaxed) != depth {
                    return 0;
                }
                let mut new = 0;
                for m in 0..36u8 {
                    new += set(perm.apply(m, d) as usize, depth + 1) as u64;
                }
                for (touched, src) in &deep {
                    let base = (0..24).filter(|&i| (touched >> i) & 1 == 0).fold(0u32, |x, i| x | ((d >> src[i]) & 1) << i);
                    // Every subset of the eight places.
                    let mut sub = *touched;
                    loop {
                        new += set((base | sub) as usize, depth + 1) as u64;
                        if sub == 0 {
                            break;
                        }
                        sub = (sub - 1) & touched;
                    }
                }
                new
            })
            .sum();
        eprintln!("  6x6x6 pairing bound: depth {:2}  {:>10} new", depth + 1, n);
        if n == 0 {
            break;
        }
    }
    let mut v = std::mem::ManuallyDrop::new(dist);
    // AtomicU8 has the same layout as u8.
    unsafe { Vec::from_raw_parts(v.as_mut_ptr() as *mut u8, v.len(), v.capacity()) }
}

/// 3-layer quarter turns move one inner slice a quarter turn: an odd permutation of the inner wings.
fn flips_inner(m: u8) -> bool {
    m >= 36 && m % 3 != 1
}

/// 2- and 3-layer quarter turns move the second slice a quarter turn: an odd permutation of the outer wings.
fn flips_outer(m: u8) -> bool {
    m >= 18 && m % 3 != 1
}

/// Steps 3 and 4 together: the U/D patterns of the inner x centres, the two
/// oblique orbits and the outer x centres, and the parities of the inner
/// (bit 0) and outer (bit 1) wings.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Node34 {
    x: u16,
    a: u16,
    b: u16,
    o: u16,
    odd: u8,
}

#[cfg(not(target_arch = "wasm32"))]
struct PairRl<'a> {
    s: &'a Stage6,
    moves: [u8; 54],
}

#[cfg(not(target_arch = "wasm32"))]
impl crate::search::Problem for PairRl<'_> {
    type Node = [u32; 3];

    fn moves(&self) -> &[u8] {
        &self.moves
    }

    #[inline(always)]
    fn next(&self, n: &Self::Node, k: usize) -> Self::Node {
        let p = &self.s.perms;
        [p[X_IN].apply(k as u8, n[0]), p[OBL_A].apply(k as u8, n[1]), p[OBL_B].apply(k as u8, n[2])]
    }

    fn bound(&self, n: &Self::Node) -> usize {
        self.s.h1(n)
    }

    fn done(&self, n: &Self::Node) -> bool {
        n[0] == GOAL_RL && n[1] == n[2]
    }

    #[inline(always)]
    fn solved(&self, n: &Self::Node) -> bool {
        self.done(n)
    }

    #[inline(always)]
    fn prefetch(&self, n: &Self::Node) {
        crate::search::fetch(&self.s.in_rl, n[0] as usize);
        crate::search::fetch(&self.s.unpaired, (n[1] ^ n[2]) as usize);
    }
}

/// `pair_ud`: the state of step 3 without the outer x centres and the outer wings.
struct PairUd<'a> {
    s: &'a Stage6,
}

impl crate::search::Problem for PairUd<'_> {
    type Node = Node34;

    fn moves(&self) -> &[u8] {
        &self.s.m3
    }

    fn next(&self, n: &Node34, k: usize) -> Node34 {
        let (s, m) = (self.s, self.s.m3[k]);
        Node34 {
            x: s.in_ud_mv[n.x as usize][k],
            a: s.obl_ud_mv[0][n.a as usize][k],
            b: s.obl_ud_mv[1][n.b as usize][k],
            o: 0,
            odd: n.odd ^ flips_inner(m) as u8,
        }
    }

    fn bound(&self, n: &Node34) -> usize {
        let s = self.s;
        s.in_ud[n.x as usize * 2 + n.odd as usize].max(s.obl_ud[n.a as usize * N_UD + n.b as usize]) as usize
    }

    fn done(&self, _: &Node34) -> bool {
        true
    }

    #[inline(always)]
    fn solved(&self, n: &Node34) -> bool {
        n.a == n.b && self.bound(n) == 0
    }

    #[inline(always)]
    fn prefetch(&self, n: &Node34) {
        crate::search::fetch(&self.s.obl_ud, n.a as usize * N_UD + n.b as usize);
    }
}

struct Step34<'a> {
    s: &'a Stage6,
    s5: &'a Stage5,
}

impl crate::search::Problem for Step34<'_> {
    type Node = Node34;

    fn moves(&self) -> &[u8] {
        &self.s.m3
    }

    fn next(&self, n: &Node34, k: usize) -> Node34 {
        let (s, m) = (self.s, self.s.m3[k]);
        Node34 {
            x: s.in_ud_mv[n.x as usize][k],
            a: s.obl_ud_mv[0][n.a as usize][k],
            b: s.obl_ud_mv[1][n.b as usize][k],
            o: s.out_ud_mv[n.o as usize][k],
            odd: n.odd ^ flips_inner(m) as u8 ^ (flips_outer(m) as u8) << 1,
        }
    }

    fn bound(&self, n: &Node34) -> usize {
        let s = self.s;
        s.in_ud[n.x as usize * 2 + (n.odd & 1) as usize].max(s.obl_ud[n.a as usize * N_UD + n.b as usize]) as usize
    }

    fn done(&self, n: &Node34) -> bool {
        self.s5.b_dist(n.o as usize, n.a as usize, n.odd & 2 != 0) == 0
    }

    #[inline(always)]
    fn solved(&self, n: &Node34) -> bool {
        n.a == n.b && self.bound(n) == 0 && self.done(n)
    }

    #[inline(always)]
    fn prefetch(&self, n: &Node34) {
        crate::search::fetch(&self.s.obl_ud, n.a as usize * N_UD + n.b as usize);
        self.s5.b_fetch(n.o as usize, n.a as usize, n.odd & 2 != 0);
        self.s5.b_fetch(n.o as usize, n.b as usize, n.odd & 2 != 0);
    }
}

struct Run1<'a> {
    s: &'a Stage6,
    /// The first move, and the results of all of them (`InOrder`).
    job: usize,
    order: &'a crate::search::InOrder,
    out: Vec<Vec<u8>>,
    path: [u8; 32],
}

impl Run1<'_> {
    /// The search below one first move.
    fn dfs(&mut self, n: &[u32; 3], m: u8, rem: usize, depth: usize) -> bool {
        let s = self.s;
        let next = [s.perms[X_IN].apply(m, n[0]), s.perms[OBL_A].apply(m, n[1]), s.perms[OBL_B].apply(m, n[2])];
        self.s.h1(&next) < rem && self.enter(&next, m, rem, depth)
    }

    /// Judges the state `next` that move `m` led to with `rem` moves left
    /// (that move included), and searches on from it.
    fn enter(&mut self, next: &[u32; 3], m: u8, rem: usize, depth: usize) -> bool {
        let done = next[0] == GOAL_RL && next[1] == next[2];
        self.path[depth] = m;
        if rem == 1 {
            if done {
                self.out.push(self.path[..=depth].to_vec());
                if self.order.add(self.job) {
                    return true;
                }
            }
            return false;
        }
        if done {
            return false;
        }
        if self.order.over(self.job) {
            return true;
        }
        let s = self.s;
        let legal = s.followers[m as usize];
        if rem <= 4 {
            let len = rem - 1;
            let mismatch = next[1] ^ next[2];
            let Some(group) = s.suffixes[len - 1].get(&next[0]) else { return false };
            return group.visit(mismatch, |suffix| {
                let moves = &suffix.moves[..len];
                if legal >> moves[0] & 1 != 0 && completes_staging(&s.perms, *next, moves) {
                    let end = depth + 1 + len;
                    self.path[depth + 1..end].copy_from_slice(moves);
                    self.out.push(self.path[..end].to_vec());
                    if self.order.add(self.job) {
                        return true;
                    }
                }
                false
            });
        }
        // Both tables are larger than the cache: the states one move on are
        // made first and their entries asked for, then judged in order.
        let x = s.mask_moves[0].apply(next[0]);
        let a = s.mask_moves[1].apply(next[1]);
        let b = s.mask_moves[2].apply(next[2]);
        let mut left = legal;
        while left != 0 {
            let k = left.trailing_zeros() as usize;
            left &= left - 1;
            crate::search::fetch(&s.in_rl, x[k] as usize);
            crate::search::fetch(&s.unpaired, (a[k] ^ b[k]) as usize);
        }
        let mut left = legal;
        while left != 0 {
            let k = left.trailing_zeros() as usize;
            left &= left - 1;
            let child = [x[k], a[k], b[k]];
            if s.h1(&child) < rem - 1 && self.enter(&child, k as u8, rem - 1, depth + 1) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    #[ignore = "uses the cached native 5x5 and 6x6 tables"]
    fn choosing_the_first_colour_pair_preserves_physical_turns() {
        let s = Stage6::load();
        let mut f = s.g.solved();
        s.g.apply_seq(&mut f, &[21, 39, 3, 41, 5, 24, 10, 52, 33, 7, 19, 13]);
        let results = s.stage_colours(&Stage5::load(), &f, &Wide::plain(4));
        assert!(!results.is_empty());
        for (moves, staged) in results {
            assert!(s.is_staged(&staged));
            let mut original = f.clone();
            for m in moves {
                s.g.apply(&mut original, m as usize);
            }
            // All stickers of one input colour still have one output
            // colour, irrespective of how the axes were named.
            let mut map = [None; 6];
            for (a, b) in original.into_iter().zip(staged) {
                assert_eq!(*map[a as usize].get_or_insert(b), b);
            }
        }
    }

    #[test]
    fn indexed_staging_suffixes_match_forward_search_in_move_order() {
        let orbits = centre_orbits(&Geometry::new(6));
        let perms: Vec<_> = orbits.iter().map(|o| BitPerm::from_src(&o.src)).collect();
        let tables = staging_suffixes(&orbits, &perms[X_IN]);
        let step = |n: [u32; 3], m| {
            [perms[X_IN].apply(m, n[0]), perms[OBL_A].apply(m, n[1]), perms[OBL_B].apply(m, n[2])]
        };
        let goal = |n: [u32; 3]| n[0] == GOAL_RL && n[1] == n[2];
        let mut positive = [0; 3];
        for seed in 0..16 {
            let mask = (0..8).fold(0, |bits, k| bits | 1 << ((seed + 5 * k) % 24));
            let mut start = [GOAL_RL, mask, mask];
            let len = 1 + seed % 3;
            for i in 0..len {
                start = step(start, ((41 + seed * 3 + i * 7) % 54) as u8);
            }
            if goal(start) {
                continue;
            }
            for last in [255, (seed * 3) as u8] {
                let legal = |prev, m| prev == 255 || !skip54(prev, m);
                let mut frontier = vec![(start, Vec::new(), last)];
                let mut expected = Vec::new();
                for depth in 1..=len {
                    let mut next = Vec::new();
                    for (n, path, prev) in frontier {
                        for m in (0..54).filter(|&m| legal(prev, m)) {
                            let child = step(n, m);
                            let mut path = path.clone();
                            path.push(m);
                            if goal(child) {
                                if depth == len {
                                    expected.push(path);
                                }
                            } else if depth < len {
                                next.push((child, path, m));
                            }
                        }
                    }
                    frontier = next;
                }
                let mut indexed = Vec::new();
                if let Some(group) = tables[len - 1].get(&start[0]) {
                    group.visit(start[1] ^ start[2], |s| {
                        let path = &s.moves[..len];
                        if legal(last, path[0]) && completes_staging(&perms, start, path) {
                            indexed.push(path.to_vec());
                        }
                        false
                    });
                }
                assert_eq!(indexed, expected, "length {len}, seed {seed}, previous move {last}");
                positive[len - 1] += indexed.len();
            }
        }
        assert!(positive.iter().all(|&count| count > 0));
    }
}
