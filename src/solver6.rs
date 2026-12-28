//! 6x6x6, the whole solve.
//!
//! Layers 1, 3, 4 and 6 of the cube form a 4x4x4 (corners, inner wings, inner
//! x centres) whose wide turn is our 3-layer turn. Layers 1, 2, 3|4, 5 and 6
//! form a 5x5x5 once the two middle layers look alike: its centre is the
//! block of inner x centres, its t centres are the pairs of obliques, its
//! middle edges the pairs of inner wings, and its moves are our 1- and
//! 2-layer turns.
//!
//! 1. The centres are staged (`stage6`).
//! 2. The inner wings are split into the two halves of the wing positions,
//!    with face turns and wide half turns. The same search leaves the
//!    obliques so that step 3 can pair them: step 3 never turns R or L by a
//!    quarter, so on those faces the pairs that lie along a row and the
//!    pairs that lie along a column must each be fixable among themselves.
//! 3. The inner 4x4x4 is reduced with the moves of the last phase of our
//!    4x4x4 solver, and its pairing and centre tables as bounds. The same
//!    search makes every pair of obliques one colour: only 3-layer turns
//!    change which obliques are mates, and after this step there are none.
//! 4. Our 5x5x5 solver finishes.
//!
//! Step 3 does two jobs that share few moves: its lower bound is about 10
//! moves where the answer is about 17, and the exact search takes from
//! seconds to many minutes. A beam search on the sum of the two bounds
//! (`Inner6::reduce_beam`) finds 17 moves in a fraction of a second.
//!
//! The quick way (`Quads`) is what is left when the beam is off or finds
//! nothing: the obliques are first matched to the inner x centres they sit
//! next to. The moves of the inner 4x4x4 carry each quarter of a face (an
//! inner x centre and the two obliques beside it) as one piece, so once
//! every quarter is consistent, reducing the inner cube brings the obliques
//! home with the centres and no search has to watch them. That costs about
//! five moves more.

use crate::cube::{tables as cube_tables, Cube};
use crate::cuben::Geometry;
use crate::edges5::MaskRank;
use crate::solver::Solver;
use crate::solver5::{Params5, Solver5};
use crate::stage6::{skip54, Stage6, OBL_A, OBL_B, X_IN};
use crate::tables::{ct3_mask, ct3_parity, edges_pairable, sigma_move, sigma_of, sigma_rank, BitPerm, P3_MOVES};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

mod split;
use split::SplitMask;

const FAR: u8 = 255;
const LOW_HALF: u32 = 0xFFF;

/// Positions of the wings a labelling sends to the low half: of every pair
/// of wings, the one whose type is the labelling's bit for that pair.
fn chosen(ep: &[u8; 24], lab: u16) -> u32 {
    (0..24).fold(0u32, |m, p| m | ((((ep[p] / 12) as u16 ^ (lab >> (ep[p] % 12))) & 1 == 0) as u32) << p)
}

/// One move of step 3: our move, and the phase-3 move of the 4x4x4 it is for the inner cube.
struct Move3 {
    m: u8,
    k: usize,
    /// A 3-layer half turn: the only kind that changes the inner pairing and the mates.
    deep: bool,
}

/// State of step 3: the inner 4x4x4 as its last phase sees it, and where
/// the obliques of each orbit show U, R or F.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Node3 {
    sigma: [u8; 12],
    /// `sigma_rank` of it, kept because every use of a state needs it.
    rank: u32,
    centres: u32,
    parity: u8,
    a: u32,
    b: u32,
}

impl std::hash::Hash for Node3 {
    /// The rank says nothing the pairing does not.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.sigma.hash(state);
        self.centres.hash(state);
        self.parity.hash(state);
        self.a.hash(state);
        self.b.hash(state);
    }
}

/// The quick way: face turns and wide half turns until, on every axis, the
/// two oblique orbits show the same pattern as the inner x centres or
/// exactly the opposite one.
///
/// A place is numbered by its quarter: `axis * 8 + side * 4 + row half * 2 +
/// column half`. Each orbit has one centre in each quarter, so three masks of
/// 24 bits (set where the centre shows U, R or F) describe the state.
pub struct Quads {
    moves: Vec<u8>,
    /// Per orbit (inner x, obliques, their mates): its facelet in each quarter.
    facelet: [[usize; 24]; 3],
    perms: [BitPerm; 3],
    rank8: [u8; 256],
    /// Per axis: a lower bound in half moves, by the three patterns, with the
    /// cost of each move shared out so that the axes may be added.
    dist: [Vec<u8>; 3],
}

impl Quads {
    pub fn new(s6: &Stage6) -> Quads {
        let n = 6;
        let moves: Vec<u8> = (0..54u8).filter(|m| m / 18 == 0 || m % 3 == 1).collect();
        let quarter = |f: usize| {
            let (face, r, c) = (f / (n * n), f / n % n, f % n);
            face % 3 * 8 + face / 3 * 4 + (r >= n / 2) as usize * 2 + (c >= n / 2) as usize
        };
        let mut facelet = [[0usize; 24]; 3];
        let mut srcs: Vec<Vec<[u8; 24]>> = Vec::new();
        for (k, &o) in [X_IN, OBL_A, OBL_B].iter().enumerate() {
            let orbit = &s6.orbits[o];
            let (mut place_of, mut position_at) = ([0usize; 24], [0usize; 24]);
            for p in 0..24 {
                place_of[p] = quarter(orbit.facelet[p]);
                facelet[k][place_of[p]] = orbit.facelet[p];
                position_at[place_of[p]] = p;
            }
            srcs.push(
                moves
                    .iter()
                    .map(|&m| {
                        let mut row = [0u8; 24];
                        for q in 0..24 {
                            row[q] = place_of[orbit.src[m as usize][position_at[q]] as usize] as u8;
                        }
                        row
                    })
                    .collect(),
            );
        }
        let perms = [BitPerm::from_src(&srcs[0]), BitPerm::from_src(&srcs[1]), BitPerm::from_src(&srcs[2])];
        let mut rank8 = [255u8; 256];
        let unrank8: Vec<u32> = (0..256u32).filter(|x| x.count_ones() == 4).collect();
        for (i, &x) in unrank8.iter().enumerate() {
            rank8[x as usize] = i as u8;
        }
        let axis_table = |axis: usize| -> Vec<u8> {
            let shift = 8 * axis as u32;
            let mv: Vec<Vec<Vec<u8>>> = (0..3)
                .map(|k| {
                    (0..70)
                        .map(|r| {
                            (0..moves.len())
                                .map(|i| {
                                    let y = perms[k].apply(i as u8, unrank8[r] << shift) >> shift;
                                    assert!(y < 256, "these moves keep the centres staged");
                                    rank8[y as usize]
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
            // In half moves: a face turn counts for its own axis, a wide half
            // turn half for each of the other two.
            let cost: Vec<u8> = moves
                .iter()
                .map(|&m| match (m >= 18, m as usize / 3 % 3 == axis) {
                    (false, true) => 2,
                    (true, false) => 1,
                    _ => 0,
                })
                .collect();
            let mut dist = vec![FAR; 70 * 70 * 70];
            for r in 0..70 {
                let opposite = rank8[(!unrank8[r] & 255) as usize] as usize;
                dist[(r * 70 + r) * 70 + r] = 0;
                dist[(r * 70 + opposite) * 70 + opposite] = 0;
            }
            loop {
                let mut changed = false;
                for s in 0..dist.len() {
                    if dist[s] == FAR {
                        continue;
                    }
                    let (x, a, b) = (s / 4900, s / 70 % 70, s % 70);
                    for i in 0..moves.len() {
                        let t = (mv[0][x][i] as usize * 70 + mv[1][a][i] as usize) * 70 + mv[2][b][i] as usize;
                        if dist[t] > dist[s] + cost[i] {
                            dist[t] = dist[s] + cost[i];
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            assert!(dist.iter().all(|&d| d != FAR), "every pattern of an axis can be matched");
            dist
        };
        let dist = [axis_table(0), axis_table(1), axis_table(2)];
        Quads { moves, facelet, perms, rank8, dist }
    }

    #[inline(always)]
    fn bound(&self, n: &[u32; 3]) -> usize {
        let mut halves = 0;
        for axis in 0..3 {
            let pat = |k: usize| self.rank8[((n[k] >> (8 * axis)) & 255) as usize] as usize;
            halves += self.dist[axis][(pat(0) * 70 + pat(1)) * 70 + pat(2)] as usize;
        }
        halves.div_ceil(2)
    }

    /// The shortest ways (up to `cap`), from a cube with staged centres.
    pub fn solve(&self, f: &[u8], cap: usize) -> Vec<Vec<u8>> {
        let root = [0, 1, 2].map(|k| (0..24).fold(0u32, |m, q| m | ((f[self.facelet[k][q]] < 3) as u32) << q));
        let h = self.bound(&root);
        if h == 0 {
            return vec![Vec::new()];
        }
        let (count, stop) = (AtomicUsize::new(0), AtomicBool::new(false));
        for depth in h..=h + 12 {
            let found: Vec<Vec<u8>> = (0..self.moves.len())
                .into_par_iter()
                .flat_map_iter(|i| {
                    let mut run = QRun { q: self, cap, count: &count, stop: &stop, out: Vec::new(), path: [0; 32] };
                    run.dfs(&root, i, depth, 0);
                    run.out
                })
                .collect();
            if !found.is_empty() {
                return found;
            }
        }
        Vec::new()
    }
}

struct QRun<'a> {
    q: &'a Quads,
    cap: usize,
    count: &'a AtomicUsize,
    stop: &'a AtomicBool,
    out: Vec<Vec<u8>>,
    path: [u8; 32],
}

impl QRun<'_> {
    fn dfs(&mut self, n: &[u32; 3], i: usize, rem: usize, depth: usize) -> bool {
        let q = self.q;
        let next = [q.perms[0].apply(i as u8, n[0]), q.perms[1].apply(i as u8, n[1]), q.perms[2].apply(i as u8, n[2])];
        let h = q.bound(&next);
        if h > rem - 1 {
            return false;
        }
        self.path[depth] = q.moves[i];
        if rem == 1 {
            self.out.push(self.path[..=depth].to_vec());
            if self.count.fetch_add(1, Relaxed) + 1 >= self.cap {
                self.stop.store(true, Relaxed);
                return true;
            }
            return false;
        }
        if h == 0 {
            return false;
        }
        if self.stop.load(Relaxed) {
            return true;
        }
        for j in 0..q.moves.len() {
            if !skip54(q.moves[i], q.moves[j]) && self.dfs(&next, j, rem - 1, depth + 1) {
                return true;
            }
        }
        false
    }
}

pub struct Inner6 {
    /// Wings of a 4x4x4 as masks of positions, and the moves (face turns and
    /// wide half turns) until twelve chosen wings fill the low half.
    wings: BitPerm,
    rk: MaskRank,
    split: Vec<u8>,
    moves3: Vec<Move3>,
    ids3: Vec<u8>,
    rank8: [u8; 256],
    /// Per axis: a lower bound, in half moves, on making the two oblique
    /// orbits alike on that axis, by their two patterns. A move's cost is
    /// shared out so that the three axes may be added: a face turn counts
    /// for its own axis, a wide half turn half for each of the other two.
    /// `FAR` where step 3 cannot pair them at all. The inner x centres of the
    /// axis are a third pattern: half moves until they are solved (either
    /// way round) and the obliques alike.
    joint: [Vec<u8>; 3],
    /// Step 2: its moves, the move of the inner 4x4x4 each one is, and per
    /// axis the moves until step 3 can pair the obliques of that axis.
    moves2: Vec<u8>,
    inner2: Vec<u8>,
    ready: [Vec<u8>; 3],
}

/// State of step 2: where the wings that must end in the low half are, and
/// where the obliques of each orbit show U, R or F.
#[derive(Clone, Copy)]
struct Node2 {
    wings: u32,
    a: u32,
    b: u32,
}

impl Inner6 {
    pub fn new(s6: &Stage6) -> Inner6 {
        let wings = BitPerm::from_src(&cube_tables().ep_src);
        let rk = MaskRank::new();
        let split_moves: Vec<u8> = (0..36u8).filter(|m| m / 18 == 0 || m % 3 == 1).collect();
        let mut split = vec![FAR; rk.unrank.len()];
        split[rk.rank(LOW_HALF)] = 0;
        let mut frontier = vec![LOW_HALF];
        let mut depth = 0;
        while !frontier.is_empty() {
            let mut next = Vec::new();
            for &x in &frontier {
                for &m in &split_moves {
                    let y = wings.apply(m, x);
                    let r = rk.rank(y);
                    if split[r] == FAR {
                        split[r] = depth + 1;
                        next.push(y);
                    }
                }
            }
            frontier = next;
            depth += 1;
        }
        assert!(split.iter().all(|&d| d != FAR));

        let k_of = |m4: u8| P3_MOVES.iter().position(|&x| x == m4).expect("a phase-3 move");
        let mut moves3 = Vec::new();
        // Face turns the last phase of the 4x4x4 allows.
        for &m in P3_MOVES.iter().filter(|&&m| m < 18) {
            moves3.push(Move3 { m, k: k_of(m), deep: false });
        }
        // 2-layer half turns: face half turns for the inner cube.
        for face in 0..6u8 {
            moves3.push(Move3 { m: 18 + face * 3 + 1, k: k_of(face * 3 + 1), deep: false });
        }
        // 3-layer half turns: its wide half turns. The other three are these seen from behind.
        for face in 0..3u8 {
            moves3.push(Move3 { m: 36 + face * 3 + 1, k: k_of(18 + face * 3 + 1), deep: true });
        }

        let mut rank8 = [255u8; 256];
        let unrank8: Vec<u32> = (0..256u32).filter(|x| x.count_ones() == 4).collect();
        for (i, &x) in unrank8.iter().enumerate() {
            rank8[x as usize] = i as u8;
        }
        let axis_table = |axis: usize| -> Vec<u8> {
            let shift = 8 * axis as u32;
            let mv: Vec<Vec<Vec<u8>>> = [OBL_A, OBL_B]
                .iter()
                .map(|&o| {
                    (0..70)
                        .map(|r| {
                            moves3
                                .iter()
                                .map(|mv| {
                                    let y = s6.perms[o].apply(mv.m, unrank8[r] << shift) >> shift;
                                    assert!(y < 256, "these moves keep the centres staged");
                                    rank8[y as usize]
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
            // Positions are numbered U D F B R L, four to a face.
            let own = |m: u8| [0, 2, 1][m as usize / 3 % 3] == axis;
            let cost: Vec<u8> = moves3
                .iter()
                .map(|mv| match (mv.m >= 18, own(mv.m)) {
                    (false, true) => 2,
                    (true, false) => 1,
                    _ => 0,
                })
                .collect();
            let mut dist = vec![FAR; 4900];
            for r in 0..70 {
                dist[r * 70 + r] = 0;
            }
            loop {
                let mut changed = false;
                for s in 0..4900 {
                    if dist[s] == FAR {
                        continue;
                    }
                    for i in 0..moves3.len() {
                        let t = mv[0][s / 70][i] as usize * 70 + mv[1][s % 70][i] as usize;
                        if dist[t] > dist[s] + cost[i] {
                            dist[t] = dist[s] + cost[i];
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            dist
        };
        let pairs = [axis_table(0), axis_table(1), axis_table(2)];
        let centres = BitPerm::from_src(&cube_tables().ct_src);
        let joint_table = |axis: usize| -> Vec<u8> {
            let shift = 8 * axis as u32;
            let step = |k: usize, r: usize, mv: &Move3| -> usize {
                let x = unrank8[r] << shift;
                let y = match k {
                    0 => centres.apply(P3_MOVES[mv.k], x),
                    1 => s6.perms[OBL_A].apply(mv.m, x),
                    _ => s6.perms[OBL_B].apply(mv.m, x),
                } >> shift;
                rank8[y as usize] as usize
            };
            let mv: Vec<Vec<Vec<u8>>> = (0..3)
                .map(|k| (0..70).map(|r| moves3.iter().map(|m| step(k, r, m) as u8).collect()).collect())
                .collect();
            let own = |m: u8| [0, 2, 1][m as usize / 3 % 3] == axis;
            let cost: Vec<u8> = moves3
                .iter()
                .map(|mv| match (mv.m >= 18, own(mv.m)) {
                    (false, true) => 2,
                    (true, false) => 1,
                    _ => 0,
                })
                .collect();
            let mut dist = vec![FAR; 70 * 70 * 70];
            for home in [0x0Fusize, 0xF0] {
                for r in 0..70 {
                    dist[(rank8[home] as usize * 70 + r) * 70 + r] = 0;
                }
            }
            loop {
                let mut changed = false;
                for s in 0..dist.len() {
                    if dist[s] == FAR {
                        continue;
                    }
                    let (x, a, b) = (s / 4900, s / 70 % 70, s % 70);
                    for i in 0..moves3.len() {
                        let t = (mv[0][x][i] as usize * 70 + mv[1][a][i] as usize) * 70 + mv[2][b][i] as usize;
                        if dist[t] > dist[s] + cost[i] {
                            dist[t] = dist[s] + cost[i];
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            dist
        };
        let joint = [joint_table(0), joint_table(1), joint_table(2)];
        // Step 2: face turns and wide half turns.
        let moves2: Vec<u8> = (0..54u8).filter(|m| m / 18 == 0 || m % 3 == 1).collect();
        // The inner 4x4x4 feels a 2-layer turn as a face turn and a 3-layer turn as its wide turn.
        let inner2: Vec<u8> = moves2.iter().map(|&m| if m >= 18 { m - 18 } else { m }).collect();
        let ready_table = |axis: usize| -> Vec<u8> {
            let shift = 8 * axis as u32;
            let step = |o: usize, r: usize, m: u8| rank8[(s6.perms[o].apply(m, unrank8[r] << shift) >> shift) as usize] as usize;
            let mut dist: Vec<u8> = pairs[axis].iter().map(|&d| if d == FAR { FAR } else { 0 }).collect();
            let mut frontier: Vec<usize> = (0..4900).filter(|&s| dist[s] == 0).collect();
            let mut depth = 0;
            while !frontier.is_empty() {
                let mut next = Vec::new();
                for &s in &frontier {
                    for &m in &moves2 {
                        let t = step(OBL_A, s / 70, m) * 70 + step(OBL_B, s % 70, m);
                        if dist[t] == FAR {
                            dist[t] = depth + 1;
                            next.push(t);
                        }
                    }
                }
                frontier = next;
                depth += 1;
            }
            assert!(dist.iter().all(|&d| d != FAR), "the obliques of an axis can always be made ready");
            dist
        };
        let ready = [ready_table(0), ready_table(1), ready_table(2)];
        let ids3 = moves3.iter().map(|mv| mv.m).collect();
        Inner6 { wings, rk, split, moves3, ids3, rank8, joint, moves2, inner2, ready }
    }

    /// `matched`: the obliques already follow the inner x centres, so only
    /// the wings matter (and 2-layer turns, which would undo that, are out).
    /// Moves needed to split the wings alone, over all labellings.
    pub fn split_bound(&self, ep: &[u8; 24]) -> usize {
        (0..4096u16)
            .filter(|lab| lab.count_ones() % 2 == 0)
            .map(|lab| self.split[self.rk.rank(chosen(ep, lab))])
            .min()
            .unwrap() as usize
    }

    #[inline(always)]
    fn bound2(&self, n: &Node2, matched: bool) -> usize {
        let mut h = self.split[self.rk.rank(n.wings)];
        if matched {
            return h as usize;
        }
        for axis in 0..3 {
            let pat = |x: u32| self.rank8[((x >> (8 * axis)) & 255) as usize] as usize;
            h = h.max(self.ready[axis][pat(n.a) * 70 + pat(n.b)]);
        }
        h as usize
    }

    /// Step 2: the shortest ways (up to `cap`), over the `labellings` most
    /// promising choices of which wing of each pair goes to the low half.
    /// `accept` has the last word on each result.
    pub fn split(
        &self,
        s6: &Stage6,
        f: &[u8],
        ep: &[u8; 24],
        matched: bool,
        labellings: usize,
        cap: usize,
        accept: &(dyn Fn(&[u8]) -> bool + Sync),
    ) -> Vec<Vec<u8>> {
        self.split_with(s6, f, ep, matched, labellings, cap, accept, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn split_with(
        &self,
        s6: &Stage6,
        f: &[u8],
        ep: &[u8; 24],
        matched: bool,
        labellings: usize,
        cap: usize,
        accept: &(dyn Fn(&[u8]) -> bool + Sync),
        filter: Option<(&SplitMask, u8)>,
    ) -> Vec<Vec<u8>> {
        let primary = |o: usize| {
            let col = s6.orbits[o].colours(f);
            (0..24).fold(0u32, |m, i| m | ((col[i] < 3) as u32) << i)
        };
        let (a, b) = (primary(OBL_A), primary(OBL_B));
        let mut roots: Vec<(usize, u32)> = (0..4096u16)
            .filter(|lab| lab.count_ones() % 2 == 0)
            .map(|lab| {
                let wings = chosen(ep, lab);
                (self.bound2(&Node2 { wings, a, b }, matched), wings)
            })
            .collect();
        roots.sort();
        roots.truncate(labellings);
        let first = roots[0].0;
        if first == 0 && accept(&[]) {
            return vec![Vec::new()];
        }
        for depth in first.max(1)..=first + 10 {
            if std::env::var_os("CUBE6_TRACE").is_some() {
                eprintln!("    step 2 depth {}", depth);
            }
            let jobs: Vec<(u32, usize)> = roots
                .iter()
                .filter(|r| r.0 <= depth)
                .flat_map(|r| (0..self.moves2.len()).map(move |i| (r.1, i)))
                .collect();
            // The first `cap` in a mixed order of the jobs: the same every
            // run, and not all of one labelling.
            let mixed = crate::search::mixed_order(jobs.len());
            let found = crate::search::InOrder::run(jobs.len(), cap, |job, order| {
                let (wings, i) = jobs[mixed[job]];
                let mut run = Run2 {
                    s6, inner: self, matched, accept, job, order, out: Vec::new(), path: [0; 32],
                    filter: filter.map(|x| x.0),
                };
                run.dfs(&Node2 { wings, a, b }, i, depth, 0, filter.map_or(0, |x| x.1));
                run.out
            });
            if !found.is_empty() {
                return found;
            }
        }
        Vec::new()
    }

    /// Bound for step 3. The larger of what the inner cube needs and what
    /// the obliques need is a true lower bound, but a weak one: the two
    /// share few moves (a cube with bounds 10 and 7 takes 16), and the exact
    /// search then runs for minutes. With `slack` below 99, their sum less
    /// `slack` is used as well while both are at least `slack`; near the end
    /// one move often serves both, so there the true bound is kept. This can
    /// miss the shortest way; the smaller the slack, the quicker the search
    /// and the longer its results.
    #[inline(always)]
    fn bound(&self, solver: &Solver, n: &Node3, slack: usize, obliques: bool) -> usize {
        let t = &solver.tabs;
        if !obliques {
            return (t.sigma[n.rank as usize] as usize).max(t.ct3[t.ct3_index(n.centres, n.parity)] as usize);
        }
        let mut halves = 0;
        for axis in 0..3 {
            let pat = |x: u32| self.rank8[((x >> (8 * axis)) & 255) as usize] as usize;
            match self.joint[axis][(pat(n.centres) * 70 + pat(n.a)) * 70 + pat(n.b)] {
                FAR => return FAR as usize,
                d => halves += d as usize,
            }
        }
        let inner = (t.sigma[n.rank as usize] as usize).max(t.ct3[t.ct3_index(n.centres, n.parity)] as usize);
        let obliques = halves.div_ceil(2);
        let both = if inner.min(obliques) >= slack { inner + obliques - slack } else { 0 };
        inner.max(obliques).max(both)
    }

    fn node3(&self, s6: &Stage6, f: &[u8], inner: &Cube) -> Node3 {
        debug_assert!(edges_pairable(inner));
        let primary = |o: usize| {
            let col = s6.orbits[o].colours(f);
            (0..24).fold(0u32, |m, i| m | ((col[i] < 3) as u32) << i)
        };
        let sigma = sigma_of(inner);
        let rank = sigma_rank(&sigma) as u32;
        Node3 { sigma, rank, centres: ct3_mask(inner), parity: ct3_parity(inner), a: primary(OBL_A), b: primary(OBL_B) }
    }

    /// What step 3 will need, for choosing among the results of step 2: the
    /// two lower bounds added. Not a lower bound itself, but the inner cube
    /// and the obliques share so few moves that it predicts the length (and
    /// with it the time) far better than the larger of the two.
    pub fn reduce_estimate(&self, s6: &Stage6, solver: &Solver, f: &[u8], inner: &Cube) -> usize {
        let n = self.node3(s6, f, inner);
        // With slack 0 the bound is the plain sum whenever both parts are non-zero.
        self.bound(solver, &n, 0, true)
    }

    /// Step 3 by beam search (see `search::beam`): the states kept are the
    /// ones for which the inner cube and the obliques together need least,
    /// their two bounds added, since they share few moves. Up to `cap`
    /// ways of the first length found; not always the shortest there is, but
    /// within a move of it at 100,000 states per level, in a fraction of a
    /// second where the exact search takes minutes.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_beam(
        &self,
        s6: &Stage6,
        solver: &Solver,
        f: &[u8],
        inner: &Cube,
        width: usize,
        cap: usize,
        salt: u32,
    ) -> Vec<Vec<u8>> {
        let root = self.node3(s6, f, inner);
        // No second try with other ties: a beam that fails here has run
        // onto a plateau that the others of the same start run onto as well.
        crate::search::beam(&Reduce3 { inner: self, s6, solver }, &root, |n| self.score3(solver, n), width, cap, 40, salt)
    }

    /// How the beam searches of step 3 rank states.
    #[inline(always)]
    fn score3(&self, solver: &Solver, n: &Node3) -> u32 {
        let t = &solver.tabs;
        let mut halves = 0u32;
        for axis in 0..3 {
            let pat = |x: u32| self.rank8[((x >> (8 * axis)) & 255) as usize] as usize;
            halves += self.joint[axis][(pat(n.centres) * 70 + pat(n.a)) * 70 + pat(n.b)] as u32;
        }
        let inner = (t.sigma[n.rank as usize] as u32).max(t.ct3[t.ct3_index(n.centres, n.parity)] as u32);
        // In half moves, the inner cube weighing half as much again.
        3 * inner + halves
    }

    /// `reduce_beam` for several cubes in one search (`search::beam_roots`):
    /// each with its inner cube and the moves it is behind the shortest.
    /// The results are the shortest in total and those of `more` lengths
    /// after them, up to `cap` of each, each with the number of its cube.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_beam_roots(
        &self,
        s6: &Stage6,
        solver: &Solver,
        cubes: &[(&[u8], Cube, usize)],
        width: usize,
        cap: usize,
        salt: u32,
        more: usize,
    ) -> Vec<(usize, Vec<u8>)> {
        let roots: Vec<(Node3, usize)> = cubes.iter().map(|(f, inner, late)| (self.node3(s6, f, inner), *late)).collect();
        crate::search::beam_roots(&Reduce3 { inner: self, s6, solver }, &roots, |n| self.score3(solver, n), width, cap, 40, salt, &|_| true, more)
    }

    /// Step 3: the shortest ways found (up to `cap`) from a cube with staged
    /// centres and split inner wings, with the given slack (see `bound`).
    /// `None` if the search visited more than `budget` positions.
    /// With `obliques` false they are left alone: the quick way, for a cube
    /// whose obliques already follow the inner x centres.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce(
        &self,
        s6: &Stage6,
        solver: &Solver,
        f: &[u8],
        inner: &Cube,
        obliques: bool,
        slack: usize,
        budget: u64,
        cap: usize,
    ) -> Option<Vec<Vec<u8>>> {
        let root = self.node3(s6, f, inner);
        let nodes = AtomicU64::new(0);
        let h = self.bound(solver, &root, slack, obliques);
        if h == 0 && (!obliques || root.a == root.b) {
            return Some(vec![Vec::new()]);
        }
        let (count, stop) = (AtomicUsize::new(0), AtomicBool::new(false));
        let trace = std::env::var_os("CUBE6_TRACE").is_some();
        if trace {
            let t = &solver.tabs;
            eprintln!(
                "    step 3 bounds: pairing {}, centres {}, centres with obliques (half moves) {:?}",
                t.sigma[root.rank as usize],
                t.ct3[t.ct3_index(root.centres, root.parity)],
                (0..3)
                    .map(|axis| {
                        let pat = |x: u32| self.rank8[((x >> (8 * axis)) & 255) as usize] as usize;
                        self.joint[axis][(pat(root.centres) * 70 + pat(root.a)) * 70 + pat(root.b)]
                    })
                    .collect::<Vec<_>>()
            );
        }
        for depth in h.max(1)..=h + 14 {
            if trace {
                eprintln!("    step 3 depth {}", depth);
            }
            let found: Vec<Vec<u8>> = (0..self.moves3.len())
                .into_par_iter()
                .flat_map_iter(|i| {
                    let mut run = Run3 {
                        s6,
                        solver,
                        inner: self,
                        obliques,
                        slack,
                        budget,
                        nodes: &nodes,
                        seen: 0,
                        cap,
                        count: &count,
                        stop: &stop,
                        out: Vec::new(),
                        path: [0; 40],
                    };
                    run.dfs(&root, i, depth, 0);
                    nodes.fetch_add(run.seen, Relaxed);
                    run.out
                })
                .collect();
            if !found.is_empty() {
                return Some(found);
            }
            if nodes.load(Relaxed) > budget {
                return None;
            }
        }
        None
    }
}

/// Step 3 for a beam search.
struct Reduce3<'a> {
    inner: &'a Inner6,
    s6: &'a Stage6,
    solver: &'a Solver,
}

impl crate::search::Problem for Reduce3<'_> {
    type Node = Node3;

    fn moves(&self) -> &[u8] {
        &self.inner.ids3
    }

    fn next(&self, n: &Node3, k: usize) -> Node3 {
        let (mv, t) = (&self.inner.moves3[k], &self.solver.tabs);
        let sigma = sigma_move(&t.pl[mv.k], &t.phinv[mv.k], &n.sigma);
        Node3 {
            sigma,
            rank: sigma_rank(&sigma) as u32,
            centres: t.bp.apply(P3_MOVES[mv.k], n.centres),
            parity: n.parity ^ mv.deep as u8,
            a: self.s6.perms[OBL_A].apply(mv.m, n.a),
            b: self.s6.perms[OBL_B].apply(mv.m, n.b),
        }
    }

    #[inline(always)]
    fn children(&self, n: &Node3, indices: &[usize], out: &mut Vec<(usize, Node3)>) {
        // A face half turn and the corresponding two-layer half turn
        // have exactly the same effect on the inner 4x4x4. Reuse its
        // pairing, rank, parity and centres when both moves are legal.
        let mut seen = [usize::MAX; P3_MOVES.len()];
        for &k in indices {
            let mv = &self.inner.moves3[k];
            let child = if let Some((_, inner)) = out.get(seen[mv.k]) {
                Node3 {
                    a: self.s6.perms[OBL_A].apply(mv.m, n.a),
                    b: self.s6.perms[OBL_B].apply(mv.m, n.b),
                    ..*inner
                }
            } else {
                let c = self.next(n, k);
                self.prefetch(&c);
                seen[mv.k] = out.len();
                c
            };
            out.push((k, child));
        }
    }

    fn bound(&self, n: &Node3) -> usize {
        self.inner.bound(self.solver, n, 99, true)
    }

    #[inline(always)]
    fn solved(&self, n: &Node3) -> bool {
        n.a == n.b && self.bound(n) == 0
    }

    /// A beam that misses the way through ends on states one 3-layer half
    /// turn short of a reduced inner cube with every pair of obliques made:
    /// the score says three half moves, the turn would unmake the pairs,
    /// and the beam held nothing else for the twenty levels it was given.
    fn patience(&self) -> usize {
        4
    }

    #[inline(always)]
    fn prefetch(&self, n: &Node3) {
        // The pairing table is 240 MB; the others stay in the cache.
        crate::search::fetch(&self.solver.tabs.sigma, n.rank as usize);
    }

    fn done(&self, n: &Node3) -> bool {
        n.a == n.b
    }
}

struct Run2<'a> {
    s6: &'a Stage6,
    inner: &'a Inner6,
    matched: bool,
    filter: Option<&'a SplitMask>,
    accept: &'a (dyn Fn(&[u8]) -> bool + Sync),
    /// Its number among the searches of this depth, and the results of all of them (`InOrder`).
    job: usize,
    order: &'a crate::search::InOrder,
    out: Vec<Vec<u8>>,
    path: [u8; 32],
}

impl Run2<'_> {
    fn dfs(&mut self, n: &Node2, i: usize, rem: usize, depth: usize, rl: u8) -> bool {
        let m = self.inner.moves2[i];
        if self.matched && (18..36).contains(&m) {
            return false;
        }
        let next = Node2 {
            wings: self.inner.wings.apply(self.inner.inner2[i], n.wings),
            a: self.s6.perms[OBL_A].apply(m, n.a),
            b: self.s6.perms[OBL_B].apply(m, n.b),
        };
        let h = self.inner.bound2(&next, self.matched);
        if h > rem - 1 {
            return false;
        }
        self.path[depth] = m;
        if rem == 1 {
            if (self.accept)(&self.path[..=depth]) {
                self.out.push(self.path[..=depth].to_vec());
                if self.order.add(self.job) {
                    return true;
                }
            }
            return false;
        }
        if self.order.over(self.job) {
            return true;
        }
        let mut moves = u32::MAX >> (32 - self.inner.moves2.len());
        let mut child_rl = rl;
        if let Some(filter) = self.filter {
            child_rl = filter.step(i, rl);
            moves &= filter.moves(next.wings, child_rl, rem - 1);
        }
        while moves != 0 {
            let j = moves.trailing_zeros() as usize;
            moves &= moves - 1;
            if !skip54(m, self.inner.moves2[j]) && self.dfs(&next, j, rem - 1, depth + 1, child_rl) {
                return true;
            }
        }
        false
    }
}

struct Run3<'a> {
    s6: &'a Stage6,
    solver: &'a Solver,
    inner: &'a Inner6,
    obliques: bool,
    slack: usize,
    budget: u64,
    nodes: &'a AtomicU64,
    seen: u64,
    cap: usize,
    count: &'a AtomicUsize,
    stop: &'a AtomicBool,
    out: Vec<Vec<u8>>,
    path: [u8; 40],
}

impl Run3<'_> {
    fn dfs(&mut self, n: &Node3, i: usize, rem: usize, depth: usize) -> bool {
        let mv = &self.inner.moves3[i];
        // Only a 3-layer half turn can be the last move that matters, and
        // 2-layer turns would undo a matching.
        if (rem == 1 && !mv.deep) || (!self.obliques && (18..36).contains(&mv.m)) {
            return false;
        }
        let t = &self.solver.tabs;
        let sigma = sigma_move(&t.pl[mv.k], &t.phinv[mv.k], &n.sigma);
        let next = Node3 {
            sigma,
            rank: sigma_rank(&sigma) as u32,
            centres: t.bp.apply(P3_MOVES[mv.k], n.centres),
            parity: n.parity ^ mv.deep as u8,
            a: self.s6.perms[OBL_A].apply(mv.m, n.a),
            b: self.s6.perms[OBL_B].apply(mv.m, n.b),
        };
        let h = self.inner.bound(self.solver, &next, self.slack, self.obliques);
        if h > rem - 1 {
            return false;
        }
        self.path[depth] = mv.m;
        if rem == 1 {
            if h == 0 && (!self.obliques || next.a == next.b) {
                self.out.push(self.path[..=depth].to_vec());
                if self.count.fetch_add(1, Relaxed) + 1 >= self.cap {
                    self.stop.store(true, Relaxed);
                    return true;
                }
            }
            return false;
        }
        self.seen += 1;
        if self.seen & 0xFFFF == 0 {
            if self.nodes.fetch_add(self.seen, Relaxed) + self.seen > self.budget {
                self.stop.store(true, Relaxed);
            }
            self.seen = 0;
        }
        if self.stop.load(Relaxed) {
            return true;
        }
        for j in 0..self.inner.moves3.len() {
            if !skip54(mv.m, self.inner.moves3[j].m) && self.dfs(&next, j, rem - 1, depth + 1) {
                return true;
            }
        }
        false
    }
}

/// How wide the search goes.
#[derive(Clone, Debug)]
pub struct Params6 {
    /// Stagings carried from step to step in step 1.
    pub width: usize,
    /// Results asked of the first step of the staging, and results of its
    /// second step taken into the third (see `stage6::Wide`).
    pub first: usize,
    pub fan: usize,
    /// Stagings taken on to step 2, in each hold.
    pub tries: usize,
    /// Wing splits of each staging that are taken through step 3.
    pub splits: usize,
    /// With 0, choose the first colour pair and axis in one search.
    /// With 1 to 6, run that many separate searches with the cube held
    /// differently. The 6x6x6 has no fixed centres, so any pair of
    /// opposite colours can lie on any axis.
    pub holds: usize,
    /// Cubes taken through the 5x5x5 solver.
    pub finals: usize,
    /// Positions the exact step 3 may visit for one staging; 0 skips it.
    pub budget: u64,
    /// States per level of the beam search that does step 3 otherwise; 0
    /// sends every cube the quick way.
    pub beam: usize,
    /// States per level of one beam search of step 3 for all the stagings
    /// of a hold and their splits at once (`inner_joint_many`), which is
    /// tried first: where it finds anything, the searches of one staging
    /// and split each are left out. 0 for those searches alone.
    pub joint: usize,
    pub outer: Params5,
}

/// The joint search of step 3: splits taken of each staging, results kept
/// per length, and lengths after the first.
const JOINT_SPLITS: usize = 8;
const JOINT_CAP: usize = 32;
const JOINT_MORE: usize = 2;

impl Params6 {
    /// A few seconds per cube. The 5x5x5 is the quick part, so it keeps
    /// more reductions than its own fast mode does.
    pub fn fast() -> Params6 {
        // No clock: the same cube gives the same solution however busy the machine is.
        let outer = Params5 { p_keep: 1000, e_keep: 600, pool: 60, time_ms: 0, ..Params5::fast() };
        Params6 { width: 4, first: 4, fan: 16, tries: 3, splits: 2, holds: 1, finals: 24, budget: 0, beam: 50_000, joint: 0, outer }
    }

    /// Try more splits together and allow two setup moves before P
    /// on the outer cube. This keeps more ways into pairing available
    /// while reducing the number of costly 3x3x3 finishes.
    pub fn normal() -> Params6 {
        let outer = Params5 {
            p_entry: 2, c_keep: 6000, p_keep: 6000, e_keep: 1200, pool: 160,
            deeper: vec![(12, 48), (13, 8)], ..Params5::embedded()
        };
        Params6 { width: 8, first: 8, fan: 32, tries: 8, splits: 4, holds: 0, finals: 100, budget: 0, beam: 100_000, joint: 260_000, outer }
    }

    /// Wider everywhere, and no clock in the 5x5x5, whose last steps get
    /// most: the 3x3x3 left over is what varies most between candidates.
    /// The exact step 3 (`budget`) stays off: it takes minutes on some
    /// cubes for less than a move.
    pub fn full() -> Params6 {
        let outer = Params5 { c_keep: 6000, p_keep: 18_000, e_keep: 9000, pool: 800, deeper: vec![(12, 200), (13, 24)], time_ms: 0, ..Params5::embedded() };
        Params6 { width: 16, first: 16, fan: 64, tries: 12, splits: 2, holds: 1, finals: 128, budget: 0, beam: 300_000, joint: 0, outer }
    }
}

pub struct Solution6 {
    pub moves: Vec<u8>,
    /// Moves per step: staging, preparing the inner cube (splitting its
    /// wings, and matching on the quick way), inner reduction, the 5x5x5
    /// (with its 3x3x3).
    pub lens: [usize; 4],
    /// The outer 5x5x5's two centre phases, three edge phases and 3x3x3 finish.
    pub outer_lens: [usize; 6],
}

pub struct Solver6 {
    pub s6: Stage6,
    pub inner: Inner6,
    pub quads: Quads,
    pub solver4: Solver,
    pub outer: Solver5,
    g5: Geometry,
    /// The six holds of the cube: the turns, and the move of the cube as
    /// given for each move of the cube as held.
    holds: Vec<(Vec<usize>, Vec<u8>)>,
}

/// A cube part of the way through: moves so far, their count per step, the cube.
pub(crate) type Partial = (Vec<u8>, [usize; 3], Vec<u8>);
/// A wing split and the full cube it leaves for the next step.
type Split = (Vec<u8>, Vec<u8>);

impl Solver6 {
    pub fn load() -> Solver6 {
        let s6 = Stage6::load();
        let inner = Inner6::new(&s6);
        let quads = Quads::new(&s6);
        let holds = s6
            .g
            .holds()
            .into_iter()
            .map(|turns| {
                let map = s6.g.frame_moves(&turns).into_iter().map(|m| m as u8).collect();
                (turns, map)
            })
            .collect();
        Solver6 { s6, inner, quads, solver4: Solver::new(), outer: Solver5::load(), g5: Geometry::new(5), holds }
    }

    fn apply(&self, f: &[u8], moves: &[u8]) -> Vec<u8> {
        let mut f = f.to_vec();
        self.s6.g.apply_seq(&mut f, &moves.iter().map(|&m| m as usize).collect::<Vec<_>>());
        f
    }

    fn inner_cube(&self, f: &[u8]) -> Cube {
        let g = &self.s6.g;
        Cube::from_facelets(&g.to_string(&g.sub_facelets(f, &[0, 2, 3, 5]))).expect("four layers form a 4x4x4")
    }

    /// The centres and the parity of the inner cube must suit its last phase.
    fn suits(&self, mut c: Cube, path: &[u8]) -> bool {
        // The inner 4x4 projection feels a two-layer turn as a face turn
        // and a three-layer turn as a wide turn.
        for &m in path {
            c.apply(if m >= 18 { m - 18 } else { m });
        }
        let t = &self.solver4.tabs;
        t.ct3[t.ct3_index(ct3_mask(&c), ct3_parity(&c))] != crate::tables::UNREACHED
    }

    /// Step 2 from a staged cube, the results that leave step 3 least to do
    /// first: (moves, cube). `matched` is for the quick way.
    fn splits(&self, f1: &[u8], matched: bool) -> Vec<Split> {
        let c = self.inner_cube(f1);
        let suits = |path: &[u8]| self.suits(c, path);
        static FILTER: std::sync::OnceLock<SplitMask> = std::sync::OnceLock::new();
        let filter = FILTER.get_or_init(|| SplitMask::new(&self.inner, &self.solver4));
        let start = (ct3_mask(&c) >> 16) as u8;
        let mut out: Vec<(usize, Vec<u8>, Vec<u8>)> = self
            .inner
            .split_with(&self.s6, f1, &c.ep, matched, 16, 64, &suits, Some((filter, start)))
            .into_iter()
            .map(|sp| {
                let f2 = self.apply(f1, &sp);
                let c = self.inner_cube(&f2);
                let est = match matched {
                    true => self.inner.bound(&self.solver4, &self.inner.node3(&self.s6, &f2, &c), 99, false),
                    false => self.inner.reduce_estimate(&self.s6, &self.solver4, &f2, &c),
                };
                (sp.len() + est, sp, f2)
            })
            .collect();
        out.sort_by_key(|x| x.0);
        // Splits that end in the same cube are one.
        let mut seen = std::collections::HashSet::new();
        out.retain(|x| seen.insert(x.2.clone()));
        out.into_iter().map(|x| (x.1, x.2)).collect()
    }

    /// Steps 2 and 3 for one staging: the exact way within the budget, else
    /// the same by beam search, else (no beam, or it found nothing) the quick way.
    pub(crate) fn inner_steps(&self, staging: &[u8], f1: &[u8], budget: u64, beam: usize, splits: usize) -> Vec<Partial> {
        let starts = if budget > 0 || beam > 0 { self.splits(f1, false) } else { Vec::new() };
        self.inner_steps_from(staging, f1, &starts, budget, beam, splits)
    }

    fn inner_steps_from(
        &self, staging: &[u8], f1: &[u8], starts: &[Split], budget: u64, beam: usize, splits: usize,
    ) -> Vec<Partial> {
        let mut out = Vec::new();
        if budget > 0 {
            if let Some((sp, f2)) = starts.first() {
                let reds = self.inner.reduce(&self.s6, &self.solver4, f2, &self.inner_cube(f2), true, 99, budget, 4);
                for red in reds.unwrap_or_default() {
                    let moves: Vec<u8> = staging.iter().chain(sp.iter()).chain(red.iter()).copied().collect();
                    out.push((moves, [staging.len(), sp.len(), red.len()], self.apply(f2, &red)));
                }
            }
        }
        if out.is_empty() && beam > 0 {
            // The same step by beam search, from the most promising splits.
            for (i, (sp, f2)) in starts.iter().take(splits).enumerate() {
                let t0 = crate::clock::cpu_ms();
                let reds = self.inner.reduce_beam(&self.s6, &self.solver4, f2, &self.inner_cube(f2), beam, 4, i as u32);
                if std::env::var_os("CUBE6_TRACE").is_some() {
                    eprintln!("    beam: split {}, {} results of {:?} moves in {:.0} ms of processor", sp.len(), reds.len(), reds.first().map(|r| r.len()), crate::clock::cpu_ms() - t0);
                }
                for red in reds {
                    let moves: Vec<u8> = staging.iter().chain(sp.iter()).chain(red.iter()).copied().collect();
                    out.push((moves, [staging.len(), sp.len(), red.len()], self.apply(f2, &red)));
                }
            }
        }
        if out.is_empty() {
            // The quick way: match the obliques to the inner x centres first.
            // Of many matchings of the same length, those that leave the wings easiest to split.
            let mut matchings: Vec<(usize, Vec<u8>, Vec<u8>)> = self
                .quads
                .solve(f1, 64)
                .into_iter()
                .map(|q| {
                    let fq = self.apply(f1, &q);
                    (q.len() + self.inner.split_bound(&self.inner_cube(&fq).ep), q, fq)
                })
                .collect();
            matchings.sort_by_key(|x| x.0);
            for (_, q, fq) in matchings.into_iter().take(4) {
                // The inner reduction is quick here, so several splits are taken to the end.
                for (sp, f2) in self.splits(&fq, true).into_iter().take(4) {
                    let reds =
                        self.inner.reduce(&self.s6, &self.solver4, &f2, &self.inner_cube(&f2), false, 99, u64::MAX, 4);
                    for red in reds.unwrap_or_default() {
                        let moves: Vec<u8> =
                            staging.iter().chain(q.iter()).chain(sp.iter()).chain(red.iter()).copied().collect();
                        out.push((moves, [staging.len(), q.len() + sp.len(), red.len()], self.apply(&f2, &red)));
                    }
                }
            }
        }
        out
    }

    /// Steps 2 and 3 from a staged cube with one beam search for several
    /// splits at once (the most promising first, as `inner_steps` takes
    /// them): up to `cap` results, the shortest in total that it finds.
    /// Nothing if the beam runs onto its plateau, which one beam does more
    /// often than the best of several.
    pub(crate) fn inner_joint(&self, f1: &[u8], beam: usize, splits: usize, cap: usize) -> Vec<Partial> {
        self.inner_joint_many(&[(Vec::new(), f1.to_vec())], &[self.splits(f1, false)], beam, splits, cap, 0)
    }

    /// `inner_joint` for several stagings of one cube at once, each given
    /// as its moves and the cube after them: one beam search from every
    /// split of every staging, each as many moves behind as it is longer
    /// than the shortest, so that the results are the shortest in total
    /// (and those of `more` lengths after them, up to `cap` of each).
    fn inner_joint_many(
        &self, stagings: &[(Vec<u8>, Vec<u8>)], starts: &[Vec<Split>], beam: usize, splits: usize, cap: usize, more: usize,
    ) -> Vec<Partial> {
        let found: Vec<(usize, &Split)> = starts.iter().enumerate()
            .flat_map(|(i, group)| group.iter().take(splits).map(move |split| (i, split)))
            .collect();
        let spent = |(i, (sp, _)): &(usize, &Split)| stagings[*i].0.len() + sp.len();
        let least = found.iter().map(spent).min().unwrap_or(0);
        let cubes: Vec<(&[u8], Cube, usize)> = found.iter().map(|entry @ (_, (_, f))| {
            (f.as_slice(), self.inner_cube(f), spent(entry) - least)
        }).collect();
        let reds = self.inner.reduce_beam_roots(&self.s6, &self.solver4, &cubes, beam, cap, 0, more);
        reds.into_iter()
            .map(|(k, red)| {
                let (i, (sp, f2)) = found[k];
                let staging = &stagings[i].0;
                let moves: Vec<u8> = staging.iter().chain(sp.iter()).chain(red.iter()).copied().collect();
                (moves, [staging.len(), sp.len(), red.len()], self.apply(f2, &red))
            })
            .collect()
    }

    /// Solves a cube given as 216 facelets (faces U R F D L B, row by row).
    pub fn solve(&self, facelets: &[u8], p: &Params6) -> Result<Solution6, String> {
        let g = &self.s6.g;
        let trace = std::env::var_os("CUBE6_TRACE").is_some();
        let (clock, cpu) = (std::time::Instant::now(), crate::clock::cpu_ms());
        let lap = |what: &str| {
            if trace {
                eprintln!("  {:10} at {:6.0} ms, {:6.0} ms of processor", what, clock.elapsed().as_secs_f64() * 1e3, crate::clock::cpu_ms() - cpu);
            }
        };
        // Steps 1 to 3 in each hold: (hold, cube part of the way through).
        let mut cands: Vec<(usize, Partial)> = Vec::new();
        for hold in 0..p.holds.clamp(1, self.holds.len()) {
            let held = g.held(facelets, &self.holds[hold].0);
            let wide = crate::stage6::Wide { first: p.first, fan: p.fan, ..crate::stage6::Wide::plain(p.width) };
            let mut stagings = if p.holds == 0 {
                self.s6.stage_colours(&self.outer.stage, &held, &wide)
            } else {
                Vec::new()
            };
            if stagings.is_empty() {
                let staged = self.s6.stage_wide(&self.outer.stage, &held, &wide, 0..3);
                stagings = staged.into_iter().take(p.tries).map(|st| {
                    let cube = self.apply(&held, &st.moves);
                    (st.moves, cube)
                }).collect();
            }
            stagings.truncate(p.tries);
            lap("staged");
            // Step 3 for all the stagings and their splits in one beam
            // search first: on 20 cubes 107.65 moves in 5.2 s, where a
            // search for each staging and split took 7.6 s for 107.90. The
            // one search finds nothing on some cubes; they get the others.
            // The joint search and its fallback start from the same ranked splits.
            let starts: Vec<Vec<Split>> = if p.joint > 0 || p.budget > 0 || p.beam > 0 {
                stagings.par_iter().map(|(_, f)| self.splits(f, false)).collect()
            } else {
                vec![Vec::new(); stagings.len()]
            };
            let mut found = match p.joint {
                0 => Vec::new(),
                beam => self.inner_joint_many(&stagings, &starts, beam, JOINT_SPLITS, JOINT_CAP, JOINT_MORE),
            };
            if trace && p.joint > 0 {
                eprintln!("    joint: {} results of {:?} to {:?} moves", found.len(), found.first().map(|c| c.0.len()), found.last().map(|c| c.0.len()));
            }
            if found.is_empty() {
                // Overlap two ordinary beams to fill idle workers. A wider beam
                // gets the same memory headroom as a standalone search.
                let batch_size = if p.beam <= 100_000 && p.budget == 0 { 2 } else { 1 };
                for (batch, cuts) in stagings.chunks(batch_size).zip(starts.chunks(batch_size)) {
                    let results: Vec<_> = batch.par_iter().zip(cuts).map(|((moves, f1), cuts)| {
                        self.inner_steps_from(moves, f1, cuts, p.budget, p.beam, p.splits)
                    }).collect();
                    found.extend(results.into_iter().flatten());
                }
            }
            cands.extend(found.into_iter().map(|c| (hold, c)));
            lap("reduced");
        }
        cands.sort_by_key(|c| c.1 .0.len());
        // The same cube reached twice is one candidate.
        let mut seen = std::collections::HashSet::new();
        cands.retain(|c| seen.insert(c.1 .2.clone()));
        cands.truncate(p.finals);
        if cands.is_empty() {
            return Err("no reduction of the inner cube found".to_string());
        }
        // Step 4: the outer 5x5x5 of every candidate, named by the colours of
        // its centres; the 5x5x5 solver picks among them by total length.
        let outers: Vec<(Vec<u8>, usize)> = cands
            .iter()
            .map(|(_, (moves, _, f))| (self.g5.reframe(&g.sub_facelets(f, &[0, 1, 2, 4, 5]), &[]), moves.len()))
            .collect();
        let (which, sol5) = self.outer.solve_any(&outers, &p.outer)?;
        let (hold, (moves, lens, _)) = &cands[which];
        if trace {
            eprintln!("  hold {}, steps so far {:?}, outer steps {:?}, chosen among {}", hold, lens, sol5.lens, cands.len());
        }
        lap("solved");
        // Back from the cube as held to the cube as given.
        let given = &self.holds[*hold].1;
        let all: Vec<u8> = moves.iter().chain(sol5.moves.iter()).map(|&m| given[m as usize]).collect();
        Ok(Solution6 { moves: all, lens: [lens[0], lens[1], lens[2], sol5.moves.len()], outer_lens: sol5.lens })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::Problem;

    #[test]
    #[ignore = "uses the cached native 4x4 and 6x6 tables"]
    fn reusing_the_inner_move_preserves_every_legal_child() {
        let s6 = Stage6::load();
        let inner = Inner6::new(&s6);
        let solver = Solver::new();
        let p = Reduce3 { inner: &inner, s6: &s6, solver: &solver };
        let mut n = inner.node3(&s6, &s6.g.solved(), &Cube::solved());
        for (i, &last) in p.moves().iter().enumerate() {
            n = p.next(&n, i);
            let legal: Vec<_> = (0..p.moves().len()).filter(|&k| !skip54(last, p.moves()[k])).collect();
            let mut out = vec![];
            p.children(&n, &legal, &mut out);
            assert!(out.iter().copied().eq(legal.iter().map(|&k| (k, p.next(&n, k)))));
        }
    }
}
