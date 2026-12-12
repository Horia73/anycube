//! 5x5x5, first part: stage every centre on a face of its own axis and make
//! the wing permutation even. This is what phases 1 and 2 of Chen Shuang's
//! cube555 achieve.
//!
//! Phase A (all 36 moves) brings the R/L-coloured x and t centres onto the
//! R and L faces. Phase B (22 moves) separates the U/D centres from the F/B
//! ones and fixes the wing parity; its 331 million states have an exact
//! table, so every phase-A solution is scored with one lookup and the
//! shortest total wins.

use crate::c5::{tables5, Cube5};
use crate::cube::{skip_move, tables as cube_tables};
use crate::sym::{axis_move_maps, closure, conjugators, destinations, renamed, CombRank, MaskMap};
use crate::tables::{gen_stage, load_or_gen, load_or_gen_quiet, table_dir, BitPerm, Bytes, MaskMoves, Ranks, UNREACHED};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

const GOAL_RL: u32 = 0xFF_0000;
const GOAL_UD: u32 = 0x00_00FF;
/// U F D B face turns, R and L two-layer turns, and the other two-layer half turns.
pub const B_MOVES: [u8; 22] = [0, 1, 2, 6, 7, 8, 9, 10, 11, 15, 16, 17, 19, 25, 28, 34, 21, 22, 23, 30, 31, 32];
const N_UD: usize = 12870;
const N_B: usize = N_UD * N_UD * 2;

pub struct Stage5 {
    /// Mask permutations of the x and t centres.
    bx: BitPerm,
    bt: BitPerm,
    /// All 36 children in move order, and canonical moves after each turn.
    x_moves: MaskMoves<36>,
    t_moves: MaskMoves<36>,
    follow: [u64; 36],
    ranks: Ranks,
    /// Moves to bring one orbit's R/L centres onto R and L, by the rank of
    /// their mask among the 735,471 there are: small enough to stay in the
    /// processor's cache, which the same table indexed by the mask is not.
    ax: Vec<u8>,
    at: Vec<u8>,
    rank8: CombRank,
    /// Exact length of phase B.
    b: Bytes,
    x_mv: Vec<[u16; 22]>,
    t_mv: Vec<[u16; 22]>,
    /// The three frames: whole-cube turns and the original name of each move.
    frames: Vec<(Vec<usize>, Vec<usize>)>,
    /// Phase-A lower bound near the goal; see `gen_near`.
    near: Bytes,
    /// The symmetries of phase A, as they move the x and the t positions.
    syms: Vec<(MaskMap, MaskMap)>,
    /// For each x pattern, its least image and the symmetries attaining it.
    x_images: Vec<(u32, u16)>,
}

/// Phase-A lower bound near the goal. Every state within `NEAR_A` moves of
/// the goal writes its exact distance into a bucket chosen by a hash; a
/// bucket keeps the smallest value written, and an untouched bucket means
/// "further than `NEAR_A`". Four bits per bucket, so most far states are
/// recognised as far. Never more than the true distance.
///
/// Alongside this lower bound, two blocked Bloom filters answer whether
/// a state might be within seven or eight moves. Three bits of a single
/// word must all be set. Collisions only admit extra branches. Keeping
/// the lower bound intact also lets the 7x7x7 search use it as before.
///
/// States that are images of one another under the sixteen symmetries that
/// keep the R/L axis are equally far, so only one of each kind is stored
/// (`canonical`). Each move further the table reaches cuts the search
/// before it by a factor of about thirty.
const NEAR_A: usize = 7;
const NEAR_A_STATES: usize = 20_561_744;
/// States within six moves counted without the symmetries, as the table
/// that stored every one of them found: a check on the reduction.
const WITHIN_SIX: usize = 17_168_476;
const BUCKETS: usize = 1 << 27;
/// Layout on disk: packed distances, then two arrays of little-endian words.
#[derive(Clone, Copy)]
struct Filter {
    offset: usize,
    words: usize,
}

const SEVEN: Filter = Filter { offset: BUCKETS / 2, words: 1 << 22 };
const EIGHT: Filter = Filter { offset: SEVEN.end(), words: 1 << 25 };
const NEAR_BYTES: usize = EIGHT.end();

impl Filter {
    const fn end(self) -> usize {
        self.offset + self.words * 8
    }

    #[inline(always)]
    fn hash(key: u64) -> u64 {
        (key ^ (key >> 19)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
    }

    // High bits address a word, three disjoint groups of low bits select bits in it.
    #[inline(always)]
    fn word(self, hash: u64) -> usize {
        (hash >> (u64::BITS - self.words.ilog2())) as usize
    }

    #[inline(always)]
    fn mask(hash: u64) -> u64 {
        (1u64 << (hash & 63)) | (1u64 << (hash >> 6 & 63)) | (1u64 << (hash >> 12 & 63))
    }

    #[inline(always)]
    fn contains(self, table: &[u8], hash: u64) -> bool {
        let pos = self.offset + self.word(hash) * 8;
        let word = u64::from_le_bytes(table[pos..pos + 8].try_into().unwrap());
        let mask = Self::mask(hash);
        word & mask == mask
    }
}

#[inline(always)]
fn bucket(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 37) as usize & (BUCKETS - 1)
}

/// Every map of the x and t positions that commutes with the moves up to
/// renaming them and keeps the R/L faces in place.
fn a_symmetries() -> Vec<(MaskMap, MaskMap)> {
    let all: Vec<u8> = (0..36).collect();
    let dx = destinations(&cube_tables().ct_src);
    let dt = destinations(&tables5().t_src);
    let mut generators = Vec::new();
    for mu in axis_move_maps() {
        let pairs = renamed(&all, &mu);
        let xa = |m: usize, p: usize| dx[m][p] as usize;
        let ta = |m: usize, p: usize| dt[m][p] as usize;
        for px in conjugators(24, &pairs, &xa, &xa, &[]) {
            for pt in conjugators(24, &pairs, &ta, &ta, &[]) {
                if MaskMap::new(&px).apply(GOAL_RL) == GOAL_RL && MaskMap::new(&pt).apply(GOAL_RL) == GOAL_RL {
                    generators.push(vec![px.clone(), pt]);
                }
            }
        }
    }
    closure(&generators).into_iter().map(|e| (MaskMap::new(&e[0]), MaskMap::new(&e[1]))).collect()
}

/// The smallest image of a state under the symmetries, as one number.
#[inline(always)]
fn canonical(syms: &[(MaskMap, MaskMap)], x: u32, t: u32) -> u64 {
    let mut best = u64::MAX;
    for (sx, st) in syms {
        best = best.min((sx.apply(x) as u64) << 24 | st.apply(t) as u64);
    }
    best
}

fn gen_near(bx: &BitPerm, bt: &BitPerm, syms: &[(MaskMap, MaskMap)]) -> Vec<u8> {
    let far = (NEAR_A + 1) as u8;
    let mut table = vec![far | far << 4; BUCKETS / 2];
    let mut put = |key: u64, d: u8| {
        let b = bucket(key);
        let shift = (b & 1) * 4;
        if (table[b >> 1] >> shift) & 15 > d {
            table[b >> 1] = (table[b >> 1] & !(15 << shift)) | d << shift;
        }
    };
    let mut seven = vec![0u64; SEVEN.words];
    let mut mark7 = |key| {
        let h = Filter::hash(key);
        seven[SEVEN.word(h)] |= Filter::mask(h);
    };
    let shell: Vec<AtomicU64> = (0..EIGHT.words).into_par_iter().map(|_| AtomicU64::new(0)).collect();
    let mark = |key: u64| {
        let h = Filter::hash(key);
        let b = Filter::mask(h);
        let cell = &shell[EIGHT.word(h)];
        if cell.load(Relaxed) & b != b {
            cell.fetch_or(b, Relaxed);
        }
    };
    // Level by level; a neighbour of a state is one level nearer, as near, or one further.
    let goal = canonical(syms, GOAL_RL, GOAL_RL);
    put(goal, 0);
    mark(goal);
    mark7(goal);
    let (mut before, mut level) = (Vec::new(), vec![goal]);
    let mut states = 1;
    // How many states one stored state stands for.
    let images = |k: u64| {
        let (x, t) = ((k >> 24) as u32, (k & 0xFF_FFFF) as u32);
        let mut all: Vec<u64> = syms.iter().map(|(sx, st)| (sx.apply(x) as u64) << 24 | st.apply(t) as u64).collect();
        all.sort_unstable();
        all.dedup();
        all.len()
    };
    let neighbours = |k: u64| {
        let (x, t) = ((k >> 24) as u32, (k & 0xFF_FFFF) as u32);
        (0..36u8).map(move |m| canonical(syms, bx.apply(m, x), bt.apply(m, t)))
    };
    let mut within_six = 1;
    for depth in 1..=NEAR_A {
        let mut next: Vec<u64> = level.par_iter().flat_map_iter(|&k| neighbours(k)).collect();
        next.par_sort_unstable();
        next.dedup();
        next.retain(|k| before.binary_search(k).is_err() && level.binary_search(k).is_err());
        for &k in &next {
            put(k, depth as u8);
            mark7(k);
        }
        next.par_iter().for_each(|&k| mark(k));
        states += next.len();
        if depth <= 6 {
            within_six += next.par_iter().map(|&k| images(k)).sum::<usize>();
        }
        before = level;
        level = next;
    }
    assert_eq!(within_six, WITHIN_SIX, "states of phase A within six moves of the goal");
    assert_eq!(states, NEAR_A_STATES, "states of phase A within {} moves of the goal, up to symmetry", NEAR_A);
    // One move further: every neighbour of the last level. The ones that
    // are nearer have their bits already.
    level.par_iter().for_each(|&k| neighbours(k).for_each(&mark));
    let set: u64 = shell.par_iter().map(|c| c.load(Relaxed).count_ones() as u64).sum();
    eprintln!("  5x5x5 phase A near table: {} states within {} moves, {:.1}% of the bits for {} moves set", states, NEAR_A, set as f64 * 100.0 / (EIGHT.words * 64) as f64, NEAR_A + 1);
    table.reserve(NEAR_BYTES - table.len());
    for c in seven {
        table.extend_from_slice(&c.to_le_bytes());
    }
    for c in shell {
        table.extend_from_slice(&c.into_inner().to_le_bytes());
    }
    table
}

/// Positions visited by phase A since the program started.
pub static POSITIONS: AtomicU64 = AtomicU64::new(0);

struct Ctx<'a> {
    out: &'a mut Vec<Vec<u8>>,
    limit: usize,
    nodes: u64,
    /// Of these, the positions below the depth at which a level is sampled:
    /// only they grow and shrink with the part that is searched.
    deep: u64,
    stop: &'a AtomicBool,
    deadline: Option<Instant>,
    /// With this, a phase-A solution is kept only if phase B after it is short enough.
    score: Option<Score<'a>>,
    /// Of the ways to make the first `SAMPLE_AT` moves, the part that is
    /// followed, as a range of 65536ths, and what tells one level's choice
    /// from another's.
    part: (u32, u32),
    salt: u64,
    /// Its number among the jobs of a level with a cap on its positions
    /// (a level that turns out much larger than it was taken for ends
    /// there), and what says when to stop for it (`search::in_order_until`).
    job: usize,
    until: Option<&'a crate::search::Until>,
}

/// A level of phase A that is too large to search whole is searched in
/// part: after this many moves a branch is followed or dropped, by a hash
/// of those moves, so that what is searched is spread over the whole level.
const SAMPLE_AT: usize = 3;
/// How much larger than the one before a level of phase A may be. The
/// first part of a level is sized as if it were this much larger; what
/// that part took tells how large the level is, and the second part is
/// sized by that.
const GROWTH: f64 = 400.0;

/// What it takes to know the length of phase B at the end of a phase-A
/// solution without making its moves on the whole cube: where the U/D
/// centres of both orbits are before it, and the parity of the wings.
struct Score<'a> {
    ud_x: u32,
    ud_t: u32,
    odd: bool,
    /// The shortest staging found so far, by any job.
    best: &'a AtomicUsize,
    /// Phase-A solutions seen, kept or not.
    seen: &'a AtomicUsize,
}

/// Stagings this much longer than the shortest one found are not kept:
/// the edge phases that follow cannot make up for more.
const SLACK: usize = 3;

/// A way to stage the centres.
pub struct Staged {
    /// Moves in the original frame.
    pub moves: Vec<u8>,
    pub len_a: usize,
}

fn rl_mask(colours: &[u8; 24]) -> u32 {
    (0..24).fold(0, |m, i| m | ((colours[i] % 3 == 1) as u32) << i)
}

fn ud_mask(colours: &[u8; 24]) -> u32 {
    (0..16).fold(0, |m, i| m | ((colours[i] % 3 == 0) as u32) << i)
}

/// The same over all 24 positions, for a cube whose R/L centres are not yet on their faces.
fn ud_mask_all(colours: &[u8; 24]) -> u32 {
    (0..24).fold(0, |m, i| m | ((colours[i] % 3 == 0) as u32) << i)
}

/// Wide quarter turns move one inner slice a quarter turn: an odd wing permutation.
fn flips_parity(m: u8) -> bool {
    m >= 18 && m % 3 != 1
}

impl Stage5 {
    pub fn load() -> Stage5 {
        let t5 = tables5();
        let bx = BitPerm::from_src(&cube_tables().ct_src);
        let bt = BitPerm::from_src(&t5.t_src);
        let ranks = Ranks::new();
        let all: Vec<u8> = (0..36).collect();
        let dir = table_dir();
        let rank8 = CombRank::new(8);
        let by_rank = |file: &str, bp: &BitPerm| -> Vec<u8> {
            let by_mask = load_or_gen_quiet(&dir.join(file), 1 << 24, &|| gen_stage(bp, GOAL_RL, &all));
            rank8.unrank.iter().map(|&mask| by_mask[mask as usize]).collect()
        };
        let ax = by_rank("stage555-x.bin", &bx);
        let at = by_rank("stage555-t.bin", &bt);
        // Phase-B moves keep the R/L centres on their faces, so the other 16
        // positions of each orbit are permuted among themselves.
        let table = |bp: &BitPerm| -> Vec<[u16; 22]> {
            (0..N_UD)
                .map(|r| {
                    let mut row = [0u16; 22];
                    for (k, &m) in B_MOVES.iter().enumerate() {
                        let y = bp.apply(m, ranks.unrank16[r] as u32);
                        assert!(y < 1 << 16, "phase-B moves keep the R/L centres in place");
                        row[k] = ranks.rank16[y as usize];
                    }
                    row
                })
                .collect()
        };
        let x_mv = table(&bx);
        let t_mv = table(&bt);
        let b = load_or_gen(&dir.join("phase2-555.bin"), N_B, || gen_b(&x_mv, &t_mv, &ranks));
        let g = &t5.geometry;
        let frames = [vec![], vec![0, 1], vec![0, 1, 0, 1]]
            .into_iter()
            .map(|turns| {
                let map = g.frame_moves(&turns);
                (turns, map)
            })
            .collect();
        let syms = a_symmetries();
        assert_eq!(syms.len(), 16, "symmetries of phase A");
        let near = load_or_gen(&dir.join("stage555-bloom8.bin"), NEAR_BYTES, || gen_near(&bx, &bt, &syms));
        let x_images = rank8.unrank.par_iter().map(|&x| {
            let (mut least, mut matches) = (u32::MAX, 0u16);
            for (i, (sx, _)) in syms.iter().enumerate() {
                let image = sx.apply(x);
                if image < least {
                    least = image;
                    matches = 0;
                }
                if image == least {
                    matches |= 1 << i;
                }
            }
            (least, matches)
        }).collect();
        let x_moves = MaskMoves::new(&bx);
        let t_moves = MaskMoves::new(&bt);
        let follow = std::array::from_fn(|last| {
            (0..36u8).filter(|&m| !skip_move(last as u8, m)).fold(0, |mask, m| mask | (1 << m))
        });
        Stage5 { bx, bt, x_moves, t_moves, follow, ranks, ax, at, rank8, b, x_mv, t_mv, frames, near, syms, x_images }
    }

    fn b_index(&self, c: &Cube5) -> usize {
        let x = self.ranks.rank16[ud_mask(&c.c4.ct) as usize] as usize;
        let t = self.ranks.rank16[ud_mask(&c.t) as usize] as usize;
        (x * N_UD + t) * 2 + c.c4.wing_parity() as usize
    }

    #[inline]
    fn b_next(&self, idx: usize, k: usize) -> usize {
        let (x, t, p) = (idx / 2 / N_UD, idx / 2 % N_UD, idx % 2);
        (self.x_mv[x][k] as usize * N_UD + self.t_mv[t][k] as usize) * 2 + (p ^ flips_parity(B_MOVES[k]) as usize)
    }

    /// Keep the original descent first, then other shortest paths that
    /// leave different full cubes for the edge search. The table already
    /// fixes the length, so only moves decreasing its distance are needed.
    fn b_choices(&self, cube: &Cube5, limit: usize) -> Vec<(Cube5, Vec<u8>)> {
        let idx = self.b_index(cube);
        let first = self.b_descent(idx);
        let mut end = *cube;
        end.apply_seq(&first);
        let mut pool = vec![(end, first)];
        if limit > 1 {
            self.more_b(cube, idx, &mut Vec::with_capacity(self.b[idx] as usize), limit, &mut pool);
        }
        pool
    }

    fn more_b(&self, cube: &Cube5, idx: usize, path: &mut Vec<u8>, limit: usize, pool: &mut Vec<(Cube5, Vec<u8>)>) {
        if self.b[idx] == 0 {
            let mut end = *cube;
            end.apply_seq(path);
            if pool.iter().all(|(other, _)| *other != end) {
                pool.push((end, path.clone()));
            }
            return;
        }
        for (k, &m) in B_MOVES.iter().enumerate() {
            if path.last().is_some_and(|&last| skip_move(last, m)) {
                continue;
            }
            let next = self.b_next(idx, k);
            if self.b[next] + 1 == self.b[idx] {
                path.push(m);
                self.more_b(cube, next, path, limit, pool);
                path.pop();
                if pool.len() >= limit {
                    break;
                }
            }
        }
    }

    /// The shortest ways found to stage the centres of a cube given as 150
    /// facelets: phase A is enumerated up to `extra` moves past its optimum
    /// (at most `limit` solutions kept per frame, first move and length),
    /// each completed optimally by phase B. Returns the best `keep`,
    /// shortest first.
    ///
    /// The length of phase B is read from its table at the end of every
    /// phase-A solution, from the positions of the U/D centres alone; only
    /// the solutions that give a short staging are worked out on the cube.
    ///
    /// The optimal length of phase A and the next are searched whole. The
    /// lengths after them hold about thirty times as many solutions each;
    /// with a `budget` (positions per length, 0 for no limit) each is
    /// searched only in the part that fits it, spread evenly over the level.
    ///
    /// Past `deadline` the search stops as soon as it has a result: the optimal
    /// phase-A length is always completed, the extra lengths may be cut short.
    pub fn stage(
        &self,
        facelets: &[u8],
        extra: usize,
        limit: usize,
        keep: usize,
        budget: u64,
        deadline: Option<Instant>,
    ) -> Result<Vec<Staged>, String> {
        self.stage_with_choices(facelets, extra, limit, (keep, 1), budget, deadline)
    }

    /// Keep a fixed total number of stagings but allow more than one
    /// shortest continuation per phase-A result.
    pub(crate) fn stage_with_choices(
        &self,
        facelets: &[u8],
        extra: usize,
        limit: usize,
        (keep, choices): (usize, usize),
        budget: u64,
        deadline: Option<Instant>,
    ) -> Result<Vec<Staged>, String> {
        let g = &tables5().geometry;
        let mut roots = Vec::new();
        for (turns, map) in &self.frames {
            let cube = Cube5::from_facelets(&g.reframe(facelets, turns))?;
            roots.push((cube, map));
        }
        let h = |c: &Cube5| self.a_bound(rl_mask(&c.c4.ct), rl_mask(&c.t)) as usize;
        let first = roots.iter().map(|(c, _)| h(c)).min().unwrap();
        // (length of the staging, frame, phase A)
        let mut all: Vec<(usize, usize, Vec<u8>)> = Vec::new();
        let mut optimum = None;
        let stop = AtomicBool::new(false);
        let best = AtomicUsize::new(usize::MAX);
        let mut level_size = 1.0f64;
        let trace = std::env::var_os("CUBE5_TRACE").is_some();
        let t_all = Instant::now();
        for depth in first..=first + 12 {
            if optimum.is_some_and(|o| depth > o + extra) || stop.load(Relaxed) {
                break;
            }
            let t_depth = Instant::now();
            // A cube whose centres are staged as it comes (as the larger
            // cubes hand them over) has nothing to gain past one more move.
            if best.load(Relaxed) == 0 && optimum.is_some_and(|o| depth > o + 1) {
                break;
            }
            // Only the lengths past the optimum may be cut short.
            let cut = if optimum.is_some() { deadline } else { None };
            let seen = AtomicUsize::new(0);
            // One job per frame and first move, in a mixed order: a level
            // that is cut short at its cap has been searched all over.
            let jobs: Vec<(usize, u8)> =
                (0..roots.len()).flat_map(|f| (0..36u8).map(move |m| (f, m))).collect();
            let jobs: Vec<(usize, u8)> = crate::search::mixed_order(jobs.len()).into_iter().map(|j| jobs[j]).collect();
            let whole = optimum.is_none_or(|o| depth <= o + 1) || budget == 0;
            // A level that turns out much larger than it was taken for ends
            // at this many positions: counted in the order of the jobs, so
            // that it ends at the same place every run.
            let cap = if whole { u64::MAX } else { budget * 2 };
            let spent = std::cell::Cell::new(0u64);
            let capped = std::cell::Cell::new(false);
            // Searches one part of the level; returns what it kept and the
            // positions it visited below the depth at which the level is sampled.
            let search = |part: (u32, u32)| -> (Vec<(usize, usize, Vec<u8>)>, u64) {
                let deep: Vec<AtomicU64> = jobs.iter().map(|_| AtomicU64::new(0)).collect();
                let room = cap - spent.get().min(cap);
                let (found, weight, counted) = crate::search::in_order_until(
                    jobs.len(),
                    |weight, _| weight >= room,
                    |job, until| {
                        let (f, m) = jobs[job];
                        let cube = &roots[f].0;
                        let mut out = Vec::new();
                        let score = || Score {
                            ud_x: ud_mask_all(&cube.c4.ct),
                            ud_t: ud_mask_all(&cube.t),
                            odd: cube.c4.wing_parity() != 0,
                            best: &best,
                            seen: &seen,
                        };
                        let mut ctx = Ctx {
                            out: &mut out,
                            limit,
                            nodes: 0,
                            deep: 0,
                            stop: &stop,
                            deadline: cut,
                            score: Some(score()),
                            part,
                            salt: (depth * 3 + f) as u64,
                            job,
                            until: Some(until),
                        };
                        if depth == 0 {
                            if m == 0 && h(cube) == 0 {
                                self.leaf(&[], &mut ctx);
                            }
                        } else {
                            let (x, t) = (self.bx.apply(m, rl_mask(&cube.c4.ct)), self.bt.apply(m, rl_mask(&cube.t)));
                            if self.a_bound(x, t) as usize <= depth - 1 {
                                let mut path = [0u8; 32];
                                path[0] = m;
                                self.dfs_a(x, t, depth - 1, m, 1, &mut path, &mut ctx);
                            }
                        }
                        POSITIONS.fetch_add(ctx.nodes, Relaxed);
                        deep[job].store(ctx.deep, Relaxed);
                        let nodes = ctx.nodes;
                        let score = score();
                        (out.into_iter().map(|a| (a.len() + self.b_after(&score, &a), f, a)).collect::<Vec<_>>(), nodes)
                    },
                );
                spent.set(spent.get() + weight);
                capped.set(capped.get() || counted < jobs.len());
                (found, deep[..counted].iter().map(|d| d.load(Relaxed)).sum())
            };
            if whole {
                let (found, visited) = search((0, 65536));
                level_size = visited.max(1) as f64;
                all.extend(found);
            } else {
                // A first part small enough for the largest level there could be, then the rest of the budget.
                let first = ((budget as f64 / 8.0 / (level_size * GROWTH) * 65536.0) as u32).clamp(1, 65536);
                let (found, visited) = search((0, first));
                all.extend(found);
                let per_part = visited.max(1) as f64 / first as f64;
                let upto = ((budget as f64 / per_part) as u32).clamp(first, 65536);
                let mut total = visited;
                if upto > first && !stop.load(Relaxed) && !capped.get() {
                    let (found, visited) = search((first, upto));
                    all.extend(found);
                    total += visited;
                }
                level_size = (total.max(1) as f64 / (upto as f64 / 65536.0)).max(1.0);
            }
            if trace {
                eprintln!("    A depth {:2}: {:6.0} ms, {} kept so far, level size {:.0}, whole {}", depth, t_depth.elapsed().as_secs_f64() * 1e3, all.len(), level_size, whole);
            }
            if capped.get() {
                stop.store(true, Relaxed);
            }
            if seen.load(Relaxed) > 0 && optimum.is_none() {
                optimum = Some(depth);
            }
        }
        // A staging was kept if it was within `SLACK` of the shortest known
        // when it was found, which depends on what the other threads had
        // found by then; within `SLACK` of the shortest of all does not.
        let shortest = all.iter().map(|s| s.0).min().unwrap_or(0);
        if trace {
            eprintln!("    A searched in {:.0} ms, {} kept, shortest {}", t_all.elapsed().as_secs_f64() * 1e3, all.len(), shortest);
        }
        all.retain(|s| s.0 <= shortest + SLACK);
        // Among stagings of one length, no frame or first move comes first.
        let mix = |a: &[u8]| a.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &m| (h ^ m as u64).wrapping_mul(0x100_0000_01B3));
        all.sort_by_cached_key(|s| (s.0, mix(&s.2), s.1));
        all.truncate(keep);
        // A tie goes to the first continuation of each prefix before any
        // second ones. If the pool is full, alternatives at its longest
        // length cannot enter it. Avoid generating them in the first place.
        let cutoff = if all.len() == keep { all.last().map(|s| s.0) } else { None };
        let mut staged: Vec<_> = all
            .into_par_iter()
            .flat_map_iter(|(len, f, a)| {
                let (cube, map) = &roots[f];
                let mut c = *cube;
                c.apply_seq(&a);
                let count = if Some(len) == cutoff { 1 } else { choices };
                self.b_choices(&c, count).into_iter().enumerate().map(move |(order, (_, b))| {
                    let moves: Vec<u8> = a.iter().chain(&b).map(|&m| map[m as usize] as u8).collect();
                    assert_eq!(moves.len(), len, "phase B is as long as its table said");
                    (order, Staged { moves, len_a: a.len() })
                })
            })
            .collect();
        if choices > 1 {
            staged.sort_by_key(|(order, s)| (s.moves.len(), *order));
            staged.truncate(keep);
        }
        Ok(staged.into_iter().map(|(_, s)| s).collect())
    }

    /// The length of phase B after a phase-A solution.
    fn b_after(&self, score: &Score, a: &[u8]) -> usize {
        let (mut x, mut t, mut odd) = (score.ud_x, score.ud_t, score.odd);
        for &m in a {
            x = self.bx.apply(m, x);
            t = self.bt.apply(m, t);
            odd ^= flips_parity(m);
        }
        debug_assert!(x < 1 << 16 && t < 1 << 16, "phase A leaves the U/D centres off the R and L faces");
        self.b_dist(self.ranks.rank16[x as usize] as usize, self.ranks.rank16[t as usize] as usize, odd) as usize
    }

    /// A phase-A solution has been found; true if the search should end.
    fn leaf(&self, a: &[u8], ctx: &mut Ctx) -> bool {
        if let Some(score) = &ctx.score {
            score.seen.fetch_add(1, Relaxed);
            let total = a.len() + self.b_after(score, a);
            let best = score.best.fetch_min(total, Relaxed).min(total);
            if total > best + SLACK {
                return false;
            }
        }
        ctx.out.push(a.to_vec());
        ctx.out.len() >= ctx.limit
    }

    /// Phase A on the positions of the R/L centres alone (x orbit, t orbit),
    /// in this frame only: every solution of the shortest length and of the
    /// next `extra` lengths, at most `limit` per first move and length.
    /// For cubes whose centres move like these, such as the outer x centres
    /// and the oblique pairs of a 6x6x6.
    pub fn phase_a(&self, x: u32, t: u32, extra: usize, limit: usize, deadline: Option<Instant>) -> Vec<Vec<u8>> {
        let h = self.a_bound(x, t) as usize;
        let stop = AtomicBool::new(false);
        let mut all = Vec::new();
        let mut optimum = None;
        for depth in h..=h + 12 {
            if optimum.is_some_and(|o| depth > o + extra) || stop.load(Relaxed) {
                break;
            }
            if depth == 0 {
                all.push(Vec::new());
                optimum = Some(0);
                continue;
            }
            let cut = if optimum.is_some() { deadline } else { None };
            let found: Vec<Vec<u8>> = (0..36u8)
                .into_par_iter()
                .flat_map_iter(|m| {
                    let mut out = Vec::new();
                    let (a, b) = (self.bx.apply(m, x), self.bt.apply(m, t));
                    if self.a_bound(a, b) as usize <= depth - 1 {
                        let mut path = [0u8; 32];
                        path[0] = m;
                        let mut ctx =
                            Ctx { out: &mut out, limit, nodes: 0, deep: 0, stop: &stop, deadline: cut, score: None, part: (0, 65536), salt: 0, job: 0, until: None };
                        self.dfs_a(a, b, depth - 1, m, 1, &mut path, &mut ctx);
                        POSITIONS.fetch_add(ctx.nodes, Relaxed);
                    }
                    out
                })
                .collect();
            if !found.is_empty() && optimum.is_none() {
                optimum = Some(depth);
            }
            all.extend(found);
        }
        all
    }

    /// A lower bound on phase A from the positions of the R/L centres of the two orbits.
    #[inline(always)]
    pub fn a_bound(&self, x: u32, t: u32) -> u8 {
        self.ax[self.rank8.rank(x)].max(self.at[self.rank8.rank(t)])
    }

    /// X occupies the high bits of the joint key. Only its minimising
    /// symmetries can win, including every tied symmetry of a symmetric X.
    #[inline(always)]
    fn near_key(&self, x_rank: usize, t: u32) -> u64 {
        let (x, mut matches) = self.x_images[x_rank];
        let mut best = u32::MAX;
        while matches != 0 {
            let i = matches.trailing_zeros() as usize;
            matches &= matches - 1;
            best = best.min(self.syms[i].1.apply(t));
        }
        ((x as u64) << 24) | best as u64
    }

    /// A lower bound on phase A that is exact for most states within
    /// `NEAR_A` moves of the end (the table of `gen_near`), and the bound of
    /// the two orbits taken singly further out.
    #[inline(always)]
    pub fn a_close(&self, x: u32, t: u32) -> u8 {
        let xr = self.rank8.rank(x);
        let k = bucket(self.near_key(xr, t));
        ((self.near[k >> 1] >> ((k & 1) * 4)) & 15).max(self.ax[xr]).max(self.at[self.rank8.rank(t)])
    }

    /// Asks for the entry of the near table `a_close` will read (see
    /// `search::fetch`); the tables of the single orbits stay in the cache.
    #[inline(always)]
    pub fn a_fetch(&self, x: u32, t: u32) {
        crate::search::fetch(&self.near, bucket(self.near_key(self.rank8.rank(x), t)) >> 1);
    }

    /// Exact length of phase B from the ranks (`Ranks::rank16`) of the U/D
    /// patterns of the x and t orbits and the parity of the wing permutation.
    /// For searches on larger cubes that do the work of phase B among other things.
    #[inline(always)]
    pub fn b_dist(&self, x: usize, t: usize, odd: bool) -> u8 {
        self.b[(x * N_UD + t) * 2 + odd as usize]
    }

    /// Asks for the entry `b_dist` will read (see `search::fetch`).
    #[inline(always)]
    pub fn b_fetch(&self, x: usize, t: usize, odd: bool) {
        crate::search::fetch(&self.b, (x * N_UD + t) * 2 + odd as usize);
    }

    /// An optimal phase B from the positions of the U/D centres among the
    /// sixteen places on U, D, F and B (x orbit, t orbit) and the parity of
    /// the wing permutation.
    pub fn phase_b(&self, x_ud: u32, t_ud: u32, odd: bool) -> Vec<u8> {
        let idx = (self.ranks.rank16[x_ud as usize] as usize * N_UD + self.ranks.rank16[t_ud as usize] as usize) * 2
            + odd as usize;
        self.b_descent(idx)
    }

    fn b_descent(&self, mut idx: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.b[idx] as usize);
        while self.b[idx] > 0 {
            let next = B_MOVES.iter().enumerate().find_map(|(k, &m)| {
                let j = self.b_next(idx, k);
                (self.b[j] + 1 == self.b[idx]).then_some((m, j))
            });
            let (m, j) = next.expect("the phase-B table is consistent");
            out.push(m);
            idx = j;
        }
        out
    }

    /// All the children of a position are looked at together, one table
    /// at a time: the entries are far apart in memory, and read this way
    /// they are fetched side by side.
    fn dfs_a(&self, x: u32, t: u32, rem: usize, last: u8, depth: usize, path: &mut [u8; 32], ctx: &mut Ctx) -> bool {
        if rem == 0 {
            // The last move was checked to reach the goal.
            return self.leaf(&path[..depth], ctx);
        }
        if depth == SAMPLE_AT && ctx.part != (0, 65536) {
            let mix = path[..SAMPLE_AT]
                .iter()
                .fold(ctx.salt ^ 0xCBF2_9CE4_8422_2325, |h, &m| (h ^ m as u64).wrapping_mul(0x100_0000_01B3));
            let at = ((mix >> 24) & 0xFFFF) as u32;
            if at < ctx.part.0 || at >= ctx.part.1 {
                return false;
            }
        }
        ctx.nodes += 1;
        ctx.deep += (depth >= SAMPLE_AT) as u64;
        if ctx.nodes % 4096 == 0 {
            if ctx.deadline.is_some_and(|d| Instant::now() > d) {
                ctx.stop.store(true, Relaxed);
            }
            if ctx.stop.load(Relaxed) || ctx.until.is_some_and(|until| until.over(ctx.job)) {
                return true;
            }
        }
        if rem == 1 {
            for m in 0..36u8 {
                // A sequence that ends with a phase-B move is a shorter one plus that move.
                if skip_move(last, m) || B_MOVES.contains(&m) {
                    continue;
                }
                if self.bx.apply(m, x) == GOAL_RL && self.bt.apply(m, t) == GOAL_RL {
                    path[depth] = m;
                    if self.leaf(&path[..depth + 1], ctx) {
                        return true;
                    }
                }
            }
            return false;
        }
        let max = (rem - 1) as u8;
        let xs = self.x_moves.apply(x);
        let ts = self.t_moves.apply(t);
        let mut mv = [0u8; 36];
        let mut live = 0;
        let mut moves = self.follow[last as usize];
        while moves != 0 {
            mv[live] = moves.trailing_zeros() as u8;
            live += 1;
            moves &= moves - 1;
        }
        // A node has rem - 1 moves left after the turn. Compute all keys
        // before any probes so the processor can overlap the memory reads.
        // Farther out all single-orbit bounds are at most eight.
        if rem <= NEAR_A + 2 {
            let count = live;
            live = 0;
            let mut hashes = [0u64; 36];
            for i in 0..count {
                let m = mv[i] as usize;
                let key = self.near_key(self.rank8.rank(xs[m]), ts[m]);
                hashes[i] = if rem > NEAR_A { Filter::hash(key) } else { bucket(key) as u64 };
            }
            let mut ok = [false; 36];
            if rem > NEAR_A {
                let filter = if rem == NEAR_A + 1 { SEVEN } else { EIGHT };
                for i in 0..count {
                    ok[i] = filter.contains(&self.near, hashes[i]);
                }
            } else {
                for i in 0..count {
                    let k = hashes[i] as usize;
                    ok[i] = (self.near[k >> 1] >> ((k & 1) * 4)) & 15 <= max;
                }
            }
            for i in 0..count {
                if ok[i] {
                    let m = mv[i] as usize;
                    if self.a_bound(xs[m], ts[m]) <= max {
                        mv[live] = mv[i];
                        live += 1;
                    }
                }
            }
        }
        for &turn in &mv[..live] {
            path[depth] = turn;
            let m = turn as usize;
            if self.dfs_a(xs[m], ts[m], rem - 1, turn, depth + 1, path, ctx) {
                return true;
            }
        }
        false
    }

    /// True if every centre is on a face of its own axis and the wing permutation is even.
    pub fn is_staged(c: &Cube5) -> bool {
        let on_axis = |col: &[u8; 24]| rl_mask(col) == GOAL_RL && ud_mask(col) == GOAL_UD;
        on_axis(&c.c4.ct) && on_axis(&c.t) && c.c4.wing_parity() == 0
    }
}

fn gen_b(x_mv: &[[u16; 22]], t_mv: &[[u16; 22]], ranks: &Ranks) -> Vec<u8> {
    let dist: Vec<AtomicU8> = (0..N_B).into_par_iter().map(|_| AtomicU8::new(UNREACHED)).collect();
    let goal = ranks.rank16[GOAL_UD as usize] as usize;
    dist[(goal * N_UD + goal) * 2].store(0, Relaxed);
    let mut depth = 0u8;
    let mut done = 1u64;
    loop {
        let new: u64 = (0..N_UD)
            .into_par_iter()
            .map(|x| {
                let mut n = 0u64;
                for t in 0..N_UD {
                    for p in 0..2 {
                        if dist[(x * N_UD + t) * 2 + p].load(Relaxed) != depth {
                            continue;
                        }
                        for (k, &m) in B_MOVES.iter().enumerate() {
                            let j = (x_mv[x][k] as usize * N_UD + t_mv[t][k] as usize) * 2
                                + (p ^ flips_parity(m) as usize);
                            if dist[j].load(Relaxed) == UNREACHED
                                && dist[j].compare_exchange(UNREACHED, depth + 1, Relaxed, Relaxed).is_ok()
                            {
                                n += 1;
                            }
                        }
                    }
                }
                n
            })
            .sum();
        if new == 0 {
            break;
        }
        depth += 1;
        done += new;
        eprintln!("  5x5x5 phase B table: depth {:2}  {:>10} new  {:>10} total", depth, new, done);
    }
    assert_eq!(done as usize, N_B, "every phase-B state must be reachable");
    let mut v = std::mem::ManuallyDrop::new(dist);
    // AtomicU8 has the same layout as u8.
    unsafe { Vec::from_raw_parts(v.as_mut_ptr() as *mut u8, v.len(), v.capacity()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_phase_a_children_match_the_single_move_tables() {
        let stage = Stage5::load();
        for last in 0..36u8 {
            let allowed = (0..36u8).filter(|&m| !skip_move(last, m)).collect::<Vec<_>>();
            let mut mask = stage.follow[last as usize];
            for m in allowed {
                assert_eq!(mask.trailing_zeros(), m as u32);
                mask &= mask - 1;
            }
            assert_eq!(mask, 0);
        }
        // Every possible byte of each of the three transposed rows.
        for x in 0..256 {
            let mask = x | ((255 - x) << 8) | ((x ^ 0x55) << 16);
            assert_eq!(stage.x_moves.apply(mask), std::array::from_fn(|m| stage.bx.apply(m as u8, mask)));
            assert_eq!(stage.t_moves.apply(mask), std::array::from_fn(|m| stage.bt.apply(m as u8, mask)));
        }
    }

    #[test]
    fn equally_short_b_paths_offer_distinct_staged_cubes() {
        let stage = Stage5::load();
        let mut cube = Cube5::solved();
        let mut seed = 121u64;
        let mut multiple = false;
        for _ in 0..96 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            cube.apply(B_MOVES[(seed >> 32) as usize % B_MOVES.len()]);
            let choices = stage.b_choices(&cube, 8);
            let d = stage.b[stage.b_index(&cube)] as usize;
            assert!((1..=8).contains(&choices.len()));
            assert_eq!(stage.b_choices(&cube, 1), choices[..1]);
            assert_eq!(stage.b_choices(&cube, 2), choices[..choices.len().min(2)]);
            for (i, (end, path)) in choices.iter().enumerate() {
                let mut after = cube;
                after.apply_seq(path);
                assert_eq!(&after, end);
                assert_eq!(d, path.len());
                assert!(Stage5::is_staged(end));
                assert!(choices[..i].iter().all(|(other, _)| other != end));
            }
            multiple |= choices.len() > 1;
        }
        assert!(multiple);
    }

    #[test]
    fn filters_keep_every_prefix_of_short_walks_from_the_goal() {
        let stage = Stage5::load();
        let mut seed = 193u64;
        for _ in 0..4096 {
            let (mut x, mut t) = (GOAL_RL, GOAL_RL);
            for depth in 0..=8 {
                let key = stage.near_key(stage.rank8.rank(x), t);
                let hash = Filter::hash(key);
                assert!(EIGHT.contains(&stage.near, hash));
                if depth <= 7 {
                    assert!(SEVEN.contains(&stage.near, hash));
                    assert!(stage.a_close(x, t) <= depth);
                }
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let m = ((seed >> 32) % 36) as u8;
                x = stage.bx.apply(m, x);
                t = stage.bt.apply(m, t);
            }
        }
    }

    #[test]
    fn cached_joint_key_handles_symmetric_and_asymmetric_centres() {
        let stage = Stage5::load();
        let ranks = &stage.rank8;
        for x in [0x0000ff, 0x00ff00, 0xff0000].into_iter()
            .chain(ranks.unrank.iter().copied().step_by(589))
        {
            for t in [0xff0000, 0x0f0f00, ranks.unrank[(ranks.rank(x) + 917) % ranks.unrank.len()]] {
                assert_eq!(stage.near_key(ranks.rank(x), t), canonical(&stage.syms, x, t));
            }
        }
    }
}
