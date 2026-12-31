//! Joint inner reduction by a forward beam paired with exact reverse suffixes.
use super::{chosen, skip54, Node2, Node3, Params6, Reduce3, Solution6, Solver6, OBL_A, OBL_B};
use crate::cube::inv_move;
use crate::search::{beam_roots, Problem};
use crate::stage6::Wide;
use rayon::prelude::*;
use std::sync::OnceLock;

// Select one wing of every pair. A Gray-code step changes one of the
// first eleven choices and toggles the last one to keep even parity.
fn even_wings(ep: &[u8; 24]) -> impl Iterator<Item = u32> {
    let mut flips = [0; 12];
    for (pos, &wing) in ep.iter().enumerate() {
        flips[wing as usize % 12] |= 1u32 << pos;
    }
    let mut wings = chosen(ep, 0);
    (0u32..2048).map(move |i| {
        if i != 0 {
            wings ^= flips[i.trailing_zeros() as usize] ^ flips[11];
        }
        wings
    })
}

const DEPTH: usize = 5;
const BITS: usize = 17;
struct Entry {
    key: u64,
    next: u32,
    path: u32,
    map: [u16; 3],
}
struct Suffixes {
    heads: Vec<u32>,
    entries: Vec<Entry>,
    maps: Vec<[u8; 256]>,
}
// Complementing two axis bytes changes the solved orientation only. The
// pairing rank is injective here because the split enforces even parity.
fn key(n: &Node3) -> u64 {
    let c = n.centres;
    let norm = c ^ (0xff00ff * (c & 1)) ^ (0xffff00 * ((c >> 8) & 1));
    (u64::from(n.rank) << 25) | (u64::from(n.parity) << 24) | u64::from(norm)
}
fn bucket(k: u64) -> usize {
    ((k ^ (k >> 21)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - BITS)) as usize
}
impl Suffixes {
    fn build(p: &Reduce3) -> Self {
        let goal = Node3 {
            sigma: std::array::from_fn(|i| i as u8),
            rank: 0,
            centres: 0x0f0f0f,
            parity: 0,
            a: 0,
            b: 0,
        };
        let mut pending = Vec::with_capacity(400000);
        let id = std::array::from_fn(|i| i as u8);
        Self::visit(p, &mut pending, goal, id, 255, 0, DEPTH);
        // Each oblique permutation describes which position of B must match
        // each position of A. Keep the shortest witness for each requirement.
        // The path encoding uses nonzero five-bit digits, shortest first.
        pending.sort_unstable();
        pending.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        let mut t = Self {
            heads: vec![0; 1 << BITS],
            entries: Vec::with_capacity(pending.len()),
            maps: Vec::new(),
        };
        let mut by_map = std::collections::HashMap::new();
        for (k, perm, path) in pending {
            // These moves preserve each 8-site colour axis. Precompute the
            // image of any single byte once per distinct axis permutation.
            let map = std::array::from_fn(|axis| {
                debug_assert!((0..8).all(|i| perm[8 * axis + i] as usize / 8 == axis));
                let part: [u8; 8] = std::array::from_fn(|i| perm[axis * 8 + i] % 8);
                *by_map.entry(part).or_insert_with(|| {
                    let idx = t.maps.len() as u16;
                    t.maps.push(std::array::from_fn(|n| {
                        (0..8).fold(0u8, |a, j| a | (((n >> j) & 1) as u8) << part[j])
                    }));
                    idx
                })
            });
            let i = bucket(k);
            t.entries.push(Entry {
                key: k,
                next: t.heads[i],
                path,
                map,
            });
            t.heads[i] = t.entries.len() as u32;
        }
        t
    }
    fn visit(
        p: &Reduce3,
        pending: &mut Vec<(u64, [u8; 24], u32)>,
        n: Node3,
        perm: [u8; 24],
        last: u8,
        path: u32,
        rem: usize,
    ) {
        pending.push((key(&n), perm, path));
        if rem == 0 {
            return;
        }
        for (j, &m) in p.moves().iter().enumerate() {
            if (last == 255 && m < 36) || (last != 255 && skip54(m, last)) {
                continue;
            }
            let undo = p.moves().iter().position(|&x| x == inv_move(m)).unwrap();
            let (a, b) = (
                &p.s6.orbits[OBL_A].src[m as usize],
                &p.s6.orbits[OBL_B].src[m as usize],
            );
            // Prepending m means an old requirement A[i] == B[perm[i]]
            // becomes A[srcA[m][i]] == B[srcB[m][perm[i]]].
            let mut next = [0; 24];
            for k in 0..24 {
                next[a[k] as usize] = b[perm[k] as usize];
            }
            Self::visit(
                p,
                pending,
                p.next(&n, undo),
                next,
                m,
                (path << 5) | (j as u32 + 1),
                rem - 1,
            );
        }
    }
}
struct Meet<'a> {
    base: Reduce3<'a>,
    suffixes: &'a Suffixes,
}
impl Meet<'_> {
    fn find(&self, n: &Node3, mut emit: impl FnMut(u32) -> bool) -> bool {
        let t = &self.base.solver.tabs;
        if t.sigma[n.rank as usize] as usize > DEPTH
            || t.ct3[t.ct3_index(n.centres, n.parity)] as usize > DEPTH
        {
            return false;
        }
        let k = key(n);
        let mut i = self.suffixes.heads[bucket(k)];
        let maps = &self.suffixes.maps;
        while i != 0 {
            let e = &self.suffixes.entries[i as usize - 1];
            i = e.next;
            if e.key != k {
                continue;
            }
            let matches = (0..3).all(|axis| {
                let a = (n.a >> (axis * 8)) as u8;
                let b = (n.b >> (axis * 8)) as u8;
                maps[e.map[axis] as usize][a as usize] == b
            });
            if matches && emit(e.path) {
                return true;
            }
        }
        false
    }
}
impl Problem for Meet<'_> {
    type Node = Node3;
    fn moves(&self) -> &[u8] {
        self.base.moves()
    }
    fn next(&self, n: &Node3, k: usize) -> Node3 {
        self.base.next(n, k)
    }
    fn bound(&self, n: &Node3) -> usize {
        self.base.bound(n).saturating_sub(DEPTH)
    }
    fn solved(&self, n: &Node3) -> bool {
        self.find(n, |_| true)
    }
    fn done(&self, n: &Node3) -> bool {
        self.solved(n)
    }
    fn prefetch(&self, n: &Node3) {
        self.base.prefetch(n);
    }
    fn patience(&self) -> usize {
        3
    }
}

// Limit the split search by the best total across all stagings. Avoid
// finishing a difficult split when easier frame choices are still available.
struct SplitSearch<'a> {
    s: &'a Solver6,
}
impl SplitSearch<'_> {
    fn dfs(&self, n: Node2, rem: usize, path: &mut Vec<u8>, f: &[u8], out: &mut Vec<Vec<u8>>) {
        if rem == 0 {
            if self.s.suits(f, path) {
                out.push(path.clone());
            }
            return;
        }
        let inner = &self.s.inner;
        for (j, &m) in inner.moves2.iter().enumerate() {
            if path.last().is_some_and(|&last| skip54(last, m)) {
                continue;
            }
            let next = Node2 {
                wings: inner.wings.apply(inner.inner2[j], n.wings),
                a: self.s.s6.perms[OBL_A].apply(m, n.a),
                b: self.s.s6.perms[OBL_B].apply(m, n.b),
            };
            if inner.bound2(&next, false) >= rem {
                continue;
            }
            path.push(m);
            self.dfs(next, rem - 1, path, f, out);
            path.pop();
            if out.len() >= 24 {
                return;
            }
        }
    }
}
impl Solver6 {
    fn short_splits(&self, f: &[u8], max_len: usize, spare: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
        let mask = |o: usize| {
            self.s6.orbits[o]
                .colours(f)
                .iter()
                .enumerate()
                .fold(0u32, |a, (i, &c)| a | (((c < 3) as u32) << i))
        };
        let (a, b) = (mask(OBL_A), mask(OBL_B));
        let ep = self.inner_cube(f).ep;
        let mut roots = Vec::new();
        for wings in even_wings(&ep) {
            let h = self.inner.bound2(&Node2 { wings, a, b }, false);
            if h <= max_len {
                roots.push((h, wings));
            }
        }
        roots.sort_unstable();
        roots.truncate(12);
        let mut out = Vec::new();
        let Some(&(first, _)) = roots.first() else {
            return out;
        };
        let mut paths = Vec::new();
        for depth in first..=max_len.min(first + spare) {
            for &(h, wings) in &roots {
                if h > depth {
                    break;
                }
                SplitSearch { s: self }.dfs(
                    Node2 { wings, a, b },
                    depth,
                    &mut Vec::with_capacity(depth),
                    f,
                    &mut paths,
                );
                if paths.len() >= 24 {
                    break;
                }
            }
            if !paths.is_empty() {
                break;
            }
        }
        for path in paths {
            let end = self.apply(f, &path);
            out.push((path, end));
        }
        out
    }
    /// Alternative native 6x6 search. A failed narrow search falls back to
    /// Normal with the same outer 5x5 options. The ordinary solver is unchanged.
    pub fn solve_rapid(&self, facelets: &[u8], p: &Params6) -> Result<Solution6, String> {
        if facelets.len() != 216
            || facelets.iter().any(|&c| c >= 6)
            || [
                p.width, p.first, p.tries, p.splits, p.beam, p.joint, p.finals,
            ]
            .contains(&0)
        {
            return Err("expected 216 facelets and positive rapid search widths".to_string());
        }
        crate::api::check::validate(6, facelets).map_err(|e| e.message)?;
        if self.s6.g.is_solved(facelets) {
            return Ok(Solution6 {
                moves: Vec::new(),
                lens: [0; 4],
                outer_lens: [0; 6],
            });
        }
        let mut finals = self.rapid_reductions(facelets, p);
        // With a narrower, independent beam the centre and wing searches
        // discard different branches. Share the next 5x5 search across both.
        let small = Params6 {
            first: 80000,
            width: 32,
            fan: 192,
            tries: 128,
            splits: 24,
            beam: 14000,
            joint: 30000,
            finals: 64,
            ..Params6::normal()
        };
        finals.extend(self.rapid_reductions(facelets, &small));
        finals.sort_by_key(|r| r.0.len());
        let mut seen = std::collections::HashSet::new();
        finals.retain(|r| seen.insert(r.3.clone()));
        finals.truncate(p.finals * 2);
        if finals.is_empty() {
            return self.solve(facelets, &Params6::normal());
        }
        // A short inner prefix also occurs on some nearly solved cubes.
        // Match physical turns in both directions before expanding a large
        // projected edge pool. Long random scrambles skip this lookup.
        if finals[0].0.len() <= 14 {
            if let Some(moves) = super::short::find(&self.s6.g, facelets) {
                if self.s6.g.is_solved(&self.apply(facelets, &moves)) {
                    return Ok(Solution6 {
                        lens: [0, 0, moves.len(), 0],
                        outer_lens: [0; 6],
                        moves,
                    });
                }
            }
        }
        let outers = finals
            .iter()
            .map(|(moves, _, _, f)| (f.clone(), moves.len()))
            .collect::<Vec<_>>();
        let Ok((which, sol)) = self.outer.solve_any(&outers, &p.outer) else {
            return self.solve(facelets, &Params6::normal());
        };
        let (mut moves, lens, hold, _) = finals.into_iter().nth(which).unwrap();
        moves.extend(sol.moves.iter().map(|&m| self.holds[hold].1[m as usize]));
        if !self.s6.g.is_solved(&self.apply(facelets, &moves)) {
            return Err("invalid replay".into());
        }
        Ok(Solution6 {
            moves,
            lens: [lens[0], lens[1], lens[2], sol.moves.len()],
            outer_lens: sol.lens,
        })
    }
    fn rapid_reductions(&self, facelets: &[u8], p: &Params6) -> Vec<Exit> {
        let t0 = std::time::Instant::now();
        let trace = std::env::var_os("CUBE6_TRACE").is_some();
        let lap = |tag: &str, n: usize, low: usize| {
            if trace {
                eprintln!("  {tag} {:.3}s n={n} low={low}", t0.elapsed().as_secs_f32());
            }
        };
        let wide = Wide {
            width: p.width,
            first: p.first,
            fan: p.fan,
            beam: p.beam,
        };
        let stage = self.s6.rapid_centres(&self.outer.stage, facelets, &wide);
        lap("stage", stage.len(), stage.first().map_or(0, |x| x.0.len()));
        if stage.is_empty() {
            return vec![];
        }
        let g = &self.s6.g;
        // Rotate each fully staged cube to choose which axis the split
        // constrains. Only the split and later turns require an inverse map.
        let mut angles: Vec<_> = stage
            .iter()
            .flat_map(|(st, f)| {
                self.holds
                    .iter()
                    .take(3)
                    .enumerate()
                    .map(move |(j, (turns, _))| {
                        let x = g.held(f, turns);
                        let b = even_wings(&self.inner_cube(&x).ep)
                            .map(|w| self.inner.split[self.inner.rk.rank(w)])
                            .min()
                            .unwrap() as usize;
                        (st.len() + b, j, st, x)
                    })
            })
            .collect();
        angles.sort_by_key(|r| (r.0, r.2.len()));
        angles.truncate(p.tries);
        let mut split = Vec::new();
        for spare in 0..=3 {
            let cap = angles[0].0 + spare + 1;
            split = angles
                .par_iter()
                .enumerate()
                .flat_map_iter(|(i, (_, _, st, f))| {
                    self.short_splits(f, cap.saturating_sub(st.len()), spare)
                        .into_iter()
                        .take(p.splits)
                        .map(move |sp| (i, sp))
                })
                .collect();
            if split.len() >= p.width * 2 || (spare >= 2 && !split.is_empty()) {
                break;
            }
        }
        let Some(least) = split
            .iter()
            .map(|(i, (sp, _))| angles[*i].2.len() + sp.len())
            .min()
        else {
            return vec![];
        };
        lap("split", split.len(), least);
        let roots: Vec<_> = split
            .iter()
            .map(|(i, (sp, x))| {
                (
                    self.inner.node3(&self.s6, x, &self.inner_cube(x)),
                    angles[*i].2.len() + sp.len() - least,
                )
            })
            .collect();
        let base = Reduce3 {
            inner: &self.inner,
            s6: &self.s6,
            solver: &self.solver4,
        };
        static TABLE: OnceLock<Suffixes> = OnceLock::new();
        let suffixes = TABLE.get_or_init(|| Suffixes::build(&base));
        lap("suffixes", suffixes.entries.len(), 0);
        let meet = Meet { base, suffixes };
        let score = |n: &Node3| self.inner.score3(&self.solver4, n);
        let found = beam_roots(&meet, &roots, score, p.joint, p.finals, 23, 0, &|_| true, 2);
        lap(
            "beam",
            found.len(),
            found
                .first()
                .map_or(0, |(i, w)| least + roots[*i].1 + w.len() + DEPTH),
        );
        let mut finals = vec![];
        for (i, prefix) in found {
            let node = prefix.iter().fold(roots[i].0, |n, &m| {
                meet.next(&n, meet.moves().iter().position(|&x| x == m).unwrap())
            });
            let (angle, (sp, x)) = &split[i];
            let (_, hold, st, _) = &angles[*angle];
            let mut count = 0;
            meet.find(&node, |mut path| {
                let mut red = prefix.clone();
                while path != 0 {
                    red.push(meet.moves()[(path & 31) as usize - 1]);
                    path >>= 5;
                }
                let f = self.apply(x, &red);
                let out = self.g5.reframe(&g.sub_facelets(&f, &[0, 1, 2, 4, 5]), &[]);
                let mut moves = st.to_vec();
                let map = &self.holds[*hold].1;
                moves.extend(sp.iter().chain(&red).map(|&m| map[m as usize]));
                finals.push((moves, [st.len(), sp.len(), red.len()], *hold, out));
                count += 1;
                count >= 16
            });
        }
        finals.sort_by_key(|x| x.0.len());
        let mut seen = std::collections::HashSet::new();
        finals.retain(|x| seen.insert(x.3.clone()));
        finals.truncate(p.finals);
        // The edit search works on all 216 stickers in one physical frame.
        // Transform the extra exits back to the original frame only once.
        let mut starts = Vec::new();
        for (path, lens, hold, _) in &finals {
            let (turns, map) = &self.holds[*hold];
            let end = g.held(&self.apply(facelets, path), turns);
            let held = path
                .iter()
                .map(|m| map.iter().position(|v| v == m).unwrap() as u8)
                .collect();
            starts.push((*hold, (held, *lens, end)));
        }
        super::variants::expand(g, &mut starts, p.finals);
        for (hold, (path, lens, end)) in starts.into_iter().skip(finals.len()) {
            let projected = self
                .g5
                .reframe(&g.sub_facelets(&end, &[0, 1, 2, 4, 5]), &[]);
            // Deduplicate only after comparing the prefix costs from both
            // beams. The edited path can be cheaper for the same projection.
            let moves = path
                .iter()
                .map(|&m| self.holds[hold].1[m as usize])
                .collect();
            finals.push((moves, lens, hold, projected));
        }
        lap(
            "finals",
            finals.len(),
            finals.first().map_or(0, |x| x.0.len()),
        );
        finals
    }
}

// Physical path, its phase lengths, frame of the projected 5x5 and facelets.
type Exit = (Vec<u8>, [usize; 3], usize, Vec<u8>);

impl Params6 {
    /// Settings for Solver6::solve_rapid. Here first and beam are the two
    /// centre beam widths. The joint beam ends at exact five-turn suffixes.
    pub fn rapid() -> Self {
        Self {
            first: 160000,
            width: 64,
            fan: 192,
            tries: 384,
            splits: 24,
            beam: 24000,
            joint: 110000,
            finals: 96,
            outer: crate::solver5::Params5 {
                stage_extra: 0,
                e_keep: 240,
                pool: 96,
                c_keep: 7200,
                ..Self::normal().outer
            },
            ..Self::normal()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn goal() -> Node3 {
        Node3 {
            sigma: std::array::from_fn(|i| i as u8),
            rank: 0,
            centres: 0x0f0f0f,
            parity: 0,
            a: 0x336699,
            b: 0x336699,
        }
    }

    #[test]
    fn even_wing_sets_match_direct_enumeration() {
        for k in 0..24 {
            let ep = std::array::from_fn(|i| ((i * 7 + k) % 24) as u8);
            let mut direct: Vec<_> = (0u16..4096)
                .filter(|m| m.count_ones() % 2 == 0)
                .map(|m| chosen(&ep, m))
                .collect();
            let mut faster: Vec<_> = even_wings(&ep).collect();
            direct.sort_unstable();
            faster.sort_unstable();
            assert_eq!(direct, faster);
        }
    }

    #[test]
    fn only_proper_axis_flips_share_a_key() {
        let n = goal();
        for mask in [0x00ffff, 0xffff00, 0xff00ff] {
            assert_eq!(
                key(&n),
                key(&Node3 {
                    centres: n.centres ^ mask,
                    ..n
                })
            );
        }
        assert_ne!(
            key(&n),
            key(&Node3 {
                centres: n.centres ^ 0xff,
                ..n
            })
        );
        assert_ne!(key(&n), key(&Node3 { parity: 1, ..n }));
    }

    #[test]
    #[ignore = "loads cached native solver tables"]
    fn reverse_joins_cover_legal_tails_and_replay_stickers() {
        let solver = Solver6::load();
        let base = Reduce3 {
            inner: &solver.inner,
            s6: &solver.s6,
            solver: &solver.solver4,
        };
        let suffixes = Suffixes::build(&base);
        let meet = Meet {
            base,
            suffixes: &suffixes,
        };
        let mut seed = 97u64;
        for i in 0..96 {
            let mut n = goal();
            n.centres ^= [0, 0x00ffff, 0xffff00, 0xff00ff][i % 4];
            let mut last = 255;
            for _ in 0..(i % DEPTH) + 1 {
                let m = loop {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let m = meet.moves()[(seed >> 32) as usize % meet.moves().len()];
                    if (last == 255 && m >= 36) || (last != 255 && !skip54(m, last)) {
                        break m;
                    }
                };
                n = meet.next(
                    &n,
                    meet.moves().iter().position(|&x| x == inv_move(m)).unwrap(),
                );
                last = m;
            }
            let mut witnesses = 0;
            meet.find(&n, |mut path| {
                let mut x = n;
                while path > 0 {
                    x = meet.next(&x, (path & 31) as usize - 1);
                    path >>= 5;
                }
                assert!(meet.base.solved(&x));
                witnesses += 1;
                false
            });
            assert!(witnesses > 0);
        }
        let g = &solver.s6.g;
        let mut x = g.solved();
        g.apply_seq(&mut x, &g.parse_moves("3Uw2 Fw2 U' Rw2 3Fw2 B2 D").unwrap());
        let params = Params6::rapid();
        assert!(solver
            .solve_rapid(&g.solved(), &params)
            .unwrap()
            .moves
            .is_empty());
        assert!(solver.solve_rapid(&[0; 216], &params).is_err());
        let exits = solver.rapid_reductions(&x, &params);
        assert!(!exits.is_empty());
        for (path, lens, hold, projected) in exits {
            assert_eq!(path.len(), lens.iter().sum::<usize>());
            let end = g.held(&solver.apply(&x, &path), &solver.holds[hold].0);
            let sub = g.sub_facelets(&end, &[0, 1, 2, 4, 5]);
            assert_eq!(solver.g5.reframe(&sub, &[]), projected);
        }
    }
}
