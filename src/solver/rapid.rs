//! Reopen the last few turns of cheap pairing paths. Each extra path is
//! checked in its own pairing frame and can share the caller's final beam.

use super::Solver;
use crate::c3::C3;
use crate::cube::{inv_move, perm_parity, skip_move, Cube};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const DEPTH: usize = 4;
const SLOTS: usize = 1 << 17;
const WINDOW: usize = 5;
const MAX_SEEDS: usize = 40;
const MAX_EDIT_SPAN: usize = 12;

// If two cubes have a common outer-turn finish after applying a given
// suffix, the sets of four equal centres and the wing pairs agree before
// that suffix. A hash hit is only a reason to replay the moves.
fn fingerprint(x: &Cube) -> u64 {
    let mut loc = [0; 24];
    let mut centers = [0u32; 6];
    for i in 0..24 {
        loc[x.ep[i] as usize] = i as u8;
        centers[x.ct[i] as usize] |= 1 << i;
    }
    let mut key = 0u64;
    for mask in centers {
        key ^= (mask as u64)
            .wrapping_mul(0x9e3779b97f4a7c15)
            .rotate_left(mask.trailing_zeros());
    }
    for i in 0..12 {
        let (a, b) = (loc[i], loc[i + 12]);
        key ^= (0x94d049bb133111ebu64)
            .wrapping_mul(1 + a.min(b) as u64)
            .rotate_left(a.max(b) as u32);
    }
    key.wrapping_mul(0xbf58476d1ce4e5b9)
}

struct Entry {
    key: u64,
    code: u32,
    next: u32,
}
struct Index {
    heads: Vec<u32>,
    entries: Vec<Entry>,
}

impl Index {
    fn get() -> &'static Self {
        static TABLE: OnceLock<Index> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut s = Self {
                heads: vec![u32::MAX; SLOTS],
                entries: Vec::with_capacity(100_000),
            };
            s.insert(Cube::solved(), 0, 0, 255);
            s
        })
    }

    fn insert(&mut self, c: Cube, code: u32, depth: usize, first: u8) {
        if depth > 0 {
            let key = fingerprint(&c);
            let slot = (key as usize) & (SLOTS - 1);
            self.entries.push(Entry {
                key,
                code,
                next: self.heads[slot],
            });
            self.heads[slot] = (self.entries.len() - 1) as u32;
        }
        if depth == DEPTH {
            return;
        }
        // End with a wide move. Any trailing outer turns belong to the finish.
        for m in (if depth == 0 { 18 } else { 0 })..27 {
            if (depth > 0 && skip_move(m, first)) || (depth == 1 && m / 3 % 3 == first / 3 % 3) {
                continue;
            }
            let mut x = c;
            x.apply(inv_move(m));
            self.insert(x, code * 28 + 1 + u32::from(m), depth + 1, m);
        }
    }

    fn find(
        &self,
        x: Cube,
        prefix: &mut Vec<u8>,
        head: usize,
        room: usize,
        keep: &mut impl FnMut(&[u8], C3),
    ) {
        let key = fingerprint(&x);
        let mut slot = self.heads[(key as usize) & (SLOTS - 1)];
        while slot != u32::MAX {
            let entry = &self.entries[slot as usize];
            slot = entry.next;
            if entry.key != key {
                continue;
            }
            let mut c = x;
            let mut code = entry.code;
            let n = prefix.len();
            // The first step outside the index fixes a unique split.
            if head > 0
                && (code < 28u32.pow(DEPTH as u32 - 1)
                    || skip_move(prefix[n - 1], (code % 28 - 1) as u8))
            {
                continue;
            }
            while code != 0 && prefix.len() - n < room {
                let m = (code % 28 - 1) as u8;
                prefix.push(m);
                c.apply(m);
                code /= 28;
            }
            if code == 0 {
                if let Some(reduced) = reduced(c) {
                    keep(prefix, reduced);
                }
            }
            prefix.truncate(n);
        }
        if room > DEPTH {
            for m in 0..27 {
                if head > 0 && skip_move(*prefix.last().unwrap(), m) {
                    continue;
                }
                let mut next = x;
                next.apply(m);
                prefix.push(m);
                self.find(next, prefix, head + 1, room - 1, keep);
                prefix.pop();
            }
        }
    }
}

fn reduced(c: Cube) -> Option<C3> {
    let x = C3::from_cube(&c.with_home_centres()?)?;
    (x.eo.iter().sum::<u8>() % 2 == 0 && perm_parity(&x.cp) == perm_parity(&x.ep)).then_some(x)
}

impl Solver {
    /// Each source gives a caller key, the state at the start of pairing,
    /// its prefix length and a known pairing word. Returned words replace
    /// only the pairing part. The caller retains its original solutions.
    /// Input cubes and move IDs must be legal, as in Cube::apply_seq.
    /// A valid pairing may still produce no extra roots.
    pub fn rapid_reductions<'a>(
        &self,
        sources: impl IntoIterator<Item = (usize, Cube, usize, &'a [u8])>,
        cap: usize,
    ) -> Vec<(usize, Vec<u8>)> {
        if cap == 0 {
            return Vec::new();
        }
        let mut seen = HashSet::new();
        let mut seeds = Vec::new();
        for (i, c, paid, path) in sources {
            if path.iter().any(|&m| usize::from(m) >= crate::cube::N_MOVES) {
                continue;
            }
            let mut goal = c;
            goal.apply_seq(path);
            if let Some(r) = reduced(goal) {
                if seen.insert(r) && !path.is_empty() {
                    seeds.push((i, c, paid, path));
                }
            }
        }
        seeds.sort_by_key(|s| s.2.saturating_add(s.3.len()));
        let mut found: Vec<(usize, Vec<u8>, usize, C3)> = Vec::new();
        let mut cache: HashMap<C3, usize> = HashMap::new();
        let mut starts = HashSet::new();
        for (i, start, paid, path) in seeds.into_iter().take(MAX_SEEDS) {
            let offset = path.len().saturating_sub(WINDOW);
            let mut root = start;
            root.apply_seq(&path[..offset]);
            let mut keep = |w: &[u8], c: C3| {
                if seen.contains(&c) {
                    return;
                }
                let n = paid.saturating_add(w.len());
                let j = *cache.entry(c).or_insert(found.len());
                if j == found.len() {
                    found.push((i, w.to_vec(), n, c));
                } else if n < found[j].2 {
                    found[j] = (i, w.to_vec(), n, c);
                }
            };
            if starts.insert(root) {
                let mut prefix = path[..offset].to_vec();
                Index::get().find(root, &mut prefix, 0, path.len() + 1 - offset, &mut keep);
            }
            splice(start, path, &mut keep);
        }
        if std::env::var_os("ANYCUBE_DEBUG").is_some() {
            let mut dist = std::collections::BTreeMap::new();
            for (_, _, n, _) in &found {
                *dist.entry(n).or_insert(0usize) += 1;
            }
            eprintln!(
                "rapid roots {} candidates {} {dist:?}",
                starts.len(),
                found.len()
            );
        }
        if found.len() > cap {
            found.sort_by_cached_key(|(_, _, n, c)| {
                let d = self.two.domino_distance(&self.t3, c, 8).unwrap_or(9);
                (n.saturating_mul(3).saturating_add(usize::from(d)), *n)
            });
            found.truncate(cap);
        }
        found.sort_by_key(|row| row.2);
        found.into_iter().map(|(i, w, _, _)| (i, w)).collect()
    }
}

// A substitution or deletion consumes one turn. An insertion consumes none.
// We generate only U/R/F wide turns, as in the other reduction searches.
fn edits(old: u8) -> impl Iterator<Item = (Option<u8>, usize)> {
    (0..27)
        .filter(move |&m| m != old)
        .map(|m| (Some(m), 1))
        .chain(std::iter::once((None, 1)))
        .chain(
            (0..27)
                .filter(move |&m| !skip_move(m, old))
                .map(|m| (Some(m), 0)),
        )
}

// Edit two positions anywhere in a retained pairing path. Match by
// the unordered sets of equal centres and partners, then verify exactly.
fn splice(start: Cube, path: &[u8], keep: &mut impl FnMut(&[u8], C3)) {
    let n = path.len();
    let mut right = Cube::solved();
    let mut suffix = vec![right; n + 1];
    let lo = n.saturating_sub(MAX_EDIT_SPAN);
    for j in (lo..n).rev() {
        right.apply(inv_move(path[j]));
        suffix[j] = right;
    }
    let mut base = start;
    base.apply_seq(&path[..lo]);
    let mut left: Vec<(Cube, usize, Option<u8>, usize)> = Vec::new();
    let mut w = Vec::with_capacity(n + 1);
    let mut tips = HashMap::<u64, Vec<(Option<u8>, usize)>>::new();
    for j in lo..n {
        tips.clear();
        // A right edit is replayed backwards from the untouched suffix.
        for (m, skip) in edits(path[j]) {
            if j + 1 == n && skip == 1 && m.is_some_and(|x| x < 18) {
                continue;
            }
            let mut r = suffix[j + skip];
            if let Some(turn) = m {
                r.apply(inv_move(turn));
            }
            tips.entry(fingerprint(&r)).or_default().push((m, skip));
        }
        // Each earlier edit has already been replayed up to the join.
        for (x, i, p, k) in &mut left {
            if let Some(matches) = tips.get(&fingerprint(x)) {
                for &(m, skip) in matches {
                    w.clear();
                    w.extend_from_slice(&path[..*i]);
                    w.extend(*p);
                    w.extend_from_slice(&path[*i + *k..j]);
                    w.extend(m);
                    w.extend_from_slice(&path[j + skip..]);
                    if w.len() > n + 1 || *w.last().unwrap_or(&0) < 18 {
                        continue;
                    }
                    let mut y = start;
                    y.apply_seq(&w);
                    if let Some(c) = reduced(y) {
                        keep(&w, c);
                    }
                }
            }
            x.apply(path[j]);
        }
        // This edit becomes a candidate left edit for later joins.
        for (m, skip) in edits(path[j]) {
            if j > 0 && m.is_some_and(|turn| skip_move(path[j - 1], turn)) {
                continue;
            }
            let mut x = base;
            if let Some(turn) = m {
                x.apply(turn);
            }
            if skip == 0 {
                x.apply(path[j]);
            }
            left.push((x, j, m, skip));
        }
        base.apply(path[j]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::{inv_seq, parse_moves};

    fn moves(word: &str) -> Vec<u8> {
        parse_moves(word).unwrap()
    }

    #[test]
    fn projections_ignore_outer_scrambles_but_parity_still_matters() {
        let w = moves("Uw Fw2 D F2 Rw'");
        let mut a = Cube::from_moves(&moves("R B2 U L'"));
        a.apply_seq(&w);
        assert_eq!(fingerprint(&a), fingerprint(&Cube::from_moves(&w)));
        let mut flip = Cube::solved();
        flip.ep.swap(2, 14);
        assert_eq!(fingerprint(&flip), fingerprint(&Cube::solved()));
        assert!(reduced(flip).is_none());
        let mut swap = Cube::solved();
        swap.ep.swap(0, 1);
        swap.ep.swap(12, 13);
        assert!(reduced(swap).is_none());
        assert!(reduced(Cube::from_moves(&moves("Rw"))).is_none());
    }

    #[test]
    fn reverse_table_replays_paths_across_the_split() {
        let mut prefix = moves("R U");
        let target = Cube::from_moves(&moves("U R' B D"));
        for suffix in ["Fw", "D Rw U Fw", "L F R U D Rw2"] {
            let path = moves(suffix);
            let mut start = target;
            start.apply_seq(&inv_seq(&path));
            let mut hit = false;
            Index::get().find(start, &mut prefix, 0, path.len(), &mut |w, c| {
                let mut x = start;
                x.apply_seq(&w[2..]);
                assert_eq!(reduced(x), Some(c));
                assert!(w.len() <= path.len() + 2);
                hit |= w[2..] == path;
            });
            assert!(hit, "{suffix}");
            assert_eq!(prefix, moves("R U"));
        }
    }

    #[test]
    fn two_separated_edits_produce_real_reductions() {
        let word = moves("U' Fw2 U R U' L' Fw2 Rw2 F2 L Fw2");
        let x = Cube::from_moves(&inv_seq(&word));
        let mut alternatives = HashSet::new();
        splice(x, &word, &mut |w, c| {
            let mut y = x;
            y.apply_seq(w);
            assert!(w.len() <= word.len() + 1);
            assert_eq!(reduced(y), Some(c));
            if c != C3::identity() {
                alternatives.insert(c);
            }
        });
        assert!(!alternatives.is_empty());
    }

    #[test]
    #[ignore = "uses the cached native 4x4 tables"]
    fn bounded_extras_are_unique_and_replay_in_the_pairing_frame() {
        let solver = Solver::new();
        let moves = moves("U' Fw2 U R U' L' Fw2 Rw2 F2 L Fw2");
        let start = Cube::from_moves(&inv_seq(&moves));
        let input = [(9, start, 12, moves.as_slice())];
        assert!(solver.rapid_reductions(input, 0).is_empty());
        let a = solver.rapid_reductions(input, 3);
        assert_eq!(a, solver.rapid_reductions(input, 3));
        assert!(!a.is_empty() && a.len() <= 3);
        let mut distinct = HashSet::from([C3::identity()]);
        for (key, w) in a {
            assert_eq!(key, 9);
            let mut x = start;
            x.apply_seq(&w);
            assert!(distinct.insert(reduced(x).unwrap()));
        }
    }
}
