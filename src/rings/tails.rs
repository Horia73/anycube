//! Exact endings of up to three turns for columns being made alike.
//! For any ending, one of the two eight-bit patterns determines the
//! other. Take the smallest list of words that can repair a mismatch,
//! then check all the remaining orbits.
use super::{Grow, Node, FAR};
use crate::stage6::skip54;
use std::sync::{Arc, LazyLock, Mutex};

type Path = [u8; 3];
type Postings = Vec<Vec<u16>>;
static CACHE: LazyLock<Mutex<std::collections::HashMap<Vec<u8>, Arc<Postings>>>> = LazyLock::new(Default::default);

pub(super) struct Tails {
    words: Vec<Path>,
    lookup: Vec<Arc<Postings>>,
}

fn paths(g: &Grow, path: Path, depth: usize, words: &mut Vec<Path>) {
    for (k, &m) in g.ids.iter().enumerate() {
        if depth > 0 && skip54(g.ids[path[depth - 1] as usize], m) {
            continue;
        }
        let mut next = path;
        next[depth] = k as u8;
        if g.cuts[k] {
            words.push(next);
        }
        if depth < 2 {
            paths(g, next, depth + 1, words);
        }
    }
}

impl Tails {
    pub(super) fn new(g: &Grow) -> Self {
        let mut words = Vec::new();
        paths(g, [FAR; 3], 0, &mut words);
        assert!(words.len() <= u16::MAX as usize);
        let mut lookup = Vec::new();
        for (x, y, _) in &g.twos {
            for axis in 0..3 {
                let pattern = |j: usize, k: usize, r: usize| {
                    let v = g.ring.perms[j].apply(g.places[k] as u8, g.ring.unrank8[r] << (8 * axis));
                    g.ring.rank8[(v >> (8 * axis)) as usize]
                };
                // Two steps can reuse word IDs only if they have the
                // same legal paths in the same order and the same actions
                // on both patterns. Physical move numbers can differ.
                let mut key = Vec::new();
                let mut left = vec![[0u8; 70]; g.ids.len()];
                let mut right = left.clone();
                for (k, &m) in g.ids.iter().enumerate() {
                    key.push(g.cuts[k] as u8);
                    key.extend(g.ids.iter().map(|&p| skip54(m, p) as u8));
                    for r in 0..70 {
                        left[k][r] = pattern(*x, k, r);
                        right[k][pattern(*y, k, r) as usize] = r as u8;
                    }
                    key.extend_from_slice(&left[k]);
                    key.extend_from_slice(&right[k]);
                }
                let index = CACHE
                    .lock()
                    .unwrap()
                    .entry(key)
                    .or_insert_with(|| {
                        let mut buckets = vec![Vec::new(); 4900];
                        for (id, word) in words.iter().enumerate() {
                            let end = word.iter().position(|&k| k == FAR).unwrap_or(3);
                            // If left starts at r, right must start at
                            // the inverse image of left's final pattern.
                            for r in 0..70 {
                                let mut s = r;
                                for &k in &word[..end] {
                                    s = left[k as usize][s] as usize;
                                }
                                for &k in word[..end].iter().rev() {
                                    s = right[k as usize][s] as usize;
                                }
                                buckets[r * 70 + s].push(id as u16);
                            }
                        }
                        Arc::new(buckets)
                    })
                    .clone();
                lookup.push(index);
            }
        }
        Self { words, lookup }
    }

    pub(super) fn finish(&self, g: &Grow, n: &Node, last: u8, out: &mut Vec<u8>) -> bool {
        let mut choices: Option<&[u16]> = None;
        let mut which = self.lookup.iter();
        for (x, y, _) in &g.twos {
            for axis in 0..3 {
                let rank = |i: usize| g.ring.rank8[(n[i] >> (8 * axis) & 255) as usize] as usize;
                let list = &which.next().unwrap()[rank(*x) * 70 + rank(*y)];
                if list.is_empty() {
                    return false;
                }
                if choices.is_none_or(|c| list.len() < c.len()) {
                    choices = Some(list);
                }
            }
        }
        for &idx in choices.unwrap() {
            let word = &self.words[idx as usize];
            if last != FAR && skip54(last, g.ids[word[0] as usize]) {
                continue;
            }
            let end = word.iter().position(|&k| k == FAR).unwrap_or(3);
            let final_mask = |j: usize| {
                word[..end]
                    .iter()
                    .fold(n[j], |a, &k| g.ring.perms[j].apply(g.places[k as usize] as u8, a))
            };
            if g.twos.iter().all(|(x, y, _)| final_mask(*x) == final_mask(*y)) {
                out.extend(word[..end].iter().rev().map(|&k| g.ids[k as usize]));
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuben::Geometry;
    use crate::rings::Ring;
    use crate::search::Problem;

    // No bounds or precomputed endings. Include non-cutting last turns.
    fn brute(g: &Grow, n: &Node, left: usize, last: u8, path: &mut Vec<u8>) -> bool {
        if g.twos.iter().all(|(x, y, _)| n[*x] == n[*y]) {
            return true;
        }
        if left > 0 {
            for (k, &m) in g.ids.iter().enumerate() {
                if last != FAR && skip54(last, m) {
                    continue;
                }
                if brute(g, &g.next(n, k), left - 1, m, path) {
                    path.push(m);
                    return true;
                }
            }
        }
        false
    }

    #[test]
    #[ignore = "uses the cached long-row distance tables"]
    fn indexed_endings_match_unpruned_search() {
        for (size, rows, columns) in [(10, 3, vec![4, 5]), (13, 2, vec![6, 5, 7]), (10, 2, vec![4, 5])] {
            let g = Geometry::new(size);
            let ring = Ring::band(&g, 1, columns, usize::MAX, rows);
            let new: Vec<_> = (1..ring.len()).collect();
            let step = ring.band_step(ring.level[1], 0, &new, rows);
            let cuts: Vec<_> = (0..step.ids.len()).filter(|&k| step.cuts[k]).collect();
            let mut hits = 0;
            for i in 0..32 {
                let mut n = ring.node(&g.solved()).unwrap();
                n = step.next(&n, cuts[i % cuts.len()]);
                for j in 0..i % 5 {
                    n = step.next(&n, (i * 13 + j * 7) % step.ids.len());
                }
                let last = if i % 2 == 0 { FAR } else { step.ids[i % step.ids.len()] };
                assert_eq!(step.score_at(&step.prefetch(&n)), step.score(&n));
                let (mut reference, mut indexed) = (Vec::new(), Vec::new());
                let success = brute(&step, &n, 3, last, &mut reference);
                hits += usize::from(!reference.is_empty());
                assert_eq!(success, step.finish(&n, 3, last, &mut indexed), "size {size}, case {i}");
                assert_eq!(reference, indexed, "size {size}, case {i}");
            }
            assert!(hits >= 8, "{hits} non-empty cases");
        }
    }
}
