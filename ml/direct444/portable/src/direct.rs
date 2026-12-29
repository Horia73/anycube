//! Full-cube neural beam. Keep the DBL corner fixed after each action,
//! restoring the physical frame only when returning a path.
use crate::{
    index::Index,
    model::{stickers, Model},
};
use anycube::cube::{inv_move, skip_move, tables, Cube};
use rayon::prelude::*;
use std::time::Instant;

fn normalize(mut c: Cube) -> (Cube, usize) {
    let t = tables();
    let frame = t
        .rots
        .iter()
        .position(|r| {
            let i = r.state.cp[6] as usize;
            c.cp[i] == 6 && (c.co[i] + r.state.co[6]).is_multiple_of(3)
        })
        .expect("valid DBL corner");
    c.apply_seq(&t.rots[frame].seq);
    (c, frame)
}
fn hash(x: &Cube) -> u64 {
    let mut h = 0x9e3779b97f4a7c15u64;
    for a in [x.ct.as_slice(), &x.ep, &x.cp, &x.co] {
        for p in a.as_chunks::<8>().0 {
            h = (h ^ u64::from_le_bytes(*p))
                .wrapping_mul(0x94d049bb133111eb)
                .rotate_left(21);
        }
    }
    h ^ h.wrapping_mul(0xbf58476d1ce4e5b9).rotate_right(19)
}
struct Geometry {
    correction: [usize; 27],
    next: [[usize; 27]; 24],
}
impl Geometry {
    fn new() -> Self {
        let t = tables();
        let correction = std::array::from_fn(|m| normalize(Cube::from_moves(&[m as u8])).1);
        let next = std::array::from_fn(|f| {
            std::array::from_fn(|m| {
                let mut v = t.rots[f].state;
                v.apply_seq(&t.rots[correction[m]].seq);
                t.rots.iter().position(|r| r.state == v).unwrap()
            })
        });
        Self { correction, next }
    }
    fn step(&self, mut c: Cube, m: u8) -> Cube {
        c.apply(m);
        c.apply_seq(&tables().rots[self.correction[m as usize]].seq);
        c
    }
    fn physical(&self, mut frame: usize, steps: &[u8]) -> Vec<u8> {
        steps
            .iter()
            .map(|&m| {
                let k = tables().relabel[frame][m as usize];
                frame = self.next[frame][m as usize];
                k
            })
            .collect()
    }
}

pub struct Direct {
    geo: Geometry,
    index: Index,
}
struct Node {
    c: Cube,
    path: Vec<u8>,
    cost: f32,
}
impl Direct {
    pub fn new() -> Self {
        let d = Self {
            geo: Geometry::new(),
            index: Index::new(),
        };
        d.index.add(hash(&Cube::solved()), 1);
        (0u8..27)
            .into_par_iter()
            .for_each(|m| d.visit(d.geo.step(Cube::solved(), m), m, 28 + m as u32, 4));
        d
    }
    fn visit(&self, x: Cube, last: u8, code: u32, rem: usize) {
        self.index.add(hash(&x), code);
        if rem == 0 {
            return;
        }
        for m in 0..27 {
            if !skip_move(last, m) {
                self.visit(self.geo.step(x, m), m, code * 28 + m as u32, rem - 1);
            }
        }
    }
    fn lookup(&self, mut c: Cube) -> Option<Vec<u8>> {
        let mut code = self.index.get(hash(&c))?;
        let mut path = Vec::new();
        while code != 1 {
            let m = inv_move((code % 28) as u8);
            c = self.geo.step(c, m);
            path.push(m);
            code /= 28;
        }
        (c == Cube::solved()).then_some(path)
    }
    fn probe(&self, c: Cube) -> Option<Vec<u8>> {
        if let Some(word) = self.lookup(c) {
            return Some(word);
        }
        for m in 0..27 {
            if let Some(mut word) = self.lookup(self.geo.step(c, m)) {
                word.insert(0, m);
                return Some(word);
            }
        }
        None
    }
    pub fn solve(
        &self,
        net: &Model,
        c: Cube,
        width: usize,
        deadline: Option<Instant>,
    ) -> Option<Vec<u8>> {
        let t = tables();
        // Equivalent holds produce different predictions. Every retry shares
        // the same deadline. A miss remains a miss in direct-only mode.
        for hold in [0, 7, 13] {
            if deadline.is_some_and(|t| Instant::now() >= t) {
                break;
            }
            let mut rotated = c.after_rotation(&t.rots[t.rot_inv[hold]].state);
            rotated.apply_seq(&t.rots[hold].seq);
            if let Some(word) = self.attempt(net, rotated, width, deadline) {
                return Some(
                    word.into_iter()
                        .map(|m| t.relabel[hold][m as usize])
                        .collect(),
                );
            }
        }
        None
    }
    fn attempt(
        &self,
        net: &Model,
        c: Cube,
        width: usize,
        deadline: Option<Instant>,
    ) -> Option<Vec<u8>> {
        let (start, frame) = normalize(c);
        let mut beam = vec![Node {
            c: start,
            path: Vec::new(),
            cost: 0.,
        }];
        let mut seen = vec![0u64; (width * 128).next_power_of_two()];
        let mask = seen.len() - 1;
        for depth in 0..=90 {
            if beam.is_empty() || deadline.is_some_and(|t| Instant::now() >= t) {
                break;
            }
            let hit = beam
                .par_iter()
                .filter_map(|n| {
                    let tail = self.probe(n.c)?;
                    let mut steps = n.path.clone();
                    steps.extend(tail);
                    Some(steps)
                })
                .min_by_key(|x| x.len());
            if let Some(steps) = hit {
                return Some(self.geo.physical(frame, &steps));
            }
            if depth == 90 {
                break;
            }
            let mut scores = Vec::with_capacity(beam.len() * 12);
            let prune = beam.len() * 27 > width;
            let pred = if prune {
                let inputs = beam.iter().map(|n| stickers(&n.c)).collect::<Vec<_>>();
                net.predict(&inputs)
            } else {
                Vec::new()
            };
            // Extend the reverse lookup for near states, including all wide
            // turns. A table collision can never complete a search.
            let near = pred
                .par_iter()
                .zip(&beam)
                .filter_map(|(v, n)| {
                    if v[0] > 12.0 {
                        return None;
                    }
                    for m in 0..27 {
                        let x = self.geo.step(n.c, m);
                        if let Some(word) = self.probe(x) {
                            let mut steps = n.path.clone();
                            steps.push(m);
                            steps.extend(word);
                            return Some(steps);
                        }
                    }
                    None
                })
                .min_by_key(|x| x.len());
            if let Some(steps) = near {
                return Some(self.geo.physical(frame, &steps));
            }
            for (i, node) in beam.iter().enumerate() {
                let h = hash(&node.c);
                seen[h as usize & mask] = h;
                let last = node.path.last().copied();
                let legal = |m| last.is_none_or(|k| !skip_move(k, m));
                if !prune {
                    for m in 0..27 {
                        if legal(m) {
                            scores.push((0., 0., i, m));
                        }
                    }
                    continue;
                }
                let v = &pred[i];
                let logits = &v[1..];
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let logz = max + logits.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
                let undo = last.map_or(0., |m| {
                    (logits[inv_move(m) as usize] - logz + 27f32.ln()).max(0.)
                });
                let mut ids = std::array::from_fn::<_, 27, _>(|k| k as u8);
                ids.sort_unstable_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
                for m in ids.into_iter().filter(|&m| legal(m)).take(12) {
                    let cost = node.cost * 0.65 + logz - logits[m as usize] + undo * 0.5;
                    scores.push((v[0] + cost * 0.25, cost, i, m));
                }
            }
            let mut children = Vec::with_capacity(width);
            scores.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for (_, cost, i, m) in scores {
                let c = self.geo.step(beam[i].c, m);
                let h = hash(&c);
                let slot = &mut seen[h as usize & mask];
                if *slot == h {
                    continue;
                }
                *slot = h;
                let mut path = beam[i].path.clone();
                path.push(m);
                children.push(Node { c, path, cost });
                if children.len() == width {
                    break;
                }
            }
            beam = children;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn each_normalized_turn_and_inverse_restore_the_cubies() {
        let geo = Geometry::new();
        let mut c = Cube::solved();
        for m in 0..36 {
            c.apply(m);
            let (n, _) = normalize(c);
            for k in 0..27 {
                let p = geo.step(n, k);
                assert_eq!((p.cp[6], p.co[6]), (6, 0));
                assert_eq!(geo.step(p, inv_move(k)), n);
            }
        }
    }
    #[test]
    fn physical_words_match_the_normalized_walk_in_all_holds() {
        let t = tables();
        let geo = Geometry::new();
        let mut c = Cube::from_moves(&[27, 16, 5, 21, 32, 14, 25, 11, 2]);
        let word = (0..27).map(|k| (k * 7 + 5) % 27).collect::<Vec<_>>();
        for r in &t.rots {
            c.apply_seq(&r.seq);
            let (mut n, f) = normalize(c);
            let mut raw = c;
            raw.apply_seq(&geo.physical(f, &word));
            for &m in &word {
                n = geo.step(n, m);
            }
            assert_eq!(normalize(raw).0, n);
        }
    }
    #[test]
    fn unrestricted_index_recovers_a_six_move_path_in_every_frame() {
        let solver = Direct::new();
        let t = tables();
        let start = Cube::from_moves(&[28, 5, 11, 33, 12, 23]);
        for r in &t.rots {
            let mut c = start;
            c.apply_seq(&r.seq);
            let (n, f) = normalize(c);
            let word = solver.geo.physical(f, &solver.probe(n).unwrap());
            assert!(word.len() <= 6);
            c.apply_seq(&word);
            assert!(c.is_solved());
        }
    }
}
