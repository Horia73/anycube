//! Search a common beam at equal total cost. An exact six-turn suffix
//! table also tests each of the 18 immediate successors before pruning.
use crate::index::Index;
use crate::{model::Model, Reduction};
use anycube::{
    c3::C3,
    cube::{inv_move, inv_seq, skip_move, Cube},
};
use rayon::prelude::*;
use std::time::Instant;

fn hash(c: &C3) -> u64 {
    let a = u64::from_le_bytes(c.cp) ^ (u64::from_le_bytes(c.co) << 4);
    let b = u64::from_le_bytes(c.ep[..8].try_into().unwrap())
        ^ (u64::from_le_bytes(c.eo[..8].try_into().unwrap()) << 4);
    let d = u32::from_le_bytes(c.ep[8..].try_into().unwrap())
        ^ (u32::from_le_bytes(c.eo[8..].try_into().unwrap()) << 4);
    let x = a.wrapping_mul(0x9e3779b97f4a7c15)
        ^ b.wrapping_mul(0x85ebca77c2b2ae63)
        ^ (d as u64).wrapping_mul(0xc2b2ae3d27d4eb4f);
    let y = (x ^ (x >> 31)).wrapping_mul(0x94d049bb133111eb);
    y ^ (y >> 32)
}

pub struct Ball {
    index: Index,
    moves: [C3; 18],
}
impl Ball {
    pub fn new() -> Self {
        let ball = Self {
            index: Index::new(),
            moves: std::array::from_fn(|i| C3::from_cube(&Cube::from_moves(&[i as u8])).unwrap()),
        };
        ball.index.add(hash(&C3::identity()), 1);
        (0u8..18)
            .into_par_iter()
            .for_each(|m| ball.visit(&ball.moves[m as usize], m, 19 + m as u32, 5));
        ball
    }
    fn visit(&self, x: &C3, last: u8, code: u32, d: u8) {
        self.index.add(hash(x), code);
        if d > 0 {
            for m in 0..18 {
                if !skip_move(last, m) {
                    self.visit(
                        &x.mul(&self.moves[m as usize]),
                        m,
                        code * 19 + m as u32,
                        d - 1,
                    );
                }
            }
        }
    }
    fn get(&self, c: &C3) -> Option<Vec<u8>> {
        let mut code = self.index.get(hash(c))?;
        let mut word = Vec::with_capacity(7);
        let mut x = *c;
        while code != 1 {
            let m = inv_move((code % 19) as u8);
            x = x.mul(&self.moves[m as usize]);
            word.push(m);
            code /= 19;
        }
        (x == C3::identity()).then_some(word)
    }
    fn probe(&self, x: &C3, last: u8) -> Option<Vec<u8>> {
        if let Some(p) = self.get(x) {
            return Some(p);
        }
        for m in 0..18 {
            if last < 18 && skip_move(last, m) {
                continue;
            }
            if let Some(mut word) = self.get(&x.mul(&self.moves[m as usize])) {
                word.insert(0, m);
                return Some(word);
            }
        }
        None
    }
}
#[derive(Clone, Copy)]
struct Node {
    origin: usize,
    cost: f32,
    path: [u8; 24],
    steps: usize,
}
impl Node {
    fn last(&self) -> u8 {
        if self.steps == 0 {
            255
        } else {
            self.path[self.steps - 1]
        }
    }
}
pub struct Beam<'a> {
    pub net: &'a Model,
    pub ball: &'a Ball,
    pub width: usize,
}
impl Beam<'_> {
    pub fn solve(
        &self,
        roots: &[Reduction],
        reverse: bool,
        mut limit: usize,
        deadline: Instant,
    ) -> Option<Vec<u8>> {
        let first = roots.iter().map(|x| x.path.len()).min()?;
        let last = roots.iter().map(|x| x.path.len()).max()?;
        let mut answer = None;
        let mut states = Vec::new();
        let mut nodes = Vec::<Node>::new();
        let mut seen = vec![0u64; (self.width * 64).next_power_of_two()];
        let mask = seen.len() - 1;
        for depth in first..=limit.min(first + 23) {
            if Instant::now() >= deadline || depth > limit {
                break;
            }
            for (i, r) in roots.iter().enumerate() {
                if r.path.len() != depth {
                    continue;
                }
                states.push(if reverse { r.state.inverse() } else { r.state });
                nodes.push(Node {
                    origin: i,
                    cost: 0.,
                    path: [0; 24],
                    steps: 0,
                });
            }
            if states.is_empty() {
                continue;
            }
            let hit = states
                .par_iter()
                .zip(&nodes)
                .filter_map(|(x, n)| {
                    let tail = self.ball.probe(x, n.last())?;
                    if tail.len() + depth > limit {
                        return None;
                    }
                    let mut word = roots[n.origin].path.clone();
                    let mut end = n.path[..n.steps].to_vec();
                    end.extend(tail);
                    if reverse {
                        end = inv_seq(&end);
                    }
                    word.extend(end);
                    Some(word)
                })
                .min_by_key(|x| x.len());
            if let Some(path) = hit {
                limit = path.len().saturating_sub(1);
                answer = Some(path);
            }
            if depth >= limit || depth >= last && depth + 7 >= limit || Instant::now() >= deadline {
                break;
            }
            let pred = self.net.eval(&states);
            let mut scores = Vec::with_capacity(18 * pred.len());
            for (i, (v, n)) in pred.iter().zip(&nodes).enumerate() {
                let h = hash(&states[i]);
                seen[h as usize & mask] = h;
                let logits = &v[1..19];
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let logz = max + logits.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
                for (m, &q) in logits.iter().enumerate() {
                    if n.steps != 0 && skip_move(n.last(), m as u8) {
                        continue;
                    }
                    let cost = n.cost * 0.55 + logz - q;
                    scores.push((v[0] + cost * 0.28, cost, i, m));
                }
            }
            if scores.len() > 2 * self.width {
                scores.select_nth_unstable_by(2 * self.width, |a, b| a.0.total_cmp(&b.0));
                scores.truncate(2 * self.width);
            }
            scores.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut next = Vec::new();
            let mut children = Vec::new();
            for (_, cost, i, m) in scores {
                let x = states[i].mul(&self.ball.moves[m]);
                let h = hash(&x);
                let slot = &mut seen[h as usize & mask];
                if *slot == h {
                    continue;
                }
                *slot = h;
                let mut node = nodes[i];
                node.path[node.steps] = m as u8;
                node.steps += 1;
                node.cost = cost;
                next.push(x);
                children.push(node);
                if next.len() == self.width {
                    break;
                }
            }
            states = next;
            nodes = children;
        }
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_outer_tails_work_in_both_directions() {
        let ball = Ball::new();
        let c = C3::from_cube(&Cube::from_moves(&[0, 4, 8, 9, 13, 16, 1])).unwrap();
        for x in [c, c.inverse(), C3::identity()] {
            let word = ball.probe(&x, 255).unwrap();
            assert!(word.len() <= 7);
            assert_eq!(
                x.mul(&C3::from_cube(&Cube::from_moves(&word)).unwrap()),
                C3::identity()
            );
        }
    }
}
