//! Shortest four-turn ways to stage the centres. A row is independent of
//! the cube and frame. A branch counts all intermediate prefixes, even
//! those whose last move fails the parity or wing tests, so a fixed node
//! budget still ends at exactly the same job.
use super::{Ctx, LastMove, Node, Solver};
use crate::ctab::{GOAL_RL, GOAL_UD};
use crate::cube::tables;
use crate::tables::{p2_flips_parity, P1_MOVES};
use std::collections::HashSet;

pub(super) const LEN: usize = 4;

#[derive(Clone, Copy, Default)]
struct Row {
    key: u64,
    start: u32,
    end: u32,
}

struct Branch {
    first: u8,
    nodes: [u16; LEN],
    start: u32,
    end: u32,
}

struct Word {
    moves: [u8; LEN],
    parity: u8,
    low: [u32; 3],
}

pub(super) struct Tails {
    rows: Vec<Row>,
    branches: Vec<Branch>,
    words: Vec<Word>,
}

impl Tails {
    fn slot(&self, key: u64) -> usize {
        let mut i =
            (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 36) as usize & (self.rows.len() - 1);
        while self.rows[i].key != key && self.rows[i].key != 0 {
            i = (i + 1) & (self.rows.len() - 1);
        }
        i
    }

    pub(super) fn new(solver: &Solver, lm: &LastMove) -> Self {
        let bp = &solver.tabs.bp;
        let mut states = HashSet::from([(GOAL_RL, GOAL_UD)]);
        for depth in 1..=LEN {
            let mut next = HashSet::new();
            for &(r, u) in &states {
                for &m in &P1_MOVES {
                    let pair = (bp.apply(m, r), bp.apply(m, u));
                    if solver.near.get(pair.0, pair.1).unwrap().0 as usize == depth {
                        next.insert(pair);
                    }
                }
            }
            states = next;
        }
        let mut out = Self {
            rows: vec![Row::default(); (states.len() * 2).next_power_of_two()],
            branches: Vec::new(),
            words: Vec::new(),
        };
        for (r, u) in states {
            let key = (r as u64) << 24 | u as u64;
            let start = out.branches.len() as u32;
            let mut mask = solver.near.get(r, u).unwrap().1;
            while mask != 0 {
                let first = mask.trailing_zeros() as u8;
                mask &= mask - 1;
                let mut branch = Branch {
                    first,
                    nodes: [0; LEN],
                    start: out.words.len() as u32,
                    end: 0,
                };
                let mut moves = [0; LEN];
                moves[0] = first;
                out.build(
                    solver,
                    lm,
                    &mut branch,
                    &mut moves,
                    1,
                    (bp.apply(first, r), bp.apply(first, u)),
                );
                branch.end = out.words.len() as u32;
                out.branches.push(branch);
            }
            let i = out.slot(key);
            out.rows[i] = Row {
                key,
                start,
                end: out.branches.len() as u32,
            };
        }
        out
    }

    fn build(
        &mut self,
        solver: &Solver,
        lm: &LastMove,
        branch: &mut Branch,
        moves: &mut [u8; LEN],
        depth: usize,
        (r, u): (u32, u32),
    ) {
        let last = moves[depth - 1] as usize;
        if depth == LEN {
            let parity = moves.iter().fold(0, |p, &m| p ^ p2_flips_parity(m) as u8);
            let low = std::array::from_fn(|f| {
                if lm.live[f] >> last & 1 == 0 {
                    return 0;
                }
                // Pull the last move's low half back through the other
                // moves, so every pair can be checked at the start.
                let mut low = 0;
                for i in 0..24 {
                    if lm.to_low[f][i] >> last & 1 != 0 {
                        let before = moves[..LEN - 1]
                            .iter()
                            .rev()
                            .fold(i, |p, &m| tables().ep_src[m as usize][p] as usize);
                        low |= 1 << before;
                    }
                }
                low
            });
            if low != [0; 3] {
                self.words.push(Word {
                    moves: *moves,
                    parity,
                    low,
                });
            }
            return;
        }
        branch.nodes[LEN - depth] += 1;
        let bp = &solver.tabs.bp;
        let mut mask = solver.near.get(r, u).unwrap().1 & lm.followers[last];
        while mask != 0 {
            let m = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            moves[depth] = m;
            self.build(
                solver,
                lm,
                branch,
                moves,
                depth + 1,
                (bp.apply(m, r), bp.apply(m, u)),
            );
        }
    }
}

impl Ctx<'_> {
    pub(super) fn follow_tails(&mut self, tails: &Tails, n: &Node, allowed: u32, depth: usize) {
        let key = (n.rl as u64) << 24 | n.ud as u64;
        let row = tails.rows[tails.slot(key)];
        debug_assert_eq!(row.key, key);
        let before = self.nodes;
        for branch in &tails.branches[row.start as usize..row.end as usize] {
            if allowed >> branch.first & 1 == 0 {
                continue;
            }
            for i in 1..LEN {
                self.nodes += branch.nodes[i] as u64;
                self.by_rem[i] += branch.nodes[i] as usize;
            }
            for word in &tails.words[branch.start as usize..branch.end as usize] {
                if word.parity != n.parity {
                    continue;
                }
                for k in self.wings_known..depth {
                    self.wings[k + 1] = crate::cube::compose_src(
                        &self.last_move.dest[self.path[k] as usize],
                        &self.wings[k],
                    );
                }
                self.wings_known = depth;
                let pos = &self.wings[depth];
                let mut frames = 0;
                for (f, &mask) in word.low.iter().enumerate() {
                    if mask != 0 && (0..12).all(|i| (mask >> pos[i] ^ mask >> pos[i + 12]) & 1 != 0)
                    {
                        frames |= 1 << f;
                    }
                }
                if frames == 0 {
                    continue;
                }
                let mut next = *n;
                let bp = &self.solver.tabs.bp;
                for &m in &word.moves {
                    next.r = bp.apply(m, next.r);
                    for x in &mut next.pr {
                        *x = bp.apply(m, *x);
                    }
                }
                next.parity = 0;
                self.frames_ok = frames;
                self.path[depth..depth + LEN].copy_from_slice(&word.moves);
                self.leaf(&next, depth + LEN);
            }
        }
        if before / super::BATCH != self.nodes / super::BATCH
            && self.shared.have_endpoint.load(super::Relaxed)
            && self
                .shared
                .deadline
                .is_some_and(|d| std::time::Instant::now() > d)
        {
            self.shared.timed_out.store(true, super::Relaxed);
            self.shared.stop_at.store(0, super::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::cube::{parse_moves, Cube};
    use crate::solver::{Params, Solver, Variant};

    #[test]
    #[ignore = "uses the cached native 4x4 tables"]
    fn joint_tails_preserve_the_ordered_endpoints() {
        let solver = Solver::new();
        let p = Params {
            joint_nodes: 1_000_000,
            ..Params::default()
        };
        for s in std::fs::read_to_string("bench/scrambles-1000.txt")
            .unwrap()
            .lines()
            .take(3)
        {
            let cube = Cube::from_moves(&parse_moves(s).unwrap());
            let variants: Vec<_> = solver
                .variant_cubes(&cube)
                .into_iter()
                .map(|(cube, frame)| Variant { cube, frame })
                .collect();
            let old = solver.search_endpoints(&variants, &p, None, false).unwrap();
            let new = solver.search_endpoints(&variants, &p, None, true).unwrap();
            assert!(!old.is_empty());
            assert_eq!(old.len(), new.len());
            for (a, b) in old.iter().zip(new.iter()) {
                assert_eq!(
                    (a.variant, &a.moves, a.cube, a.value),
                    (b.variant, &b.moves, b.cube, b.value)
                );
            }
        }
    }
}
