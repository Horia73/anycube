//! Meet the wing split from both directions. The last move of a
//! four-turn completion must change the split or its R/L centre class.
//! All G moves preserve both, and the forward search already rejects
//! paths which arrive a move early. Keep the same order as dfs_c.
use super::{CNode, Edges5, Search, H_MOVES, LOW_HALF};
use crate::cube::{inv_move, skip_move};

const BITS: usize = 14;
const N: usize = 1 << BITS;

struct Tail {
    key: u64,
    path: [u8; 4],
    early: u8,
}

pub(super) struct Suffixes {
    offsets: Vec<usize>,
    tails: Vec<Tail>,
}

fn key(mask: u32, flip: usize) -> u64 {
    mask as u64 | (flip as u64) << 24
}

fn bucket(key: u64) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - BITS)) as usize
}

impl Suffixes {
    pub(super) fn new(e: &Edges5) -> Self {
        let mut tails = Vec::new();
        let mut offsets = vec![0; N + 1];
        for a in H_MOVES {
            for b in H_MOVES {
                if skip_move(a, b) {
                    continue;
                }
                for c in H_MOVES {
                    if skip_move(b, c) {
                        continue;
                    }
                    for d in [3, 5, 12, 14] {
                        if skip_move(c, d) {
                            continue;
                        }
                        let path = [a, b, c, d];
                        let (mut mask, mut flip, mut early) = (LOW_HALF, 0usize, 0u8);
                        for (j, &m) in path.iter().enumerate().rev() {
                            if j < 3 && mask == LOW_HALF && flip == 0 {
                                early |= 1 << j;
                            }
                            let r = inv_move(m);
                            mask = e.bw.apply(r, mask);
                            flip = e.t3.flip_mv[flip][r as usize % 18] as usize;
                        }
                        let key = key(mask, flip);
                        offsets[bucket(key) + 1] += 1;
                        tails.push(Tail { key, path, early });
                    }
                }
            }
        }
        for i in 1..=N {
            offsets[i] += offsets[i - 1];
        }
        tails.sort_by_key(|t| bucket(t.key));
        Self { offsets, tails }
    }
}

impl Search<'_> {
    pub(super) fn finish_c(&mut self, n: &CNode, last: u8, depth: usize) -> bool {
        let e = self.e5;
        let table = e.suffixes.get_or_init(|| Suffixes::new(e));
        let key = key(n.mask, n.flip);
        let b = bucket(key);
        let ready = |x: u32, t: u32| e.c_centres[e.rank8[(x >> 16) as usize] as usize * 70 + e.rank8[(t >> 16) as usize] as usize] == 0;
        'next: for tail in &table.tails[table.offsets[b]..table.offsets[b + 1]] {
            if tail.key != key || (last != 255 && skip_move(last, tail.path[0])) {
                continue;
            }
            let (mut x, mut t) = (n.x, n.t);
            for (j, &m) in tail.path.iter().enumerate() {
                x = e.bx.apply(m, x);
                t = e.bt.apply(m, t);
                if tail.early & (1 << j) != 0 && ready(x, t) {
                    continue 'next;
                }
            }
            if ready(x, t) {
                self.path[depth..depth + 4].copy_from_slice(&tail.path);
                if self.found(depth + 4) {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c5::Cube5;
    use crate::cube::inv_seq;
    use crate::edges5::{Limits, Node, G_MOVES};

    #[test]
    #[ignore = "uses the cached 5x5 edge tables"]
    fn four_move_lookup_keeps_every_dfs_answer_in_order() {
        let e = Edges5::load();
        let limits = Limits {
            keep: 4096,
            cap: 4096,
            per_node: 4096,
            floor: 1,
            deadline: None,
        };
        let mut hits = 0;
        for i in 0..32 {
            let path = [
                H_MOVES[i % 24],
                H_MOVES[(5 * i + 2) % 24],
                H_MOVES[(7 * i + 1) % 24],
                [3, 5, 12, 14][i % 4],
            ];
            let mut cube = Cube5::solved();
            cube.apply_seq(&[G_MOVES[i % 20], G_MOVES[(i * 3 + 4) % 20]]);
            cube.apply_seq(&inv_seq(&path));
            let n = e.c_node(&cube, 0);
            let last = if i % 2 == 0 { 255 } else { H_MOVES[(11 * i) % 24] };
            let run = |index: bool| {
                let roots = vec![Node {
                    est: 4,
                    cost: 0,
                    start: 0,
                    last,
                    data: n,
                }];
                e.by_total(0, roots, &limits, 4, |s, _, _| {
                    if index {
                        s.dfs_c(&n, 4, last, 0);
                        return;
                    }
                    // Expand the first turn by hand to bypass the lookup.
                    for m in H_MOVES {
                        if last != 255 && skip_move(last, m) {
                            continue;
                        }
                        let mut child = cube;
                        child.apply(m);
                        let child = e.c_node(&child, 0);
                        if (1..=3).contains(&e.c_bound(&child)) {
                            s.path[0] = m;
                            if s.dfs_c(&child, 3, m, 1) {
                                break;
                            }
                        }
                    }
                })
                .into_iter()
                .map(|f| f.moves)
                .collect::<Vec<_>>()
            };
            let dfs = run(false);
            hits += usize::from(!dfs.is_empty());
            assert_eq!(dfs, run(true), "case {i}");
        }
        assert!(hits >= 8, "{hits} non-empty cases");
    }
}
