//! Try replacing each contiguous block of 10 or 11 turns by a shorter one.
//! Each input line contains scramble, tab, solution. Output has the same format.
use anycube::cube::{format_moves, parse_moves, skip_move, tables, Cube};
use rayon::prelude::*;
use std::io::{self, BufRead};

type Wings = [u8; 24];
const EMPTY: u32 = u32::MAX;
const BITS: usize = 24;
const COUNTS: [usize; 6] = [1, 28, 595, 12340, 255826, 5303422];

fn normalize(mut p: Cube) -> (Wings, usize) {
    // All turns outside the first 27 can be simulated by the opposite
    // wide turn and a change of hold. Fix one corner after every step.
    for (r, rot) in tables().rots.iter().enumerate() {
        let j = rot.state.cp[6] as usize;
        if p.cp[j] == 6 && (p.co[j] + rot.state.co[6]).is_multiple_of(3) {
            p.apply_seq(&rot.seq);
            debug_assert_eq!((p.cp[6], p.co[6]), (6, 0));
            return (p.ep, r);
        }
    }
    unreachable!()
}

fn inverse(p: Wings) -> Wings {
    let mut out = [0; 24];
    for (i, &j) in p.iter().enumerate() {
        out[j as usize] = i as u8;
    }
    out
}

#[inline]
fn slot(p: &Wings, q: &Wings) -> usize {
    let mut k = 0u64;
    for i in 0..12 {
        k = (k << 5) | p[q[i * 5 % 24] as usize] as u64;
    }
    (k.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - BITS)) as usize
}

fn decode(mut code: u32) -> Vec<u8> {
    let mut word = Vec::new();
    while code != 0 {
        word.push((code % 28 - 1) as u8);
        code /= 28;
    }
    word.reverse();
    word
}

struct Entry {
    ep: Wings,
    code: u32,
    link: u32,
}
struct Index {
    heads: Vec<u32>,
    left: Vec<Entry>,
    right: Vec<Wings>,
    correction: [usize; 27],
    compose: [[usize; 24]; 24],
    width: usize,
}

impl Index {
    fn new(width: usize) -> Self {
        assert!((3..=11).contains(&width));
        let t = tables();
        let compose = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                t.rot_index(&[t.rots[i].seq.as_slice(), t.rots[j].seq.as_slice()].concat())
            })
        });
        let steps: [_; 27] = std::array::from_fn(|i| normalize(Cube::from_moves(&[i as u8])));
        let correction = steps.map(|v| v.1);
        let id = Cube::solved().ep;
        let mut heads = vec![EMPTY; 1 << BITS];
        let mut left = Vec::with_capacity(COUNTS[width / 2]);
        left.push(Entry {
            ep: id,
            code: 0,
            link: EMPTY,
        });
        heads[slot(&id, &id)] = 0;
        let mut start = 0;
        for &expected in &COUNTS[1..=width / 2] {
            let stop = left.len();
            for parent in start..stop {
                let code = left[parent].code;
                for (m, (p, _)) in steps.iter().enumerate() {
                    if code != 0 && skip_move((code % 28 - 1) as u8, m as u8) {
                        continue;
                    }
                    let ep = p.map(|j| left[parent].ep[j as usize]);
                    let h = slot(&id, &ep);
                    left.push(Entry {
                        ep,
                        code: code * 28 + m as u32 + 1,
                        link: heads[h],
                    });
                    heads[h] = (left.len() - 1) as u32;
                }
            }
            start = stop;
            assert_eq!(left.len(), expected);
        }
        let right = left[..COUNTS[(width - 1) / 2]]
            .iter()
            .map(|r| inverse(r.ep))
            .collect();
        Self {
            heads,
            left,
            right,
            correction,
            compose,
            width,
        }
    }

    fn replacement(&self, word: &[u8], at: usize, end: usize, a: u32, b: u32) -> Vec<u8> {
        let t = tables();
        let mut result = word[..at].to_vec();
        let mut frame = 0;
        for m in decode(a).into_iter().chain(decode(b)) {
            result.push(t.relabel[frame][m as usize]);
            frame = self.compose[frame][self.correction[m as usize]];
        }
        // The replacement and the original have different changes of
        // hold. Carry their difference through the remaining turns.
        frame = self.compose[frame][t.rot_inv[end]];
        result.extend(
            word[at + self.width..]
                .iter()
                .map(|&m| t.relabel[frame][m as usize]),
        );
        result
    }

    fn shorten(&self, state: &Cube, word: &[u8]) -> Option<Vec<u8>> {
        let mut best: Option<Vec<u8>> = None;
        for (at, w) in word.windows(self.width).enumerate() {
            let (goal, end) = normalize(Cube::from_moves(w));
            for (b, q) in self.right.iter().enumerate() {
                let mut id = self.heads[slot(&goal, q)];
                while id != EMPTY {
                    let entry = &self.left[id as usize];
                    // Equal transformations must agree on every labelled
                    // wing. The final replay also checks corners and all
                    // centre colours, including coincidences on this input.
                    if (0..24).all(|i| entry.ep[i] == goal[q[i] as usize]) {
                        let alt = self.replacement(word, at, end, entry.code, self.left[b].code);
                        if best.as_ref().is_none_or(|x| alt.len() < x.len()) {
                            let mut check = *state;
                            check.apply_seq(&alt);
                            if check.is_solved() {
                                best = Some(alt);
                            }
                        }
                    }
                    id = entry.link;
                }
            }
        }
        best
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let width: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "10".into())
        .parse()?;
    if !(3..=11).contains(&width) {
        return Err("expected window size 3..11".into());
    }
    let mut cases = Vec::new();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (s, w) = line
            .split_once('\t')
            .ok_or("expected scramble and solution")?;
        let state = Cube::from_moves(&parse_moves(s)?);
        let word = parse_moves(w)?;
        let mut trial = state;
        trial.apply_seq(&word);
        if !trial.is_solved() {
            return Err("invalid starting word".into());
        }
        cases.push((s.to_owned(), state, word));
    }
    let index = Index::new(width);
    cases.par_iter_mut().for_each(|(_, state, word)| {
        while let Some(better) = index.shorten(state, word) {
            assert!(better.len() < word.len());
            *word = better;
        }
    });
    for (s, _, word) in cases {
        println!("{}\t{}", s, format_moves(&word));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use anycube::cube::inv_seq;

    #[test]
    fn canonical_turns_and_commutations() {
        let act = |mut p: Cube, m: u8| {
            let (_, r) = normalize(Cube::from_moves(&[m]));
            p.apply(m);
            p.apply_seq(&tables().rots[r].seq);
            p
        };
        let mut start = Cube::solved();
        start.ct = start.ep;
        for m in 0..36 {
            assert!((0..27).any(|n| act(start, m) == act(start, n)));
        }
        for m in 0..27 {
            for n in 0..27 {
                if skip_move(m, n) {
                    let result = act(act(start, m), n);
                    assert_eq!(result, act(act(start, n), m));
                    if m / 3 == n / 3 {
                        assert!(result == start || (0..27).any(|k| act(start, k) == result));
                    }
                }
            }
        }
    }

    #[test]
    fn shorter_across_frames() {
        let index = Index::new(5);
        for m in 0..36 {
            let word = [3, m, 11, 14, 12, 24, 1, 16, 30];
            let state = Cube::from_moves(&inv_seq(&word));
            let better = index.shorten(&state, &word).unwrap();
            assert!(better.len() <= word.len() - 2);
            let mut check = state;
            check.apply_seq(&better);
            assert!(check.is_solved());
        }
    }
    #[test]
    fn keep_shortest() {
        let index = Index::new(3);
        let word = parse_moves("Uw B R").unwrap();
        let state = Cube::from_moves(&inv_seq(&word));
        assert!(index.shorten(&state, &word).is_none());
    }
}
