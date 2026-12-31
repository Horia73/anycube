//! Recover alternative staged 5×5 projections from completed inner reductions.
//!
//! The last inner search merges paths that agree on paired inner wings,
//! centres and obliques. Those paths may leave completely different outer
//! wings. Try local changes to the paid word, keeping only exits where every
//! pair across both middle seams still agrees.

use crate::c5::{tables5, Cube5};
use crate::cube::{inv_move, perm_parity};
use crate::cuben::Geometry;
use crate::stage5::Stage5;
use rayon::prelude::*;
use std::collections::HashMap;

type Exit = (usize, (Vec<u8>, [usize; 3], Vec<u8>));
type Perm = [u8; 216];

const DROP: u8 = 54;
// Compare one paid turn with the gain from aligning two to three wings.
const MOVE_PRICE: usize = 7;
const SETUPS: [u8; 10] = [3, 5, 12, 14, 19, 22, 25, 28, 31, 34];

/// A single change expressed in the coordinates of the completed cube.
/// Two changes in word order act on that cube in the same order.
struct Edit {
    at: usize,
    turn: u8,
    insert: bool,
    take: Perm,
    /// Inner-centre colours just before this edit if it restores the centres.
    need: u32,
}

fn centres() -> [usize; 24] {
    std::array::from_fn(|i| (i / 4) * 36 + 14 + (i % 4) / 2 * 6 + i % 2)
}

/// The seam covers each inner wing pair and each oblique pair exactly once.
/// The four centres of a face are checked separately.
fn seams() -> [(usize, usize); 48] {
    std::array::from_fn(|i| {
        let face = (i / 8) * 36;
        let j = [0, 5, 1, 4][i % 4];
        if i % 8 < 4 {
            (face + 6 * j + 2, face + 6 * j + 3)
        } else {
            (face + 12 + j, face + 18 + j)
        }
    })
}

fn inner(f: &[u8]) -> u32 {
    centres()
        .iter()
        .fold(0, |acc, &p| acc << 1 | (f[p] < 3) as u32)
}

fn edits(g: &Geometry, f: &[u8], path: &[u8], start: usize) -> Vec<Edit> {
    let mut suffix: Perm = std::array::from_fn(|i| i as u8);
    let mut out = Vec::with_capacity((path.len() - start) * 58);
    for at in (start..path.len()).rev() {
        let old = path[at];
        let before = g.move_src(inv_move(old) as usize);
        let mut destination = [0; 216];
        for (i, &p) in suffix.iter().enumerate() {
            destination[p as usize] = i as u8;
        }
        // Undo the suffix, undo the old turn, perform its replacement,
        // reapply the suffix. This includes outer <-> two-wide choices.
        // Insertions use the boundary immediately after this turn.
        for insert in [false, true] {
            for turn in 0..=DROP {
                if turn >= 18 && turn != DROP && turn % 3 != 1 {
                    continue;
                }
                if insert {
                    if turn == DROP
                        || at + 1 == path.len()
                        || turn / 3 == old / 3
                        || turn / 3 == path[at + 1] / 3
                    {
                        continue;
                    }
                } else if turn == old {
                    continue;
                }
                let take: Perm = std::array::from_fn(|i| {
                    let p = suffix[i] as usize;
                    let q = if turn == DROP {
                        p
                    } else {
                        g.move_src(turn as usize)[p] as usize
                    };
                    destination[if insert { q } else { before[q] as usize }]
                });
                let mut required = [0; 216];
                for i in centres() {
                    required[take[i] as usize] = f[i];
                }
                out.push(Edit {
                    at,
                    turn,
                    insert,
                    take,
                    need: inner(&required),
                });
            }
        }
        let m = g.move_src(old as usize);
        suffix = suffix.map(|p| m[p as usize] as u8);
    }
    out
}

fn apply(f: &[u8], p: &Perm) -> Perm {
    p.map(|x| f[x as usize])
}

// Only a ranking heuristic. Acceptance is checked on the actual stickers.
// Each middle edge fixes which of its two wings is needed in the low half.
// A correctly split wing can still be in the wrong edge slot.
fn mistakes(c: &Cube5) -> usize {
    let mut flips = [0u8; 12];
    for (&e, &flip) in c.mid.ep.iter().zip(&c.mid.eo) {
        flips[e as usize] = flip;
    }
    let mut score = 0;
    for (i, &piece) in c.c4.ep.iter().enumerate() {
        let k = (piece % 12) as usize;
        score += 2 * ((piece / 12) ^ flips[k] != (i / 12) as u8) as usize;
        score += 3 * (c.mid.ep[i % 12] as usize != k) as usize;
    }
    score
}

/// Exact physical checks. In particular, a visually paired cube may still
/// require a parity repair that the outer solver cannot make.
fn rating(g: &Geometry, f: &[u8]) -> Option<usize> {
    let g5 = &tables5().geometry;
    let raw = g.sub_facelets(f, &[0, 1, 2, 4, 5]);
    let mut best = usize::MAX;
    for turns in [&[][..], &[0, 1], &[0, 1, 0, 1]] {
        let c = Cube5::from_facelets(&g5.reframe(&raw, turns)).ok()?;
        if turns.is_empty()
            && (!Stage5::is_staged(&c)
                || c.mid.eo.iter().sum::<u8>() % 2 != 0
                || perm_parity(&c.c4.cp) != perm_parity(&c.mid.ep))
        {
            return None;
        }
        let mut h = mistakes(&c);
        // Price simple setups. Other legal moves of phase C preserve both
        // terms, so there is no need to evaluate every possible child.
        for m in SETUPS {
            let mut child = c;
            child.apply(m);
            h = h.min(MOVE_PRICE + mistakes(&child));
        }
        best = best.min(h);
    }
    Some(best)
}

fn variants(g: &Geometry, entry: &Exit) -> Vec<Exit> {
    let (hold, (path, lens, f)) = entry;
    let base = lens[0] + lens[1];
    let begin = base.max(path.len().saturating_sub(18));
    let variants = edits(g, f, path, begin);
    let mut buckets: HashMap<u32, Vec<&Edit>> = HashMap::new();
    let mut out = Vec::new();
    let seam = seams();
    let centre = centres();
    let mut save = |a: &Edit, b: Option<&Edit>, mut end: Perm| {
        // Highly symmetric or nearly solved inputs can admit many edits
        // of a single prefix. Bound the scratch space of each worker.
        if out.len() >= 4096 {
            return;
        }
        if !centre.iter().all(|&p| end[p] == f[p]) || !seam.iter().all(|&(i, j)| end[i] == end[j]) {
            return;
        }
        let mut word = path.clone();
        for change in b.into_iter().chain([a]) {
            if change.insert {
                word.insert(change.at + 1, change.turn);
            } else if change.turn == DROP {
                word.remove(change.at);
            } else {
                word[change.at] = change.turn;
            }
        }
        // A trailing narrow or two-layer turn preserves every seam.
        // Leave that choice to the projected search.
        while word.len() > base && *word.last().unwrap() < 36 {
            let inv = inv_move(word.pop().unwrap());
            let m = g.move_src(inv as usize);
            end = std::array::from_fn(|i| end[m[i] as usize]);
        }
        let steps = [lens[0], lens[1], word.len() - base];
        out.push((*hold, (word, steps, end.to_vec())));
    };
    // Visit changes from the end of the word. The candidates already
    // indexed are all at later positions, so no additional replay is needed.
    for group in variants.chunk_by(|a, b| a.at == b.at) {
        for a in group {
            let y = apply(f, &a.take);
            save(a, None, y);
            if let Some(after) = buckets.get(&inner(&y)) {
                for &b in after {
                    if !(a.insert && b.insert)
                        && seam
                            .iter()
                            .all(|&(i, j)| y[b.take[i] as usize] == y[b.take[j] as usize])
                    {
                        save(a, Some(b), apply(&y, &b.take));
                    }
                }
            }
        }
        for b in group {
            buckets.entry(b.need).or_default().push(b);
        }
    }
    out
}

/// Add up to `extra` distinct 5×5 starts to the solver's existing pool.
/// Retain the original starts, including their hold and the three paid costs.
pub fn expand(g: &Geometry, starts: &mut Vec<Exit>, extra: usize) {
    if starts.is_empty() || extra == 0 {
        return;
    }
    let best = starts.iter().map(|(_, x)| x.0.len()).min().unwrap();
    let choices: Vec<_> = starts
        .iter()
        .filter(|(_, x)| x.0.len() <= best + 2)
        .take(32)
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|x| variants(g, x))
        .collect();
    // A one-turn continuation of an existing exit is already available
    // through phase C. Suppress it unless the new prefix is cheaper.
    let mut seen: HashMap<Vec<u8>, usize> = HashMap::new();
    for (_, x) in starts.iter() {
        seen.insert(x.2.clone(), x.0.len());
    }
    for (_, x) in starts.iter() {
        for m in (0..36).filter(|m| *m < 18 || m % 3 == 1) {
            let next = g
                .move_src(m)
                .iter()
                .map(|&i| x.2[i as usize])
                .collect::<Vec<_>>();
            seen.entry(next).or_insert(x.0.len() + 1);
        }
    }
    let mut ordered: Vec<_> = choices.into_iter().flatten().collect();
    ordered.sort_by_key(|(_, x)| x.0.len());
    ordered.retain(|(_, x)| {
        if seen.get(&x.2).is_some_and(|&n| n <= x.0.len()) {
            return false;
        }
        seen.insert(x.2.clone(), x.0.len());
        true
    });
    let mut scored: Vec<_> = ordered
        .into_par_iter()
        .filter_map(|x| {
            let (_, (word, _, state)) = &x;
            let h = rating(g, state)?;
            Some((MOVE_PRICE * word.len() + h, x))
        })
        .collect();
    scored.sort_by_key(|x| x.0);
    starts.extend(scored.into_iter().take(extra).map(|x| x.1));
    // Callers map only the new suffix of starts back to the original frame.
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::inv_seq;

    fn run(g: &Geometry, start: &[u8], path: &[u8]) -> Vec<u8> {
        let mut state = start.to_vec();
        g.apply_seq(
            &mut state,
            &path.iter().map(|&m| m as usize).collect::<Vec<_>>(),
        );
        state
    }

    #[test]
    fn skipped_setups_have_identical_scores() {
        let mut c = Cube5::solved();
        for setup in [4, 22, 6, 12, 2, 31, 13, 17, 7, 28] {
            c.apply(setup);
            let before = mistakes(&c);
            for m in (0..18).filter(|m| !SETUPS.contains(m)) {
                let mut other = c;
                other.apply(m);
                assert_eq!(mistakes(&other), before);
            }
        }
    }

    #[test]
    fn edited_endpoints_agree_with_full_replay() {
        let g = Geometry::new(6);
        let path = [1, 19, 40, 4, 0, 9, 22, 43];
        // Distinct numbers catch even a single swapped sticker.
        let root: Vec<u8> = (0..216).collect();
        let finished = run(&g, &root, &path);
        let all = edits(&g, &finished, &path, 0);
        let change = |v: &mut Vec<u8>, e: &Edit| {
            if e.insert {
                v.insert(e.at + 1, e.turn)
            } else if e.turn == DROP {
                v.remove(e.at);
            } else {
                v[e.at] = e.turn;
            }
        };
        for a in &all {
            let mut word = path.to_vec();
            change(&mut word, a);
            let one = apply(&finished, &a.take);
            assert_eq!(one.as_slice(), run(&g, &root, &word));
            for b in all.iter().step_by(43).filter(|b| b.at > a.at) {
                let mut both = path.to_vec();
                change(&mut both, b);
                change(&mut both, a);
                assert_eq!(apply(&one, &b.take).as_slice(), run(&g, &root, &both));
            }
        }
    }

    #[test]
    fn odd_middle_flip_is_ineligible_despite_paired_stickers() {
        let g = Geometry::new(6);
        let mut f = g.solved();
        assert!(rating(&g, &f).is_some());
        for i in [2, 3] {
            f.swap(30 + i, 72 + i);
        }
        assert!(seams().iter().all(|&(i, j)| f[i] == f[j]));
        assert!(rating(&g, &f).is_none());
    }

    #[test]
    fn recover_shorter_prefix_in_renamed_frames() {
        let g = Geometry::new(6);
        for turns in [&[][..], &[0], &[1, 0], &[2, 1, 1]] {
            let f = g.turned(&g.solved(), turns);
            // Uw2 and 3Uw2 commute, so dropping the first still leaves
            // an exact 5x5, albeit a different one.
            let prefix = vec![19, 37];
            let root = run(&g, &f, &inv_seq(&prefix));
            let original = (3, (prefix, [0, 0, 2], f));
            let mut starts = vec![original.clone()];
            expand(&g, &mut starts, 0);
            assert_eq!(starts, vec![original.clone()]);
            expand(&g, &mut starts, 16);
            assert_eq!(starts[0], original);
            assert!(starts.iter().any(|e| e.1 .0 == [37]));
            assert!(starts.len() <= 17);
            for (hold, (word, cost, end)) in starts {
                assert_eq!(hold, 3);
                assert_eq!(cost.iter().sum::<usize>(), word.len());
                assert_eq!(end, run(&g, &root, &word));
                assert!(rating(&g, &end).is_some());
                assert!(seams().iter().all(|&(i, j)| end[i] == end[j]));
            }
        }
    }
}
