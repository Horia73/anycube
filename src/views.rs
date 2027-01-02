//! The same cube seen from other sides.
//!
//! The steps of the solvers do not treat the axes alike, and each keeps only
//! some of many results that are equally good. So the same cube held in
//! another way is another draw, and the deep speed takes the best of several.

use crate::cuben::Geometry;
use rayon::prelude::*;

/// A cube held in another way, or its image in a mirror, with the colours
/// named after the faces that they belong on there.
pub struct View {
    pub facelets: Vec<u8>,
    /// For each move of this cube the one of the cube as given.
    pub moves: Vec<usize>,
}

/// The 24 ways of holding a cube as whole-cube turns: each six differ in
/// which pair of colours lies on which axis, as `Geometry::holds` has them.
fn ways(g: &Geometry) -> Vec<Vec<usize>> {
    let (nn, solved) = (g.n * g.n, g.solved());
    let look = |turns: &[usize]| {
        let f = g.turned(&solved, turns);
        (f[nn], f[0])
    };
    let mut all: Vec<((u8, u8), Vec<usize>)> = vec![(look(&[]), Vec::new())];
    let mut at = 0;
    while at < all.len() {
        for t in 0..3 {
            let turns = [&all[at].1[..], &[t]].concat();
            let seen = look(&turns);
            if all.iter().all(|a| a.0 != seen) {
                all.push((seen, turns));
            }
        }
        at += 1;
    }
    let holds: Vec<(u8, u8)> = g.holds().iter().map(|turns| look(turns)).collect();
    let alike = |a: &(u8, u8), b: &(u8, u8)| (a.0 % 3, a.1 % 3) == (b.0 % 3, b.1 % 3);
    (0..4).flat_map(|k| holds.iter().map(move |h| (k, h))).filter_map(|(k, h)| all.iter().filter(|a| alike(&a.0, h)).nth(k)).map(|a| a.1.clone()).collect()
}

/// Right and left exchanged, the rest of the faces as they are.
fn mirrored(face: usize) -> usize {
    [0, 4, 2, 3, 1, 5][face]
}

/// The first `count` of the 48 views of a cube, itself first: six that differ
/// in the axes of the colours, their mirror images, and so on.
pub fn views(g: &Geometry, facelets: &[u8], count: usize) -> Vec<View> {
    let (n, ways) = (g.n, ways(g));
    (0..count.min(48)).map(|i| {
        let turns = &ways[i / 12 * 6 + i % 6];
        let (held, moves) = (g.held(facelets, turns), g.frame_moves(turns));
        if i / 6 % 2 == 0 {
            return View { facelets: held, moves };
        }
        let sticker = |to: usize| {
            let (face, row, col) = (to / (n * n), to / n % n, to % n);
            mirrored(held[(mirrored(face) * n + row) * n + n - 1 - col] as usize) as u8
        };
        // Face, depth and power of a move; clockwise is the other way round in a mirror.
        let other = |m: usize| (m / 18 * 6 + mirrored(m / 3 % 6)) * 3 + 2 - m % 3;
        View { facelets: (0..6 * n * n).map(sticker).collect(), moves: (0..moves.len()).map(|m| moves[other(m)]).collect() }
    }).collect()
}

/// The shortest answer to several views of a cube: `solve` gives one, in the
/// moves of the cube as given, and its length. The first view goes alone, so
/// that whatever the solver makes on first use is there; of the others
/// `together` go at a time.
pub(crate) fn shortest<T: Send>(views: &[View], together: usize, solve: impl Fn(&View) -> Result<(usize, T), String> + Sync) -> Result<T, String> {
    let (first, rest) = views.split_first().ok_or("no cube to solve")?;
    let mut best = solve(first);
    for some in rest.chunks(together.max(1)) {
        let found: Vec<_> = some.par_iter().with_max_len(1).map(&solve).collect();
        for x in found {
            let less = match (&x, &best) {
                (Ok(x), Ok(b)) => x.0 < b.0,
                (x, _) => x.is_ok(),
            };
            if less {
                best = x;
            }
        }
    }
    best.map(|b| b.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A solution of any view solves the cube as given, and the views differ.
    #[test]
    fn views_are_the_same_cube() {
        for n in [3, 4, 5, 6, 7] {
            let g = Geometry::new(n);
            let word: Vec<usize> = (0..40).map(|i| (i * i * 31 + i * 17 + n) % g.move_count()).collect();
            let mut f = g.solved();
            g.apply_seq(&mut f, &word);
            let all = views(&g, &f, 48);
            assert_eq!(all.len(), 48);
            assert!(all[0].facelets == f && all[0].moves.iter().enumerate().all(|(i, &m)| i == m));
            for (i, v) in all.iter().enumerate() {
                assert!(all[..i].iter().all(|u| u.facelets != v.facelets));
                // The word undone, in the moves of the view.
                let there = |m: usize| v.moves.iter().position(|&x| x == m).unwrap();
                let back: Vec<usize> = word.iter().rev().map(|&m| there(m / 3 * 3 + 2 - m % 3)).collect();
                let mut seen = v.facelets.clone();
                g.apply_seq(&mut seen, &back[..25]);
                let mut given = f.clone();
                g.apply_seq(&mut given, &back[..25].iter().map(|&m| v.moves[m]).collect::<Vec<_>>());
                assert!(views(&g, &given, i + 1)[i].facelets == seen);
                g.apply_seq(&mut seen, &back[25..]);
                assert!(g.is_solved(&seen));
            }
        }
    }

    #[test]
    fn the_shortest_answer_is_kept() {
        let g = Geometry::new(3);
        let all = views(&g, &g.solved(), 7);
        let at = |v: &View| all.iter().position(|u| std::ptr::eq(u, v)).unwrap();
        let of = |answers: [Option<usize>; 7]| shortest(&all, 4, |v| answers[at(v)].map(|n| (n, at(v))).ok_or("none".to_string()));
        assert_eq!(of([Some(5), Some(4), Some(6), None, Some(4), Some(3), Some(3)]), Ok(5));
        assert_eq!(of([None, None, Some(9), None, None, None, None]), Ok(2));
        assert!(of([None; 7]).is_err());
    }
}
