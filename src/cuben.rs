//! A cube of any size as a picture of its stickers.
//!
//! This is the common ground for every size: scrambles are applied to it and
//! solutions are checked on it. Moves are built from geometry, so nothing
//! here is specific to one size. The solvers keep their own compact models.
//!
//! Facelets are in URFDLB order, each face row by row, as in Kociemba's
//! notation. Move `(face + 6 * (layers - 1)) * 3 + power` turns the outer
//! `layers` layers of `face`; for a 4x4x4 this is the numbering of `cube.rs`.

/// Outward normal, column direction and row direction of each face (URFDLB),
/// in a frame with x to the right, y up and z to the front.
const FACES: [([i32; 3], [i32; 3], [i32; 3]); 6] = [
    ([0, 1, 0], [1, 0, 0], [0, 0, 1]),
    ([1, 0, 0], [0, 0, -1], [0, -1, 0]),
    ([0, 0, 1], [1, 0, 0], [0, -1, 0]),
    ([0, -1, 0], [1, 0, 0], [0, 0, -1]),
    ([-1, 0, 0], [0, 0, 1], [0, -1, 0]),
    ([0, 0, -1], [-1, 0, 0], [0, -1, 0]),
];

fn dot(a: [i32; 3], b: [i32; 3]) -> i32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// A quarter turn clockwise, seen from outside along `axis`.
fn turn(axis: [i32; 3], v: [i32; 3]) -> [i32; 3] {
    let (c, d) = (cross(axis, v), dot(axis, v));
    [axis[0] * d - c[0], axis[1] * d - c[1], axis[2] * d - c[2]]
}

/// Sticker geometry and move permutations for one cube size.
pub struct Geometry {
    pub n: usize,
    /// `moves[m][j]` is the facelet whose sticker move `m` brings to facelet `j`.
    moves: Vec<Vec<u32>>,
    /// The same for the whole-cube quarter turns x (about R), y (about U) and z (about F).
    rotations: [Vec<u32>; 3],
}

impl Geometry {
    /// Shared sticker permutations for the frequently requested pocket cube.
    pub(crate) fn pocket() -> &'static Geometry {
        static G: std::sync::OnceLock<Geometry> = std::sync::OnceLock::new();
        G.get_or_init(|| Geometry::new(2))
    }

    pub fn new(n: usize) -> Geometry {
        assert!(n >= 2);
        let nn = n as i32;
        // Position (doubled, so that it is integral) and normal of every facelet.
        let place = |i: usize| -> ([i32; 3], [i32; 3]) {
            let (f, r, c) = (i / (n * n), (i / n % n) as i32, (i % n) as i32);
            let (normal, right, down) = FACES[f];
            let (a, b) = (2 * c - (nn - 1), 2 * r - (nn - 1));
            let mut p = [0; 3];
            for k in 0..3 {
                p[k] = normal[k] * nn + right[k] * a + down[k] * b;
            }
            (p, normal)
        };
        let index = |p: [i32; 3], normal: [i32; 3]| -> usize {
            let f = FACES.iter().position(|x| x.0 == normal).unwrap();
            let (_, right, down) = FACES[f];
            let c = (dot(p, right) + nn - 1) / 2;
            let r = (dot(p, down) + nn - 1) / 2;
            f * n * n + r as usize * n + c as usize
        };
        let total = 6 * n * n;
        let mut moves = Vec::new();
        for layers in 1..=n / 2 {
            for f in 0..6 {
                let axis = FACES[f].0;
                // The quarter turn, then its square and cube.
                let mut quarter: Vec<u32> = (0..total as u32).collect();
                for i in 0..total {
                    let (p, normal) = place(i);
                    // A sticker is in the outer `layers` layers if its cubie is.
                    let depth = dot(p, axis).min(nn - 1);
                    if depth > nn - 1 - 2 * layers as i32 {
                        quarter[index(turn(axis, p), turn(axis, normal))] = i as u32;
                    }
                }
                let half: Vec<u32> = (0..total).map(|j| quarter[quarter[j] as usize]).collect();
                let back: Vec<u32> = (0..total).map(|j| quarter[half[j] as usize]).collect();
                moves.push(quarter);
                moves.push(half);
                moves.push(back);
            }
        }
        // Whole-cube turns follow the R, U and F faces.
        let whole = |f: usize| -> Vec<u32> {
            let axis = FACES[f].0;
            let mut perm = vec![0u32; total];
            for i in 0..total {
                let (p, normal) = place(i);
                perm[index(turn(axis, p), turn(axis, normal))] = i as u32;
            }
            perm
        };
        let rotations = [whole(1), whole(0), whole(2)];
        Geometry { n, moves, rotations }
    }

    /// Where move `m` takes its stickers from.
    pub fn move_src(&self, m: usize) -> &[u32] {
        &self.moves[m]
    }

    /// Where a clockwise quarter turn of the whole cube about U, R or F takes its stickers from.
    pub fn whole(&self, face: usize) -> &[u32] {
        &self.rotations[[1, 0, 2][face]]
    }

    /// Turns the whole cube by a sequence of quarter turns (0 = x, 1 = y, 2 = z)
    /// and renames the colours so that the fixed centres read URFDLB again.
    /// The result is the same puzzle seen from another side. Odd sizes only.
    pub fn reframe(&self, facelets: &[u8], turns: &[usize]) -> Vec<u8> {
        assert!(self.n % 2 == 1, "only odd cubes have fixed centres");
        let mut f = facelets.to_vec();
        for &t in turns {
            let old = f.clone();
            for (j, x) in f.iter_mut().enumerate() {
                *x = old[self.rotations[t][j] as usize];
            }
        }
        let nn = self.n * self.n;
        let mut name = [0u8; 6];
        for face in 0..6 {
            name[f[face * nn + nn / 2] as usize] = face as u8;
        }
        f.iter().map(|&c| name[c as usize]).collect()
    }

    /// The same cube held differently: turned as a whole by a sequence of
    /// quarter turns (0 = x, 1 = y, 2 = z), colours left as they are. A move
    /// `m` made on the result is the move `frame_moves(turns)[m]` of the
    /// cube as it was.
    pub fn turned(&self, facelets: &[u8], turns: &[usize]) -> Vec<u8> {
        let mut f = facelets.to_vec();
        for &t in turns {
            let old = f.clone();
            for (j, x) in f.iter_mut().enumerate() {
                *x = old[self.rotations[t][j] as usize];
            }
        }
        f
    }

    /// The same cube held differently and its colours renamed after the
    /// faces they belong on in that hold: a solved cube stays the solved
    /// cube. For cubes without fixed centres, which may be solved any way
    /// round: to a solver that treats the axes differently this is another
    /// cube with the same answer, and a move `m` of its solution is the
    /// move `frame_moves(turns)[m]` of the cube as it was.
    pub fn held(&self, facelets: &[u8], turns: &[usize]) -> Vec<u8> {
        let nn = self.n * self.n;
        let solved = self.turned(&self.solved(), turns);
        let mut name = [0u8; 6];
        for face in 0..6 {
            name[solved[face * nn] as usize] = face as u8;
        }
        self.turned(facelets, turns).iter().map(|&c| name[c as usize]).collect()
    }

    /// The six holds that differ in which pair of colours lies on which
    /// axis, as whole-cube turns for `held`; the first is the cube as it
    /// is. The first three differ in the colours of the R/L axis, the
    /// other three have those again with the other two axes exchanged.
    pub fn holds(&self) -> Vec<Vec<usize>> {
        let nn = self.n * self.n;
        let mut seen: Vec<(u8, u8)> = Vec::new();
        let mut out: Vec<Vec<usize>> = Vec::new();
        let mut frames: Vec<Vec<usize>> = vec![Vec::new()];
        let mut at = 0;
        while at < frames.len() {
            let turns = frames[at].clone();
            at += 1;
            let solved = self.turned(&self.solved(), &turns);
            // The colour pairs on the R/L axis and on the U/D axis.
            let roles = (solved[nn] % 3, solved[0] % 3);
            if !seen.contains(&roles) {
                seen.push(roles);
                out.push(turns.clone());
            }
            if turns.len() < 3 {
                frames.extend((0..3).map(|t| turns.iter().copied().chain([t]).collect()));
            }
        }
        // The first hold with each pair of colours on the R/L axis, then the rest.
        let first = |i: usize| (0..i).all(|j| seen[j].0 != seen[i].0);
        let order = (0..out.len()).filter(|&i| first(i)).chain((0..out.len()).filter(|&i| !first(i)));
        order.map(|i| out[i].clone()).collect()
    }

    /// For a frame reached by `turns`: `out[m]` is the move of the original cube
    /// that does what move `m` does in the new frame.
    pub fn frame_moves(&self, turns: &[usize]) -> Vec<usize> {
        // A proper rotation changes only the face name of a block turn.
        // The source face of one sticker identifies the whole rotated face.
        let nn = self.n * self.n;
        let mut faces = [0, 1, 2, 3, 4, 5];
        for &t in turns {
            faces = std::array::from_fn(|f| faces[self.rotations[t][f * nn] as usize / nn]);
        }
        (0..self.move_count()).map(|m| 18 * (m / 18) + 3 * faces[m / 3 % 6] + m % 3).collect()
    }

    /// The turns of a word in fewer moves, where some that follow each other
    /// turn the same axis: a cube that the word solves is solved by this one
    /// too, perhaps held differently. Where two steps of a solver meet there
    /// is now and then a move to save.
    pub fn joined(&self, word: &[usize]) -> Vec<usize> {
        let (n, axis) = (self.n, |m: usize| m / 3 % 3);
        // Turns of the whole cube that were left out, and what the moves of the word are called since.
        let (mut whole, mut named) = (Vec::new(), self.frame_moves(&[]));
        let mut out = Vec::with_capacity(word.len());
        for run in word.chunk_by(|&a, &b| axis(a) == axis(b)) {
            // How far every layer turns, as seen from the first of the two faces.
            let mut by = vec![0; n];
            for &m in run {
                let (far, width, power) = (m / 3 % 6 > 2, m / 18 + 1, m % 3 + 1);
                let (layers, power) = if far { (n - width..n, 4 - power) } else { (0..width, power) };
                by[layers].iter_mut().for_each(|b| *b = (*b + power) % 4);
            }
            // A layer in the middle stays, and wherever two neighbours turn differently there is a move from the outside to there.
            let still = if by[(n - 1) / 2] == 0 { (n - 1) / 2 } else { n / 2 };
            let near = (0..still).map(|l| (0, l, (4 + by[l] - by[l + 1]) % 4));
            let far = (still + 1..n).map(|l| (3, n - 1 - l, (4 + by[l - 1] - by[l]) % 4));
            let short: Vec<usize> = near.chain(far).filter(|x| x.2 > 0).map(|(side, l, power)| 18 * l + 3 * (axis(run[0]) + side) + power - 1).collect();
            if short.len() == run.len() {
                out.extend(run.iter().map(|&m| named[m]));
                continue;
            }
            out.extend(short.iter().map(|&m| named[m]));
            if by[still] > 0 {
                whole.extend(vec![[1, 0, 2][axis(run[0])]; by[still]]);
                named = self.frame_moves(&whole);
            }
        }
        // What is left may have new neighbours.
        if out.len() < word.len() { self.joined(&out) } else { out }
    }

    /// The facelets of the smaller cube made of the given layers of this one
    /// (the same list for rows and columns, counted from 0). With layers
    /// that mirror each other, such as `[0, 1, 3, 5, 6]` on a 7x7x7, turning
    /// `k` chosen layers of the smaller cube is turning the layers of this
    /// cube up to the `k`-th chosen one.
    pub fn sub_facelets(&self, facelets: &[u8], layers: &[usize]) -> Vec<u8> {
        let nn = self.n * self.n;
        let mut out = Vec::with_capacity(6 * layers.len() * layers.len());
        for face in 0..6 {
            for &r in layers {
                for &c in layers {
                    out.push(facelets[face * nn + r * self.n + c]);
                }
            }
        }
        out
    }

    pub fn move_count(&self) -> usize {
        self.moves.len()
    }

    pub fn solved(&self) -> Vec<u8> {
        (0..6 * self.n * self.n).map(|i| (i / (self.n * self.n)) as u8).collect()
    }

    pub fn apply(&self, facelets: &mut Vec<u8>, m: usize) {
        let src = &self.moves[m];
        let old = facelets.clone();
        for (j, f) in facelets.iter_mut().enumerate() {
            *f = old[src[j] as usize];
        }
    }

    pub fn apply_seq(&self, facelets: &mut Vec<u8>, seq: &[usize]) {
        for &m in seq {
            self.apply(facelets, m);
        }
    }

    /// Every face shows a single colour.
    pub fn is_solved(&self, facelets: &[u8]) -> bool {
        facelets.chunks(self.n * self.n).all(|face| face.iter().all(|&c| c == face[0]))
    }

    /// `U`, `Uw` (two layers), `3Uw` (three layers), with `2` and `'` suffixes.
    pub fn move_name(&self, m: usize) -> String {
        let (f, layers, power) = (m / 3 % 6, m / 18 + 1, m % 3);
        let face = ['U', 'R', 'F', 'D', 'L', 'B'][f];
        let body = match layers {
            1 => face.to_string(),
            2 => format!("{}w", face),
            k => format!("{}{}w", k, face),
        };
        body + ["", "2", "'"][power]
    }

    pub fn parse_moves(&self, s: &str) -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        for tok in s.split_whitespace() {
            let bad = || format!("bad move '{}' for a {}x{}x{}", tok, self.n, self.n, self.n);
            let digits = tok.bytes().take_while(u8::is_ascii_digit).count();
            let mut layers: usize = if digits > 0 { tok[..digits].parse().map_err(|_| bad())? } else { 1 };
            let rest = &tok.as_bytes()[digits..];
            // A lower-case face letter is a two-layer turn, as in `Uw`.
            let first = *rest.first().ok_or_else(bad)?;
            if first.is_ascii_lowercase() {
                layers = layers.max(2);
            }
            let face = b"URFDLB".iter().position(|&x| x == first.to_ascii_uppercase()).ok_or_else(bad)?;
            let mut power = 0;
            for &ch in &rest[1..] {
                match ch {
                    b'w' => layers = layers.max(2),
                    b'2' => power = 1,
                    b'\'' => power = 2,
                    _ => return Err(bad()),
                }
            }
            if layers == 0 || layers > self.n / 2 {
                return Err(bad());
            }
            out.push((face + 6 * (layers - 1)) * 3 + power);
        }
        Ok(out)
    }

    pub fn to_string(&self, facelets: &[u8]) -> String {
        facelets.iter().map(|&c| b"URFDLB"[c as usize] as char).collect()
    }

    pub fn from_string(&self, s: &str) -> Result<Vec<u8>, String> {
        let b = s.trim().as_bytes();
        if b.len() != 6 * self.n * self.n {
            return Err(format!("expected {} facelets, got {}", 6 * self.n * self.n, b.len()));
        }
        b.iter()
            .map(|c| b"URFDLB".iter().position(|x| x == c).map(|p| p as u8).ok_or_else(|| "bad facelet".to_string()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::Cube;

    #[test]
    fn agrees_with_the_4x4x4_model() {
        let g = Geometry::new(4);
        assert_eq!(g.move_count(), 36);
        let mut seed = 7u64;
        let mut facelets = g.solved();
        let mut cube = Cube::solved();
        for _ in 0..200 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let m = (seed >> 33) as usize % 36;
            g.apply(&mut facelets, m);
            cube.apply(m as u8);
            assert_eq!(g.to_string(&facelets), cube.to_facelets());
        }
    }

    #[test]
    fn moves_have_order_four_on_every_size() {
        for n in 2..=7 {
            let g = Geometry::new(n);
            assert_eq!(g.move_count(), 18 * (n / 2));
            for m in (0..g.move_count()).step_by(3) {
                let mut f = g.solved();
                // Mark every sticker so that the test sees more than face colours.
                for (i, x) in f.iter_mut().enumerate() {
                    *x = (i % 251) as u8;
                }
                let start = f.clone();
                g.apply(&mut f, m);
                assert_ne!(f, start);
                g.apply(&mut f, m + 1);
                g.apply(&mut f, m);
                assert_eq!(f, start, "size {} move {}", n, g.move_name(m));
            }
        }
    }

    #[test]
    fn reframing_commutes_with_moves() {
        let g = Geometry::new(5);
        let mut seed = 11u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % 36
        };
        let mut f = g.solved();
        for _ in 0..60 {
            g.apply(&mut f, rnd());
        }
        for turns in [vec![0, 1], vec![0, 1, 0, 1], vec![2], vec![1, 1]] {
            let map = g.frame_moves(&turns);
            let seq: Vec<usize> = (0..25).map(|_| rnd()).collect();
            // Moves made in the new frame ...
            let mut a = g.reframe(&f, &turns);
            g.apply_seq(&mut a, &seq);
            // ... are the mapped moves made in the old one.
            let mut b = f.clone();
            g.apply_seq(&mut b, &seq.iter().map(|&m| map[m]).collect::<Vec<_>>());
            assert_eq!(a, g.reframe(&b, &turns));
        }
        assert_eq!(g.reframe(&g.solved(), &[0, 1]), g.solved());
    }

    #[test]
    fn every_width_maps_to_the_same_permutation_in_a_new_frame() {
        for n in [4, 7, 12] {
            let g = Geometry::new(n);
            let f: Vec<u8> = (0..6 * n * n).map(|i| (i % 251) as u8).collect();
            for turns in [&[0][..], &[1, 2], &[2, 1, 0, 0]] {
                let framed = g.turned(&f, turns);
                for (m, mapped) in g.frame_moves(turns).into_iter().enumerate() {
                    let mut here = framed.clone();
                    g.apply(&mut here, m);
                    let mut original = f.clone();
                    g.apply(&mut original, mapped);
                    assert_eq!(here, g.turned(&original, turns), "size {n}, move {m}");
                }
            }
        }
    }

    #[test]
    fn joined_words_solve_the_same_cubes() {
        let mut seed = 5u64;
        let mut rnd = |below: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % below
        };
        let mut saved = 0;
        for n in 4..=9 {
            let g = Geometry::new(n);
            for length in 1..60 {
                // More than half of the moves turn the axis of the one before.
                let mut word: Vec<usize> = Vec::new();
                while word.len() < length {
                    let m = rnd(g.move_count());
                    word.push(match word.last() {
                        Some(&l) if rnd(5) < 3 => m / 9 * 9 + l / 3 % 3 * 3 + m % 3,
                        _ => m,
                    });
                }
                let mut f = g.solved();
                word.iter().rev().for_each(|&m| g.apply(&mut f, m / 3 * 3 + 2 - m % 3));
                let short = g.joined(&word);
                g.apply_seq(&mut f, &short);
                assert!(g.is_solved(&f) && short.len() <= word.len(), "size {n}: {word:?}");
                assert_eq!(g.joined(&short), short);
                saved += word.len() - short.len();
            }
        }
        assert!(saved > 1000, "{saved}");
        let g = Geometry::new(6);
        for (word, short) in [("3Rw 3Lw", 1), ("3Rw 3Lw' U", 1), ("U 3Rw 3Lw' D", 2), ("U R R' U'", 0), ("Rw 3Rw Rw'", 1), ("R L Uw", 3)] {
            assert_eq!(g.joined(&g.parse_moves(word).unwrap()).len(), short, "{word}");
        }
    }

    #[test]
    fn names_round_trip() {
        let g = Geometry::new(7);
        for m in 0..g.move_count() {
            assert_eq!(g.parse_moves(&g.move_name(m)).unwrap(), vec![m]);
        }
        assert!(Geometry::new(5).parse_moves("3Uw").is_err());
    }
}
