//! The straight way back for a cube that is not far from solved.
//!
//! The other solvers take the road of a cube turned at random, by goals that
//! every cube can be led through. On a cube a few moves from solved that
//! road begins with taking it apart: an 8x8x8 after seven moves came back in
//! 55. Here there is no goal but the last one.
//!
//! What leads the way are neighbours, the stickers side by side on a face. A
//! turn slides two layers that touch along each other, and of all the pairs
//! of neighbours only those across that cut are new ones. So the pairs of
//! different colours, of which a solved cube has none, are counted after
//! every possible turn without making it, and a search keeps the cubes with
//! the fewest, level by level. A turn parts four rows of neighbours at most,
//! which says how many moves are left at least; where that alone drops
//! cubes and never the width of the search, its answer is a shortest one.
//!
//! A cube turned at random has hardly two neighbours alike but by chance. It
//! is told by the first count, and nothing is searched.

use crate::cuben::Geometry;
use rayon::prelude::*;
use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};

/// Cubes that the first search keeps at every level; each further one keeps
/// `WIDER` times as many. For sizes up to `FULL`: a larger cube takes longer
/// to look at, and is told more by its neighbours.
const WIDTH: usize = 1000;
const WIDER: usize = 8;
const FULL: usize = 8;
/// The largest cube whose neighbours can be counted in 16 bits.
const LARGEST: usize = 70;

pub struct Direct<'a> {
    g: &'a Geometry,
    /// By axis (U, R, F) and layer from that face: the places around the
    /// axis, twice. A clockwise quarter turn of the layer is `n` places.
    rings: Vec<u32>,
    /// By axis, cut (below so many layers and one) and quarter turns less one: the move of the smaller side.
    turns: Vec<u16>,
}

/// Turns, and whether there is no shorter way.
type Way = (Vec<usize>, bool);

/// Names of cubes, which are numbers that are mixed well already.
type Names = HashSet<u64, BuildHasherDefault<Same>>;

#[derive(Default)]
struct Same(u64);

impl Hasher for Same {
    fn write(&mut self, _: &[u8]) {
        unreachable!("only names of cubes are kept")
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

impl Direct<'_> {
    pub fn new(g: &Geometry) -> Direct<'_> {
        let (n, nn) = (g.n, g.n * g.n);
        let mut rings = Vec::with_capacity(24 * nn);
        for axis in 0..3 {
            // Where a turn of the whole cube about this axis takes every place.
            let mut to = vec![0u32; 6 * nn];
            g.whole(axis).iter().enumerate().for_each(|(i, &from)| to[from as usize] = i as u32);
            for layer in 0..n {
                // A row of F, a column of F, and a row of U.
                let first = (0..n).map(|i| match axis {
                    0 => 2 * nn + layer * n + i,
                    1 => 2 * nn + i * n + n - 1 - layer,
                    _ => (n - 1 - layer) * n + i,
                } as u32);
                let begin = rings.len();
                rings.extend(first);
                for i in begin..begin + 7 * n {
                    rings.push(to[rings[i] as usize]);
                }
            }
        }
        let turns = (0..9 * (n - 1)).map(|k| {
            let (axis, cut, power) = (k / (3 * (n - 1)), k / 3 % (n - 1), k % 3);
            // The other side of a cut turns the other way for the same step.
            if cut < n / 2 { 18 * cut + 3 * axis + power } else { 18 * (n - 2 - cut) + 3 * (axis + 3) + power }
        });
        Direct { g, rings, turns: turns.map(|m| m as u16).collect() }
    }

    /// The pairs of neighbours of different colours, and by turn how many there are after it. `desk`: room for the rings.
    fn look(&self, f: &[u8], desk: &mut Vec<u8>, after: &mut [u16]) -> u16 {
        let n = self.g.n;
        let differ = |a: &[u8], b: &[u8]| -> u16 {
            let part = |(a, b): (&[u8], &[u8])| a.iter().zip(b).fold(0u8, |sum, (x, y)| sum + (x != y) as u8) as u16;
            a.chunks(255).zip(b.chunks(255)).map(part).sum()
        };
        desk.clear();
        desk.extend(self.rings.iter().map(|&i| f[i as usize]));
        let mut sum = 0u16;
        for (k, after) in after.chunks_exact_mut(3).enumerate() {
            let layer = k / (n - 1) * n + k % (n - 1);
            let (near, far) = (&desk[8 * n * layer..][..8 * n], &desk[8 * n * (layer + 1)..][..4 * n]);
            let now = differ(&near[..4 * n], far);
            (1..4).for_each(|power| after[power - 1] = differ(&near[(4 - power) * n..][..4 * n], far).wrapping_sub(now));
            sum += now;
        }
        after.iter_mut().for_each(|a| *a = a.wrapping_add(sum));
        sum
    }

    /// The pairs of neighbours of different colours.
    pub fn count(&self, f: &[u8]) -> usize {
        self.look(f, &mut Vec::new(), &mut vec![0; self.turns.len()]) as usize
    }

    /// The way back, if the cube looks like one that is not far from solved
    /// and `searches`, each wider than the one before, find it. Another run
    /// finds the same.
    pub fn solve(&self, f: &[u8], searches: usize) -> Option<Way> {
        let n = self.g.n;
        if n > LARGEST {
            return None;
        }
        // At random five in six are different.
        let pairs = self.count(f);
        if pairs >= 9 * n * (n - 1) {
            return None;
        }
        // Most ways are less than twice as long as the fewest turns that could part so many.
        let mut longest = 3 * pairs.div_ceil(4 * n) + 2;
        let mut width = (WIDTH * FULL * FULL / (n * n).max(FULL * FULL)).max(1);
        let mut best = None;
        for _ in 0..searches {
            match self.way(f, width, longest) {
                (Some(word), true) => return Some((word, true)),
                (Some(word), false) => {
                    longest = word.len() - 1;
                    best = Some(word);
                }
                // One more search after the last that found something, unless it had them all.
                (None, whole) => {
                    if whole || best.is_some() {
                        return best.map(|word| (word, whole));
                    }
                }
            }
            width *= WIDER;
        }
        best.map(|word| (word, false))
    }

    /// The first way that is found by keeping `width` cubes a level, of at
    /// most `longest` moves, and whether the search left out no cube that
    /// could have had one.
    fn way(&self, f: &[u8], width: usize, longest: usize) -> (Option<Vec<usize>>, bool) {
        let (size, turns, row) = (f.len(), self.turns.len(), 4 * self.g.n);
        let (mut states, mut whole) = (f.to_vec(), true);
        // Where the cubes of every level came from: the cube of the level before, times the turns, and the turn.
        let mut levels: Vec<Vec<u32>> = Vec::new();
        // The cubes of this level and of the two before: a turn that is taken back or joined with the last one leads to one of them.
        let mut seen: [Names; 3] = [Names::from_iter([name(f)]), Names::default(), Names::default()];
        while levels.len() < longest {
            let mut after = vec![0u16; states.len() / size * turns];
            after.par_chunks_mut(64 * turns).zip(states.par_chunks(64 * size)).for_each_init(Vec::new, |desk, (after, states)| {
                after.chunks_exact_mut(turns).zip(states.chunks_exact(size)).for_each(|(a, s)| {
                    self.look(s, desk, a);
                });
            });
            if let Some(k) = after.iter().position(|&a| a == 0) {
                return (Some(self.word(&levels, k)), whole);
            }
            // How many cubes have so many pairs, up to what the moves left can mend.
            let mut by = vec![0usize; (row * (longest - levels.len() - 1)).min(3 * size) + 1];
            after.iter().for_each(|&a| if let Some(b) = by.get_mut(a as usize) { *b += 1 });
            // All with fewer than `least`, and of those with as many a part, evenly.
            let (mut least, mut sum) = (0, 0);
            while least < by.len() && sum + by[least] <= width {
                sum += by[least];
                least += 1;
            }
            let (part, all) = (width - sum, by.get(least).copied().unwrap_or(0));
            whole &= all == 0;
            let mut met = 0;
            let chosen: Vec<u32> = (0..after.len()).filter(|&k| {
                let a = after[k] as usize;
                if a == least && all > 0 {
                    met += part;
                }
                let some = met >= all && all > 0;
                if some {
                    met -= all;
                }
                a < least || some
            }).map(|k| k as u32).collect();
            let mut next = vec![0u8; chosen.len() * size];
            let names: Vec<u64> = next.par_chunks_mut(size).zip(&chosen).with_min_len(64).map(|(to, &k)| {
                let from = &states[k as usize / turns * size..][..size];
                let places = self.g.move_src(self.turns[k as usize % turns] as usize);
                to.iter_mut().zip(places).for_each(|(to, &i)| *to = from[i as usize]);
                name(to)
            }).collect();
            seen.rotate_right(1);
            seen[0].clear();
            let mut level = Vec::with_capacity(chosen.len());
            for (i, &name) in names.iter().enumerate() {
                if !seen[1].contains(&name) && !seen[2].contains(&name) && seen[0].insert(name) {
                    next.copy_within(i * size..(i + 1) * size, level.len() * size);
                    level.push(chosen[i]);
                }
            }
            if level.is_empty() {
                return (None, whole);
            }
            next.truncate(level.len() * size);
            states = next;
            levels.push(level);
        }
        (None, whole)
    }

    /// The moves to the `k`-th place among the turns of the last level's cubes.
    fn word(&self, levels: &[Vec<u32>], k: usize) -> Vec<usize> {
        let turns = self.turns.len();
        let mut places = vec![k];
        for level in levels.iter().rev() {
            places.push(level[places[places.len() - 1] / turns] as usize);
        }
        places.iter().rev().map(|k| self.turns[k % turns] as usize).collect()
    }
}

/// A number for the stickers of a cube.
fn name(f: &[u8]) -> u64 {
    f.chunks(8).fold(0, |h: u64, c| {
        let x = c.iter().fold(0u64, |x, &b| x << 8 | b as u64);
        (h ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Turns that do not follow one of the same axis, always the same for a seed.
    fn scramble(g: &Geometry, moves: usize, seed: u64) -> Vec<usize> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut word: Vec<usize> = Vec::new();
        while word.len() < moves {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let m = (x >> 20) as usize % g.move_count();
            if word.last().is_none_or(|&last| last / 3 % 3 != m / 3 % 3) {
                word.push(m);
            }
        }
        word
    }

    #[test]
    fn what_a_turn_does_is_known_before_it_is_made() {
        for n in [4, 5, 6, 9, 21] {
            let g = Geometry::new(n);
            let d = Direct::new(&g);
            // Counted sticker by sticker.
            let pairs = |f: &[u8]| -> usize {
                let differ = |i: usize, j: usize| (f[i] != f[j]) as usize;
                (0..6 * n * n).map(|i| {
                    let (row, column) = (i / n % n, i % n);
                    (if column + 1 < n { differ(i, i + 1) } else { 0 }) + if row + 1 < n { differ(i, i + n) } else { 0 }
                }).sum()
            };
            assert_eq!(d.count(&g.solved()), 0);
            let mut f = g.solved();
            g.apply_seq(&mut f, &scramble(&g, 3 * n, n as u64));
            let mut after = vec![0; d.turns.len()];
            assert_eq!(d.look(&f, &mut Vec::new(), &mut after) as usize, pairs(&f));
            for (&m, &a) in d.turns.iter().zip(&after) {
                let mut y = f.clone();
                g.apply(&mut y, m as usize);
                assert_eq!(pairs(&y), a as usize, "{n}x{n}x{n} after {}", g.move_name(m as usize));
            }
        }
    }

    #[test]
    fn a_few_moves_are_taken_back_and_a_random_cube_is_told() {
        for n in 4..=12 {
            let g = Geometry::new(n);
            let d = Direct::new(&g);
            for moves in 1..=9 {
                let mut f = g.solved();
                g.apply_seq(&mut f, &scramble(&g, moves, (n * moves) as u64));
                let (word, shortest) = d.solve(&f, 2).expect("so few moves are found");
                assert!(word.len() <= moves && (shortest || moves > 3), "{n}x{n}x{n} after {moves} moves: {word:?}, {shortest}");
                g.apply_seq(&mut f, &word);
                assert!(g.is_solved(&f));
            }
            let mut f = g.solved();
            g.apply_seq(&mut f, &scramble(&g, 20 * n, n as u64));
            assert_eq!(d.solve(&f, 2), None);
        }
    }
}
