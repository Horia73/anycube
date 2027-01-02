//! The steps taken with a large cube so far: many cubes at once, each with
//! the turns that lead to it, and what the next step chooses among them.

use super::beam::Path;
use super::puzzle::{fold, KEYS};
use rayon::prelude::*;

/// A cube that a step ended with.
pub(super) struct End {
    /// Turns so far, less those of the shortest.
    pub(super) cost: u8,
    /// The cube that the step began from, and the turns since, as the whole cube numbers them.
    pub(super) parent: u32,
    pub(super) turns: Box<[u16]>,
}

/// Ends this much dearer than the cheapest are of no use, and a cost fits a byte.
pub(super) const DEAREST: usize = 100;

/// The steps that were taken from a cube, and the cubes they ended with. The next step begins from the last of them.
pub(super) struct Chain {
    /// Turns of the shortest so far.
    pub(super) least: usize,
    steps: Vec<Vec<End>>,
}

impl Chain {
    /// Nothing done yet.
    pub(super) fn new() -> Chain {
        Chain { least: 0, steps: vec![vec![End { cost: 0, parent: 0, turns: Box::new([]) }]] }
    }

    fn ends(&self) -> &[End] {
        &self.steps[self.steps.len() - 1]
    }

    /// Turns spent on the cubes that the next step begins from, less those of the shortest.
    pub(super) fn costs(&self) -> Vec<u8> {
        self.ends().iter().map(|e| e.cost).collect()
    }

    /// A step taken: its ends cost `low` and more, counted from the shortest cube it began from.
    pub(super) fn add(&mut self, ends: Vec<End>, low: usize) {
        self.steps.push(ends);
        self.least += low;
    }

    /// The turns to one of the cubes that the chain ends with.
    pub(super) fn word(&self, mut which: usize) -> Vec<usize> {
        let mut parts: Vec<&[u16]> = Vec::with_capacity(self.steps.len());
        for ends in self.steps.iter().rev() {
            parts.push(&ends[which].turns);
            which = ends[which].parent as usize;
        }
        parts.iter().rev().flat_map(|p| p.iter().map(|&m| m as usize)).collect()
    }
}

/// The cheapest way to every different state, at most `most` of them, the cheapest first.
pub(super) fn different<W: Sync>(paths: &[Path<W>], most: usize, key: impl Fn(&Path<W>) -> u64 + Sync) -> Vec<u32> {
    let mut all: Vec<(u64, u8, u32)> = paths.par_iter().enumerate().with_min_len(256).map(|(i, p)| (key(p), p.cost, i as u32)).collect();
    all.par_sort_unstable();
    all.dedup_by_key(|x| x.0);
    all.par_sort_unstable_by_key(|x| (x.1, x.2));
    all.truncate(most);
    all.into_iter().map(|x| x.2).collect()
}

/// A number for a way, different for different ones. In what order turns of one axis come makes no difference.
pub(super) fn trail<W: AsRef<[u8]>>(p: &Path<W>, moves: &[[u8; 3]]) -> u64 {
    let (mut h, mut run, mut axis) = (p.start as u64 + 1, 0u64, 3);
    for &m in p.turns() {
        let now = moves[m as usize][0] % 3;
        if now != axis {
            (h, run, axis) = (fold(h ^ run, KEYS[0]), 0, now);
        }
        run = run.wrapping_add((m as u64 + 1).wrapping_mul(KEYS[1]).rotate_left(23).wrapping_mul(KEYS[2]));
    }
    fold(h ^ run, KEYS[0])
}

/// A word of a step: its cost, the cube it begins from, and its turns (face, layers, power) on the small cube that the step is about.
pub(super) type Word = (u8, u32, Vec<[u8; 3]>);

/// The number of a turn of the whole cube.
pub(super) fn number(face: usize, width: usize, power: usize) -> u16 {
    ((face + 6 * (width - 1)) * 3 + power - 1) as u16
}

/// The ends that words lead to when the cube inside is layer `a` and those further in. Its turns of one layer are the same for it with any
/// width up to `a`, so each word stands for very many: up to `most` cubes together, as many for one word as for another.
pub(super) fn widths(words: &[Word], a: usize, most: usize) -> Vec<End> {
    let each = (most / words.len().max(1)).max(1);
    words
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, (cost, parent, turns))| {
            let free = turns.iter().filter(|t| t[1] == 1).count() as u32;
            let all = (a as u64).checked_pow(free).unwrap_or(u64::MAX);
            (0..all.min(each as u64)).map(move |k| {
                // All of them, or some drawn at random, always the same ones.
                let mut which = if all <= each as u64 { k } else { ((i as u64) << 32 | k).wrapping_mul(KEYS[0]).rotate_left(31).wrapping_mul(KEYS[1]) >> 8 };
                let word = turns.iter().map(|&[face, layers, power]| {
                    let mut width = layers as usize + a - 1;
                    if layers == 1 {
                        width = 1 + (which % a as u64) as usize;
                        which /= a as u64;
                    }
                    number(face as usize, width, power as usize)
                });
                End { cost: *cost, parent: *parent, turns: word.collect() }
            })
        })
        .collect()
}

/// A step that was done: what it is, the size of the cube it was about, the fewest turns from the scrambled cube to its end, and the
/// seconds it took.
#[derive(Debug, Clone)]
pub struct Done {
    pub what: &'static str,
    pub size: usize,
    pub turns: usize,
    pub seconds: f64,
}

/// What the steps of a solution came to.
#[derive(Default, Debug, Clone)]
pub struct Said {
    pub steps: Vec<Done>,
    /// States the networks were asked about.
    pub asked: usize,
}

impl Said {
    /// The turns of every kind of step; together they are those of the solution.
    pub fn parts(&self) -> Vec<(&'static str, usize)> {
        let (mut out, mut before): (Vec<(&'static str, usize)>, usize) = (Vec::new(), 0);
        for s in &self.steps {
            match out.iter_mut().find(|p| p.0 == s.what) {
                Some(p) => p.1 += s.turns - before,
                _ => out.push((s.what, s.turns - before)),
            }
            before = s.turns;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(start: u32, cost: u8, turns: &[u8]) -> Path {
        let mut p = Path { cost, start, length: turns.len() as u8, word: [0; super::super::beam::LONGEST] };
        p.word[..turns.len()].copy_from_slice(turns);
        p
    }

    #[test]
    fn ways_are_told_apart_but_not_by_the_order_of_turns_of_one_axis() {
        // U, D, R and L as turns 0 to 3.
        let moves = [[0, 1, 1], [3, 1, 1], [1, 1, 1], [4, 1, 1]];
        let key = |p: &Path| trail(p, &moves);
        assert_eq!(key(&path(0, 4, &[0, 1, 2, 3])), key(&path(0, 4, &[1, 0, 3, 2])));
        let all = [path(0, 2, &[0, 2]), path(0, 2, &[2, 0]), path(1, 2, &[0, 2]), path(0, 3, &[0, 2, 1]), path(0, 3, &[0, 1, 2]), path(0, 1, &[0]), path(0, 2, &[0, 0])];
        let mut keys: Vec<u64> = all.iter().map(key).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), all.len());
        // The cheapest of those that are the same, and the cheapest first.
        let some = [path(0, 5, &[0, 1]), path(0, 4, &[1, 0]), path(0, 3, &[2])];
        assert_eq!(different(&some, 9, key), [2, 1]);
    }

    #[test]
    fn a_word_stands_for_turns_of_any_width_up_to_the_cube_inside() {
        // U, 2R2 and F' of a cube whose second layer is the third of the whole: 3 widths for each of the two turns of one layer.
        let words = [(1, 7, vec![[0, 1, 1], [1, 2, 2], [2, 1, 3]])];
        let ends = widths(&words, 3, 100);
        let mut all: Vec<Vec<u16>> = ends.iter().map(|e| e.turns.to_vec()).collect();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 9);
        assert!(ends.iter().all(|e| (e.cost, e.parent, e.turns[1]) == (1, 7, number(1, 4, 2))));
        assert_eq!(widths(&words, 3, 5).len(), 5);
        // Together as many as are wanted, from every word as many.
        assert_eq!(widths(&[words[0].clone(), words[0].clone()], 3, 8).len(), 8);
    }

    #[test]
    fn a_chain_knows_the_turns_to_its_ends() {
        let end = |cost, parent, turns: &[u16]| End { cost, parent, turns: turns.into() };
        let mut chain = Chain::new();
        chain.add(vec![end(0, 0, &[1, 2]), end(1, 0, &[3, 4, 5])], 2);
        chain.add(vec![end(2, 1, &[6]), end(0, 0, &[7])], 1);
        assert_eq!((chain.least, chain.costs()), (3, vec![2, 0]));
        assert_eq!((chain.word(0), chain.word(1)), (vec![3, 4, 5, 6], vec![1, 2, 7]));
    }
}
