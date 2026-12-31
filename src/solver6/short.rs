//! A short route for positions already close to the group used for the
//! inner reduction. Some such positions produce hundreds of easy-looking
//! but costly two-phase finishes. Probe the physical cube first.
use crate::cube::{inv_seq, skip_move};
use crate::cuben::Geometry;
use rayon::prelude::*;
use std::collections::HashMap;

type State = [u8; 216];
type Endings = HashMap<State, Vec<u8>>;

struct Search<'a> {
    g: &'a Geometry,
    corner: [usize; 3],
}

impl Search<'_> {
    // All six colours are fixed by the three stickers at one corner and
    // their opposites. This changes names only, so no move needs relabelling.
    fn key(&self, x: &State) -> State {
        let mut name = [0; 6];
        for (i, &pos) in self.corner.iter().enumerate() {
            let c = x[pos] as usize;
            name[c] = i as u8;
            name[(c + 3) % 6] = i as u8 + 3;
        }
        x.map(|c| name[c as usize])
    }

    fn step(&self, x: &State, m: u8) -> State {
        let src = self.g.move_src(m as usize);
        std::array::from_fn(|i| x[src[i] as usize])
    }

    fn back(&self, x: &State, path: &mut Vec<u8>, table: &mut Endings) {
        let key = self.key(x);
        if table.get(&key).is_none_or(|old| path.len() < old.len()) {
            table.insert(key, inv_seq(path));
        }
        if path.len() < 3 {
            for m in 0..54 {
                if path.last().is_some_and(|&prev| skip_move(prev, m)) {
                    continue;
                }
                path.push(m);
                self.back(&self.step(x, m), path, table);
                path.pop();
            }
        }
    }

    fn forward(
        &self,
        x: &State,
        left: usize,
        path: &mut Vec<u8>,
        table: &Endings,
    ) -> Option<Vec<u8>> {
        if left == 0 {
            let tail = table.get(&self.key(x))?;
            return Some(path.iter().chain(tail).copied().collect());
        }
        for m in 0..54 {
            if skip_move(*path.last().unwrap(), m) {
                continue;
            }
            path.push(m);
            if let Some(word) = self.forward(&self.step(x, m), left - 1, path, table) {
                return Some(word);
            }
            path.pop();
        }
        None
    }
}

pub(super) fn find(g: &Geometry, f: &[u8]) -> Option<Vec<u8>> {
    let x = f.try_into().ok()?;
    let mut corner = [0; 3];
    for i in 0..216 {
        let s = crate::api::check::sticker(6, i);
        if s.cubie == [5, 5, 5] {
            corner[s.face] = i;
        }
    }
    let search = Search { g, corner };
    let mut table = Endings::with_capacity(150_000);
    search.back(
        &g.solved().try_into().unwrap(),
        &mut Vec::with_capacity(3),
        &mut table,
    );
    if let Some(word) = table.get(&search.key(x)) {
        return Some(word.clone());
    }
    // A solution shorter than depth + 3 would have met at a smaller depth.
    for depth in 1..=4 {
        let result = (0u8..54).into_par_iter().find_map_first(|m| {
            search.forward(&search.step(x, m), depth - 1, &mut vec![m], &table)
        });
        if result.is_some() {
            return result;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_physical_paths_survive_colour_renaming() {
        let g = Geometry::new(6);
        for word in ["3Bw", "R2 D' 3Lw F", "3Uw2 Fw2 U' Rw2 3Fw2 B2 D"] {
            let moves = g.parse_moves(word).unwrap();
            let mut start = g.turned(&g.solved(), &[0, 2]);
            g.apply_seq(&mut start, &moves);
            let sol = find(&g, &start).unwrap();
            assert!(sol.len() <= moves.len());
            for m in sol {
                g.apply(&mut start, m as usize);
            }
            assert!(g.is_solved(&start));
        }
    }
}
