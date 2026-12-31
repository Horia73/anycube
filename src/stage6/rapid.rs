//! Finish the second centre axis from both remaining colour assignments.
//! Exact reverse witnesses keep different full states even when the last
//! few turns would collapse to the same reduced centre coordinates.
use super::{inv_move, Node34, Stage5, Stage6, Staged6, Step34, Wide, N_UD, OBL_A, X_OUT};
use crate::search::{beam_roots, Problem};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::OnceLock;

impl Stage6 {
    pub(crate) fn rapid_centres(
        &self,
        s5: &Stage5,
        f: &[u8],
        wide: &Wide,
    ) -> Vec<(Vec<u8>, Vec<u8>)> {
        let frames: [&[usize]; 3] = [&[], &[1], &[2]];
        let mut cubes = Vec::new();
        for turns in self.g.holds().iter().take(3) {
            let map = self.g.frame_moves(turns);
            let mut name = [0; 6];
            for i in 0..6 {
                name[map[3 * i] / 3] = i as u8;
            }
            let renamed: Vec<_> = f.iter().map(|&c| name[c as usize]).collect();
            for frame in frames {
                cubes.push((self.g.turned(&renamed, frame), 0));
            }
        }
        let paths = self.rows(0, &cubes, wide.first, 512, 2);
        let mut seen = std::collections::HashSet::new();
        let mut starts = Vec::new();
        for (root, moves) in paths {
            let mut cube = cubes[root].0.clone();
            for &m in &moves {
                self.g.apply(&mut cube, m as usize);
            }
            if seen.insert(cube.clone()) {
                starts.push((
                    Staged6 {
                        lens: [moves.len(), 0, 0],
                        moves,
                    },
                    cube,
                    root % 3,
                ));
            }
        }
        starts.sort_by_cached_key(|(st, cube, _)| {
            let d = s5.a_close(self.mask(X_OUT, cube, 1), self.mask(OBL_A, cube, 1));
            (st.moves.len() + d as usize, st.moves.len())
        });
        starts.truncate(wide.width);
        let mut axis = self.stage_from(s5, starts, wide, 1..2);
        // Either choice of the remaining U/F colours is still available.
        let mut swap = [0; 6];
        for (i, c) in self
            .g
            .frame_moves(&[0])
            .iter()
            .step_by(3)
            .take(6)
            .enumerate()
        {
            swap[i] = (c / 3) as u8;
        }
        let mut renamed: Vec<_> = axis
            .iter()
            .map(|(st, f, i)| {
                (
                    st.clone(),
                    f.iter().map(|&c| swap[c as usize]).collect::<Vec<_>>(),
                    *i,
                )
            })
            .collect();
        axis.append(&mut renamed);
        axis.sort_by_key(|c| c.0.moves.len());
        if axis.is_empty() {
            return vec![];
        }
        let root_cost = axis[0].0.moves.len();
        let groups = (wide.width / 16).clamp(1, 4).min(axis.len());
        let found: Vec<_> = (0..groups)
            .into_par_iter()
            .flat_map_iter(|j| {
                let roots: Vec<_> = axis
                    .iter()
                    .skip(j)
                    .step_by(groups)
                    .map(|(c, f, _)| (self.root34(f), c.moves.len() - root_cost))
                    .collect();
                self.last_axis(s5, &roots, wide.beam)
                    .into_iter()
                    .map(move |(i, path)| (j + i * groups, path))
            })
            .collect();
        seen.clear();
        let mut out = Vec::new();
        for (i, word) in found {
            let (st, start, frame) = &axis[i];
            let mut f = start.clone();
            for &m in &word {
                self.g.apply(&mut f, m as usize);
            }
            if !seen.insert(f.clone()) {
                continue;
            }
            let turns = frames[*frame];
            let map = self.g.frame_moves(turns);
            let moves = st
                .moves
                .iter()
                .chain(word.iter())
                .map(|&m| map[m as usize] as u8)
                .collect::<Vec<_>>();
            out.push((moves, self.g.held(&f, &turns.repeat(3))));
        }
        out.sort_by_key(|x| x.0.len());
        out.truncate(wide.width * 4);
        out
    }
}
struct LastAxis<'a> {
    base: Step34<'a>,
    tail: &'a HashMap<Node34, u32>,
}
impl LastAxis<'_> {
    // Node34 captures all centre positions and both parity signs required
    // by this phase. One shortest suffix per state fits in five 6-bit fields.
    fn reverse(p: &Step34) -> HashMap<Node34, u32> {
        let root = p.s.root34(&p.s.g.solved());
        let mut tail = HashMap::from([(root, 0)]);
        let mut level = vec![(root, 0)];
        for _ in 0..5 {
            let mut next = Vec::new();
            for (n, path) in level {
                for (i, &m) in p.moves().iter().enumerate() {
                    let child = p.next(&n, i);
                    if let std::collections::hash_map::Entry::Vacant(slot) = tail.entry(child) {
                        let w = (path << 6) | (inv_move(m) as u32 + 1);
                        slot.insert(w);
                        next.push((child, w));
                    }
                }
            }
            level = next;
        }
        tail
    }
}
impl Problem for LastAxis<'_> {
    type Node = Node34;
    fn moves(&self) -> &[u8] {
        self.base.moves()
    }
    fn next(&self, n: &Node34, k: usize) -> Node34 {
        self.base.next(n, k)
    }
    fn bound(&self, n: &Node34) -> usize {
        self.base.bound(n).saturating_sub(5)
    }
    fn done(&self, n: &Node34) -> bool {
        self.tail.contains_key(n)
    }
    fn prefetch(&self, n: &Node34) {
        self.base.prefetch(n);
    }
}
impl Stage6 {
    fn last_axis(
        &self,
        s5: &Stage5,
        roots: &[(Node34, usize)],
        beam: usize,
    ) -> Vec<(usize, Vec<u8>)> {
        let base = Step34 { s: self, s5 };
        static LOOKUP: OnceLock<HashMap<Node34, u32>> = OnceLock::new();
        let tail = LOOKUP.get_or_init(|| LastAxis::reverse(&base));
        let p = LastAxis { base, tail };
        let score = |n: &Node34| {
            let (x, a, b, o) = (n.x as usize, n.a as usize, n.b as usize, n.o as usize);
            2 * self.in_ud[x * 2 + (n.odd & 1) as usize] as u32
                + 2 * self.obl_ud[a * N_UD + b] as u32
                + s5.b_dist(o, a, n.odd & 2 != 0) as u32
                + s5.b_dist(o, b, n.odd & 2 != 0) as u32
        };
        let found = beam_roots(&p, roots, score, beam, 96, 18, 0, &|_| true, 2);
        let mut out = Vec::new();
        for (i, mut path) in found {
            let n = path.iter().fold(roots[i].0, |n, m| {
                p.next(&n, p.moves().iter().position(|v| v == m).unwrap())
            });
            let mut word = tail[&n];
            while word != 0 {
                path.push((word & 63) as u8 - 1);
                word >>= 6;
            }
            out.push((i, path));
        }
        out
    }
}
