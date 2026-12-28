//! Two pairs of rows of a large cube formed in one search.
//!
//! `stage7` forms one pair of mirror orbits of obliques at a time. Here two
//! pairs of one ring, next to each other, are formed together as a 9x9x9
//! made of layers: the row is the outer pair, the inner pair and the t
//! centre, and only turns of three layers part the outer pair from the
//! inner one, only turns of four layers the inner pair from the t centre.
//! Each parting looks like the one a 7x7x7 has, so its tables serve here.

use crate::cube::Cube;
use crate::cuben::Geometry;
use crate::orbits::centre_orbits;
use crate::search::{beam_roots, fetch, Problem};
use crate::stage5::Stage5;
use crate::stage7::{Stage7, N_UD, OBL_A, OBL_B, T_IN, T_OUT, X_IN};
use crate::tables::BitPerm;

/// Obliques of the outer pair, the inner pair, the t centre, the inner and the outer mates.
const ROW: [usize; 5] = [1, 2, 3, 4, 5];

pub struct Stage9 {
    g: Geometry,
    facelet: [[usize; 24]; 11],
    perms: Vec<BitPerm>,
    /// Moves of the first and of the second axis.
    m2: Vec<u8>,
    m4: Vec<u8>,
    /// Second axis: x and t centres of the ring inside, then the row.
    mv: [Vec<u16>; 11],
}

#[inline(always)]
fn nibble(bytes: &[u8], i: usize) -> u32 {
    ((bytes[i >> 1] >> ((i & 1) * 4)) & 15) as u32
}

type Row = [u32; 5];

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Node {
    x: u16,
    t: u16,
    row: [u16; 5],
    /// The ring of the outer pair's column, staged before: its x centres, an
    /// oblique, its t centres and the other oblique. Turns of three layers
    /// against four can take it apart.
    ring: [u16; 4],
    /// Whether the wings of the inner and of the outer pair's layer are odd.
    odd: [bool; 2],
}

struct First<'a> {
    s: &'a Stage9,
    s7: &'a Stage7,
}

struct Second<'a> {
    s: &'a Stage9,
    s7: &'a Stage7,
    s5: &'a Stage5,
    free: bool,
}

impl Stage9 {
    pub fn new(s7: &Stage7) -> Stage9 {
        let g = Geometry::new(9);
        let all = centre_orbits(&g);
        let at = |cell: (usize, usize)| all.iter().position(|o| o.cell == cell).unwrap();
        let inner = [at((3, 3)), at((3, 4))];
        // A turn of the 7x7x7 of the outer three or of the inner two and the middle.
        for m in 0..72 {
            let (turn, depth) = (m % 18, m / 18);
            let shrunk = [0, 1, 1, 2][depth] * 18 + turn;
            let outer = [0, 1, 2, 2][depth] * 18 + turn;
            for (o, model, like) in [(inner[0], X_IN, shrunk), (inner[1], T_IN, shrunk), (3, T_OUT, shrunk), (2, OBL_A, shrunk), (4, OBL_B, shrunk), (1, OBL_A, outer), (5, OBL_B, outer)] {
                assert!(all[o].src[m] == s7.orbits[model].src[like], "orbit {o}, move {m}");
            }
        }
        let side = |f: usize| f != 1 && f != 4;
        let pick = |keep: &dyn Fn(usize, usize, usize) -> bool| -> Vec<u8> {
            (0..72u8).filter(|&m| keep(m as usize / 3 % 6, m as usize / 18 + 1, m as usize % 3)).collect()
        };
        let m2 = pick(&|f, layers, power| layers < 3 || !side(f) || power == 1);
        let m4 = pick(&|f, layers, power| if layers == 1 { side(f) } else { !side(f) || power == 1 });
        let order = [inner[0], inner[1], 1, 2, 3, 4, 5, at((2, 2)), at((2, 3)), at((2, 4)), at((2, 5))];
        let perms: Vec<BitPerm> = ROW.iter().map(|&o| BitPerm::from_src(&all[o].src)).collect();
        let mv = order.map(|o| {
            let perm = BitPerm::from_src(&all[o].src);
            (0..N_UD).flat_map(|r| m4.iter().map(move |&m| (r, m))).map(|(r, m)| s7.ranks.rank16[perm.apply(m, s7.ranks.unrank16[r] as u32) as usize]).collect()
        });
        Stage9 { facelet: order.map(|o| all[o].facelet), g, perms, m2, m4, mv }
    }

    fn mask(&self, k: usize, f: &[u8], axis: u8) -> u32 {
        self.facelet[k].iter().enumerate().fold(0, |m, (i, &at)| m | ((f[at] % 3 == axis) as u32) << i)
    }

    fn odd(&self, f: &[u8], layer: usize) -> bool {
        let sub = self.g.sub_facelets(f, &[0, layer, 8 - layer, 8]);
        Cube::from_facelets(&self.g.to_string(&sub)).unwrap().wing_parity() == 1
    }

    /// As `Stage7::rows`, for two pairs. Not `free`: the wings of both layers end even.
    #[allow(clippy::too_many_arguments)]
    pub fn rows(&self, s7: &Stage7, s5: &Stage5, pass: usize, cubes: &[(Vec<u8>, usize)], beam: usize, cap: usize, salt: u32, free: bool, more: usize) -> Vec<(usize, Vec<u8>)> {
        let all = &|_: &[u8]| true;
        if pass == 0 {
            let roots: Vec<(Row, usize)> = cubes.iter().map(|(f, late)| (std::array::from_fn(|k| self.mask(k + 2, f, 1)), *late)).collect();
            let p = First { s: self, s7 };
            return beam_roots(&p, &roots, |n| p.score(n), beam, cap, 60, salt, all, more);
        }
        let rank = |k: usize, f: &[u8]| s7.ranks.rank16[self.mask(k, f, 0) as usize];
        let roots: Vec<(Node, usize)> = cubes
            .iter()
            .map(|(f, late)| {
                let odd = if free { [false; 2] } else { [self.odd(f, 3), self.odd(f, 2)] };
                (Node { x: rank(0, f), t: rank(1, f), row: std::array::from_fn(|k| rank(k + 2, f)), ring: std::array::from_fn(|k| rank(k + 7, f)), odd }, *late)
            })
            .collect();
        let p = Second { s: self, s7, s5, free };
        beam_roots(&p, &roots, |n| p.score(n), beam, cap, 60, salt, all, more)
    }
}

impl First<'_> {
    /// The table of each parting, from the outside in, and where it is read.
    #[inline(always)]
    fn parts(&self, n: &Row) -> [(usize, u32); 4] {
        [(1, n[0] ^ n[1]), (1, n[1] ^ n[2]), (2, n[2] ^ n[3]), (2, n[3] ^ n[4])]
    }

    #[inline(always)]
    fn score(&self, n: &Row) -> u32 {
        self.parts(n).iter().map(|&(t, d)| self.s7.diff2[t][d as usize] as u32 * 64 + d.count_ones()).sum()
    }
}

impl Problem for First<'_> {
    type Node = Row;

    fn moves(&self) -> &[u8] {
        &self.s.m2
    }

    #[inline(always)]
    fn next(&self, n: &Row, k: usize) -> Row {
        std::array::from_fn(|i| self.s.perms[i].apply(self.s.m2[k], n[i]))
    }

    #[inline(always)]
    fn bound(&self, n: &Row) -> usize {
        self.parts(n).iter().map(|&(t, d)| self.s7.diff2[t][d as usize] as usize).max().unwrap()
    }

    fn done(&self, n: &Row) -> bool {
        self.solved(n)
    }

    #[inline(always)]
    fn solved(&self, n: &Row) -> bool {
        n[1..].iter().all(|&x| x == n[0])
    }

    #[inline(always)]
    fn prefetch(&self, n: &Row) {
        for (t, d) in self.parts(n) {
            fetch(&self.s7.diff2[t], d as usize);
        }
    }
}

impl Second<'_> {
    #[inline(always)]
    fn inner(&self, n: &Node) -> u32 {
        let d = |odd| self.s5.b_dist(n.x as usize, n.t as usize, odd) as u32;
        if self.free { d(false).min(d(true)) } else { d(n.odd[0]) }
    }

    /// What the ring of the outer pair's column needs to be staged again.
    #[inline(always)]
    fn ring(&self, n: &Node) -> u32 {
        let d = |odd| self.s5.b_dist(n.ring[0] as usize, n.ring[2] as usize, odd) as u32;
        if self.free { d(false).min(d(true)) } else { d(n.odd[1]) }
    }

    #[inline(always)]
    fn parts(&self, n: &Node) -> [(usize, usize); 9] {
        let r = n.row.map(|x| x as usize);
        let i = n.ring.map(|x| x as usize);
        [(1, r[0] * N_UD + r[1]), (1, r[1] * N_UD + r[2]), (2, r[2] * N_UD + r[3]), (2, r[3] * N_UD + r[4]), (0, r[0] * N_UD + r[4]), (0, r[1] * N_UD + r[3]), (1, i[1] * N_UD + i[2]), (2, i[2] * N_UD + i[3]), (0, i[1] * N_UD + i[3])]
    }

    #[inline(always)]
    fn score(&self, n: &Node) -> u32 {
        2 * self.inner(n) + 2 * self.ring(n) + self.parts(n).iter().map(|&(t, i)| nibble(&self.s7.pair4[t], i)).sum::<u32>()
    }
}

impl Problem for Second<'_> {
    type Node = Node;

    fn moves(&self) -> &[u8] {
        &self.s.m4
    }

    #[inline(always)]
    fn next(&self, n: &Node, k: usize) -> Node {
        let (w, m) = (self.s.m4.len(), self.s.m4[k]);
        let quarter = !self.free && m % 3 != 1;
        Node {
            x: self.s.mv[0][n.x as usize * w + k],
            t: self.s.mv[1][n.t as usize * w + k],
            row: std::array::from_fn(|i| self.s.mv[i + 2][n.row[i] as usize * w + k]),
            ring: std::array::from_fn(|i| self.s.mv[i + 7][n.ring[i] as usize * w + k]),
            odd: [n.odd[0] ^ (quarter && m >= 54), n.odd[1] ^ (quarter && m >= 36)],
        }
    }

    #[inline(always)]
    fn bound(&self, n: &Node) -> usize {
        self.parts(n).iter().map(|&(t, i)| nibble(&self.s7.pair4[t], i)).max().unwrap().max(self.inner(n)).max(self.ring(n)) as usize
    }

    fn done(&self, n: &Node) -> bool {
        self.solved(n)
    }

    #[inline(always)]
    fn solved(&self, n: &Node) -> bool {
        n.row[1..].iter().all(|&x| x == n.row[0]) && n.ring[1] == n.ring[2] && n.ring[2] == n.ring[3] && self.inner(n) == 0 && self.ring(n) == 0
    }

    #[inline(always)]
    fn prefetch(&self, n: &Node) {
        self.s5.b_fetch(n.x as usize, n.t as usize, n.odd[0]);
        self.s5.b_fetch(n.ring[0] as usize, n.ring[2] as usize, n.odd[1]);
        for (t, i) in self.parts(n) {
            fetch(&self.s7.pair4[t], i >> 1);
        }
    }
}
