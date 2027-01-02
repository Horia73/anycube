//! The pairing phase of the 4x4x4 with a closer bound: the exact number of
//! moves to pair the twelve dedges and solve the U and D centres together,
//! and, by turning the cube, the same with the F and B centres.
//!
//! The pairing permutation alone (239.5 million states) and the centres alone
//! say little about a position that needs both. Together with one pair of
//! centre faces (35 patterns up to swapping the two colours) and the parity
//! of the phase there are 1.7e10 states, 4.3e9 up to the three half turns of
//! the cube: two bits each, distances modulo 3, 1.1 GB. (Arhan Chaudhary's
//! eggg-solver does the same; this is an implementation of the idea only.)
//!
//! A row of the table is a pairing permutation: the class of what the four
//! slots of the middle layer hold, and the arrangement of the other eight.
//! Its 70 states are filled 70 at a time.

use crate::cube::{skip_move, tables as cube_tables};
use crate::far3::v::{self, Any, Way, V};
use crate::search::{fetch, fetch_at};
use crate::solver::tail::{self, Tail};
use crate::tables::{load_or_gen, p3_flips_parity, sigma_rank, table_dir, Bytes, Tabs, P3_MOVES};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

const ROWS: usize = 20_160;
const WORDS: usize = 9;
const MOVES: usize = P3_MOVES.len();
/// The exact table gives way to sweeps over all rows from this distance on.
const SWEEP: usize = 7;

/// One way of looking at the cube: as it is, or turned so that the F and B
/// centres take the place of the U and D ones.
struct View {
    low: [[u8; 16]; MOVES],
    high: [[u8; 16]; MOVES],
    /// Centre pattern after each move.
    pattern: [[u8; MOVES]; 35],
}

pub struct Pair4 {
    table: Bytes,
    views: [View; 2],
    /// Slots of the cube as the second view names them, and back.
    other: [[u8; 16]; 2],
    /// Where the second view has the centres of F and B.
    from_fb: [u8; 8],
    /// The half turns of the cube on slots and on centre patterns.
    half: [[u8; 16]; 4],
    half_pattern: [[u8; 35]; 4],
    /// By the four values in the middle layer: class, and half turn to its first member.
    class: Vec<u32>,
    reps: Vec<[u8; 4]>,
    /// Per class, the rank of each other value among those not in the middle layer.
    rest: Vec<[u8; 16]>,
    first4: Vec<u16>,
    last4: Vec<u8>,
    pattern_of: [u8; 256],
}

/// A position of the phase.
#[derive(Clone, Copy)]
struct At {
    s: [V; 2],
    p: [u8; 2],
    parity: u8,
    /// Exact distance of each view; before `settle` it may be three or six more.
    d: [u8; 2],
    mask: u32,
}

/// No pairing that is asked for is longer.
pub(crate) const LONGEST: usize = 26;

/// A pairing that has begun: where it has got to and by which moves, and how many are left.
#[derive(Clone, Copy)]
pub(crate) struct Part {
    at: At,
    left: usize,
    made: usize,
    /// The move before the next one, of this phase or the one before; 255 for none.
    last: u8,
    moves: [u8; LONGEST],
}

impl Part {
    /// No fewer moves finish the phase.
    pub fn bound(&self) -> usize {
        self.at.d[0].max(self.at.d[1]) as usize
    }

    /// The same with so many moves left.
    pub fn with(self, left: usize) -> Part {
        Part { left, ..self }
    }
}

/// What a walk to the goal needs on its way.
struct Walk<'a> {
    t: &'a Tabs,
    tail: &'a Tail,
    moves: [u8; LONGEST],
    steps: u32,
    over: bool,
    stop: &'a dyn Fn() -> bool,
    found: &'a mut dyn FnMut(&[u8]),
}

/// How a symmetry of the cube, given by where it sends the faces, moves `n`
/// places that `src` permutes: a place is known by the layers it is in.
fn places(faces: [usize; 6], src: &[[u8; 24]]) -> [u8; 24] {
    let layers = |p: usize| -> [bool; 12] {
        std::array::from_fn(|l| {
            let outer = src[3 * (l % 6)][p] as usize != p;
            if l < 6 { outer } else { !outer && src[18 + 3 * (l % 6)][p] as usize != p }
        })
    };
    std::array::from_fn(|p| {
        let a = layers(p);
        let mut to = [false; 12];
        for l in 0..12 { to[faces[l % 6] + l / 6 * 6] = a[l]; }
        (0..24).find(|&q| layers(q) == to).unwrap() as u8
    })
}

fn wide(x: impl Fn(usize) -> u8) -> [u8; 16] {
    std::array::from_fn(|i| if i < 12 { x(i) } else { i as u8 })
}

fn bytes(a: V) -> [u8; 16] {
    let (x, y) = v::halves(a);
    let mut out = [0; 16];
    out[..8].copy_from_slice(&x.to_le_bytes());
    out[8..].copy_from_slice(&y.to_le_bytes());
    out
}

impl Pair4 {
    pub fn load(t: &Tabs) -> Pair4 {
        let ct = cube_tables();
        // Faces U R F D L B. The half turns of the cube, and a symmetry that swaps U/D with F/B
        // and keeps the two kinds of wing apart.
        let turns = [[0, 1, 2, 3, 4, 5], [3, 1, 5, 0, 4, 2], [0, 4, 5, 3, 1, 2], [3, 4, 2, 0, 1, 5]];
        let wings = turns.map(|f| places(f, &ct.ep_src));
        let centres = turns.map(|f| places(f, &ct.ct_src));
        for w in &wings {
            for s in 0..12 { assert!(w[s] < 12 && w[s + 12] == w[s] + 12, "half turns of the cube keep the wing halves"); }
        }
        let quarter = [[2, 1, 0, 5, 4, 3], [2, 4, 0, 5, 1, 3], [2, 1, 3, 5, 4, 0], [2, 4, 3, 5, 1, 0]].into_iter()
            .find(|&f| places(f, &ct.ep_src)[..12].iter().all(|&q| q < 12)).expect("one of them keeps the wing halves");
        let (side, seen) = (places(quarter, &ct.ep_src), places(quarter, &ct.ct_src));
        // A reflection reverses the turns. It is one if the faces U R F are taken to a left-handed corner.
        let right = |f: [usize; 6]| {
            let axis = |x: usize| (x % 3, if x < 3 { 1i32 } else { -1 });
            let ((a, sa), (b, sb), (c, sc)) = (axis(f[0]), axis(f[1]), axis(f[2]));
            sa * sb * sc * if (a + 1) % 3 == b && (b + 1) % 3 == c { 1 } else { -1 } > 0
        };
        let renamed = |m: u8| {
            let (layer, turn) = (m as usize / 3, m % 3);
            let to = quarter[layer % 6] + layer / 6 * 6;
            // Phase 3 writes its wide half turns on U, R and F; the opposite side does the same up to a turn of the cube.
            (to * 3) as u8 + if right(quarter) { turn } else { 2 - turn }
        };
        // Patterns of four of eight centres, up to swapping the colours.
        let mut pattern_of = [255u8; 256];
        let mut pattern = Vec::new();
        for x in 0..256usize {
            if x.count_ones() == 4 && pattern_of[x] == 255 {
                pattern_of[x] = pattern.len() as u8;
                pattern_of[255 - x] = pattern.len() as u8;
                pattern.push(x as u8);
            }
        }
        assert_eq!(pattern.len(), 35);
        let on = |map: &dyn Fn(usize) -> usize, x: u8| (0..8).filter(|&p| x >> p & 1 != 0).fold(0usize, |a, p| a | 1 << map(p));
        let half_pattern = std::array::from_fn(|g| std::array::from_fn(|i| pattern_of[on(&|p| centres[g][p] as usize, pattern[i])]));
        let view = |names: &dyn Fn(u8) -> u8| {
            let m: Vec<usize> = P3_MOVES.iter().map(|&m| names(m) as usize).collect();
            let mut out = View { low: [[0; 16]; MOVES], high: [[0; 16]; MOVES], pattern: [[0; MOVES]; 35] };
            for (k, &m) in m.iter().enumerate() {
                let src = &ct.ep_src[m];
                out.low[k] = wide(|s| src[s]);
                let mut back = [0u8; 12];
                for s in 0..12 { back[src[s + 12] as usize - 12] = s as u8; }
                out.high[k] = wide(|s| back[s]);
                for (i, &x) in pattern.iter().enumerate() {
                    let y = t.bp.apply(m as u8, x as u32);
                    assert!(y < 256, "the phase keeps centres on their axis");
                    out.pattern[i][k] = pattern_of[y as usize];
                }
            }
            out
        };
        let views = [view(&|m| m), view(&renamed)];
        let mut back = [0u8; 12];
        for s in 0..12 { back[side[s] as usize] = s as u8; }
        // Classes of the four values in the middle layer, which the half turns keep as a set.
        for w in &wings { assert!((8..12).all(|s| (8..12).contains(&w[s]))); }
        let mut class = vec![u32::MAX; 1 << 16];
        let (mut reps, mut rest) = (Vec::new(), Vec::new());
        let code = |v: &[u8; 4]| (0..4).fold(0usize, |a, i| a | (v[i] as usize) << (4 * i));
        for x in 0..1usize << 16 {
            let v: [u8; 4] = std::array::from_fn(|i| (x >> (4 * i) & 15) as u8);
            if class[x] != u32::MAX || v.iter().any(|&a| a >= 12) || (0..4).any(|i| (0..i).any(|j| v[i] == v[j])) { continue; }
            for (g, w) in wings.iter().enumerate() {
                // What the class's first member looks like after the half turn; the same turn takes it back.
                let mut y = [0u8; 4];
                for i in 0..4 { y[w[8 + i] as usize - 8] = w[v[i] as usize]; }
                if class[code(&y)] == u32::MAX { class[code(&y)] = (reps.len() as u32) << 2 | g as u32; }
            }
            let mut r = [0u8; 16];
            for (n, a) in (0..12u8).filter(|a| !v.contains(a)).enumerate() { r[a as usize] = n as u8; }
            reps.push(v);
            rest.push(r);
        }
        let digits = |x: usize| -> [usize; 4] { std::array::from_fn(|i| x >> (3 * i) & 7) };
        let (mut first4, mut last4) = (vec![u16::MAX; 4096], vec![0u8; 4096]);
        let mut n = 0;
        for a in 0..8 { for b in 0..8 { for c in 0..8 { for d in 0..8 {
            let v = [a, b, c, d];
            if (0..4).any(|i| (0..i).any(|j| v[i] == v[j])) { continue; }
            first4[a | b << 3 | c << 6 | d << 9] = n;
            n += 1;
        } } } }
        assert_eq!(n, 1680);
        for (x, r) in last4.iter_mut().enumerate() {
            let v = digits(x);
            let smaller = |i: usize| (i + 1..4).filter(|&j| v[j] < v[i]).count();
            *r = (3 * smaller(0) + smaller(1)) as u8;
        }
        let mut pair = Pair4 {
            table: Bytes::Owned(Vec::new()), views, other: [wide(|s| side[s]), wide(|s| back[s])],
            from_fb: std::array::from_fn(|i| seen[8 + i]),
            half: std::array::from_fn(|g| wide(|s| wings[g][s])), half_pattern, class, reps, rest, first4, last4, pattern_of,
        };
        assert!(pair.from_fb.iter().all(|&p| p < 8), "the second view has F and B where U and D were");
        let size = pair.reps.len() * ROWS * WORDS * 2;
        pair.table = load_or_gen(&table_dir().join("pairing-centres.bin"), size, || pair.generate(&pattern));
        pair
    }

    /// Reads the table through, so that no search waits for the disk.
    pub fn warm(&self) {
        self.table.touch();
    }

    /// Row of the table, and the half turn that leads there.
    #[inline(always)]
    fn row<W: Way>(&self, s: V) -> (usize, usize) {
        let x = v::halves(s).1;
        let x = (x | x >> 4) & 0x00FF_00FF;
        let c = self.class[((x | x >> 8) & 0xFFFF) as usize] as usize;
        let (c, g) = (c >> 2, c & 3);
        let h = v::load(&self.half[g]);
        let s = W::pick(h, W::pick(s, h));
        let x = v::halves(W::pick(v::load(&self.rest[c]), s)).0;
        let x = (x | x >> 5) & 0x003F_003F_003F_003F;
        let x = (x | x >> 10) & 0x0000_0FFF_0000_0FFF;
        let n = self.first4[(x & 0xFFF) as usize] as usize * 12 + self.last4[(x >> 32) as usize] as usize;
        (c * ROWS + n, g)
    }

    /// Place of a state: byte of its row and bit.
    #[inline(always)]
    fn place<W: Way>(&self, s: V, pattern: u8, parity: u8) -> (usize, usize) {
        let (r, g) = self.row::<W>(s);
        (r * WORDS * 2, parity as usize * 35 + self.half_pattern[g][pattern as usize] as usize)
    }

    #[inline(always)]
    fn read(&self, (at, bit): (usize, usize)) -> u8 {
        let b = |k: usize| self.table[at + (k >> 3)] >> (k & 7) & 1;
        b(bit) | b(bit + 70) << 1
    }

    #[inline(always)]
    fn turned<W: Way>(&self, view: usize, k: usize, s: V) -> V {
        let w = &self.views[view];
        W::pick(v::load(&w.high[k]), W::pick(s, v::load(&w.low[k])))
    }

    /// A pairing with no moves left yet, and a lower bound for it. The cube is as `sigma_of`,
    /// `ct3_mask` and `ct3_parity` say it; `last` is the last move of the first two phases (255: none).
    pub(crate) fn start(&self, t: &Tabs, sigma: &[u8; 12], mask: u32, parity: u8, last: u8) -> Part {
        let (to, back) = (&self.other[0], &self.other[1]);
        let s = [wide(|i| sigma[i]), wide(|i| to[sigma[back[i] as usize] as usize])].map(|s| v::load(&s));
        let fb = (0..8).filter(|&i| mask >> (8 + i) & 1 != 0).fold(0usize, |a, i| a | 1 << self.from_fb[i]);
        let p = [self.pattern_of[(mask & 255) as usize], self.pattern_of[fb]];
        // No view has less than the pairing alone, and the table has the rest of a division by three.
        let least = t.sigma[sigma_rank(sigma)];
        let at = [0, 1].map(|w| self.place::<Any>(s[w], p[w], parity));
        let d = at.map(|at| least + (self.read(at) + 3 - least % 3) % 3);
        Part { at: At { s, p, parity, d, mask }, left: 0, made: 0, last, moves: [0; LONGEST] }
    }

    /// The same with exact distances, found by walking down to the goal. It takes as long as a
    /// few dozen positions of the search, so only for what the first bound leaves.
    pub(crate) fn settle(&self, part: Part) -> Part {
        let a = part.at;
        Part { at: At { d: [0, 1].map(|w| self.distance(w, a.s[w], a.p[w], a.parity)), ..a }, ..part }
    }

    fn distance(&self, view: usize, mut s: V, mut p: u8, mut parity: u8) -> u8 {
        let goal = self.pattern_of[0x0F];
        let solved = |s: V| bytes(s)[..12].iter().enumerate().all(|(i, &x)| x as usize == i);
        let mut n = 0;
        while !(parity == 0 && p == goal && solved(s)) {
            let want = (self.read(self.place::<Any>(s, p, parity)) + 2) % 3;
            (s, p, parity) = (0..MOVES).map(|k| (self.turned::<Any>(view, k, s), self.views[view].pattern[p as usize][k], parity ^ p3_flips_parity(P3_MOVES[k]) as u8))
                .find(|&(s, p, q)| self.read(self.place::<Any>(s, p, q)) == want).expect("a move leads closer");
            n += 1;
        }
        n
    }

    /// The positions one move further from which the moves then left may be enough.
    #[inline(always)]
    fn kids(&self, t: &Tabs, a: &At, len: usize, last: u8, first: bool, kids: &mut [(u8, At); MOVES]) -> usize {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("ssse3") {
            #[target_feature(enable = "ssse3")]
            fn fast(pair: &Pair4, t: &Tabs, a: &At, len: usize, last: u8, first: bool, kids: &mut [(u8, At); MOVES]) -> usize {
                pair.kids_by::<v::Ssse3>(t, a, len, last, first, kids)
            }
            // This processor has them.
            return unsafe { fast(self, t, a, len, last, first, kids) };
        }
        self.kids_by::<Any>(t, a, len, last, first, kids)
    }

    #[inline(always)]
    fn kids_by<W: Way>(&self, t: &Tabs, a: &At, len: usize, last: u8, first: bool, kids: &mut [(u8, At); MOVES]) -> usize {
        let left = (len - 1) as u8;
        let mut at = [(0usize, 0usize); MOVES];
        let mut n = 0;
        for (k, &m) in P3_MOVES.iter().enumerate() {
            // Turns of one axis have an order, but not across the border of the two phases.
            if last != 255 && skip_move(last, m) && (!first || last / 3 == m / 3) { continue; }
            // A last face turn belongs to the 3x3x3, and so does one that the last wide turn commutes with.
            if len == 1 && (m < 18 || (!first && last < 18 && last / 3 % 3 == m / 3 % 3)) { continue; }
            let mask = t.bp.apply(m, a.mask);
            let parity = a.parity ^ p3_flips_parity(m) as u8;
            if t.ct3[t.ct3_index(mask, parity)] > left { continue; }
            let s = self.turned::<W>(0, k, a.s[0]);
            let p = self.views[0].pattern[a.p[0] as usize][k];
            at[n] = self.place::<W>(s, p, parity);
            fetch(&self.table, at[n].0 + (at[n].1 >> 3));
            kids[n] = (k as u8, At { s: [s, a.s[1]], p: [p, a.p[1]], parity, d: a.d, mask });
            n += 1;
        }
        // The table has the distance modulo three, and a move changes it by one at most.
        let next = |d: u8, r: u8| d + (r + 3 - (d + 2) % 3) % 3 - 1;
        let mut kept = 0;
        for i in 0..n {
            let (k, mut b) = kids[i];
            b.d[0] = next(a.d[0], self.read(at[i]));
            if b.d[0] > left { continue; }
            b.s[1] = self.turned::<W>(1, k as usize, a.s[1]);
            b.p[1] = self.views[1].pattern[a.p[1] as usize][k as usize];
            at[kept] = self.place::<W>(b.s[1], b.p[1], b.parity);
            fetch(&self.table, at[kept].0 + (at[kept].1 >> 3));
            kids[kept] = (k, b);
            kept += 1;
        }
        n = 0;
        for i in 0..kept {
            let (k, mut b) = kids[i];
            b.d[1] = next(a.d[1], self.read(at[i]));
            if b.d[1] > left { continue; }
            kids[n] = (P3_MOVES[k as usize], b);
            n += 1;
        }
        n
    }

    /// Cuts a pairing by its next moves into ones with no more than `most` left, or until there are at least `enough` of them.
    pub(crate) fn split(&self, t: &Tabs, part: Part, most: usize, enough: usize) -> Vec<Part> {
        let mut parts = vec![part];
        while parts.len() < enough && parts.first().is_some_and(|p| p.left > most) {
            parts = parts.iter().flat_map(|p| {
                let mut kids = [(0, p.at); MOVES];
                let n = self.kids(t, &p.at, p.left, p.last, p.made == 0, &mut kids);
                kids.into_iter().take(n).map(|(m, at)| {
                    let mut moves = p.moves;
                    moves[p.made] = m;
                    Part { at, left: p.left - 1, made: p.made + 1, last: m, moves }
                })
            }).collect();
        }
        parts
    }

    /// Gives `found` the moves of every pairing that is done, with a wide turn, in exactly the
    /// moves that `part` has left; those it began with come first. Ends early when told to `stop`.
    pub(crate) fn finish(&self, t: &Tabs, tail: &Tail, part: &Part, stop: &dyn Fn() -> bool, found: &mut dyn FnMut(&[u8])) {
        let mut x = Walk { t, tail, moves: part.moves, steps: 0, over: false, stop, found };
        self.walk(&mut x, &part.at, part.left, part.last, part.made);
    }

    fn walk(&self, x: &mut Walk, a: &At, len: usize, last: u8, made: usize) {
        if len == 0 {
            if a.d == [0; 2] && x.t.ct3[x.t.ct3_index(a.mask, a.parity)] == 0 { (x.found)(&x.moves[..made]); }
            return;
        }
        x.steps += 1;
        if x.steps.is_multiple_of(4096) && (x.stop)() { x.over = true; }
        let mut kids = [(0, *a); MOVES];
        let n = self.kids(x.t, a, len, last, made == 0, &mut kids);
        for (m, b) in &kids[..n] {
            if x.over { return; }
            if len == tail::DEPTH + 1 && !x.tail.contains(sigma_rank(bytes(b.s[0])[..12].try_into().unwrap()), b.mask, b.parity) { continue; }
            x.moves[made] = *m;
            self.walk(x, b, len - 1, *m, made + 1);
        }
    }

    /// The rows one move away from `s`, and the half turns that lead there.
    fn beside(&self, s: V) -> [(usize, usize); MOVES] {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("ssse3") {
            #[target_feature(enable = "ssse3")]
            fn fast(pair: &Pair4, s: V) -> [(usize, usize); MOVES] { pair.beside_by::<v::Ssse3>(s) }
            // This processor has them.
            return unsafe { fast(self, s) };
        }
        self.beside_by::<Any>(s)
    }

    #[inline(always)]
    fn beside_by<W: Way>(&self, s: V) -> [(usize, usize); MOVES] {
        let mut to = [(0, 0); MOVES];
        for (k, t) in to.iter_mut().enumerate() { *t = self.row::<W>(self.turned::<W>(0, k, s)); }
        to
    }

    fn generate(&self, pattern: &[u8]) -> Vec<u8> {
        let begun = std::time::Instant::now();
        let rows = self.reps.len() * ROWS;
        let table: Vec<AtomicU16> = {
            let v = std::mem::ManuallyDrop::new(vec![u16::MAX; rows * WORDS]);
            // AtomicU16 has the same layout as u16.
            unsafe { Vec::from_raw_parts(v.as_ptr() as *mut AtomicU16, v.len(), v.capacity()) }
        };
        const ALL: u128 = (1 << 70) - 1;
        let load = |r: usize| -> (u128, u128) {
            let w: [u16; WORDS] = std::array::from_fn(|i| table[r * WORDS + i].load(Acquire));
            let low = (0..8).fold(0u128, |a, i| a | (w[i] as u128) << (16 * i));
            (low & ALL, (low >> 70 | (w[8] as u128) << 58) & ALL)
        };
        // Clears bits: an entry goes from 3 (not reached) to its value once. On the way to 0 it is 1
        // for a moment, never 2: other threads read the rows meanwhile, lower words first, and 2
        // would look like one move less than the distance that is being filled in.
        let clear = |r: usize, bit: usize| { table[r * WORDS + (bit >> 4)].fetch_and(!(1 << (bit & 15)), Release); };
        let set = |r: usize, mut new: u128, value: usize| {
            while new != 0 {
                let b = new.trailing_zeros() as usize;
                new &= new - 1;
                if value & 2 == 0 { clear(r, b + 70); }
                if value & 1 == 0 { clear(r, b); }
            }
        };
        // The first distances by walking away from the goal.
        let same: Vec<Vec<usize>> = self.reps.iter().map(|v| {
            (0..4).filter(|&g| (0..4).all(|i| {
                let h = &self.half[g];
                v[h[8 + i] as usize - 8] == h[v[i] as usize]
            })).collect()
        }).collect();
        let goal = (v::load(&wide(|i| i as u8)), self.pattern_of[0x0F], 0u8);
        let step = |&(s, p, q): &(V, u8, u8), k: usize| (self.turned::<Any>(0, k, s), self.views[0].pattern[p as usize][k], q ^ p3_flips_parity(P3_MOVES[k]) as u8);
        type State = (V, u8, u8);
        fn walk(x: State, left: usize, last: u8, step: &dyn Fn(&State, usize) -> State, leaf: &dyn Fn(State)) {
            if left == 0 { return leaf(x); }
            for (k, &m) in P3_MOVES.iter().enumerate() {
                if last == 255 || !skip_move(last, m) { walk(step(&x, k), left - 1, m, step, leaf); }
            }
        }
        for d in 0..=SWEEP {
            let count = AtomicU64::new(0);
            let leaf = |(s, p, q): (V, u8, u8)| {
                let (r, g) = self.row::<Any>(s);
                for &u in &same[r / ROWS] {
                    // The row's other names: the class's first member turned onto itself.
                    let h = v::load(&self.half[g]);
                    let mut s = v::pick(h, v::pick(s, h));
                    let h = v::load(&self.half[u]);
                    s = v::pick(h, v::pick(s, h));
                    let mut r2 = self.row::<Any>(s);
                    // `row` may turn it back; the row itself is wanted.
                    if r2.1 != 0 { let h = v::load(&self.half[r2.1]); r2 = self.row::<Any>(v::pick(h, v::pick(s, h))); }
                    let bit = q as usize * 35 + self.half_pattern[u][self.half_pattern[g][p as usize] as usize] as usize;
                    let (lo, hi) = load(r2.0);
                    if lo >> bit & hi >> bit & 1 != 0 { set(r2.0, 1 << bit, d % 3); count.fetch_add(1, Relaxed); }
                }
            };
            if d < 2 { walk(goal, d, 255, &step, &leaf); } else {
                (0..MOVES * MOVES).into_par_iter().for_each(|i| {
                    let (a, b) = (i / MOVES, i % MOVES);
                    if !skip_move(P3_MOVES[a], P3_MOVES[b]) { walk(step(&step(&goal, a), b), d - 2, P3_MOVES[b], &step, &leaf); }
                });
            }
            eprintln!("  pairing and centres: distance {d:2}  {:>11} new after {:.1} s", count.load(Relaxed), begun.elapsed().as_secs_f64());
        }
        // Then row by row, from what each move of the phase leads to.
        // after[k][g][byte][bits]: the patterns that move k and half turn g take to these.
        let after: Vec<u64> = (0..MOVES * 4 * 5 * 256).map(|i| {
            let (bits, byte, g, k) = (i % 256, i / 256 % 5, i / 1280 % 4, i / 5120);
            (0..35).filter(|&p| {
                let q = self.half_pattern[g][self.views[0].pattern[p][k] as usize] as usize;
                q / 8 == byte && bits >> (q % 8) & 1 != 0
            }).fold(0u64, |a, p| a | 1 << p)
        }).collect();
        let _ = pattern;
        let mut place4 = vec![[0u8; 4]; 1680];
        for x in 0..4096usize {
            if self.first4[x] != u16::MAX { place4[self.first4[x] as usize] = std::array::from_fn(|i| (x >> (3 * i) & 7) as u8); }
        }
        const ORDERS: [[usize; 4]; 24] = {
            let mut out = [[0; 4]; 24];
            let mut i = 0;
            while i < 24 {
                let (a, b, c) = (i / 6, i / 2 % 3, i % 2);
                let mut left = [0, 1, 2, 3];
                let mut row = [0; 4];
                let pick = [a, b, c, 0];
                let mut j = 0;
                while j < 4 {
                    row[j] = left[pick[j]];
                    let mut l = pick[j];
                    while l + 1 < 4 { left[l] = left[l + 1]; l += 1; }
                    j += 1;
                }
                out[i] = row;
                i += 1;
            }
            out
        };
        for d in SWEEP.. {
            let (was, now) = (d % 3, (d + 1) % 3);
            let (wl, wh) = (if was & 1 != 0 { 0 } else { ALL }, if was & 2 != 0 { 0 } else { ALL });
            let count: u64 = (0..self.reps.len()).into_par_iter().map(|c| {
                let mut count = 0u64;
                let mut value = [0u8; 8];
                for a in 0..12u8 { if !self.reps[c].contains(&a) { value[self.rest[c][a as usize] as usize] = a; } }
                let mut s = [0u8; 12];
                s[8..].copy_from_slice(&self.reps[c]);
                for (f, four) in place4.iter().enumerate() {
                    for i in 0..4 { s[i] = value[four[i] as usize]; }
                    let left: Vec<u8> = (0..8u8).filter(|x| !four.contains(x)).map(|x| value[x as usize]).collect();
                    let put = |s: &mut [u8; 12], o: usize| for i in 0..4 { s[4 + i] = left[ORDERS[o][i]]; };
                    put(&mut s, 0);
                    let odd = crate::cube::perm_parity(&s) as usize;
                    for l in 0..12 {
                        let r = c * ROWS + f * 12 + l;
                        let (lo, hi) = load(r);
                        let mut open = lo & hi;
                        if open == 0 { continue; }
                        let parity = ORDERS[2 * l].iter().enumerate().map(|(i, &x)| ORDERS[2 * l][i + 1..].iter().filter(|&&y| y < x).count()).sum::<usize>() % 2;
                        put(&mut s, 2 * l + (odd ^ parity));
                        let x = v::load(&wide(|i| s[i]));
                        let to = self.beside(x);
                        to.iter().for_each(|t| fetch_at(&table[t.0 * WORDS]));
                        let mut new = 0u128;
                        for (k, &(r2, g)) in to.iter().enumerate() {
                            let (lo, hi) = load(r2);
                            let hit = (lo ^ wl) & (hi ^ wh);
                            if hit == 0 { continue; }
                            let flip = p3_flips_parity(P3_MOVES[k]) as usize;
                            for q in 0..2 {
                                let x = (hit >> (35 * (q ^ flip))) as u64 & ((1 << 35) - 1);
                                if x == 0 { continue; }
                                let base = (k * 4 + g) * 5 * 256;
                                let y = (0..5).fold(0u64, |a, b| a | after[base + b * 256 + (x >> (8 * b) & 255) as usize]);
                                new |= (y as u128) << (35 * q);
                            }
                            if open & !new == 0 { break; }
                        }
                        new &= open;
                        if new != 0 {
                            open &= !new;
                            let _ = open;
                            count += new.count_ones() as u64;
                            set(r, new, now);
                        }
                    }
                }
                count
            }).sum();
            eprintln!("  pairing and centres: distance {:2}  {count:>11} new after {:.1} s", d + 1, begun.elapsed().as_secs_f64());
            if count == 0 { break; }
        }
        let v = std::mem::ManuallyDrop::new(table);
        // Little-endian words as bytes, as the searches read them.
        let words = unsafe { Vec::from_raw_parts(v.as_ptr() as *mut u16, v.len(), v.capacity()) };
        words.into_iter().flat_map(u16::to_le_bytes).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::{inv_seq, Cube};
    use crate::tables::{ct3_mask, ct3_parity, sigma_of};
    use std::collections::BTreeSet;

    fn random(seed: &mut u64) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize
    }

    fn start(pair: &Pair4, t: &Tabs, c: &Cube) -> Part {
        pair.start(t, &sigma_of(c), ct3_mask(c), ct3_parity(c), 255)
    }

    fn found(pair: &Pair4, t: &Tabs, tail: &Tail, parts: &[Part]) -> BTreeSet<Vec<u8>> {
        let mut out = BTreeSet::new();
        for part in parts { pair.finish(t, tail, part, &|| false, &mut |p| assert!(out.insert(p.to_vec()), "a pairing came twice")); }
        out
    }

    /// Whether the dedges are paired and the cube is a 3x3x3.
    fn paired(c: &Cube) -> bool {
        sigma_of(c).iter().enumerate().all(|(i, &s)| s as usize == i) && c.with_home_centres().is_some()
    }

    #[test]
    #[ignore = "needs the tables of the 4x4x4 and the 1.1 GB of the long search"]
    fn pairings_are_all_there_is() {
        let t = Tabs::load();
        let (pair, tail) = (Pair4::load(&t), Tail::load(&t));
        let mut seed = 5;
        // A walk of some moves away from the goal is no shorter than the distances say.
        for n in 0..14 {
            for _ in 0..300 {
                let c = Cube::from_moves(&(0..n).map(|_| P3_MOVES[random(&mut seed) % MOVES]).collect::<Vec<u8>>());
                let low = start(&pair, &t, &c);
                let exact = pair.settle(low);
                for (low, d) in low.at.d.into_iter().zip(exact.at.d) { assert!(low <= d && (d - low) % 3 == 0 && d as usize <= n); }
            }
        }
        // All the pairings of a few moves, as a plain search has them.
        for n in [0usize, 1, 2, 3, 4, 4, 5, 5] {
            let c = Cube::from_moves(&inv_seq(&(0..n).map(|k| if k + 1 == n { 19 } else { P3_MOVES[random(&mut seed) % MOVES] }).collect::<Vec<u8>>()));
            let mut front: Vec<(Vec<u8>, Cube)> = vec![(Vec::new(), c)];
            for len in 0..=n {
                let part = pair.settle(start(&pair, &t, &c)).with(len);
                let want: BTreeSet<Vec<u8>> = front.iter().filter(|(p, c)| {
                    // Turns of a face at the end, or next to a wide turn of its axis there, are left to the 3x3x3.
                    let own = p.last().is_none_or(|&m| m >= 18) && (p.len() < 2 || p[len - 2] >= 18 || p[len - 2] / 3 % 3 != p[len - 1] / 3 % 3);
                    own && paired(c)
                }).map(|x| x.0.clone()).collect();
                let have = if part.bound() <= len { found(&pair, &t, &tail, &[part]) } else { BTreeSet::new() };
                assert_eq!(have, want, "{len} moves, {n} away");
                front = front.iter().flat_map(|(p, c)| P3_MOVES.iter().filter(|&&m| p.last().is_none_or(|&l| !skip_move(l, m))).map(|&m| {
                    let mut c = *c;
                    c.apply(m);
                    (p.iter().copied().chain([m]).collect(), c)
                })).collect();
                if len + 1 > 4 { break; }
            }
        }
        // The same long pairings in one piece and cut by their first moves.
        let mut all = 0;
        for _ in 0..40 {
            let c = Cube::from_moves(&(0..40).map(|_| P3_MOVES[random(&mut seed) % MOVES]).collect::<Vec<u8>>());
            let part = pair.settle(start(&pair, &t, &c)).with(13);
            // Few of the moves are wide, so some of these are nearly paired: they have millions.
            if !(10..=13).contains(&part.bound()) { continue; }
            let whole = found(&pair, &t, &tail, &[part]);
            assert_eq!(whole, found(&pair, &t, &tail, &pair.split(&t, part, 11, usize::MAX)));
            assert_eq!(whole, found(&pair, &t, &tail, &pair.split(&t, part, 9, 40)));
            for p in &whole {
                let mut c = c;
                c.apply_seq(p);
                assert!(paired(&c) && p.len() == 13);
            }
            all += whole.len();
        }
        assert!(all > 20, "{all} pairings of 13 moves");
    }
}
