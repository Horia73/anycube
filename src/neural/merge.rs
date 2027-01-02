//! The layers in the middle of a cube made to hold together, with a network:
//! the two of an even cube, the three of an odd one. What is left is a cube
//! of one or two layers less whose middle is thick, in any state at all.
//!
//! On every face the middle layers cut out a block of four or nine centres,
//! and between the block and every edge a strip of two or three in each
//! layer. The layers hold together when the block shows one colour, every
//! strip shows one colour, whichever it is, and every wing of these layers is
//! beside its partner or its middle edge.
//!
//! Before this step the centres of the block are on faces of their own axis
//! and the wings of these layers in an even permutation. That stays so under
//! all turns that leave the middle whole and half turns of half the cube, and
//! these are the turns of the step. Nothing says how an even cube is held:
//! its colours are named so that most of the block is at home.
//!
//! The pairs of wings of an even cube become the middle edges of a cube that
//! turns cannot solve if they are an odd permutation of its corners, and the
//! shortest ways may all lead there. So a state knows which of the two it
//! would be if its pairs, in the order of their first slots, were put
//! together in that order.

use super::maps::Maps;
use super::net::Net;
use super::puzzle::{fold, pair, pieces, Book, Pieces, Puzzle, KEYS};
use crate::cuben::Geometry;

/// The most turns of a path.
pub const LONGEST_MERGE: usize = 96;
/// Orbits of centres in strips: three of a 7x7x7, two of a 6x6x6.
const ORBITS: usize = 3;
const ALL: u32 = (1 << 24) - 1;

/// A state: where the wings belong, which centres of the block show the second colour of their axis, and the colours of the strips, orbit
/// by orbit in three planes: whether the axis is the second, whether it is the third, and which of its colours it is. `odd` is about the
/// pairs of wings of an even cube and its corners.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Mixed {
    wings: [u8; 24],
    odd: bool,
    block: [u32; 2],
    strips: [[u32; 3]; ORBITS],
}

/// What a channel of the network is shown of a state.
enum Shown {
    /// Whether two centres of the block are alike: orbit and map of each.
    Block([(u8, u8); 2]),
    /// Whether two centres of strips are alike: numbers in `looks`.
    Strips([u8; 2]),
}

/// The middle layers of a 6x6x6 or a 7x7x7.
pub struct Merge {
    book: Book,
    pub n: usize,
    /// Orbits of the block, and centres of a strip.
    inner: usize,
    each: usize,
    orbits: usize,
    wings: Vec<Pieces>,
    goal: [u8; 24],
    mate: [u8; 24],
    /// Of an even cube, by turn: the slots that wings go to, and whether the corners are moved oddly. And the stickers of the corners.
    to: Vec<([u8; 24], bool)>,
    corners: [[usize; 3]; 8],
    /// The places of the block that are on the second face of their axis, by orbit, and on each axis.
    home: [u32; 2],
    axes: [u32; 3],
    /// By turn: what it does to the orbits of the block and of the strips.
    turns: Vec<([u8; 2], [u8; ORBITS])>,
    maps: Maps,
    /// The inputs that are single centres of the block: orbit and place.
    cells: Vec<(u8, u8)>,
    /// Orbits of strips as the views of the network see them, each once; the channels from `first` on that compare centres.
    looks: Vec<(u8, u8)>,
    channels: Vec<Shown>,
    first: usize,
    views: Maps,
    /// Stickers: the cells orbit by orbit, and the slots of the wings with what belongs beside them (`Merge::read`).
    at: Vec<[usize; 24]>,
    slots: [Vec<usize>; 4],
    /// Where the network file has the cells of a state: orbit and place.
    order: Vec<(u8, u8)>,
}

impl Merge {
    pub fn new(net: &Net) -> Merge {
        let shorts = |name: &str| -> Vec<usize> { net.get(name).shorts().iter().map(|&x| x as usize).collect() };
        let (n, stickers, all) = (shorts("merge")[0], shorts("cells"), shorts("orbits"));
        let (g, book, inner) = (Geometry::new(n), Book::of(net), 1 + n % 2);
        let orbits = all.len() / 24 - inner;
        assert!((n == 6 || n == 7) && orbits == 2 + n % 2, "a network for the middle layers of a cube of size {n} with {orbits} orbits");
        let at: Vec<[usize; 24]> = all.chunks_exact(24).map(|o| std::array::from_fn(|k| stickers[o[k]])).collect();
        let order: Vec<(u8, u8)> = stickers.iter().map(|&s| at.iter().enumerate().find_map(|(o, at)| at.iter().position(|&x| x == s).map(|k| (o as u8, k as u8))).unwrap()).collect();
        let mut maps = Maps::default();
        let turns = (0..book.count())
            .map(|m| {
                let from = g.move_src(book.named(m as u8));
                let mut map = |o: usize| maps.number(std::array::from_fn(|k| at[o].iter().position(|&x| x == from[at[o][k]] as usize).expect("an orbit is closed under turns") as u8));
                let (mut block, mut strips) = ([0; 2], [0; ORBITS]);
                block.iter_mut().enumerate().take(inner).for_each(|(o, t)| *t = map(o));
                strips.iter_mut().enumerate().take(orbits).for_each(|(o, t)| *t = map(inner + o));
                (block, strips)
            })
            .collect();
        let face = |s: usize| s / (n * n);
        let places = |o: usize, is: &dyn Fn(usize) -> bool| at[o].iter().enumerate().fold(0u32, |a, (k, &s)| a | (is(face(s)) as u32) << k);
        let to = net.get("src").bytes().chunks_exact(24).enumerate().map(|(m, src)| (std::array::from_fn(|i| src.iter().position(|&x| x as usize == i).unwrap() as u8), book.moves[m][2] != 2)).collect();
        let home = std::array::from_fn(|o| if o < inner { places(o, &|f| f >= 3) } else { 0 });
        let axes = std::array::from_fn(|q| places(0, &|f| f % 3 == q));
        // The channels: single inputs first, then those that compare two cells.
        let (mut views, mut looks, mut channels, mut first) = (Maps::default(), Vec::new(), Vec::new(), 0);
        for (c, (a, b)) in shorts("first").chunks_exact(24).zip(shorts("second").chunks_exact(24)).enumerate() {
            if a[0] == 65535 {
                first = c + 1;
                assert!(channels.is_empty(), "comparisons come last");
                continue;
            }
            // The same two orbits for every view, the one with the lower number first.
            let of: Vec<[(u8, u8); 2]> = a.iter().zip(b).map(|(&a, &b)| { let (x, y) = (order[a], order[b]); if y.0 < x.0 { [y, x] } else { [x, y] } }).collect();
            assert!(of.iter().all(|x| x[0].0 == of[0][0].0 && x[1].0 == of[0][1].0));
            let seen: [(u8, u8); 2] = std::array::from_fn(|e| (of[0][e].0, views.number(std::array::from_fn(|v| of[v][e].1))));
            channels.push(if (seen[1].0 as usize) < inner {
                Shown::Block(seen)
            } else {
                Shown::Strips(seen.map(|(o, map)| {
                    let look = (o - inner as u8, map);
                    let i = looks.iter().position(|&l| l == look).unwrap_or_else(|| { looks.push(look); looks.len() - 1 });
                    u8::try_from(i).expect("few different views")
                }))
            });
        }
        Merge {
            n,
            inner,
            each: 2 + n % 2,
            orbits,
            wings: pieces(net),
            goal: net.get("goal").bytes().try_into().unwrap(),
            mate: net.get("mate").bytes().try_into().unwrap(),
            to,
            corners: corners(n),
            home,
            axes,
            turns,
            maps,
            cells: order[..24 * inner].to_vec(),
            looks,
            channels,
            first,
            views,
            slots: ["wing", "wing2", "side", "side2"].map(shorts),
            at,
            order,
            book,
        }
    }

    /// The names of the colours of an even cube that have most of the block at home, and of those as good always the same.
    #[inline(always)]
    fn plain(&self, s: &mut Mixed) {
        let away = s.block[0] ^ self.home[0];
        // A half turn of the whole cube about an axis exchanges the colours of the two others.
        let best = (0..4).map(|k| { let a = if k == 3 { away } else { away ^ ALL ^ self.axes[k] }; (a.count_ones(), a, k) }).min().unwrap().2;
        if best < 3 {
            s.block[0] ^= ALL ^ self.axes[best];
            for p in &mut s.strips[..self.orbits] {
                let same = match best { 0 => ALL & !(p[0] | p[1]), 1 => p[0], _ => p[1] };
                p[2] ^= ALL & !same;
            }
        }
    }

    /// Whether the pairs of wings of an even cube, in the order of their first slots, come out of a turn in an order that is an odd
    /// permutation of it.
    #[inline(always)]
    fn swapped(wings: &[u8; 24], to: &[u8; 24]) -> bool {
        let (mut seen, mut count) = (0u32, 0);
        for (i, &j) in wings.iter().enumerate() {
            if i < j as usize {
                let first = to[i].min(to[j as usize % 24]);
                count += (seen >> first).count_ones();
                seen |= 1 << first;
            }
        }
        count % 2 == 1
    }

    /// The state of a cube of size `n` given by its stickers, in colours 0 to 5 in the order U R F D L B that the middles of its faces name
    /// if it has any. None if the block is not on its axes.
    pub fn read(&self, f: &[u8]) -> Option<Mixed> {
        let [a, b, c, d] = &self.slots;
        let own: [u8; 24] = std::array::from_fn(|k| f[a[k]] * 6 + f[b[k]]);
        let want: [u8; 24] = std::array::from_fn(|k| if self.n % 2 == 1 { f[c[k]] * 6 + f[d[k]] } else { own[k] % 6 * 6 + own[k] / 6 });
        let mut of = [255u8; 36];
        want.iter().enumerate().for_each(|(i, &w)| of[w as usize % 36] = i as u8);
        let wings = own.map(|w| of[w as usize % 36]);
        if wings.contains(&255) {
            return None;
        }
        let show = |at: &[usize; 24], name: &[u8; 6]| -> [u32; 3] {
            at.iter().enumerate().fold([0; 3], |mut p, (k, &s)| {
                let c = name[f[s] as usize % 6];
                p[0] |= ((c % 3 == 1) as u32) << k;
                p[1] |= ((c % 3 == 2) as u32) << k;
                p[2] |= ((c >= 3) as u32) << k;
                p
            })
        };
        let on = |p: &[u32; 3], o: usize| {
            let at = |q: usize| self.at[o].iter().enumerate().fold(0u32, |a, (k, &s)| a | ((s / (self.n * self.n) % 3 == q) as u32) << k);
            p[0] == at(1) && p[1] == at(2)
        };
        for name in if self.n % 2 == 1 { &NAMES[..1] } else { &NAMES[..] } {
            let block: Vec<[u32; 3]> = self.at[..self.inner].iter().map(|at| show(at, name)).collect();
            if block.iter().enumerate().all(|(o, p)| on(p, o)) {
                let mut s = Mixed { wings, ..Mixed::default() };
                s.block.iter_mut().zip(&block).for_each(|(b, p)| *b = p[2]);
                s.strips.iter_mut().zip(&self.at[self.inner..]).for_each(|(p, at)| *p = show(at, name));
                if self.n % 2 == 0 {
                    self.plain(&mut s);
                    // The pairs of the solved cube and of this one, each by its two colours, and the same for the corners.
                    let pairs = |mate: &[u8; 24], colours: &dyn Fn(usize) -> u8| -> Vec<u8> { (0..24).filter(|&i| i < mate[i] as usize).map(colours).collect() };
                    let home = pairs(&self.goal, &|i| 1 << face_of(a[i], self.n) | 1 << face_of(b[i], self.n));
                    let here = pairs(&wings, &|i| 1 << name[f[a[i]] as usize % 6] | 1 << name[f[b[i]] as usize % 6]);
                    let solved = self.corners.map(|c| c.iter().fold(0, |x, &s| x | 1 << face_of(s, self.n)));
                    let corner = self.corners.map(|c| c.iter().fold(0, |x, &s| x | 1 << name[f[s] as usize % 6]));
                    s.odd = oddly(&home, &here)? ^ oddly(&solved, &corner)?;
                }
                return Some(s);
            }
        }
        None
    }
}

fn face_of(sticker: usize, n: usize) -> usize {
    sticker / (n * n)
}

/// Whether `b` is an odd permutation of `a`; None if it is none.
fn oddly(a: &[u8], b: &[u8]) -> Option<bool> {
    let at = b.iter().map(|x| a.iter().position(|y| y == x)).collect::<Option<Vec<usize>>>()?;
    Some((0..at.len()).flat_map(|i| (0..i).map(move |j| (i, j))).filter(|&(i, j)| at[j] > at[i]).count() % 2 == 1)
}

/// The three stickers of every corner.
fn corners(n: usize) -> [[usize; 3]; 8] {
    crate::cube::CORNER_FACELET.map(|c| c.map(|x| { let x = x as usize; x / 16 * n * n + x / 4 % 4 / 3 * (n - 1) * n + x % 4 / 3 * (n - 1) }))
}

/// What the colours U R F D L B are called when the cube is held in another way: one for every way to put the axes.
const NAMES: [[u8; 6]; 6] = [[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3], [2, 0, 1, 5, 3, 4], [1, 0, 5, 4, 3, 2], [2, 4, 0, 5, 1, 3], [3, 2, 1, 0, 5, 4]];

impl Puzzle for Merge {
    type State = Mixed;
    type Word = [u8; LONGEST_MERGE];
    const BLANK: Self::Word = [0; LONGEST_MERGE];

    fn book(&self) -> &Book {
        &self.book
    }

    fn step(&self, s: &Mixed, m: usize) -> Mixed {
        let (block, strips) = &self.turns[m];
        let mut x = Mixed { wings: self.wings[m].of(&s.wings), ..Mixed::default() };
        for o in 0..self.inner {
            [x.block[o]] = self.maps.of(block[o], [s.block[o]]);
        }
        for o in 0..self.orbits {
            x.strips[o] = self.maps.of(strips[o], s.strips[o]);
        }
        if self.n % 2 == 0 {
            self.plain(&mut x);
            let (to, quarter) = &self.to[m];
            x.odd = s.odd ^ quarter ^ Merge::swapped(&s.wings, to);
        }
        x
    }

    fn hash(s: &Mixed) -> u64 {
        let word = |i: usize| u64::from_le_bytes(s.wings[8 * i..8 * i + 8].try_into().unwrap());
        let h = fold(word(0) ^ KEYS[0], word(1) ^ KEYS[1]);
        let h = fold(h ^ word(2) ^ KEYS[2], (s.block[0] as u64 | (s.block[1] as u64) << 24 | (s.odd as u64) << 48) ^ KEYS[3]);
        s.strips.iter().fold(h, |h, p| fold(h ^ p[0] as u64 ^ (p[1] as u64) << 24 ^ KEYS[0], h.rotate_left(32) ^ p[2] as u64 ^ KEYS[1]))
    }

    /// Too many to list: the strips may be of any colours.
    fn goals(&self) -> Vec<Mixed> {
        Vec::new()
    }

    fn is_goal(&self, s: &Mixed) -> bool {
        s.block == self.home && s.wings == self.goal && !s.odd && s.strips[..self.orbits].chunks_exact(self.each).all(|f| f[1..].iter().all(|p| *p == f[0]))
    }

    fn show(&self, s: &Mixed, out: &mut [u32]) {
        out.fill(0);
        let mut next = 0;
        if self.n % 2 == 1 {
            let mut at = [0u8; 32];
            for (i, &w) in s.wings.iter().enumerate() {
                self.book.put(out, 24 * i + w as usize);
                at[w as usize & 31] = i as u8;
            }
            for (i, &w) in s.wings.iter().enumerate() {
                let j = at[self.mate[w as usize % 24] as usize & 31] as usize;
                if i < j {
                    self.book.put(out, 576 + pair(i, j));
                }
            }
            next = 576;
        } else {
            for (i, &j) in s.wings.iter().enumerate() {
                if i < j as usize {
                    self.book.put(out, pair(i, j as usize));
                }
            }
        }
        next += 276;
        for (k, &(o, p)) in self.cells.iter().enumerate() {
            if (s.block[o as usize & 1] ^ self.home[o as usize & 1]) >> p & 1 == 0 {
                self.book.put(out, next + k);
            }
        }
        let mut looks = [[0u32; 3]; 256];
        for (to, &(o, map)) in looks.iter_mut().zip(&self.looks) {
            *to = self.views.of(map, s.strips[o as usize]);
        }
        for (to, c) in out[self.first..].iter_mut().zip(&self.channels) {
            let apart = match c {
                Shown::Strips([a, b]) => {
                    let (a, b) = (&looks[*a as usize], &looks[*b as usize]);
                    a[0] ^ b[0] | a[1] ^ b[1] | a[2] ^ b[2]
                }
                Shown::Block([a, b]) => {
                    // Neighbours are on one face, so on one axis.
                    let [[a], [b]] = [a, b].map(|x| self.views.of(x.1, [s.block[x.0 as usize & 1]]));
                    a ^ b
                }
            };
            *to = ALL & !apart;
        }
    }

    /// Turns of less than half the cube keep the middle whole, before a turn of the same axis as after it.
    fn idle(&self, m: [u8; 3], next: [u8; 3]) -> bool {
        m[0] % 3 == next[0] % 3 && m[1] as usize != self.n / 2
    }

    fn ends(&self, m: [u8; 3]) -> bool {
        m[1] as usize == self.n / 2
    }

    fn state(&self, x: &[u8]) -> Mixed {
        let mut s = Mixed { wings: x[..24].try_into().unwrap(), ..Mixed::default() };
        for (&(o, k), &c) in self.order.iter().zip(&x[24..]) {
            match (o as usize).checked_sub(self.inner) {
                None => s.block[o as usize] |= ((c >= 3) as u32) << k,
                Some(o) => s.strips[o].iter_mut().zip([c % 3 == 1, c % 3 == 2, c >= 3]).for_each(|(p, b)| *p |= (b as u32) << k),
            }
        }
        if self.n % 2 == 0 {
            self.plain(&mut s);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a turn does to a state is what it does to the stickers, and a cube that the pairs of wings leave unsolvable is known to be one.
    #[test]
    fn states_follow_the_stickers() {
        for (n, bytes) in [(6, &include_bytes!("nets/merge6.net")[..]), (7, &include_bytes!("nets/merge7.net")[..])] {
            let (puzzle, g) = (Merge::new(&Net::read(bytes).unwrap()), Geometry::new(n));
            let (mut f, mut x) = (g.solved(), 1u64);
            let mut s = puzzle.read(&f).unwrap();
            assert!(puzzle.is_goal(&s));
            let mut odd = 0;
            for _ in 0..3000 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let m = (x >> 33) as usize % puzzle.book().count();
                g.apply(&mut f, puzzle.book().named(m as u8));
                s = puzzle.step(&s, m);
                assert!(puzzle.read(&f) == Some(s), "size {n}");
                odd += s.odd as usize;
            }
            assert_eq!(odd > 0, n == 6);
            // Two of its inner wings exchanged with two others: every pair is a pair again, but no turns solve the cube inside.
            if n == 6 {
                let mut f = g.solved();
                let (up, front) = ([2, 3].map(|c| 5 * 6 + c), [2, 3].map(|c| 2 * 36 + c));
                let (back, behind) = ([2, 3].map(|c| c), [3, 2].map(|c| 5 * 36 + c));
                (0..2).for_each(|k| { f.swap(up[k], back[1 - k]); f.swap(front[k], behind[1 - k]); });
                let s = puzzle.read(&f).unwrap();
                assert!(s.odd && !puzzle.is_goal(&s) && s.wings == puzzle.goal);
            }
        }
    }
}
