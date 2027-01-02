//! The strips of further layers, joined on a word that is given.
//!
//! A word that takes the block in the middle of every face to one colour,
//! with the wings of the middle layers and the strips of one layer, is a way
//! for a 7x7x7, or for a 6x6x6 if the cube is even. On a larger cube it
//! leaves open what the other layers between the face and the middle do:
//! whether they turn along with the face, along with the middle or by
//! themselves, the block and the wings come out the same. Such a layer moves
//! whole strips, and only its own. So every further layer is a search by
//! itself: at every chance that the word gives, one of four powers, for the
//! turns that this adds to the word, until its strips hold together too.
//!
//! What leads the search needs no network. When the rest of the word is
//! filled in at random, cheap powers more often than dear ones, the chance
//! that the piece at one place and the piece at another end up in one strip
//! is known for all pairs of places at once, from the end of the word
//! backwards. The chance of a whole state is taken for the product over the
//! colours of the ways to pair off their pieces, which are permanents of four
//! by four. How much more often cheap powers are taken is settled for every
//! search by itself: as often as still leaves enough different ways for one
//! of them to join the strips.
//!
//! At most chances most states take the cheapest power. So the places are
//! those of a layer that always does: then these states stay as they are, and
//! only the others have to be made and looked up.

use super::chain::number;
use crate::cuben::Geometry;
use rayon::prelude::*;
use std::cell::RefCell;
use std::time::Instant;

/// The places of the pieces of a layer's strips, by orbit: first the piece that the others are compared with, that in the middle of the
/// three of an odd cube, then each of those beside it. In an orbit four of every colour, colour by colour.
pub type Pieces = [[u8; 24]; 3];

/// By orbit and place, where a piece goes from there. There are 24 places; with room for 32 no bound needs to be looked at.
type Places = [[u8; 32]; 3];

/// A chance to turn a layer: the face it lies behind, the powers by which that face and the deepest layer turn here, and what each of the
/// four powers costs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Chance {
    face: u8,
    outer: u8,
    deep: u8,
    /// The power of the nearest layer further out that is decided.
    along: u8,
    cost: [f32; 4],
}

/// What it costs two layers to turn alike and to turn differently, by the steps from one to the other, in turns: a step is a turn if they
/// differ. Between layers further apart there are some that are not decided yet, and what those do is taken as left to chance, each
/// difference the less likely the dearer a turn is. So with many layers in between it costs little to differ.
pub struct Steps(Vec<[f32; 2]>);

impl Steps {
    /// `dear`: a turn more makes a way so much less likely, as a logarithm.
    pub fn new(depth: usize, dear: f32) -> Steps {
        let x = (-dear as f64).exp();
        let of = |g: i32| {
            let (all, rest) = ((1.0 + 3.0 * x).powi(g) / 4.0, (1.0 - x).powi(g) / 4.0);
            [all + 3.0 * rest, all - rest].map(|p| (-p.ln() / dear as f64) as f32)
        };
        Steps((0..=depth as i32).map(|g| if g == 0 { [0.0; 2] } else { of(g) }).collect())
    }

    #[inline(always)]
    fn cost(&self, steps: usize, a: u8, b: u8) -> f32 {
        self.0[steps][(a != b) as usize]
    }
}

/// A word as what every layer does at every chance: the faces that the chances are about, and for every layer from the face to the deepest
/// one its powers, none if they are not decided.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    faces: Vec<u8>,
    layers: Vec<Vec<u8>>,
    /// The layer whose strips the word was made for.
    first: usize,
}

impl Plan {
    /// Of a word in turns (face, width, power) of a cube with the face, layer `first` and the deepest of `depth` layers: widths 1 to 3.
    pub fn new(depth: usize, first: usize, word: impl Iterator<Item = [u8; 3]>) -> Plan {
        let mut runs: Vec<(u8, [[u8; 3]; 2])> = Vec::new();
        for [face, width, power] in word {
            if runs.last().is_none_or(|r| r.0 != face % 3) {
                runs.push((face % 3, [[0; 3]; 2]));
            }
            let side = &mut runs.last_mut().unwrap().1[face as usize / 3];
            side[..width as usize].iter_mut().for_each(|p| *p = (*p + power) % 4);
        }
        let mut plan = Plan { faces: Vec::new(), layers: vec![Vec::new(); depth], first };
        let mut before = 3;
        for (axis, sides) in runs {
            // Between two turns about different axes there is room for turns about the third.
            for other in (0..3).filter(|&a| a != axis && a != before) {
                plan.put(other, [[0; 3]; 2]);
            }
            plan.put(axis, sides);
            before = axis;
        }
        if plan.faces.is_empty() {
            // No turn at all: something has to tell the decided layers from the open ones.
            plan.put(0, [[0; 3]; 2]);
        }
        plan
    }

    fn put(&mut self, axis: u8, sides: [[u8; 3]; 2]) {
        let deep = self.layers.len() - 1;
        for (k, p) in sides.iter().enumerate() {
            self.faces.push(axis + 3 * k as u8);
            self.layers[0].push(p[0]);
            self.layers[self.first].push(p[1]);
            self.layers[deep].push(p[2]);
        }
    }

    /// Chances up to the last turn of the deepest layer: what comes after it changes nothing about strips.
    fn count(&self) -> usize {
        self.layers[self.layers.len() - 1].iter().rposition(|&p| p != 0).map_or(0, |t| t + 1)
    }

    /// The same number for plans that are the same for the strips of every open layer.
    pub fn key(&self) -> u64 {
        let n = self.count();
        self.layers.iter().enumerate().filter(|l| !l.1.is_empty()).fold(0, |h, (k, l)| {
            self.faces[..n].iter().zip(&l[..n]).fold(h ^ k as u64, |h, (&f, &p)| (h ^ (4 * f + p) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29))
        })
    }

    fn is_open(&self, layer: usize) -> bool {
        self.layers[layer].is_empty()
    }

    /// The layers between the face and the deepest one in the order they are decided in: from the first outwards and then inwards.
    fn order(&self) -> impl Iterator<Item = usize> {
        (1..self.first).rev().chain(self.first + 1..self.layers.len() - 1)
    }

    /// The nearest decided layers on both sides of one.
    fn beside(&self, layer: usize) -> [usize; 2] {
        let known = |k: &usize| !self.is_open(*k);
        [(0..layer).rev().find(known), (layer + 1..self.layers.len()).find(known)].map(|k| k.expect("the face and the deepest layer are decided"))
    }

    /// What a layer can choose from.
    fn chances(&self, layer: usize, steps: &Steps) -> Vec<Chance> {
        let [a, b] = self.beside(layer);
        let (outer, deep, near, far) = (&self.layers[0], &self.layers[self.layers.len() - 1], &self.layers[a], &self.layers[b]);
        (0..self.faces.len())
            .map(|t| {
                let cost: [f32; 4] = std::array::from_fn(|q| steps.cost(layer - a, near[t], q as u8) + steps.cost(b - layer, q as u8, far[t]));
                let least = cost.iter().copied().fold(f32::MAX, f32::min);
                Chance { face: self.faces[t], outer: outer[t], deep: deep[t], along: near[t], cost: cost.map(|c| c - least) }
            })
            .collect()
    }

    /// The turns it has with what the open layers are likely to add: a word in which neighbours far apart differ gives them more to choose from.
    pub fn worth(&self, steps: &Steps) -> f32 {
        let known: Vec<usize> = (0..self.layers.len()).filter(|&k| !self.is_open(k)).collect();
        let last = self.layers[self.layers.len() - 1].iter().filter(|&&p| p != 0).count();
        let gaps = known.windows(2).map(|w| {
            let [same, other] = steps.0[w[1] - w[0]];
            let apart = self.layers[w[0]].iter().zip(&self.layers[w[1]]).filter(|(a, b)| a != b).count();
            apart as f32 * other + (self.faces.len() - apart) as f32 * same
        });
        last as f32 + gaps.sum::<f32>()
    }

    /// The turns as the cube numbers them, those of an open layer as if it turned with the next one further out.
    pub(super) fn turns(&self) -> Box<[u16]> {
        let mut out = Vec::new();
        for (t, &face) in self.faces.iter().enumerate() {
            let known: Vec<(usize, u8)> = self.layers.iter().enumerate().filter(|l| !l.1.is_empty()).map(|(k, l)| (k, l[t])).collect();
            for (i, &(_, p)) in known.iter().enumerate() {
                let (width, next) = known.get(i + 1).map_or((self.layers.len(), 0), |&(k, q)| (k, q));
                if p != next {
                    out.push(number(face as usize, width, ((p + 4 - next) % 4) as usize));
                }
            }
        }
        out.into()
    }

    /// How many they are.
    pub fn cost(&self) -> usize {
        let known: Vec<&Vec<u8>> = self.layers.iter().filter(|l| !l.is_empty()).collect();
        let last = known[known.len() - 1].iter().filter(|&&p| p != 0).count();
        last + known.windows(2).map(|w| w[0].iter().zip(w[1]).filter(|(a, b)| a != b).count()).sum::<usize>()
    }
}

/// Four numbers at a time. `NEW`: the processor is known to have AVX2 and FMA.
mod four {
    #[cfg(target_arch = "aarch64")]
    mod on {
        use std::arch::aarch64::*;
        pub type Four = float32x4_t;
        // Every processor of this kind has these.
        #[inline(always)]
        pub fn read(a: &[f32; 4]) -> Four { unsafe { vld1q_f32(a.as_ptr()) } }
        #[inline(always)]
        pub fn write(a: Four, to: &mut [f32; 4]) { unsafe { vst1q_f32(to.as_mut_ptr(), a) } }
        #[inline(always)]
        pub fn all(a: f32) -> Four { unsafe { vdupq_n_f32(a) } }
        #[inline(always)]
        pub fn add(a: Four, b: Four) -> Four { unsafe { vaddq_f32(a, b) } }
        #[inline(always)]
        pub fn sub(a: Four, b: Four) -> Four { unsafe { vsubq_f32(a, b) } }
        #[inline(always)]
        pub fn mul(a: Four, b: Four) -> Four { unsafe { vmulq_f32(a, b) } }
        #[inline(always)]
        pub fn mad<const NEW: bool>(a: Four, b: Four, c: Four) -> Four { unsafe { vfmaq_f32(c, a, b) } }
        #[inline(always)]
        pub fn max(a: Four, b: Four) -> Four { unsafe { vmaxq_f32(a, b) } }
        /// The power of two in a number, and the number without it.
        #[inline(always)]
        pub fn parts(a: Four) -> (Four, Four) {
            unsafe {
                let b = vreinterpretq_u32_f32(a);
                let e = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32::<23>(b)), vdupq_n_s32(127)));
                (e, vreinterpretq_f32_u32(vorrq_u32(vandq_u32(b, vdupq_n_u32(0x7F_FFFF)), vdupq_n_u32(0x3F80_0000))))
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    mod on {
        use std::arch::x86_64::*;
        pub type Four = __m128;
        // Every processor of this kind has these.
        #[inline(always)]
        pub fn read(a: &[f32; 4]) -> Four { unsafe { _mm_loadu_ps(a.as_ptr()) } }
        #[inline(always)]
        pub fn write(a: Four, to: &mut [f32; 4]) { unsafe { _mm_storeu_ps(to.as_mut_ptr(), a) } }
        #[inline(always)]
        pub fn all(a: f32) -> Four { unsafe { _mm_set1_ps(a) } }
        #[inline(always)]
        pub fn add(a: Four, b: Four) -> Four { unsafe { _mm_add_ps(a, b) } }
        #[inline(always)]
        pub fn sub(a: Four, b: Four) -> Four { unsafe { _mm_sub_ps(a, b) } }
        #[inline(always)]
        pub fn mul(a: Four, b: Four) -> Four { unsafe { _mm_mul_ps(a, b) } }
        #[inline(always)]
        pub fn mad<const NEW: bool>(a: Four, b: Four, c: Four) -> Four { if NEW { unsafe { _mm_fmadd_ps(a, b, c) } } else { add(mul(a, b), c) } }
        #[inline(always)]
        pub fn max(a: Four, b: Four) -> Four { unsafe { _mm_max_ps(a, b) } }
        /// The power of two in a number, and the number without it.
        #[inline(always)]
        pub fn parts(a: Four) -> (Four, Four) {
            unsafe {
                let b = _mm_castps_si128(a);
                let e = _mm_cvtepi32_ps(_mm_sub_epi32(_mm_srli_epi32::<23>(b), _mm_set1_epi32(127)));
                (e, _mm_castsi128_ps(_mm_or_si128(_mm_and_si128(b, _mm_set1_epi32(0x7F_FFFF)), _mm_set1_epi32(0x3F80_0000))))
            }
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    mod on {
        pub type Four = [f32; 4];
        pub fn read(a: &[f32; 4]) -> Four { *a }
        pub fn write(a: Four, to: &mut [f32; 4]) { *to = a }
        pub fn all(a: f32) -> Four { [a; 4] }
        pub fn add(a: Four, b: Four) -> Four { std::array::from_fn(|i| a[i] + b[i]) }
        pub fn sub(a: Four, b: Four) -> Four { std::array::from_fn(|i| a[i] - b[i]) }
        pub fn mul(a: Four, b: Four) -> Four { std::array::from_fn(|i| a[i] * b[i]) }
        pub fn mad<const NEW: bool>(a: Four, b: Four, c: Four) -> Four { std::array::from_fn(|i| a[i] * b[i] + c[i]) }
        pub fn max(a: Four, b: Four) -> Four { std::array::from_fn(|i| a[i].max(b[i])) }
        /// The power of two in a number, and the number without it.
        pub fn parts(a: Four) -> (Four, Four) {
            let b = a.map(f32::to_bits);
            (b.map(|b| (b >> 23) as f32 - 127.0), b.map(|b| f32::from_bits(b & 0x7F_FFFF | 0x3F80_0000)))
        }
    }
    pub use on::*;

    /// Logarithms of numbers above zero, to about a thousandth.
    #[inline(always)]
    pub fn ln<const NEW: bool>(a: Four) -> Four {
        let (e, m) = parts(a);
        let p = mad::<NEW>(m, all(0.158_248_71), all(-1.051_875));
        mul(add(mad::<NEW>(mad::<NEW>(m, p, all(3.047_884_2)), m, all(-2.153_620_7)), e), all(std::f32::consts::LN_2))
    }
}
use four::Four;

/// By the place of the piece beside, that of the one it is compared with, and the power a layer turns by: the chance that they end in one
/// strip.
type Pairs = [[[f32; 4]; 32]; 32];

/// How many orders an orbit has, 24 pieces in six colours, as a logarithm.
const ORBIT: f32 = 35.7;
/// A choice that costs a turn is so much less likely than one that costs none, as a logarithm within these bounds, where a word is filled in
/// at random: as much as still leaves different ways for the orders of all orbits that have to fit, and this many times that as a logarithm.
const DEAR: [f32; 2] = [1.5, 6.0];
const ENOUGH: f32 = 1.15;
/// A state has to be this many times that much likelier, as a logarithm, to be worth a turn more.
const WEIGHT: f32 = 1.2;
/// Where layers are left to chance a turn makes a way this much less likely, as a logarithm.
const LEFT: f32 = 2.6;
/// No pair is quite without a chance: what is true of a pair at a time is not the whole truth.
const FLOOR: f32 = 1e-3;
/// What a turn is worth grows from the first chance to the last, from this share less than on average to as much more.
const TILT: f32 = 0.2;
/// Ways of one search that are looked at for some that differ, and chances in which those have to.
const LOOKED: usize = 256;
const APART: usize = 6;
/// Parts of a unit by which the values of states are told apart, and how many there are.
const FINE: f32 = 32.0;
const BINS: usize = 1024;

/// Where the pieces go at a chance by each of the four powers, in places that go along with the cheapest one: by this, `main`, they stay.
struct Move {
    to: [Places; 4],
    main: usize,
}

/// A state of a search: the pieces, a number that tells it from others, the turns spent, and the state it comes from with the power.
#[derive(Clone, Copy)]
struct State {
    made: Pieces,
    name: u64,
    spent: f32,
    from: u32,
}

/// What the searches of a thread write to.
#[derive(Default)]
struct Desk {
    moves: Vec<Move>,
    pairs: Vec<[Pairs; 2]>,
    /// The states before a chance, and those that it makes of them.
    now: Vec<State>,
    new: Vec<State>,
    values: Vec<[f32; 4]>,
    /// Of every state after every chance the one before it and the power, and where the states of a chance begin.
    back: Vec<u32>,
    begin: Vec<usize>,
    /// Where a name is among the new states, with the chance they were made at, counted from 1. And a bit for every name there.
    seen: Vec<(u64, u32, u32)>,
    bits: Vec<u64>,
}

thread_local! {
    static DESK: RefCell<Desk> = RefCell::default();
}

/// Gives the memory back that the searches of all threads wrote to: up to 250 MB for each in the deep mode.
pub fn clear() {
    rayon::broadcast(|_| DESK.take());
}

/// What turns do to the strips of a layer.
pub struct Strips {
    /// Pieces of a strip beside the one they are compared with.
    sides: usize,
    /// By face and the powers of the face, of the layer and of the deepest layer.
    to: Vec<Places>,
    /// A number for a piece of a colour at a place, by orbit, colour and place.
    keys: Box<[[[u64; 32]; 6]; 3]>,
}

/// The stickers of the strips of a layer of a cube of size `n`, counted from 0 at the face, by orbit: face by face and clockwise about it.
fn places(n: usize, layer: usize) -> [Vec<usize>; 3] {
    let (m, h) = (n - 1, n / 2);
    let at = |side: usize, face: usize, along: usize| {
        let (r, c) = match side {
            0 => (layer, along),
            1 => (along, m - layer),
            2 => (m - layer, m - along),
            _ => (m - along, layer),
        };
        face * n * n + r * n + c
    };
    let orbit = |along: usize| (0..24).map(|i| at(i % 4, i / 4, along)).collect();
    // The middle first; an even cube has two, and one orbit less.
    if n % 2 == 1 { [orbit(h), orbit(h - 1), orbit(h + 1)] } else { [orbit(h), orbit(h - 1), Vec::new()] }
}

/// The places after a turn. `NEW`: as above.
#[inline(always)]
fn sent<const NEW: bool>(to: &Places, s: &Pieces) -> Pieces {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut out = [[0u8; 24]; 3];
        for o in 0..3 {
            // Every processor of this kind has these, and all that is read and written is within the arrays.
            unsafe {
                let table = vld1q_u8_x2(to[o].as_ptr());
                vst1q_u8(out[o].as_mut_ptr(), vqtbl2q_u8(table, vld1q_u8(s[o].as_ptr())));
                vst1_u8(out[o].as_mut_ptr().add(16), vqtbl2_u8(table, vld1_u8(s[o].as_ptr().add(16))));
            }
        }
        out
    }
    #[cfg(target_arch = "x86_64")]
    if NEW {
        use std::arch::x86_64::*;
        let mut out = [[0u8; 24]; 3];
        for o in 0..3 {
            // All that is read and written is within the arrays.
            unsafe {
                let halves = [_mm_loadu_si128(to[o].as_ptr().cast()), _mm_loadu_si128(to[o].as_ptr().add(16).cast())];
                let pick = |at: __m128i| _mm_blendv_epi8(_mm_shuffle_epi8(halves[0], at), _mm_shuffle_epi8(halves[1], at), _mm_cmpgt_epi8(at, _mm_set1_epi8(15)));
                _mm_storeu_si128(out[o].as_mut_ptr().cast(), pick(_mm_loadu_si128(s[o].as_ptr().cast())));
                _mm_storel_epi64(out[o].as_mut_ptr().add(16).cast(), pick(_mm_loadl_epi64(s[o].as_ptr().add(16).cast())));
            }
        }
        return out;
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::array::from_fn(|o| std::array::from_fn(|i| to[o][s[o][i] as usize & 31]))
}

impl Strips {
    pub fn new(odd: bool) -> Strips {
        let g = Geometry::new(6 + odd as usize);
        let at = places(g.n, 1);
        let whole: Vec<usize> = (0..6 * g.n * g.n).collect();
        // What a turn of one layer does, as the places that the stickers come from.
        let layer = |face: usize, depth: usize, power: usize| -> Vec<usize> {
            if power == 0 {
                return whole.clone();
            }
            let wide = |width: usize, power: usize| g.move_src((face + 6 * (width - 1)) * 3 + power - 1);
            let from = wide(depth, power);
            if depth == 1 { from.iter().map(|&x| x as usize).collect() } else { wide(depth - 1, 4 - power).iter().map(|&x| from[x as usize] as usize).collect() }
        };
        let to = (0..6 * 64)
            .map(|k| {
                let (face, powers) = (k / 64, [k / 16 % 4, k / 4 % 4, k % 4]);
                let from = powers.iter().enumerate().fold(whole.clone(), |f, (d, &p)| layer(face, d + 1, p).iter().map(|&x| f[x]).collect());
                std::array::from_fn(|o| {
                    let mut to = [0u8; 32];
                    for (i, &x) in at[o].iter().enumerate() {
                        to[at[o].iter().position(|&y| y == from[x]).expect("an orbit is closed under turns")] = i as u8;
                    }
                    to
                })
            })
            .collect();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let keys = Box::new(std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| next()))));
        Strips { sides: 1 + odd as usize, to, keys }
    }

    #[inline(always)]
    fn to(&self, c: &Chance, power: usize) -> &Places {
        &self.to[c.face as usize * 64 + c.outer as usize * 16 + power * 4 + c.deep as usize]
    }

    /// The strips of a layer of a cube of size `n` given by its stickers.
    pub fn read(f: &[u8], n: usize, layer: usize) -> Pieces {
        let (mut out, mut count) = ([[0; 24]; 3], [[0usize; 6]; 3]);
        for (o, at) in places(n, layer).iter().enumerate() {
            for (i, &s) in at.iter().enumerate() {
                let c = f[s] as usize;
                out[o][4 * c + count[o][c]] = i as u8;
                count[o][c] += 1;
            }
        }
        out
    }

    /// How much less likely a choice is for a turn that it costs, where the word is filled in at random.
    fn dear(&self, chances: &[Chance]) -> f32 {
        let [mut low, mut high] = DEAR;
        for _ in 0..12 {
            let dear = (low + high) / 2.0;
            // How many random ways there are, as a logarithm: what the four powers of every chance add to that.
            let spread: f32 = chances.iter().map(|c| {
                let share = c.cost.map(|x| (-dear * x).exp());
                let all: f32 = share.iter().sum();
                all.ln() + dear * share.iter().zip(&c.cost).map(|(s, x)| s * x).sum::<f32>() / all
            }).sum();
            if spread > ENOUGH * ORBIT * self.sides as f32 { low = dear } else { high = dear }
        }
        low
    }

    /// What the chances do, in places that go along with the cheapest powers. Returns where those lie in the end.
    fn moves(&self, chances: &[Chance], out: &mut Vec<Move>) -> Places {
        let mut at: Places = std::array::from_fn(|_| std::array::from_fn(|i| i as u8));
        out.clear();
        out.extend(chances.iter().map(|c| {
            let main = (0..4).min_by(|&p, &q| c.cost[p].total_cmp(&c.cost[q])).expect("there are four");
            let to: [Places; 4] = std::array::from_fn(|q| std::array::from_fn(|o| at[o].map(|x| self.to(c, q)[o][x as usize & 31])));
            at = to[main];
            let mut back = [[0; 32]; 3];
            (0..=self.sides).for_each(|o| (0..24).for_each(|i| back[o][at[o][i] as usize & 31] = i as u8));
            Move { to: to.map(|to| std::array::from_fn(|o| to[o].map(|x| back[o][x as usize & 31]))), main }
        }));
        at
    }

    /// Before every chance, by the power taken there: the chance that two pieces end in one strip. `at`: where the places lie in the end.
    fn pairs(&self, chances: &[Chance], moves: &[Move], at: &Places, dear: f32, out: &mut Vec<[Pairs; 2]>) {
        let mut after = [[[0f32; 32]; 32]; 2];
        for (side, after) in after.iter_mut().enumerate().take(self.sides) {
            (0..24).for_each(|i| (0..24).for_each(|k| after[i][k] = (at[side + 1][i] == at[0][k]) as u8 as f32));
        }
        if out.len() < chances.len() {
            out.resize(chances.len(), [[[[0.0; 4]; 32]; 32]; 2]);
        }
        for (t, (c, Move { to, .. })) in chances.iter().zip(moves).enumerate().rev() {
            let share: [f32; 4] = c.cost.map(|x| (-dear * x).exp());
            let all: f32 = share.iter().sum();
            let share = share.map(|x| x / all);
            for side in 0..self.sides {
                let (table, old) = (&mut out[t][side], after[side]);
                for i in 0..24 {
                    let rows: [&[f32; 32]; 4] = std::array::from_fn(|q| &old[to[q][side + 1][i] as usize & 31]);
                    for k in 0..24 {
                        let v: [f32; 4] = std::array::from_fn(|q| rows[q][to[q][0][k] as usize & 31]);
                        table[i][k] = v.map(|v| v + FLOOR);
                        after[side][i][k] = v.iter().zip(&share).map(|(v, s)| v * s).sum();
                    }
                }
            }
        }
    }

    /// How likely a state is to end well after each of the four powers, as logarithms.
    #[inline(always)]
    fn judge<const SIDES: usize, const NEW: bool>(pairs: &[Pairs; 2], s: &Pieces) -> Four {
        let mut sum = four::all(0.0);
        for c in 0..6 {
            let mut both = four::all(1.0);
            for (pairs, beside) in pairs.iter().zip(&s[1..]).take(SIDES) {
                let e: [[Four; 4]; 4] = std::array::from_fn(|a| {
                    let row = &pairs[beside[4 * c + a] as usize & 31];
                    std::array::from_fn(|b| four::read(&row[s[0][4 * c + b] as usize & 31]))
                });
                // The permanent from those of two rows and two columns.
                let two = |r: usize, a: usize, b: usize| four::mad::<NEW>(e[r][a], e[r + 1][b], four::mul(e[r][b], e[r + 1][a]));
                let mut v = four::mul(two(0, 0, 1), two(2, 2, 3));
                for (a, b, c, d) in [(0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)] {
                    v = four::mad::<NEW>(two(0, a, b), two(2, c, d), v);
                }
                both = four::mul(both, v);
            }
            sum = four::add(sum, four::ln::<NEW>(both));
        }
        sum
    }

    /// The same number for states that are the same.
    #[inline(always)]
    fn name(&self, s: &Pieces) -> u64 {
        let mut sum = 0u64;
        for o in 0..3 {
            for c in 0..6 {
                let keys = &self.keys[o][c];
                for b in 0..4 {
                    sum = sum.wrapping_add(keys[s[o][4 * c + b] as usize & 31]);
                }
            }
        }
        sum
    }

    /// Whether the strips are whole, where the places lie as in `at`.
    fn is_whole(&self, s: &Pieces, at: &Places) -> bool {
        (0..6).all(|c| {
            let set = |o: usize| s[o][4 * c..4 * c + 4].iter().fold(0u32, |m, &x| m | 1 << at[o][x as usize]);
            (1..=self.sides).all(|o| set(o) == set(0))
        })
    }

    /// The cheapest ways found to join the strips of a layer, at most `many`, no two of them alike but for a few chances, as a power for every
    /// chance. So many states are kept at a time.
    fn search(&self, chances: &[Chance], start: &Pieces, width: usize, weight: f32, many: usize, desk: &mut Desk) -> Vec<Vec<u8>> {
        if self.sides == 2 { self.beam::<2>(chances, start, width, weight, many, desk) } else { self.beam::<1>(chances, start, width, weight, many, desk) }
    }

    fn beam<const SIDES: usize>(&self, chances: &[Chance], start: &Pieces, width: usize, weight: f32, many: usize, desk: &mut Desk) -> Vec<Vec<u8>> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn with<const SIDES: usize>(s: &Strips, chances: &[Chance], start: &Pieces, to: [usize; 2], weight: f32, desk: &mut Desk) -> Vec<Vec<u8>> {
                s.beam_on::<SIDES, true>(chances, start, to[0], weight, to[1], desk)
            }
            // The processor has what it is compiled for.
            return unsafe { with::<SIDES>(self, chances, start, [width, many], weight, desk) };
        }
        self.beam_on::<SIDES, false>(chances, start, width, weight, many, desk)
    }

    #[inline(always)]
    fn beam_on<const SIDES: usize, const NEW: bool>(&self, chances: &[Chance], start: &Pieces, width: usize, weight: f32, many: usize, desk: &mut Desk) -> Vec<Vec<u8>> {
        let Desk { moves, pairs, now, new, values, back, begin, seen, bits } = desk;
        // Whole strips stay whole once the deepest layer has turned for the last time.
        let count = chances.iter().rposition(|c| c.deep != 0).map_or(0, |t| t + 1);
        let (dear, at) = (self.dear(&chances[..count]), self.moves(&chances[..count], moves));
        self.pairs(&chances[..count], moves, &at, dear, pairs);
        let room = 2 * width;
        seen.clear();
        seen.resize((2 * room).next_power_of_two(), (0, 0, 0));
        bits.clear();
        bits.resize((room / 8).next_power_of_two(), 0);
        let last = bits.len() - 1;
        // Where a name is that was seen at this chance, or else the place for it.
        let find = |seen: &[(u64, u32, u32)], name: u64, chance: u32| {
            let mask = seen.len() - 1;
            let mut at = (name >> 20) as usize & mask;
            while seen[at].1 == chance && seen[at].0 != name {
                at = (at + 1) & mask;
            }
            at
        };
        back.clear();
        begin.clear();
        now.clear();
        now.push(State { made: *start, name: self.name(start), spent: 0.0, from: 0 });
        // The children that are there already, as a share of those made.
        let mut twice = 0.0;
        for (t, ((c, Move { to, main }), pairs)) in chances[..count].iter().zip(moves.iter()).zip(pairs.iter()).enumerate() {
            let weight = weight * dear * (1.0 + TILT * (2.0 * t as f32 / count as f32 - 1.0));
            values.clear();
            values.resize(now.len(), [0.0; 4]);
            let (mut best, cost) = (four::all(f32::MIN), four::read(&c.cost.map(|c| weight * c)));
            // Not as a closure, which would be compiled for any processor.
            for (s, v) in now.iter().zip(values.iter_mut()) {
                let g = four::sub(Self::judge::<SIDES, NEW>(pairs, &s.made), four::add(cost, four::all(weight * s.spent)));
                best = four::max(best, g);
                four::write(g, v);
            }
            // The value that all but as many as are wanted are below.
            let most = ((width as f32 / (1.0 - twice)) as usize).min(room);
            let mut least = f32::MIN;
            if 4 * values.len() > most {
                let mut top = [0.0; 4];
                four::write(best, &mut top);
                let top = top.into_iter().fold(f32::MIN, f32::max);
                let mut bins = [0u32; BINS];
                values.iter().flatten().for_each(|v| bins[(((top - v) * FINE) as usize).min(BINS - 1)] += 1);
                let (mut sum, mut b) = (0, 0);
                while b < BINS - 1 && sum + bins[b] as usize <= most {
                    sum += bins[b] as usize;
                    b += 1;
                }
                // What is so far behind that it is not counted is lost anyway. If one bin holds too many, as many of them as there is room for.
                least = top - b.max(1) as f32 / FINE;
            }
            let (chance, mut made) = (t as u32 + 1, 0);
            new.clear();
            bits.fill(0);
            'all: for (i, v) in values.iter().enumerate() {
                for q in (0..4).filter(|q| q != main) {
                    if v[q] < least {
                        continue;
                    }
                    if new.len() == room {
                        break 'all;
                    }
                    made += 1;
                    let x = sent::<NEW>(&to[q], &now[i].made);
                    let x = State { made: x, name: self.name(&x), spent: now[i].spent + c.cost[q], from: (4 * i + q) as u32 };
                    let at = find(seen, x.name, chance);
                    if seen[at].1 != chance {
                        seen[at] = (x.name, chance, new.len() as u32);
                        bits[(x.name >> 6) as usize & last] |= 1 << (x.name & 63);
                        new.push(x);
                    } else if x.spent < new[seen[at].2 as usize].spent {
                        new[seen[at].2 as usize] = x;
                    }
                }
            }
            // The cheapest power costs nothing and leaves a state what it is, unless one of the new ones is the same for less.
            let mut kept = 0;
            for i in 0..now.len() {
                if values[i][*main] < least {
                    continue;
                }
                if kept + new.len() == room {
                    break;
                }
                made += 1;
                let x = State { from: (4 * i + main) as u32, ..now[i] };
                if bits[(x.name >> 6) as usize & last] >> (x.name & 63) & 1 != 0 {
                    let at = find(seen, x.name, chance);
                    if seen[at].1 == chance {
                        let same = &mut new[seen[at].2 as usize];
                        if same.spent < x.spent {
                            continue;
                        }
                        same.spent = f32::INFINITY;
                    }
                }
                now[kept] = x;
                kept += 1;
            }
            now.truncate(kept);
            now.extend(new.iter().filter(|x| x.spent < f32::INFINITY));
            begin.push(back.len());
            back.extend(now.iter().map(|x| x.from));
            twice = if made > 0 { (1.0 - now.len() as f32 / made as f32).min(0.5) } else { 0.0 };
        }
        let mut ends: Vec<usize> = (0..now.len()).filter(|&i| self.is_whole(&now[i].made, &at)).collect();
        ends.sort_by(|&i, &j| now[i].spent.total_cmp(&now[j].spent));
        let mut out: Vec<Vec<u8>> = Vec::new();
        for &end in ends.iter().take(if many > 1 { LOOKED } else { 1 }) {
            // After the last chance that matters the layer turns with the next one further out, for nothing.
            let mut word: Vec<u8> = chances.iter().map(|c| c.along).collect();
            let mut at = end;
            for (t, &first) in begin.iter().enumerate().rev() {
                let from = back[first + at];
                word[t] = (from % 4) as u8;
                at = from as usize / 4;
            }
            if out.iter().all(|w| w.iter().zip(&word).filter(|(a, b)| a != b).count() >= APART) {
                out.push(word);
                if out.len() == many {
                    break;
                }
            }
        }
        out
    }

    /// The plan with the strips of an open layer joined, in at most `many` ways.
    fn join(&self, plan: &Plan, layer: usize, start: &Pieces, [width, many]: [usize; 2], weight: f32, steps: &Steps, desk: &mut Desk) -> Vec<Plan> {
        let found = self.search(&plan.chances(layer, steps), start, width, weight, many, desk);
        found.into_iter().map(|word| { let mut p = plan.clone(); p.layers[layer] = word; p }).collect()
    }

    /// States a second that all threads together get through, each with a search of its own on a word like any other.
    pub fn speed(&self) -> f64 {
        const WIDTH: usize = 2048;
        let (mut x, mut face) = (1u64, 0);
        let mut draw = |n: u64| {
            x = x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            ((x >> 33) % n) as u8
        };
        let word: Vec<[u8; 3]> = (0..40).map(|_| {
            face = (face + 1 + draw(2) + 3 * draw(2)) % 6;
            [face, 1 + draw(3), 1 + draw(3)]
        }).collect();
        let chances = Plan::new(4, 1, word.into_iter()).chances(2, &Steps::new(4, LEFT));
        let start = std::array::from_fn(|_| std::array::from_fn(|i| (7 * i + 5) as u8 % 24));
        // The first time the threads only make room.
        (0..3).map(|_| {
            let begun = Instant::now();
            let states = rayon::broadcast(|_| DESK.with_borrow_mut(|desk| {
                self.search(&chances, &start, WIDTH, WEIGHT, 1, desk);
                desk.back.len()
            }));
            states.iter().sum::<usize>() as f64 / begun.elapsed().as_secs_f64()
        }).fold(0.0, f64::max)
    }

    /// The best of the plans with all their layers decided, the cheapest first. `pieces`: by cube and layer, from the one behind the face.
    pub fn fill(&self, mut ways: Vec<Way>, pieces: &[Vec<Pieces>], e: &Passes) -> Vec<Way> {
        let Some(depth) = ways.first().map(|w| w.plan.layers.len()) else { return ways };
        let steps = Steps::new(depth, LEFT);
        let rank = |ways: &mut Vec<Way>| ways.par_sort_by_cached_key(|w| ((w.spent as f32 + w.plan.worth(&steps)) * 1024.0) as u32);
        rank(&mut ways);
        // The best words; if nothing comes of them, the next ones.
        for some in ways.chunks(e.keep) {
            let mut ways = some.to_vec();
            for _ in 0..depth - 3 {
                ways.truncate(e.keep);
                let (mut done, mut left): (Vec<Vec<Way>>, Vec<Way>) = (Vec::new(), ways);
                // Where too few come through, the others try again with less regard for what it costs.
                for part in [1.0, 0.8, 0.6, 0.45] {
                    let found: Vec<(Way, Vec<Way>)> = left.into_par_iter().with_max_len(1).map(|w| {
                        let layer = w.plan.order().find(|&k| w.plan.is_open(k)).expect("one layer is decided at a time");
                        let start = &pieces[w.base as usize][layer - 1];
                        let plans = DESK.with_borrow_mut(|desk| self.join(&w.plan, layer, start, [e.width, e.many], part * WEIGHT, &steps, desk));
                        let next = plans.into_iter().map(|plan| Way { plan, ..w }).collect();
                        (w, next)
                    }).collect();
                    left = Vec::new();
                    found.into_iter().for_each(|(w, next)| if next.is_empty() { left.push(w) } else { done.push(next) });
                    if done.len() >= e.keep.div_ceil(8) || left.is_empty() {
                        break;
                    }
                }
                ways = done.concat();
                rank(&mut ways);
            }
            if !ways.is_empty() {
                return ways;
            }
        }
        Vec::new()
    }
}

/// A plan, the cube it begins from, and the turns that led to that cube.
#[derive(Clone, Debug)]
pub struct Way {
    pub base: u32,
    pub spent: usize,
    pub plan: Plan,
}

/// How further layers are joined on many words, one layer after another: how many of the best ways go on to the next layer, the states kept
/// in a search, and the ways taken from it.
#[derive(Clone, Copy, Debug)]
pub struct Passes {
    pub keep: usize,
    pub width: usize,
    pub many: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }

        /// A word of turns (face, width, power), widths up to 3, no two in a row about one face with one width.
        fn word(&mut self, length: usize) -> Vec<[u8; 3]> {
            let mut out: Vec<[u8; 3]> = Vec::new();
            while out.len() < length {
                let turn = [self.below(6), 1 + self.below(3), 1 + self.below(3)].map(|x| x as u8);
                if out.last().is_none_or(|l| l[0] % 3 != turn[0] % 3) {
                    out.push(turn);
                }
            }
            out
        }
    }

    fn turned(g: &Geometry, f: &[u8], turns: &[u16]) -> Vec<u8> {
        let mut f = f.to_vec();
        turns.iter().for_each(|&m| g.apply(&mut f, m as usize));
        f
    }

    #[test]
    fn a_plan_does_what_its_word_does() {
        let mut draw = Random(5);
        for (n, first) in [(8, 1), (11, 3), (12, 2), (13, 4)] {
            let (g, h) = (Geometry::new(n), n / 2);
            let word = draw.word(30);
            let plan = Plan::new(h, first, word.iter().copied());
            assert_eq!((plan.turns().len(), plan.cost()), (30, 30));
            // The same turns on the cube of the layers that the word is about.
            let layers: Vec<usize> = [0, first].into_iter().chain(h - 1..=n - h).chain([n - 1 - first, n - 1]).collect();
            let small = Geometry::new(layers.len());
            let f = turned(&g, &g.solved(), &(0..50).map(|_| draw.below(g.move_count()) as u16).collect::<Vec<_>>());
            let own: Vec<u16> = word.iter().map(|&[face, width, power]| number(face as usize, width as usize, power as usize)).collect();
            assert_eq!(g.sub_facelets(&turned(&g, &f, &plan.turns()), &layers), turned(&small, &g.sub_facelets(&f, &layers), &own));
            // Turns of one axis in another order are the same plan, another word is not.
            let mut other = word.clone();
            other.insert(3, [(word[2][0] + 3) % 6, 1, 1]);
            let mut swapped = other.clone();
            swapped.swap(2, 3);
            let key = |w: &[[u8; 3]]| Plan::new(h, first, w.iter().copied()).key();
            assert_eq!(key(&other), key(&swapped));
            assert_ne!(key(&other), key(&word));
        }
    }

    #[test]
    fn further_layers_are_joined() {
        let mut draw = Random(3);
        for n in [8, 9, 12, 13] {
            let (g, h, strips) = (Geometry::new(n), n / 2, Strips::new(n % 2 == 1));
            let f = turned(&g, &g.solved(), &(0..40 * n).map(|_| draw.below(g.move_count()) as u16).collect::<Vec<_>>());
            let pieces: Vec<Pieces> = (1..h - 1).map(|k| Strips::read(&f, n, k)).collect();
            // Words that say nothing about the strips of the layer they are made with. Few of them leave a narrow search a way.
            let ways: Vec<Way> = (0..64).map(|k| Way { base: 0, spent: k, plan: Plan::new(h, 1, draw.word(90).into_iter()) }).collect();
            let found = strips.fill(ways, &[pieces], &Passes { keep: 8, width: 8192, many: 2 });
            assert!(!found.is_empty(), "size {n}");
            for w in &found {
                assert_eq!(w.plan.turns().len(), w.plan.cost());
                let y = turned(&g, &f, &w.plan.turns());
                for layer in 2..h - 1 {
                    let [middle, one, two] = places(n, layer);
                    assert!((0..24).all(|i| y[middle[i]] == y[one[i]] && (two.is_empty() || y[middle[i]] == y[two[i]])), "size {n}, layer {layer}");
                }
            }
        }
    }

    #[test]
    fn logarithms_are_near_enough() {
        for x in [1e-30f32, 0.003, 0.5, 1.0, 7.3, 1e9] {
            let mut y = [0.0; 4];
            four::write(four::ln::<false>(four::all(x)), &mut y);
            assert!(y.iter().all(|y| (y - x.ln()).abs() < 0.01), "{x}: {y:?}");
        }
    }
}
