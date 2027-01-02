//! How far a 3x3x3 is from solved at least, by large sets, and the search that asks them: for the shortest solution of one cube
//! (`shortest3.rs`), and for programs that ask of a great many cubes whether they have a solution of so many moves (`finish3.rs`).
//!
//! What is asked is the distance to the subgroup in which every sticker shows its own or the opposite colour. Its cosets are, for the
//! corners, the twists and which corners belong to the other tetrad (153,090; 3,393 up to the 48 symmetries) and, for the edges, which
//! slice each belongs to (34,650) and the flips (2,048): the coordinate that Sebastiano Tronto uses in his optimal solver ("H48").
//! Of its 2.4e11 cosets up to symmetry only 1.1e9 are at most ten moves away. So no distances are kept but sets: for every number of
//! moves up to `FAR` the cosets that are at most so far, each as a few marks in one word of 64 bits (a blocked Bloom filter). A question
//! reads one word. It is never refused by mistake, and the largest set takes about six in a hundred that it should refuse.
//!
//! Most of the time goes into the questions where the largest set can refuse for the first time. There the moves that lead to them are
//! taken together (`Window`): what they show on the inverse is the same for both quarter turns of a face and does not change with half
//! turns, so a third of the questions answers for all of them, and the corners of 82 questions are summed up at once.

use crate::c3::{C3, T3};
use crate::cube::{skip_move, tables as cube_tables};
use crate::search::fetch_at;
use crate::tables::{load_or_gen, memory, table_dir, Bytes};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What a place counts for in the sums that make the corner coordinate: twists of
/// corners 0 to 3 and 4 to 6 in base three, then which corners are from the other tetrad.
const CORNER: [u8; 16] = [27, 9, 3, 1, 9, 3, 1, 0, 1, 2, 4, 8, 16, 32, 64, 128];

/// Sixteen bytes at once.
pub(crate) mod v {
    #[cfg(target_arch = "aarch64")]
    pub use arm::*;
    #[cfg(target_arch = "x86_64")]
    pub use x86::*;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    pub use plain::*;

    /// How the operations are made that take bytes by number.
    pub trait Way {
        fn pick(t: V, i: V) -> V;
        /// `pick` where every place is below 16 or its byte of no use.
        #[inline(always)]
        fn take(t: V, i: V) -> V { Self::pick(t, i) }
        /// By place, and one more bit that says from which of two that differ by that bit.
        #[inline(always)]
        fn either(t: &[[u8; 16]; 2], i: V) -> V { xor(Self::take(load(&t[0]), and(i, 0x0F)), and(i, 0x10)) }
        fn corner_key(c: V) -> u32;
    }

    /// As every processor of its kind can.
    pub struct Any;

    impl Way for Any {
        #[inline(always)]
        fn pick(t: V, i: V) -> V { pick(t, i) }
        #[cfg(target_arch = "aarch64")]
        #[inline(always)]
        fn either(t: &[[u8; 16]; 2], i: V) -> V { either(t, i) }
        #[inline(always)]
        fn corner_key(c: V) -> u32 { corner_key(c) }
    }

    #[cfg(target_arch = "aarch64")]
    mod arm {
        // NEON is part of every 64-bit ARM target.
        use std::arch::aarch64::*;
        pub type V = uint8x16_t;
        #[inline(always)]
        pub fn load(a: &[u8; 16]) -> V { unsafe { vld1q_u8(a.as_ptr()) } }
        #[inline(always)]
        pub fn pick(t: V, i: V) -> V { unsafe { vqtbl1q_u8(t, i) } }
        #[inline(always)]
        pub fn either(t: &[[u8; 16]; 2], i: V) -> V { unsafe { vqtbl2q_u8(vld1q_u8_x2(t.as_ptr() as *const u8), i) } }
        #[inline(always)]
        pub fn xor(a: V, b: V) -> V { unsafe { veorq_u8(a, b) } }
        #[inline(always)]
        pub fn and(a: V, b: u8) -> V { unsafe { vandq_u8(a, vdupq_n_u8(b)) } }
        /// Adds orientations kept in bits 4 and 5, modulo 3.
        #[inline(always)]
        pub fn twist(a: V, b: V) -> V {
            // Below three the difference wraps round and is the larger one.
            unsafe { let s = vaddq_u8(a, b); vminq_u8(s, vsubq_u8(s, vdupq_n_u8(0x30))) }
        }
        #[inline(always)]
        pub fn halves(a: V) -> (u64, u64) {
            unsafe { let w = vreinterpretq_u64_u8(a); (vgetq_lane_u64(w, 0), vgetq_lane_u64(w, 1)) }
        }
        /// Adds eight numbers of two bytes.
        #[inline(always)]
        pub fn add16(a: V, b: V) -> V {
            unsafe { vreinterpretq_u8_u16(vaddq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b))) }
        }
        #[inline(always)]
        pub fn store16(a: V, to: &mut [u16; 8]) { unsafe { vst1q_u16(to.as_mut_ptr(), vreinterpretq_u16_u8(a)) } }
        #[inline(always)]
        pub fn corner_key(c: V) -> u32 {
            unsafe {
                let (t, q) = (vshrq_n_u8::<4>(c), vandq_u8(veorq_u8(c, vshrq_n_u8::<2>(c)), vdupq_n_u8(1)));
                let x = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t), vreinterpretq_u64_u8(q)));
                let x = vmulq_u8(x, load(&super::super::CORNER));
                let x = vpaddq_u8(x, x);
                vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vpaddq_u8(x, x)))
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod x86 {
        // SSE2 is part of every 64-bit x86 processor; for the rest there are two ways.
        use super::{plain, Way};
        use std::arch::x86_64::*;
        pub type V = __m128i;

        #[inline(always)]
        fn bytes(a: V) -> [u8; 16] { unsafe { std::mem::transmute(a) } }
        #[inline(always)]
        pub fn load(a: &[u8; 16]) -> V { unsafe { _mm_loadu_si128(a.as_ptr() as *const V) } }
        #[inline(always)]
        pub fn pick(t: V, i: V) -> V { load(&plain::pick(bytes(t), bytes(i))) }
        #[inline(always)]
        pub fn xor(a: V, b: V) -> V { unsafe { _mm_xor_si128(a, b) } }
        #[inline(always)]
        pub fn and(a: V, b: u8) -> V { unsafe { _mm_and_si128(a, _mm_set1_epi8(b as i8)) } }
        /// Adds orientations kept in bits 4 and 5, modulo 3.
        #[inline(always)]
        pub fn twist(a: V, b: V) -> V {
            // Below three the difference wraps round and is the larger one.
            unsafe { let s = _mm_add_epi8(a, b); _mm_min_epu8(s, _mm_sub_epi8(s, _mm_set1_epi8(0x30))) }
        }
        #[inline(always)]
        pub fn halves(a: V) -> (u64, u64) {
            unsafe { (_mm_cvtsi128_si64(a) as u64, _mm_cvtsi128_si64(_mm_unpackhi_epi64(a, a)) as u64) }
        }
        /// Adds eight numbers of two bytes.
        #[inline(always)]
        pub fn add16(a: V, b: V) -> V { unsafe { _mm_add_epi16(a, b) } }
        #[inline(always)]
        pub fn store16(a: V, to: &mut [u16; 8]) { unsafe { _mm_storeu_si128(to.as_mut_ptr() as *mut V, a) } }
        #[inline(always)]
        pub fn corner_key(c: V) -> u32 { plain::corner_key(bytes(c)) }
        /// The high half of each byte.
        #[inline(always)]
        pub fn high(a: V) -> V { unsafe { and(_mm_srli_epi16::<4>(a), 15) } }

        /// With the byte shuffles of SSSE3, for functions that were compiled for processors that have them.
        pub struct Ssse3;

        impl Ssse3 {
            /// Sums of four places each of `w`, at most 128, times `a`, below 128, modulo 256.
            #[inline(always)]
            fn fours(w: V, a: V) -> V {
                unsafe { _mm_and_si128(_mm_madd_epi16(_mm_maddubs_epi16(w, a), _mm_set1_epi16(1)), _mm_set1_epi32(255)) }
            }

            /// The lowest bytes of the four numbers in `a` and then of those in `b`.
            #[inline(always)]
            fn together(a: V, b: V) -> u64 {
                unsafe { let x = _mm_packs_epi32(a, b); _mm_cvtsi128_si64(_mm_packus_epi16(x, x)) as u64 }
            }
        }

        impl Way for Ssse3 {
            /// Places of 16 and more give 0.
            #[inline(always)]
            fn pick(t: V, i: V) -> V { unsafe { _mm_shuffle_epi8(t, _mm_adds_epu8(i, _mm_set1_epi8(0x70))) } }
            #[inline(always)]
            fn take(t: V, i: V) -> V { unsafe { _mm_shuffle_epi8(t, i) } }
            #[inline(always)]
            fn corner_key(c: V) -> u32 {
                let x = unsafe { _mm_unpacklo_epi64(high(c), and(xor(c, _mm_srli_epi16::<2>(c)), 1)) };
                let s = Self::fours(load(&super::super::CORNER), x);
                Self::together(s, s) as u32
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    mod plain {
        pub type V = [u8; 16];
        #[inline(always)]
        pub fn load(a: &[u8; 16]) -> V { *a }
        #[inline(always)]
        pub fn pick(t: V, i: V) -> V { i.map(|k| if k < 16 { t[k as usize] } else { 0 }) }
        #[inline(always)]
        pub fn xor(a: V, b: V) -> V { std::array::from_fn(|i| a[i] ^ b[i]) }
        #[inline(always)]
        pub fn and(a: V, b: u8) -> V { a.map(|x| x & b) }
        #[inline(always)]
        pub fn twist(a: V, b: V) -> V {
            std::array::from_fn(|i| { let s = a[i] + b[i]; if s >= 0x30 { s - 0x30 } else { s } })
        }
        #[inline(always)]
        pub fn halves(a: V) -> (u64, u64) {
            (u64::from_le_bytes(a[..8].try_into().unwrap()), u64::from_le_bytes(a[8..].try_into().unwrap()))
        }
        #[inline(always)]
        pub fn add16(a: V, b: V) -> V {
            let mut r = a;
            for i in 0..8 { r[2 * i..][..2].copy_from_slice(&(u16::from_le_bytes([a[2 * i], a[2 * i + 1]]) + u16::from_le_bytes([b[2 * i], b[2 * i + 1]])).to_le_bytes()); }
            r
        }
        #[inline(always)]
        pub fn store16(a: V, to: &mut [u16; 8]) { *to = std::array::from_fn(|i| u16::from_le_bytes([a[2 * i], a[2 * i + 1]])); }
        /// Sums of four bytes each.
        #[inline(always)]
        fn fours(x: [u8; 16]) -> [u8; 4] {
            std::array::from_fn(|k| x[4 * k].wrapping_add(x[4 * k + 1]).wrapping_add(x[4 * k + 2]).wrapping_add(x[4 * k + 3]))
        }
        #[inline(always)]
        pub fn corner_key(c: V) -> u32 {
            u32::from_le_bytes(fours(std::array::from_fn(|i| super::super::CORNER[i] * if i < 8 { c[i] >> 4 } else { (c[i - 8] ^ c[i - 8] >> 2) & 1 })))
        }
    }
}
use v::{Way, V};

/// Corner coordinates up to the symmetries.
const N_CLASS: usize = 3_393;
/// The largest distance that has a set.
pub const FAR: usize = 10;
/// Cosets at most so many moves from solved, up to symmetry and roughly.
const COUNT: [u64; FAR + 1] = [1, 2, 8, 60, 500, 5_500, 60_000, 700_000, 8_500_000, 100_000_000, 1_150_000_000];

#[derive(Clone, Copy, Debug)]
struct Set {
    from: usize,
    words: u64,
    /// Where its patterns of marks begin.
    like: usize,
}

impl Set {
    #[inline(always)]
    fn place(&self, h: u64) -> usize { self.from + ((h as u128 * self.words as u128) >> 64) as usize }
}

/// Marks that a coset makes in its word, before they are turned round by some of its hash: 1024 patterns of each number of marks.
fn patterns() -> Vec<u64> {
    let mut seed = 1u64;
    let mut out = Vec::new();
    for n in 0..8 {
        for _ in 0..1024 {
            let mut x = 0u64;
            while x.count_ones() < n {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                x |= 1 << (seed >> 58);
            }
            out.push(x);
        }
    }
    out
}

/// A move, applied after the cube and, inverted, before its inverse.
#[derive(Clone, Copy)]
struct Turn {
    /// Edges and corners: where each position's piece comes from, and what it turns by.
    from: [[u8; 16]; 2],
    by: [[u8; 16]; 2],
    /// The inverse move as a position: piece, and its orientation in bits 4 and 5.
    back: [[u8; 16]; 2],
}

/// What a symmetry does to the edges, after a move on the cube or before one on the other side: the place that each place shows,
/// what it is flipped by, and the slice of each piece, its flip in bit 4, if it is not flipped and if it is.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Eye {
    from: [u8; 16],
    flip: [u8; 16],
    name: [[u8; 16]; 2],
}
/// By symmetry. There are 48; the rest are there so that no index needs a check.
type Eyes = [Eye; 64];

/// A cube and its inverse.
#[derive(Clone, Copy)]
pub struct Both {
    e: V,
    c: V,
    ie: V,
    ic: V,
}

/// The last moves before the largest set is asked about the inverse, as far as they show there: nothing, a quarter turn of a
/// face, or a turn and after it a quarter turn of another face. All `LANES` of them are looked at together.
struct Lanes {
    /// The first turn (18: none), and the face of the quarter turn (6: none).
    first: [u8; LANES],
    face: [u8; LANES],
    /// By place and corner: what it adds to the twists (16 bits) and to the tetrads (8 bits) of each lane.
    sums: Box<[[[V; 17]; 64]; 8]>,
}
const LANES: usize = 82;

/// What to ask about the inverse for all ways of the next few moves together: ways that show the same there are asked for once.
#[derive(Default)]
struct Window {
    /// The moves before the last two (18: none).
    pre: Vec<[u8; 2]>,
    /// Places in `pre`, and the lanes that are asked after these moves, as places in `lanes`.
    inner: Vec<(u32, u32, u32)>,
    lanes: Vec<u8>,
    /// By place in `lanes` where its ways begin: the place in `pre`, the next move << 8, and the last one << 13; a half turn, or for
    /// both quarter turns of a face the first of them.
    from: Vec<u32>,
    ways: Vec<u32>,
}

/// What a place counts for in the twists.
const TWIST: [usize; 8] = [729, 243, 81, 27, 9, 3, 1, 0];

pub struct Far3 {
    data: Bytes,
    sets: [Set; FAR + 1],
    marks: Vec<u64>,
    turns: [Turn; 18],
    /// Of the cube itself after a move.
    moved: Box<[Eyes; 18]>,
    /// Of a side when a quarter turn of a face is made on the other one; the last as it is.
    near: Box<[Eyes; 8]>,
    /// By place and corner: what it adds to the twists and the tetrads of a side when a quarter turn of each face is made on the
    /// other one, and when a half turn is made on itself.
    quarter: Box<[[[V; 2]; 64]; 8]>,
    half: Box<[[[V; 2]; 64]; 8]>,
    /// By corner coordinate: the symmetry that takes it to its class, and the number of that on bits that the edges leave free.
    class: Vec<u32>,
    lanes: Lanes,
    /// By the moves (2 to 4), whether the last is a quarter turn for sure, and the face turned before them (6: none).
    windows: Vec<[[Window; 7]; 2]>,
    /// Moves that may come after a move (18: after none).
    follow: [u32; 19],
    /// By the faces turned last on the cube and on its inverse (6: none), and by whether either needs all the moves left: the faces to
    /// turn next, 64 to turn them on the inverse, 128 if half turns are of use.
    ways: [u8; 7 * 7 * 4],
    /// The symmetries, and what each makes of the moves.
    all: Symmetries,
    images: Vec<[u8; 18]>,
}

#[inline(always)]
fn mix(key: u64) -> u64 {
    let p = key as u128 * 0x9E37_79B9_7F4A_7C15;
    p as u64 ^ (p >> 64) as u64
}

/// The number of a class on bits 6 and up that `At::key` has free there: of each byte but the first 2, 3, 5, 6 and 7.
fn spread(class: u32) -> u32 {
    (6..32).filter(|b| matches!(b % 8, 2 | 3 | 5 | 6 | 7)).enumerate().fold(0, |x, (i, b)| x | (class >> i & 1) << b)
}

/// The steps of the searches, made the way `W`.
struct At<'a, W>(&'a Far3, std::marker::PhantomData<W>);

impl<W> std::ops::Deref for At<'_, W> {
    type Target = Far3;
    #[inline(always)]
    fn deref(&self) -> &Far3 { self.0 }
}

/// Makes a step of `At` the fastest way that this processor has. The step is compiled once for each way, so this is asked only once for
/// everything that happens in it.
macro_rules! fastest {
    ($far:expr, $step:ident($($x:ident: $t:ty),*) -> $r:ty) => {{
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("ssse3") {
            #[target_feature(enable = "ssse3")]
            fn fast(far: &Far3, $($x: $t),*) -> $r { far.at::<v::Ssse3>().$step($($x),*) }
            // This processor has them.
            return unsafe { fast($far, $($x),*) };
        }
        $far.at::<v::Any>().$step($($x),*)
    }};
}

fn edges(c: &C3) -> [u8; 16] {
    std::array::from_fn(|i| if i < 12 { c.ep[i] | c.eo[i] << 4 } else { 0xFF })
}

fn corners(c: &C3) -> [u8; 16] {
    std::array::from_fn(|i| if i < 8 { c.cp[i] | c.co[i] << 4 } else { 0 })
}

#[inline(always)]
fn pack(e: V, c: V) -> [u64; 3] {
    let (a, b) = v::halves(e);
    [a, b as u32 as u64, v::halves(c).0]
}

fn tetrad(corner: u8) -> u8 {
    (corner ^ corner >> 2) & 1
}

/// The symmetries of the cube as positions: the 24 rotations, and each after
/// the mirror that swaps R and L (whose twists count the other way).
struct Symmetries {
    rots: Vec<C3>,
    mirror: C3,
}

impl Symmetries {
    fn new(t: &T3) -> Symmetries {
        let rots = cube_tables().rots.iter().map(|r| C3::from_cube(&r.state).unwrap()).collect();
        // The mirror takes each face to itself but for R and L; find where it
        // sends the pieces from what it must do to the moves.
        let face = [0usize, 4, 2, 3, 1, 5];
        let image = |m: usize| face[m / 3] * 3 + 2 - m % 3;
        let place = |n: usize, moved: &dyn Fn(usize, usize) -> bool| -> Vec<u8> {
            (0..n).map(|p| (0..n).find(|&q| (0..6).all(|f| moved(f * 3, p) == moved(image(f * 3), q))).unwrap() as u8).collect()
        };
        let mut mirror = C3::identity();
        mirror.cp.copy_from_slice(&place(8, &|m, p| t.moves[m].cp[p] as usize != p));
        mirror.ep.copy_from_slice(&place(12, &|m, p| t.moves[m].ep[p] as usize != p));
        let s = Symmetries { rots, mirror };
        let flips = (0u32..4096).find(|f| {
            let mut s2 = Symmetries { rots: Vec::new(), mirror: s.mirror };
            for i in 0..12 { s2.mirror.eo[i] = (f >> i & 1) as u8; }
            (0..18).all(|m| s2.mirrored(&t.moves[m]) == t.moves[image(m)])
        }).expect("the mirror takes moves to moves");
        let mut s = s;
        for i in 0..12 { s.mirror.eo[i] = (flips >> i & 1) as u8; }
        s
    }

    /// The mirror image of a cube.
    fn mirrored(&self, c: &C3) -> C3 {
        let m = &self.mirror;
        let mut flat = *c;
        for x in &mut flat.co { *x = (3 - *x) % 3; }
        m.inverse().mul(&flat).mul(m)
    }

    fn turned(&self, k: usize, c: &C3) -> C3 {
        let r = &self.rots[k % 24];
        let x = r.inverse().mul(c).mul(r);
        if k >= 24 { self.mirrored(&x) } else { x }
    }

    /// What one does to the edges.
    fn eye(&self, k: usize) -> Eye {
        // As far as the edges go the two steps are one.
        let s = if k >= 24 { self.rots[k % 24].mul(&self.mirror) } else { self.rots[k] };
        let i = s.inverse();
        let name: [u8; 16] = std::array::from_fn(|p| if p < 12 { slice(i.ep[p]) | i.eo[p] << 4 } else { 0 });
        Eye {
            from: std::array::from_fn(|j| if j < 12 { s.ep[j] } else { 15 }),
            flip: std::array::from_fn(|j| if j < 12 { s.eo[j] << 4 } else { 0 }),
            name: [name, name.map(|x| x ^ 0x10)],
        }
    }
}

/// The slice an edge belongs to: the ones half turns can take it to.
fn slice(edge: u8) -> u8 {
    if edge >= 8 { 2 } else { edge & 1 }
}

/// Megabytes for the largest set that suit this machine.
pub fn usual() -> usize {
    if memory().is_some_and(|m| m < 7 << 30) { 300 } else { 900 }
}

impl Far3 {
    /// `megabytes` for the largest set (`usual`); the others take 80 more.
    pub fn load(t: &T3, megabytes: usize) -> Far3 {
        // The groups of pieces that half turns keep together.
        for m in [1usize, 4, 7, 10, 13, 16] {
            for p in 0..12 { assert_eq!(slice(t.moves[m].ep[p]), slice(p as u8)); }
            for p in 0..8 { assert_eq!(tetrad(t.moves[m].cp[p]), tetrad(p as u8)); }
        }
        let same: [u8; 16] = std::array::from_fn(|i| i as u8);
        let turns: [Turn; 18] = std::array::from_fn(|m| {
            let (f, b) = (&t.moves[m], t.moves[m].inverse());
            let mut x = Turn { from: [same; 2], by: [[0; 16]; 2], back: [[0; 16]; 2] };
            for i in 0..12 { x.from[0][i] = f.ep[i]; x.by[0][i] = f.eo[i] << 4; x.back[0][i] = b.ep[i] | b.eo[i] << 4; }
            for i in 0..8 { x.from[1][i] = f.cp[i]; x.by[1][i] = f.co[i] << 4; x.back[1][i] = b.cp[i] | b.co[i] << 4; }
            x
        });
        let all = Symmetries::new(t);
        let of: Vec<Eye> = (0..64).map(|k| all.eye(k % 48)).collect();
        let eyes = |f: &dyn Fn(&Eye) -> Eye| -> Eyes { std::array::from_fn(|k| f(&of[k])) };
        let moved: Vec<Eyes> = turns.iter().map(|t| eyes(&|x| Eye {
            from: x.from.map(|j| t.from[0][j as usize]),
            flip: std::array::from_fn(|i| x.flip[i] ^ t.by[0][x.from[i] as usize]),
            name: x.name,
        })).collect();
        let near: Vec<Eyes> = (0..8).map(|f| eyes(&|x| {
            let back: [u8; 16] = if f < 6 { turns[3 * f].back[0] } else { same };
            let name = |flip: u8| std::array::from_fn(|p| x.name[0][back[p] as usize & 15] ^ back[p] & 0x10 ^ flip);
            Eye { name: [name(0), name(0x10)], ..*x }
        })).collect();
        // What a corner `x` at the place `j` adds if it goes to `place` and turns into `corner`.
        let adds = |place: usize, corner: usize| -> (u16, u16) { ((corner / 16 * TWIST[place]) as u16, (tetrad(corner as u8 & 15) as u16) << place & 127) };
        let after = |m: usize, x: usize| { let b = turns[m].back[1][x & 15] as usize; (b & 15) | ((b / 16 + x / 16) % 3 * 16) };
        let table = |f: &dyn Fn(usize, usize, usize) -> (u16, u16)| -> Box<[[[V; 2]; 64]; 8]> {
            let mut out = Box::new([[[v::load(&[0; 16]); 2]; 64]; 8]);
            for (j, by) in out.iter_mut().enumerate() {
                for (x, out) in by.iter_mut().enumerate().filter(|x| x.0 & 15 < 8 && x.0 < 48) {
                    let mut sum = [[0u8; 16]; 2];
                    for face in 0..6 {
                        let (a, b) = f(j, x, face);
                        sum[0][2 * face..][..2].copy_from_slice(&a.to_le_bytes());
                        sum[1][2 * face..][..2].copy_from_slice(&b.to_le_bytes());
                    }
                    *out = sum.map(|s| v::load(&s));
                }
            }
            out
        };
        let quarter = table(&|j, x, f| adds(j, after(3 * f, x)));
        let half = table(&|j, x, f| {
            let t = &turns[3 * f + 1];
            let i = (0..8).find(|&i| t.from[1][i] as usize == j).unwrap();
            adds(i, x % 16 + (x / 16 + t.by[1][i] as usize / 16) % 3 * 16)
        });
        let mut lanes = Lanes { first: [18; LANES], face: [6; LANES], sums: Box::new([[[v::load(&[0; 16]); 17]; 64]; 8]) };
        let pairs = (0..18u8).flat_map(|m| (0..6u8).filter(move |f| f % 3 != m / 3 % 3).map(move |f| (m, f)));
        for (n, (m, f)) in pairs.chain((0..3).map(|f| (3 * f, f + 3))).chain((0..6).map(|f| (18, f))).chain([(18, 6)]).enumerate() { (lanes.first[n], lanes.face[n]) = (m, f); }
        for i in 0..8 {
            for x in (0..48usize).filter(|x| x & 15 < 8) {
                let mut out = [0u8; 17 * 16];
                for p in 0..LANES {
                    let y = if lanes.first[p] < 18 { after(lanes.first[p] as usize, x) } else { x };
                    let (a, b) = adds(i, if lanes.face[p] < 6 { after(3 * lanes.face[p] as usize, y) } else { y });
                    out[2 * p..][..2].copy_from_slice(&a.to_le_bytes());
                    out[11 * 16 + p] = b as u8;
                }
                for (v, b) in lanes.sums[i][x].iter_mut().zip(out.chunks_exact(16)) { *v = v::load(b.try_into().unwrap()); }
            }
        }
        let mut follow = [(1u32 << 18) - 1; 19];
        for a in 0..18u8 { follow[a as usize] = (0..18u8).filter(|&b| !skip_move(a, b)).fold(0, |x, b| x | 1 << b); }
        let ways = std::array::from_fn(|x| {
            let (last, tight) = ([x / 28, x / 4 % 7], [x / 2 % 2 == 1, x % 2 == 1]);
            // On the cube the next face comes after the last one, on the inverse before it.
            let may = |s: usize, f: u8| last[s] == 6 || { let l = last[s] as u8 * 3; if s == 0 { !skip_move(l, f * 3) } else { !skip_move(f * 3, l) } };
            let way = |s: usize| (0..6u8).filter(|&f| may(s, f)).fold(0u8, |a, f| a | 1 << f) | if tight[1 - s] { 0 } else { 128 };
            let cost = |w: u8| (w & 63).count_ones() << (w >> 7);
            if cost(way(1)) < cost(way(0)) { way(1) | 64 } else { way(0) }
        });
        let boxed = |x: Vec<Eyes>| x.into_boxed_slice();
        let mut far = Far3 {
            data: Bytes::Owned(Vec::new()), sets: [Set { from: 0, words: 0, like: 0 }; FAR + 1], marks: patterns(), turns,
            moved: boxed(moved).try_into().ok().unwrap(), near: boxed(near).try_into().ok().unwrap(), quarter, half, class: Vec::new(), lanes, windows: Vec::new(), follow, ways,
            images: (0..48).map(|k| t.moves.map(|m| t.moves.iter().position(|x| *x == all.turned(k, &m)).expect("symmetries take moves to moves") as u8)).collect(), all,
        };
        // The sets, the smallest first: the smaller ones have bits to spare.
        let mut at = 0;
        for (d, set) in far.sets.iter_mut().enumerate() {
            let words = if d == FAR { (megabytes as u64) << 17 } else { (COUNT[d] * [24, 24, 24, 24, 24, 24, 24, 20, 14, 9][d]).div_ceil(64).max(64) };
            let each = words as f64 * 64.0 / COUNT[d] as f64;
            let marks = if each < 3.5 { 2 } else if each < 6.0 { 3 } else if each < 9.0 { 4 } else if each < 13.0 { 5 } else { 6 };
            *set = Set { from: at, words, like: marks * 1024 };
            at += words as usize;
        }
        // Composition of two symmetries: what turning by one and then the other is.
        let probe = [t.moves[0].mul(&t.moves[3]), t.moves[6].mul(&t.moves[0]).mul(&t.moves[4])];
        let named: Vec<[C3; 2]> = (0..48).map(|k| probe.map(|p| far.all.turned(k, &p))).collect();
        let then: Vec<[u8; 48]> = (0..48).map(|a| std::array::from_fn(|b| {
            let x = probe.map(|p| far.all.turned(b, &far.all.turned(a, &p)));
            named.iter().position(|n| *n == x).expect("symmetries are closed") as u8
        })).collect();
        // Classes of corner coordinates: the first of each, and the symmetry that takes the others back to it.
        let same = named.iter().position(|n| *n == probe).unwrap();
        let back: Vec<u32> = then.iter().map(|b| b.iter().position(|&x| x as usize == same).unwrap() as u32).collect();
        let mut fixed: Vec<Vec<u8>> = Vec::new();
        let mut number = vec![0u16; 2187 << 7];
        let mut class = vec![u32::MAX; number.len()];
        for cc in 0..class.len() {
            if class[cc] < u32::MAX { continue; }
            let Some(c) = corner_cube(cc) else { class[cc] = 0; continue };
            let images: [usize; 48] = std::array::from_fn(|k| far.at::<v::Any>().corner_coord(v::load(&corners(&far.all.turned(k, &c)))));
            for (k, &i) in images.iter().enumerate() {
                (number[i], class[i]) = (fixed.len() as u16, spread(fixed.len() as u32) | back[k]);
            }
            fixed.push((0..48u8).filter(|&k| images[k as usize] == cc).collect());
        }
        assert_eq!(fixed.len(), N_CLASS, "classes of corner coordinates");
        far.class = class;
        let windows: Vec<Window> = (0..3 * 2 * 7usize).into_par_iter().map(|x| far.window(t, x / 14 + 2, x / 7 % 2 == 1, x % 7)).collect();
        let mut windows = windows.into_iter();
        far.windows = (0..3).map(|_| std::array::from_fn(|_| std::array::from_fn(|_| windows.next().unwrap()))).collect();
        far.data = load_or_gen(&table_dir().join(format!("sets333-{megabytes}.bin")), at * 8, || far.generate(at, &number, &fixed, &then));
        far
    }

    /// Reads the sets through, so that no search waits for the disk.
    pub fn warm(&self) { self.data.touch(); }

    /// The questions for the next `n` moves on the cube after a turn of the face `last`.
    fn window(&self, t: &T3, n: usize, quarters: bool, last: usize) -> Window {
        let after = |l: usize| (0..18usize).filter(move |&m| self.follow[l] >> m & 1 == 1);
        let begin = if last == 6 { 18 } else { 3 * last };
        let pre: Vec<[u8; 2]> = match n {
            2 => vec![[18, 18]],
            3 => after(begin).map(|b| [18, b as u8]).collect(),
            _ => after(begin).flat_map(|a| after(a).map(move |b| [a as u8, b as u8])).collect(),
        };
        let apply = |c: C3, m: usize| if m < 18 { c.mul(&t.moves[m]) } else { c };
        let cubes: Vec<C3> = pre.iter().map(|p| p.iter().fold(C3::identity(), |c, &m| apply(c, m as usize))).collect();
        // What the ways show on the inverse.
        let mut by = HashMap::<(usize, u64), Vec<u32>>::new();
        for (i, c) in cubes.iter().enumerate() {
            for a in after(if pre[i][1] < 18 { pre[i][1] as usize } else { begin }) {
                // The other quarter turn of the last face shows the same.
                for b in after(a).filter(|b| b % 3 == 0 || b % 3 == 1 && !quarters) {
                    by.entry(self.raw(&apply(apply(*c, a), b).inverse())).or_default().push((i | a << 8 | b << 13) as u32);
                }
            }
        }
        let mut out = Window { pre, ..Window::default() };
        for (i, c) in cubes.iter().enumerate() {
            let from = out.lanes.len() as u32;
            for p in 0..LANES {
                let face = self.lanes.face[p] as usize;
                let c = apply(apply(*c, self.lanes.first[p] as usize), if face < 6 { 3 * face } else { 18 });
                let Some(ways) = by.remove(&self.raw(&c.inverse())) else { continue };
                out.lanes.push(p as u8);
                out.from.push(out.ways.len() as u32);
                out.ways.extend(ways);
            }
            let to = out.lanes.len() as u32;
            if to > from { out.inner.push((i as u32, from, to)); }
        }
        assert!(by.is_empty(), "every way is shown by some lane");
        out.from.push(out.ways.len() as u32);
        out
    }

    /// A cube's coset without turning it.
    fn raw(&self, c: &C3) -> (usize, u64) {
        let by = self.at::<v::Any>();
        (by.corner_coord(v::load(&corners(c))), by.key(0, v::load(&edges(c)), &self.near[6][0]))
    }

    #[inline(always)]
    fn at<W>(&self) -> At<'_, W> { At(self, std::marker::PhantomData) }

    #[inline(always)]
    fn words(&self) -> &[u64] {
        // The file is mapped at a page and the vector is made of words.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr() as *const u64, self.data.len() / 8) }
    }

    /// Whether the coset with this hash may be at most `d` moves from solved.
    #[inline(always)]
    fn has(&self, d: usize, h: u64) -> bool {
        let set = &self.sets[d];
        let marks = self.marks_of(set, h);
        unsafe { !*self.words().get_unchecked(set.place(h)) & marks == 0 }
    }

    #[inline(always)]
    fn marks_of(&self, set: &Set, h: u64) -> u64 { unsafe { self.marks.get_unchecked(set.like + (h & 1023) as usize) }.rotate_right((h >> 10) as u32 & 63) }

    #[inline(always)]
    fn fetch(&self, d: usize, h: u64) { fetch_at(unsafe { self.words().get_unchecked(self.sets[d].place(h)) }); }

    pub fn both(&self, c: &C3) -> Both {
        let i = c.inverse();
        Both { e: v::load(&edges(c)), c: v::load(&corners(c)), ie: v::load(&edges(&i)), ic: v::load(&corners(&i)) }
    }

    /// The cube packed.
    #[inline(always)]
    pub(crate) fn key(&self, c: &C3) -> [u64; 3] { pack(v::load(&edges(c)), v::load(&corners(c))) }

    /// The cubes one turn away from it, packed.
    pub(crate) fn near_keys(&self, c: &C3) -> [[u64; 3]; 18] { fastest!(self, near_keys(c: &C3) -> [[u64; 3]; 18]) }

    /// The cosets of a cube and of its inverse, which will be asked for soon.
    pub fn entries(&self, b: &Both) -> [u64; 2] { fastest!(self, entries(b: &Both) -> [u64; 2]) }

    /// The moves, as bits, that a solution of this cube may be taken to begin with: of those that a symmetry of it takes to each other one.
    pub(crate) fn firsts(&self, c: &C3) -> u32 {
        let same: Vec<&[u8; 18]> = (1..48).filter(|&k| self.all.turned(k, c) == *c).map(|k| &self.images[k]).collect();
        (0..18).filter(|&m| same.iter().all(|i| i[m] as usize >= m)).fold(0, |x, m| x | 1 << m)
    }

    /// How many moves from solved one of `entries` is at least, as far as the sets say: at most `FAR + 1`.
    pub fn low_at(&self, entry: u64) -> u8 { (0..=FAR).rev().find(|&d| !self.has(d, entry)).map_or(0, |d| d as u8 + 1) }

    /// The same of the cube and of its inverse, as `Hunt` is to be told.
    pub fn lows(&self, b: &Both) -> [u8; 2] { self.entries(b).map(|h| self.low_at(h)) }

    fn home(&self, e: V, c: V) -> bool {
        let (a, b) = v::halves(e);
        a == 0x0706_0504_0302_0100 && b as u32 == 0x0B0A_0908 && v::halves(c).0 == 0x0706_0504_0302_0100
    }
}

/// Some cube with this corner coordinate: twists, and which of the first seven places have a corner of the other tetrad.
fn corner_cube(cc: usize) -> Option<C3> {
    let (mut c, mut tw, mut mask) = (C3::identity(), cc >> 7, cc & 127);
    let mut sum = 0;
    for i in (0..7).rev() { c.co[i] = (tw % 3) as u8; sum += c.co[i]; tw /= 3; }
    c.co[7] = (3 - sum % 3) % 3;
    if mask.count_ones() == 3 { mask |= 128; }
    if mask.count_ones() != 4 { return None; }
    let mut of = [0u8..8, 0u8..8].map(|r| r.collect::<Vec<u8>>());
    for (k, v) in of.iter_mut().enumerate() { v.retain(|&q| tetrad(q) as usize == k); }
    for i in 0..8 { c.cp[i] = of[mask >> i & 1].pop().unwrap(); }
    Some(c)
}

impl<W: Way> At<'_, W> {
    #[inline(always)]
    fn near_keys(&self, c: &C3) -> [[u64; 3]; 18] {
        let (e, c) = (v::load(&edges(c)), v::load(&corners(c)));
        std::array::from_fn(|m| { let (e, c) = self.turn(m, e, c); pack(e, c) })
    }

    #[inline(always)]
    fn entries(&self, b: &Both) -> [u64; 2] {
        let at = [self.hash(b.e, b.c), self.hash(b.ie, b.ic)];
        at.iter().for_each(|&h| self.fetch(FAR, h));
        at
    }

    #[inline(always)]
    fn corner_coord(&self, c: V) -> usize {
        let k = W::corner_key(c) as usize;
        let tetrads = ((k >> 16) + (k >> 24)) & 127;
        ((k & 255) * 27 + (k >> 8 & 255)) << 7 | tetrads
    }

    /// The coset by the class and symmetry `x` of the corners and the edges `e`, seen so: all of it in one number.
    #[inline(always)]
    fn key(&self, x: u32, e: V, eye: &Eye) -> u64 {
        // Slices in bits 0 and 1 of each byte and flips in bit 4; the last four edges go in between.
        let (a, b) = v::halves(v::xor(W::either(&eye.name, W::take(e, v::load(&eye.from))), v::load(&eye.flip)));
        a ^ (b as u32 as u64) << 2 ^ ((x & !63) as u64) << 32
    }

    /// The hash of a side with the corner coordinate `at`.
    #[inline(always)]
    fn entry(&self, at: usize, e: V, eyes: &Eyes) -> u64 {
        debug_assert!(at < self.class.len());
        // In range for every cube, and this is the innermost step of all searches.
        let x = unsafe { *self.class.get_unchecked(at) };
        mix(self.key(x, e, &eyes[(x & 63) as usize]))
    }

    #[inline(always)]
    fn hash(&self, e: V, c: V) -> u64 { self.entry(self.corner_coord(c), e, &self.near[6]) }

    /// The same after the move `m` on that side.
    #[inline(always)]
    fn hash_after(&self, [e, c]: [V; 2], m: usize) -> u64 {
        let t = &self.turns[m];
        self.entry(self.corner_coord(v::twist(W::take(c, v::load(&t.from[1])), v::load(&t.by[1]))), e, &self.moved[m])
    }

    #[inline(always)]
    fn turn(&self, m: usize, e: V, c: V) -> (V, V) {
        let t = &self.turns[m];
        (v::xor(W::take(e, v::load(&t.from[0])), v::load(&t.by[0])), v::twist(W::take(c, v::load(&t.from[1])), v::load(&t.by[1])))
    }

    #[inline(always)]
    fn turn_back(&self, m: usize, e: V, c: V) -> (V, V) {
        let t = &self.turns[m];
        (
            v::xor(W::take(v::load(&t.back[0]), v::and(e, 0x0F)), v::and(e, 0x10)),
            v::twist(W::take(v::load(&t.back[1]), v::and(c, 0x0F)), v::and(c, 0x30)),
        )
    }
}

struct Fill<'a> {
    words: &'a [AtomicU64],
    /// Class by corner coordinate, the symmetries that leave each class as it is, and what two of them make.
    number: &'a [u16],
    fixed: &'a [Vec<u8>],
    then: &'a [[u8; 48]],
    depth: usize,
}

impl Far3 {
    /// Every coset up to `FAR` moves from solved, from those near solved on, each of which is gone on from only once.
    fn generate(&self, size: usize, number: &[u16], fixed: &[Vec<u8>], then: &[[u8; 48]]) -> Vec<u8> {
        let mut bytes = vec![0u8; size * 8];
        // Every allocator that there is gives so large a block whole words.
        let (before, words, _) = unsafe { bytes.align_to_mut::<AtomicU64>() };
        assert!(before.is_empty() && words.len() == size);
        let words: &[AtomicU64] = words;
        let begun = std::time::Instant::now();
        let by = self.at::<v::Any>();
        // The name of a coset: the least of the keys that its images under the class's own symmetries have.
        let least = |e: V, c: V| {
            let at = by.corner_coord(c);
            let x = self.class[at];
            fixed[number[at] as usize].iter().map(|&u| by.key(x, e, &self.near[6][then[(x & 63) as usize][u as usize] as usize])).min().unwrap()
        };
        const BY: usize = 6;
        let id = C3::identity();
        let start = (v::load(&edges(&id)), v::load(&corners(&id)));
        let mut met = HashSet::from([least(start.0, start.1)]);
        let mut front: Vec<((V, V), usize)> = vec![(start, 18)];
        for depth in 0..=FAR {
            let fill = Fill { words, number, fixed, then, depth };
            if depth <= BY {
                for x in &front { by.mark(&fill, &[x.0]); }
                if depth == BY { continue; }
                let mut next = Vec::new();
                for &((e, c), last) in &front {
                    for m in (0..18).filter(|&m| last == 18 || m / 3 != last / 3) {
                        let x = by.turn(m, e, c);
                        if met.insert(least(x.0, x.1)) { next.push((x, m)); }
                    }
                }
                front = next;
            } else {
                front.par_iter().with_max_len(64).for_each(|&((e, c), last)| {
                    for m in (0..18).filter(|&m| m / 3 != last / 3) {
                        let x = by.turn(m, e, c);
                        if depth == BY + 1 { by.mark(&fill, &[x]); } else { self.walk(&fill, x, depth - BY - 1, m); }
                    }
                });
            }
        }
        eprintln!("  sets of the 3x3x3 up to {FAR} moves in {:.1} s", begun.elapsed().as_secs_f64());
        words.par_iter().for_each(|w| w.store(w.load(Relaxed).to_le(), Relaxed));
        bytes
    }

    /// Puts what is `rem` moves further into the sets.
    fn walk(&self, fill: &Fill, at: (V, V), rem: usize, last: usize) {
        fastest!(self, walk(fill: &Fill, at: (V, V), rem: usize, last: usize) -> ())
    }
}

impl<W: Way> At<'_, W> {
    #[inline(always)]
    fn walk(&self, fill: &Fill, (e, c): (V, V), rem: usize, last: usize) {
        let mut moves = self.follow[last];
        let mut row = [(e, c); 18];
        let mut n = 0;
        while moves != 0 {
            let m = moves.trailing_zeros() as usize;
            moves &= moves - 1;
            let x = self.turn(m, e, c);
            if rem == 1 { row[n] = x; n += 1; } else { self.0.walk(fill, x, rem - 1, m); }
        }
        if rem == 1 { self.mark(fill, &row[..n]); }
    }

    #[inline(always)]
    fn mark(&self, fill: &Fill, row: &[(V, V)]) {
        let mut at = [(0u64, 0u32, 0u16); 18];
        let last = self.sets[FAR];
        for (a, &(e, c)) in at.iter_mut().zip(row) {
            let i = self.corner_coord(c);
            let x = self.class[i];
            *a = (mix(self.key(x, e, &self.near[6][(x & 63) as usize])), x, fill.number[i]);
            fetch_at(&fill.words[last.place(a.0)]);
        }
        for (&(h, x, class), &(e, _)) in at.iter().zip(row) {
            self.put(fill, h);
            let same = &fill.fixed[class as usize];
            if same.len() > 1 {
                for &u in same {
                    self.put(fill, mix(self.key(x, e, &self.near[6][fill.then[(x & 63) as usize][u as usize] as usize])));
                }
            }
        }
    }

    #[inline(always)]
    fn put(&self, fill: &Fill, h: u64) {
        for set in &self.sets[fill.depth..] {
            let (word, marks) = (&fill.words[set.place(h)], self.marks_of(set, h));
            if word.load(Relaxed) & marks != marks { word.fetch_or(marks, Relaxed); }
        }
    }
}

/// A cube after some moves at the front of its solution and some at the back.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub(crate) struct Node {
    /// The cube and its inverse: edges and corners.
    side: [[V; 2]; 2],
    /// Six bits a move, the latest lowest: 32 for a move on the inverse.
    path: u128,
    id: u32,
    made: u8,
    /// The face turned last on each side; 6 for none.
    last: [u8; 2],
    /// Whether a side is known to need all the moves that are left (with more than `FAR + 1` left: more than `FAR`).
    tight: [u8; 2],
}

impl Node {
    /// The first move of its solution, if it is made.
    pub(crate) fn first(&self) -> Option<u8> {
        (self.made > 0).then(|| (self.path >> (6 * (self.made - 1))) as u8 & 63).filter(|&m| m < 18)
    }
}

/// Positions worked on together.
const BATCH: usize = 64;
/// Questions of a window that are under way in the memory before the first is looked at.
const BEHIND: usize = 64;
const RING: usize = 256;
// A question about the next move: the position in the batch, the side the move is made on, and the move; for the second one also
// whether the other side needs all the moves that are left.
const WHO: u32 = 6;
const SIDE: u32 = 5;
const LOW: u32 = 12;

#[inline(always)]
fn asked(q: u16) -> (usize, usize, usize) { ((q >> WHO) as usize % BATCH, (q >> SIDE) as usize & 1, q as usize & 31) }

/// The moves of a way of a window: its place in `pre`, the two moves after that, and a half turn more (18: none).
#[inline(always)]
fn way_of(way: u32) -> (usize, usize, usize, usize) { ((way & 255) as usize, (way >> 8 & 31) as usize, (way >> 13 & 31) as usize, (way >> 18) as usize) }
/// No half turn after a way.
const NONE: u32 = 18 << 18;

/// A question answered with yes: whose, and the moves.
pub struct Found {
    pub id: u32,
    pub moves: Vec<u8>,
}

/// Questions of a window that the largest set did not refuse: those that the next smaller one does, and those that it does not either.
pub(crate) type Kept = [Vec<u16>; 2];

/// Questions "is there a solution of exactly so many moves?" about many cubes. Their searches advance together, always the positions
/// with the fewest moves left of which there are enough, so that reading the sets does not keep them waiting.
///
/// A move may be made at either end of the solution, that is on the cube or on its inverse. What is asked is the distance to a
/// subgroup that has the half turns, and a move on one of the two is a turn before the other. So a half turn leaves the other's
/// distance as it is, and when that one already takes all the moves left only quarter turns are tried; and the two quarter turns of a
/// face give the other the same distance, which is as good as new: one question, asked first, usually refuses both.
pub struct Hunt<'a> {
    far: &'a Far3,
    wait: [Vec<Node>; 21],
    ask: Box<([u64; 6 * BATCH], [u16; 6 * BATCH])>,
    again: Box<([u64; 18 * BATCH], [u16; 18 * BATCH])>,
    /// Positions that are solved.
    ends: Vec<Node>,
    /// Questions about the cube itself that wait for the table: its hash and the moves.
    held: Vec<(u64, u32)>,
    /// A position after each of the first moves of a window.
    turned: Vec<[[V; 2]; 2]>,
    /// Questions of the windows that were not refused, for `later`.
    pub(crate) kept: Option<Kept>,
    /// Solutions with a half turn before the last `FAR` moves have been looked for.
    pub(crate) quarters: bool,
}

impl<'a> Hunt<'a> {
    pub fn new(far: &'a Far3) -> Hunt<'a> {
        Hunt {
            far, wait: std::array::from_fn(|_| Vec::new()), ask: Box::new(([0; 6 * BATCH], [0; 6 * BATCH])), again: Box::new(([0; 18 * BATCH], [0; 18 * BATCH])),
            ends: Vec::new(), held: Vec::new(), turned: Vec::new(), kept: None, quarters: false,
        }
    }

    /// Asks whether `b`, whose sides are `low` from solved at least, has a solution of `moves` (1 to 20) moves.
    pub fn add(&mut self, b: &Both, low: [u8; 2], moves: usize, id: u32) {
        let tight = low.map(|l| (l as usize > (moves - 1).min(FAR)) as u8);
        self.wait[moves].push(Node { side: [[b.e, b.c], [b.ie, b.ic]], path: 0, id, made: 0, last: [6; 2], tight });
    }

    /// Forgets what has not been answered.
    pub fn clear(&mut self) { for w in &mut self.wait { w.clear(); } }

    /// Cuts the questions of more than `to` moves by their first moves into ones of `to`, for several threads to share.
    pub(crate) fn split(&mut self, to: usize) -> Vec<Node> {
        while let Some(r) = (to + 1..=20).rev().find(|&r| !self.wait[r].is_empty()) { self.step(r); }
        std::mem::take(&mut self.wait[to])
    }

    /// Takes on some of them.
    pub(crate) fn take(&mut self, part: &[Node], moves: usize) { self.wait[moves].extend_from_slice(part); }

    /// Goes on until a solution is found, or until nothing waits (`all`) or there is too little of it to be looked at together.
    /// None too when `stop` says so.
    pub fn work(&mut self, all: bool, stop: &dyn Fn() -> bool) -> Option<Found> {
        let mut turn = 0u32;
        loop {
            if let Some(n) = self.ends.pop() { return Some(Found { id: n.id, moves: word(n.path, n.made as usize) }); }
            // There are few positions nearer than `FAR`, and a solution is not to wait for company.
            let next = (1..=20).find(|&r| self.wait[r].len() >= if (FAR..FAR + 2).contains(&r) { BATCH } else { 1 })
                .or_else(|| if all { (1..FAR + 2).rev().find(|&r| !self.wait[r].is_empty()) } else { None })?;
            self.step(next);
            turn += match next { 14 => 16, 13 => 4, _ => 1 };
            if turn >= 16 {
                turn = 0;
                if stop() { return None; }
            }
        }
    }

    fn step(&mut self, rem: usize) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("ssse3") {
            #[target_feature(enable = "ssse3")]
            fn fast(h: &mut Hunt, rem: usize) { h.step_by::<v::Ssse3>(rem) }
            // This processor has them.
            return unsafe { fast(self, rem) };
        }
        self.step_by::<v::Any>(rem)
    }

    /// Makes the next moves, down to `FAR` left, of the last position that has `rem` left: all on the cube itself.
    #[inline(always)]
    fn window<W: Way>(&mut self, rem: usize) {
        let Some(x) = self.wait[rem].pop() else { return };
        let far = self.far.at::<W>();
        let w = &far.windows[rem - FAR - 2][self.quarters as usize][x.last[0] as usize];
        far.before(&x, w, &mut self.turned);
        let (turned, held, out, kept) = (&self.turned, &mut self.held, &mut self.wait[FAR], &mut self.kept);
        far.ask(w, turned, |hits, hash| {
            if kept.is_some() { for &h in hash { far.fetch(FAR - 1, h); } }
            far.behind(w, turned, hits, held);
            if let Some(kept) = kept { for (&q, &h) in hits.iter().zip(hash) { kept[far.has(FAR - 1, h) as usize].push(q); } }
            if held.len() >= 2 * BATCH { far.settle(&x, w, turned, held, out, None); }
        });
        far.settle(&x, w, turned, held, out, None);
    }

    /// Solutions of one move more than asked for, whose move before the last `FAR` is a half turn: what a window of `n` moves
    /// kept at the position `x`, of the sort `near`.
    pub(crate) fn later(&mut self, x: &Node, n: usize, kept: &[u16], near: bool) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("ssse3") {
            #[target_feature(enable = "ssse3")]
            fn fast(h: &mut Hunt, x: &Node, n: usize, kept: &[u16], near: bool) { h.later_by::<v::Ssse3>(x, n, kept, near) }
            // This processor has them.
            return unsafe { fast(self, x, n, kept, near) };
        }
        self.later_by::<v::Any>(x, n, kept, near)
    }

    #[inline(always)]
    fn later_by<W: Way>(&mut self, x: &Node, n: usize, kept: &[u16], near: bool) {
        let far = self.far.at::<W>();
        let w = &far.windows[n - 2][0][x.last[0] as usize];
        far.before(x, w, &mut self.turned);
        for part in kept.chunks(8) {
            far.after(w, &self.turned, part, &mut self.held);
            far.settle(x, w, &self.turned, &mut self.held, &mut self.wait[FAR], Some(near));
        }
    }

    /// Makes the next move of up to `BATCH` positions that have `rem` left.
    #[inline(always)]
    fn step_by<W: Way>(&mut self, rem: usize) {
        if (FAR + 2..=FAR + 4).contains(&rem) { return self.window::<W>(rem); }
        let (far, left) = (self.far.at::<W>(), rem - 1);
        let (below, this) = self.wait.split_at_mut(rem);
        let (this, out) = (&mut this[0], &mut below[left]);
        let from = this.len().saturating_sub(BATCH);
        let now = &this[from..];
        if left > FAR {
            // Too far for the sets to refuse anything, or to say what is of use.
            for x in now {
                let way = far.way(x, true);
                for m in (0..18).filter(|m| way >> (m / 3) & 1 == 1) { out.push(far.child(x, m, way as usize >> 6 & 1, [0; 2])); }
            }
        } else {
            let asks = far.first(now, left, &mut self.ask);
            let mut n = far.halves(now, left, &mut self.again);
            let (ask, who) = &mut *self.ask;
            let mut kept = 0;
            for j in 0..asks {
                let (h, q) = (ask[j], who[j]);
                (ask[kept], who[kept]) = (h, q);
                kept += far.has(left, h) as usize;
            }
            for j in 0..kept {
                let (k, s, m) = asked(who[j]);
                let tight = (left == 0 || !far.has(left - 1, ask[j])) as u16;
                for turn in [0, 2] {
                    self.again.0[n] = far.hash_after(now[k].side[s], m + turn);
                    self.again.1[n] = (who[j] + turn as u16) | tight << LOW;
                    far.fetch(left, self.again.0[n]);
                    n += 1;
                }
            }
            for j in 0..n {
                let (h, q) = (self.again.0[j], self.again.1[j]);
                if !far.has(left, h) { continue; }
                let (k, s, m) = asked(q);
                let mut tight = [(q >> LOW) as u8; 2];
                tight[s] = (left == 0 || !far.has(left - 1, h)) as u8;
                let y = far.child(&now[k], m, s, tight);
                if left > 0 { out.push(y); } else if far.home(y.side[0][0], y.side[0][1]) { self.ends.push(y); }
            }
        }
        this.truncate(from);
    }
}

/// The steps of a `Hunt`.
impl<W: Way> At<'_, W> {
    /// The side and the faces to turn next; `all`: half turns too, whatever is known.
    #[inline(always)]
    fn way(&self, x: &Node, all: bool) -> u8 {
        let tight = if all { 0 } else { x.tight[0] as usize * 2 + x.tight[1] as usize };
        self.ways[x.last[0] as usize * 28 + x.last[1] as usize * 4 + tight]
    }

    #[inline(always)]
    fn child(&self, x: &Node, m: usize, s: usize, tight: [u8; 2]) -> Node {
        let mut y = *x;
        let (e, c) = self.turn(m, x.side[s][0], x.side[s][1]);
        y.side[s] = [e, c];
        let (e, c) = self.turn_back(m, x.side[1 - s][0], x.side[1 - s][1]);
        y.side[1 - s] = [e, c];
        y.path = x.path << 6 | (s << 5 | m) as u128;
        y.made += 1;
        y.last[s] = (m / 3) as u8;
        y.tight = tight;
        y
    }

    /// Both sides of a position after each of the first moves of a window.
    #[inline(always)]
    fn before(&self, x: &Node, w: &Window, out: &mut Vec<[[V; 2]; 2]>) {
        out.clear();
        let step = |[a, b]: [[V; 2]; 2], m: u8| {
            if m >= 18 { return [a, b]; }
            let (a, b) = (self.turn(m as usize, a[0], a[1]), self.turn_back(m as usize, b[0], b[1]));
            [[a.0, a.1], [b.0, b.1]]
        };
        let (mut last, mut got) = (18, x.side);
        out.extend(w.pre.iter().map(|&[a, b]| {
            if a != last { (last, got) = (a, step(x.side, a)); }
            step(got, b)
        }));
    }

    /// Asks all questions of a window about the inverse; `hit` gets the places of those that the largest set does not refuse.
    #[inline(always)]
    fn ask(&self, w: &Window, turned: &[[[V; 2]; 2]], mut hit: impl FnMut(&[u16], &[u64])) {
        static NOTHING: u64 = 0;
        let set = self.sets[FAR];
        let (words, marks, class, sums) = (self.words()[set.from..].as_ptr(), self.marks[set.like..].as_ptr(), self.class.as_ptr(), &self.lanes.sums);
        let mut ring: [(u64, *const u64); RING] = [(0, &NOTHING); RING];
        let mut hits = ([0u16; 2 * RING], [0u64; 2 * RING]);
        let mut n = 0;
        let test = |ring: &[(u64, *const u64); RING], q: usize, hits: &mut ([u16; 2 * RING], [u64; 2 * RING]), n: &mut usize| unsafe {
            let (h, at) = ring[q.wrapping_sub(BEHIND) % RING];
            let marks = (*marks.add((h & 1023) as usize)).rotate_right((h >> 10) as u32 & 63);
            // At most `BATCH / 2` from before, and no more than `LANES` or `BEHIND` since.
            *hits.0.get_unchecked_mut(*n) = q.wrapping_sub(BEHIND) as u16;
            *hits.1.get_unchecked_mut(*n) = h;
            *n += (!*at & marks == 0) as usize;
        };
        for &(start, from, to) in &w.inner {
            let [_, [e, c]] = turned[start as usize];
            let c = v::halves(c).0;
            let at = |i: usize| &sums[i][(c >> (8 * i)) as usize & 63];
            let s = [at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)];
            // Eleven vectors of twists and six of tetrads.
            let mut sum = [s[0][0]; 17];
            macro_rules! add { ($($j:literal)*) => { $(sum[$j] = v::add16(
                v::add16(v::add16(s[0][$j], s[1][$j]), v::add16(s[2][$j], s[3][$j])), v::add16(v::add16(s[4][$j], s[5][$j]), v::add16(s[6][$j], s[7][$j])));)* } }
            add!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
            let sum: [[u8; 16]; 17] = unsafe { std::mem::transmute(sum) };
            let (twists, tetrads) = (sum.as_ptr() as *const u16, unsafe { sum.as_ptr().add(11) } as *const u8);
            let (low, high) = (v::and(e, 0x0F), v::and(e, 0x10));
            let mut first = [e; 19];
            for (m, x) in first[..18].iter_mut().enumerate() { *x = v::xor(W::take(v::load(&self.turns[m].back[0]), low), high); }
            for q in from as usize..to as usize {
                unsafe {
                    let p = *w.lanes.get_unchecked(q) as usize;
                    debug_assert!(p < LANES);
                    let x = *class.add((*twists.add(p) as usize) << 7).add(*tetrads.add(p) as usize);
                    let eye = self.near.get_unchecked(*self.lanes.face.get_unchecked(p) as usize).get_unchecked((x & 63) as usize);
                    let h = mix(self.key(x, *first.get_unchecked(*self.lanes.first.get_unchecked(p) as usize), eye));
                    let at = words.add(((h as u128 * set.words as u128) >> 64) as usize);
                    test(&ring, q, &mut hits, &mut n);
                    fetch_at(&*at);
                    ring[q % RING] = (h, at);
                }
            }
            if n >= BATCH / 2 { hit(&hits.0[..n], &hits.1[..n]); n = 0; }
        }
        for q in w.lanes.len()..w.lanes.len() + BEHIND { test(&ring, q, &mut hits, &mut n); }
        hit(&hits.0[..n], &hits.1[..n]);
    }

    /// For some questions of a window about the inverse those about the cube itself, after the same ways.
    #[inline(always)]
    fn behind(&self, w: &Window, turned: &[[[V; 2]; 2]], hits: &[u16], held: &mut Vec<(u64, u32)>) {
        for &q in hits {
            for &way in &w.ways[w.from[q as usize] as usize..w.from[q as usize + 1] as usize] {
                let (i, a, b, _) = way_of(way);
                let [e, c] = turned[i][0];
                let (e, c) = self.turn(a, e, c);
                let mut put = |b: usize, way: u32| {
                    let h = self.hash_after([e, c], b);
                    self.fetch(FAR, h);
                    held.push((h, way | NONE));
                };
                put(b, way);
                if b % 3 == 0 { put(b + 2, way + (2 << 13)); }
            }
        }
    }

    /// The same after one half turn more, which the inverse does not show.
    #[inline(always)]
    fn after(&self, w: &Window, turned: &[[[V; 2]; 2]], kept: &[u16], held: &mut Vec<(u64, u32)>) {
        for &q in kept {
            let q = q as usize;
            for &way in &w.ways[w.from[q] as usize..w.from[q + 1] as usize] {
                let (i, a, b, _) = way_of(way);
                let [e, c] = turned[i][0];
                let y = self.turn(a, e, c);
                for (b, way) in [(b, way), (b + 2, way + (2 << 13))].into_iter().take(if b % 3 == 0 { 2 } else { 1 }) {
                    let (e, c) = self.turn(b, y.0, y.1);
                    let [twists, tetrads] = self.sums_of(&self.half, c);
                    let mut next = self.follow[b] & 0o222222;
                    while next != 0 {
                        let l = next.trailing_zeros() as usize;
                        next &= next - 1;
                        let h = self.entry((twists[l / 3] as usize) << 7 | tetrads[l / 3] as usize, e, &self.moved[l]);
                        self.fetch(FAR, h);
                        held.push((h, way | (l as u32) << 18));
                    }
                }
            }
        }
    }

    /// The twists and the tetrads of corners after the six turns of a table.
    #[inline(always)]
    fn sums_of(&self, table: &[[[V; 2]; 64]; 8], c: V) -> [[u16; 8]; 2] {
        let c = v::halves(c).0;
        let mut sum = table[0][c as usize & 63];
        for (i, by) in table.iter().enumerate().skip(1) {
            let part = &by[(c >> (8 * i)) as usize & 63];
            sum = [v::add16(sum[0], part[0]), v::add16(sum[1], part[1])];
        }
        let mut out = [[0; 8]; 2];
        v::store16(sum[0], &mut out[0]);
        v::store16(sum[1], &mut out[1]);
        out
    }

    /// The position after a way of a window.
    #[inline(always)]
    fn arrive(&self, x: &Node, w: &Window, turned: &[[[V; 2]; 2]], way: u32) -> Node {
        let (i, a, b, l) = way_of(way);
        let [mut own, mut other] = turned[i];
        let mut y = *x;
        for m in w.pre[i] { if m < 18 { y.path = y.path << 6 | m as u128; y.made += 1; } }
        for m in [a, b, l] {
            if m >= 18 { break; }
            let (e, c) = self.turn(m, own[0], own[1]);
            own = [e, c];
            let (e, c) = self.turn_back(m, other[0], other[1]);
            other = [e, c];
            y.path = y.path << 6 | m as u128;
            y.made += 1;
            y.last[0] = (m / 3) as u8;
        }
        y.side = [own, other];
        y
    }

    /// The positions that neither side refuses. `near`: what the next smaller set says of the inverse, if that is known.
    #[inline(always)]
    fn settle(&self, x: &Node, w: &Window, turned: &[[[V; 2]; 2]], held: &mut Vec<(u64, u32)>, out: &mut Vec<Node>, near: Option<bool>) {
        let mut n = 0;
        for j in 0..held.len() {
            let q = held[j];
            held[n] = q;
            n += self.has(FAR, q.0) as usize;
        }
        if let Some(near) = near {
            out.extend(held[..n].iter().map(|q| Node { tight: [0, !near as u8], ..self.arrive(x, w, turned, q.1) }));
            n = 0;
        }
        for part in held[..n].chunks(32) {
            let from = out.len();
            let mut h = [0u64; 32];
            for (h, &(_, way)) in h.iter_mut().zip(part) {
                let y = self.arrive(x, w, turned, way);
                *h = self.hash(y.side[1][0], y.side[1][1]);
                self.fetch(FAR - 1, *h);
                out.push(y);
            }
            // The next move is made on the cube unless that says half turns are of use there, and nearly always it does not. What the
            // cube itself needs is only of use for a move on the inverse.
            for (h, y) in h.iter().zip(&mut out[from..]) { y.tight = [0, !self.has(FAR - 1, *h) as u8]; }
        }
        held.clear();
    }

    /// For each position and face the question about the other side after a quarter turn.
    #[inline(always)]
    fn first(&self, now: &[Node], d: usize, ask: &mut ([u64; 6 * BATCH], [u16; 6 * BATCH])) -> usize {
        let mut n = 0;
        for (k, x) in now.iter().enumerate() {
            let way = self.way(x, false);
            let (s, mut faces) = (way as usize >> 6 & 1, way & 63);
            let tag = (k << WHO | s << SIDE) as u16;
            let [e, c] = x.side[1 - s];
            let [twists, tetrads] = self.sums_of(&self.quarter, c);
            while faces != 0 {
                let f = faces.trailing_zeros() as usize;
                faces &= faces - 1;
                let h = self.entry((twists[f] as usize) << 7 | tetrads[f] as usize, e, &self.near[f]);
                self.fetch(d, h);
                ask.0[n] = h;
                ask.1[n] = tag | (3 * f as u16);
                n += 1;
            }
        }
        n
    }

    /// Where half turns are of use, the questions about the side itself after them.
    #[inline(always)]
    fn halves(&self, now: &[Node], left: usize, again: &mut ([u64; 18 * BATCH], [u16; 18 * BATCH])) -> usize {
        let mut n = 0;
        for (k, x) in now.iter().enumerate() {
            let way = self.way(x, false);
            if way & 128 == 0 { continue; }
            let s = way as usize >> 6 & 1;
            for f in (0..6).filter(|f| way >> f & 1 == 1) {
                let h = self.hash_after(x.side[s], 3 * f + 1);
                self.fetch(left, h);
                again.0[n] = h;
                // That leaves the other side as it is.
                again.1[n] = (k << WHO | s << SIDE | (3 * f + 1)) as u16 | (x.tight[1 - s] as u16) << LOW;
                n += 1;
            }
        }
        n
    }
}

/// The solution that a path stands for: the moves on the cube, then those
/// on its inverse undone from the last to the first.
fn word(path: u128, len: usize) -> Vec<u8> {
    let of = |side: u8| (0..len).rev().map(move |k| (path >> (6 * k)) as u8 & 63).filter(move |x| x >> 5 == side).map(|x| x & 31);
    let back: Vec<u8> = of(1).collect();
    of(0).chain(back.into_iter().rev().map(crate::cube::inv_move)).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Shuffles and sums, made the way `W`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn made<W: Way>([a, b, c]: [[u8; 16]; 3]) -> ([(u64, u64); 3], u32) {
        let cube = std::array::from_fn(|i| (a[i] & 7) | ((b[i] % 3) << 4));
        let two = [c, c.map(|x| x ^ 0x10)];
        let all = [W::pick(v::load(&a), v::load(&b)), W::take(v::load(&a), v::load(&b.map(|x| x & 15))), W::either(&two, v::load(&b.map(|x| x & 31)))];
        (all.map(v::halves), W::corner_key(v::load(&cube)))
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn both_ways_agree() {
        #[target_feature(enable = "ssse3")]
        fn fast(x: [[u8; 16]; 3]) -> ([(u64, u64); 3], u32) { made::<v::Ssse3>(x) }
        if !std::arch::is_x86_feature_detected!("ssse3") { return; }
        let mut seed = 1u64;
        for round in 0..20_000 {
            let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 40) as u8 };
            let mut x: [[u8; 16]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| next()));
            // Mostly places that exist.
            if round % 4 > 0 { x[1] = x[1].map(|i| i & 15); }
            assert_eq!(unsafe { fast(x) }, made::<v::Any>(x), "{x:?}");
        }
    }

    /// Every cube up to five moves from solved, by plain turning: what the sets are checked against.
    pub(crate) struct Near {
        t: T3,
        moves: HashMap<[u64; 3], u8>,
    }

    impl Near {
        pub(crate) fn new() -> Near {
            let t = T3::new();
            let name = |c: &C3| pack(v::load(&edges(c)), v::load(&corners(c)));
            let mut moves = HashMap::from([(name(&C3::identity()), 0)]);
            let mut front = vec![C3::identity()];
            for d in 1..=5 {
                let all: Vec<C3> = front.iter().flat_map(|c| t.moves.iter().map(move |m| c.mul(m))).collect();
                front = all.into_iter().filter(|c| moves.insert(name(c), d).is_none_or(|had| { moves.insert(name(c), had); false })).collect();
            }
            assert_eq!(moves.len(), 1 + 18 + 243 + 3_240 + 43_239 + 574_908);
            Near { t, moves }
        }

        /// The distance of a cube, if it is at most ten.
        pub(crate) fn distance(&self, c: &C3) -> Option<usize> {
            let mut front = vec![(*c, 18u8)];
            for made in 0..=5 {
                let here = |c: &C3| self.moves.get(&pack(v::load(&edges(c)), v::load(&corners(c)))).map(|&d| d as usize);
                // With `made` moves made, the first time that anything is met it is the shortest way.
                if let Some(d) = front.par_iter().filter_map(|x| here(&x.0)).min() { return Some(made + d); }
                if made < 5 {
                    front = front.par_iter().flat_map_iter(|&(c, last)| (0..18u8).filter(move |&m| last == 18 || !skip_move(last, m)).map(move |m| (c.mul(&self.t.moves[m as usize]), m))).collect();
                }
            }
            None
        }
    }

    pub(crate) fn random(seed: &mut u64, n: usize) -> Vec<usize> {
        (0..n).map(|_| { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (*seed >> 33) as usize % 18 }).collect()
    }

    /// Each solution once, turns of opposite faces in order. Where its moves on the cube meet those on the inverse one may have two
    /// turns of a face, which are less than that; such are left out.
    fn sorted(all: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        let order = |mut w: Vec<u8>| loop {
            let Some(i) = (1..w.len()).find(|&i| skip_move(w[i - 1], w[i])) else { return Some(w) };
            if w[i - 1] / 3 == w[i] / 3 { return None; }
            w.swap(i - 1, i);
        };
        let mut all: Vec<Vec<u8>> = all.into_iter().filter_map(order).collect();
        all.sort();
        all.dedup();
        all
    }

    /// All solutions of `moves` moves.
    fn all(far: &Far3, c: &C3, moves: usize, quarters: bool) -> Vec<Vec<u8>> {
        let (b, mut h) = (far.both(c), Hunt::new(far));
        h.add(&b, far.lows(&b), moves, 7);
        h.quarters = quarters;
        sorted(std::iter::from_fn(|| h.work(true, &|| false)).map(|f| f.moves).collect())
    }

    #[test]
    #[ignore = "makes the sets, ten seconds of all cores and 400 MB"]
    fn sets_refuse_nothing_by_mistake_and_every_way_finds_the_same() {
        let (t, near) = (T3::new(), Near::new());
        let far = Far3::load(&t, 300);
        let turn = |c: C3, m: usize| c.mul(&t.moves[m]);
        let home = |c: &C3, moves: &[u8]| moves.iter().fold(*c, |c, &m| turn(c, m as usize)) == C3::identity();
        let mut seed = 7;
        for n in 0..=10 {
            for _ in 0..12 {
                let c = random(&mut seed, n).into_iter().fold(C3::identity(), turn);
                let d = near.distance(&c).expect("within ten moves");
                let b = far.both(&c);
                assert!(far.lows(&b).iter().all(|&l| l as usize <= d), "{:?} > {d}", far.lows(&b));
                // The first solutions there are have as many moves as plain turning says.
                for l in d.saturating_sub(2).max(1)..d { assert!(all(&far, &c, l, false).is_empty()); }
                if d > 0 {
                    let found = all(&far, &c, d, false);
                    assert!(!found.is_empty() && found.iter().all(|s| s.len() == d && home(&c, s)));
                }
            }
        }
        // Where the next moves are taken together there are as many solutions as by making each of them.
        // Nearer to solved there are too many.
        for n in [11, 12, 13, 14, 30] {
            let c = random(&mut seed, n).into_iter().fold(C3::identity(), turn);
            for moves in FAR + 2..=FAR + 4 {
                let found = all(&far, &c, moves, false);
                let mut front = vec![(c, vec![18u8])];
                for _ in FAR..moves {
                    front = front.iter().flat_map(|(c, w)| (0..18u8).filter(|&m| *w.last().unwrap() == 18 || !skip_move(*w.last().unwrap(), m)).map(move |m| (turn(*c, m as usize), [&w[..], &[m]].concat()))).collect();
                }
                let plain: Vec<Vec<u8>> = front.par_iter().flat_map_iter(|(c, w)| {
                    all(&far, c, FAR, false).into_iter().filter(|s| !skip_move(*w.last().unwrap(), s[0])).map(|s| [&w[1..], &s[..]].concat())
                }).collect();
                assert!(found.iter().all(|s| s.len() == moves && home(&c, s)));
                assert_eq!(found, sorted(plain), "{n} moves from solved, {moves} moves");
                // And as many again by what a search for one move less kept, and then by quarter turns only.
                let b = far.both(&c);
                let mut h = Hunt::new(&far);
                h.add(&b, far.lows(&b), moves, 7);
                let root = h.split(moves)[0];
                h.take(&[root], moves);
                h.kept = Some(Kept::default());
                while h.work(true, &|| false).is_some() {}
                let kept = h.kept.take().unwrap();
                let mut more = Vec::new();
                for (sort, questions) in kept.iter().enumerate() {
                    h.later(&root, moves - FAR, questions, sort == 1);
                    more.extend(std::iter::from_fn(|| h.work(true, &|| false)).map(|f| f.moves));
                }
                let next = if moves < FAR + 4 { all(&far, &c, moves + 1, false) } else { continue };
                more.extend(all(&far, &c, moves + 1, true));
                assert_eq!(next, sorted(more), "{n} moves from solved, {moves} + 1 moves");
            }
        }
    }
}
