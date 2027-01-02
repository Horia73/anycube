//! The network on the processor.
//!
//! A few dozen states go through the whole network together on one thread, so
//! that what is between the layers stays in the cache next to it. Their numbers
//! lie by representation: for one of dimension d a matrix with d rows for every
//! state and d times the channels as columns, and a layer is one product of
//! matrices for each representation. Only the rectifier needs the 24 views of
//! a channel, and the way there and back is 160 additions: see `views`.
//!
//! The products are done in tiles that fill the registers of the processor,
//! by the widest instructions it has; on a Mac the system does them, with the
//! matrix unit of the processor.

use super::net::Net;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Entries of the representations of the rotations, and views of a channel.
const VIEWS: usize = 24;
/// The most numbers of one register.
const WIDEST: usize = 16;

/// Numbers that are worked on together: a register of some processor.
trait Lanes: Copy {
    const N: usize;
    unsafe fn all(x: f32) -> Self;
    unsafe fn load(p: *const f32) -> Self;
    unsafe fn store(self, p: *mut f32);
    unsafe fn plus(self, x: Self) -> Self;
    unsafe fn minus(self, x: Self) -> Self;
    unsafe fn max(self, x: Self) -> Self;
    /// `self + a b`
    unsafe fn plus_product(self, a: Self, b: Self) -> Self;
}

/// For a processor that nothing is known about.
impl Lanes for [f32; 4] {
    const N: usize = 4;
    #[inline(always)]
    unsafe fn all(x: f32) -> Self {
        [x; 4]
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        (p as *const [f32; 4]).read_unaligned()
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        (p as *mut [f32; 4]).write_unaligned(self)
    }
    #[inline(always)]
    unsafe fn plus(self, x: Self) -> Self {
        std::array::from_fn(|i| self[i] + x[i])
    }
    #[inline(always)]
    unsafe fn minus(self, x: Self) -> Self {
        std::array::from_fn(|i| self[i] - x[i])
    }
    #[inline(always)]
    unsafe fn max(self, x: Self) -> Self {
        std::array::from_fn(|i| if self[i] > x[i] { self[i] } else { x[i] })
    }
    #[inline(always)]
    unsafe fn plus_product(self, a: Self, b: Self) -> Self {
        std::array::from_fn(|i| self[i] + a[i] * b[i])
    }
}

/// The instructions of a processor that do the work of `Lanes`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! lanes {
    ($t:ty, $n:literal, $all:ident, $load:ident, $store:ident, $plus:ident, $minus:ident, $max:ident, |$s:ident, $a:ident, $b:ident| $product:expr) => {
        impl Lanes for $t {
            const N: usize = $n;
            #[inline(always)]
            unsafe fn all(x: f32) -> Self {
                $all(x)
            }
            #[inline(always)]
            unsafe fn load(p: *const f32) -> Self {
                $load(p)
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut f32) {
                $store(p, self)
            }
            #[inline(always)]
            unsafe fn plus(self, x: Self) -> Self {
                $plus(self, x)
            }
            #[inline(always)]
            unsafe fn minus(self, x: Self) -> Self {
                $minus(self, x)
            }
            #[inline(always)]
            unsafe fn max(self, x: Self) -> Self {
                $max(self, x)
            }
            #[inline(always)]
            unsafe fn plus_product(self, a: Self, b: Self) -> Self {
                let ($s, $a, $b) = (self, a, b);
                $product
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod registers {
    use super::Lanes;
    use std::arch::x86_64::*;
    lanes!(__m256, 8, _mm256_set1_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_add_ps, _mm256_sub_ps, _mm256_max_ps, |s, a, b| _mm256_fmadd_ps(a, b, s));
    lanes!(__m512, 16, _mm512_set1_ps, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_add_ps, _mm512_sub_ps, _mm512_max_ps, |s, a, b| _mm512_fmadd_ps(a, b, s));
}

#[cfg(target_arch = "aarch64")]
mod registers {
    use super::Lanes;
    use std::arch::aarch64::*;
    lanes!(float32x4_t, 4, vdupq_n_f32, vld1q_f32, vst1q_f32, vaddq_f32, vsubq_f32, vmaxq_f32, |s, a, b| vfmaq_f32(s, a, b));
}

/// The way of a piece of states through the network, for one kind of processor.
#[derive(Clone, Copy)]
struct Way {
    name: &'static str,
    /// Rows and columns of a tile.
    tile: [usize; 2],
    /// States that go together.
    piece: usize,
    run: unsafe fn(&Weights, &mut Room, *const u32, usize),
}

/// How many ways this processor can go.
pub fn ways() -> usize {
    all_ways().len()
}

/// The ways this processor can go, the fastest first.
fn all_ways() -> Vec<Way> {
    // Whether this processor has what it takes, and the way.
    #[cfg(target_arch = "x86_64")]
    let special = [
        (is_x86_feature_detected!("avx512f"), Way { name: "the processor, AVX-512", tile: [14, 32], piece: 56, run: wide }),
        (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"), Way { name: "the processor, AVX2", tile: [6, 16], piece: 48, run: middle }),
    ];
    #[cfg(target_arch = "aarch64")]
    let special = [
        #[cfg(target_os = "macos")]
        (true, Way { name: "the processor's matrix unit", tile: [1, 1], piece: 128, run: system }),
        (true, Way { name: "the processor, NEON", tile: [6, 16], piece: 48, run: neon }),
    ];
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let special: [(bool, Way); 0] = [];
    let any = Way { name: "the processor", tile: [4, 8], piece: 48, run: plain };
    special.into_iter().filter(|w| w.0).map(|w| w.1).chain([any]).collect()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn wide(w: &Weights, room: &mut Room, bits: *const u32, n: usize) {
    through::<std::arch::x86_64::__m512>(w, room, bits, n, |p| unsafe { tiles::<std::arch::x86_64::__m512, 14, 2>(p) })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn middle(w: &Weights, room: &mut Room, bits: *const u32, n: usize) {
    through::<std::arch::x86_64::__m256>(w, room, bits, n, |p| unsafe { tiles::<std::arch::x86_64::__m256, 6, 2>(p) })
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon(w: &Weights, room: &mut Room, bits: *const u32, n: usize) {
    through::<std::arch::aarch64::float32x4_t>(w, room, bits, n, |p| unsafe { tiles::<std::arch::aarch64::float32x4_t, 6, 4>(p) })
}

unsafe fn plain(w: &Weights, room: &mut Room, bits: *const u32, n: usize) {
    through::<[f32; 4]>(w, room, bits, n, |p| unsafe { tiles::<[f32; 4], 4, 2>(p) })
}

/// A product of matrices: `c = a b` or `c += a b`, where the rows of `a` and `c` are `step` numbers apart.
struct Product<'a> {
    rows: usize,
    a: *const f32,
    a_step: usize,
    b: &'a Matrix,
    c: *mut f32,
    c_step: usize,
    add: bool,
}

/// Weights, as the way of this processor wants them: rows are what comes in.
struct Matrix {
    rows: usize,
    columns: usize,
    /// Tiles: as many columns as a tile has, row after row, then the next ones, filled up with zeros.
    data: Lines,
}

impl Matrix {
    fn new(rows: usize, columns: usize, tile: usize, at: impl Fn(usize, usize) -> f32) -> Matrix {
        // For the system the rows as they are.
        let panel = if tile == 1 { columns } else { tile };
        let mut data = Lines::new(rows * columns.next_multiple_of(panel));
        for (k, x) in data.all().iter_mut().enumerate() {
            let (row, column) = (k / panel % rows, k / (panel * rows) * panel + k % panel);
            *x = if k < rows * columns.next_multiple_of(panel) && column < columns { at(row, column) } else { 0.0 };
        }
        Matrix { rows, columns, data }
    }
}

/// Numbers that begin where a line of the cache does.
struct Lines(Vec<Line>);

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([f32; 16]);

impl Lines {
    fn new(numbers: usize) -> Lines {
        Lines(vec![Line([0.0; 16]); numbers.div_ceil(16)])
    }

    fn all(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr() as *mut f32, self.0.len() * 16) }
    }

    fn at(&self, i: usize) -> *const f32 {
        debug_assert!(i <= self.0.len() * 16);
        unsafe { (self.0.as_ptr() as *const f32).add(i) }
    }

    fn at_mut(&mut self, i: usize) -> *mut f32 {
        debug_assert!(i <= self.0.len() * 16);
        unsafe { (self.0.as_mut_ptr() as *mut f32).add(i) }
    }
}

/// One tile of `M` rows and `W` registers of columns.
///
/// The loops over registers count, here and below. Written with iterators they have been compiled with a call for every register, by a
/// Rust that did not see through `zip`, and a tile took twenty times as long.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn tile<L: Lanes, const M: usize, const W: usize>(inner: usize, a: *const f32, a_step: usize, mut b: *const f32, c: *mut f32, c_step: usize, add: bool) {
    let mut sum = [[L::all(0.0); W]; M];
    for k in 0..inner {
        let mut row = [L::all(0.0); W];
        for j in 0..W {
            row[j] = L::load(b.add(j * L::N));
        }
        b = b.add(W * L::N);
        for i in 0..M {
            let x = L::all(*a.add(i * a_step + k));
            for j in 0..W {
                sum[i][j] = sum[i][j].plus_product(x, row[j]);
            }
        }
    }
    for i in 0..M {
        for j in 0..W {
            let (p, s) = (c.add(i * c_step + j * L::N), sum[i][j]);
            (if add { L::load(p).plus(s) } else { s }).store(p);
        }
    }
}

/// A product in tiles. The number of rows is a multiple of `M`.
#[inline(always)]
unsafe fn tiles<L: Lanes, const M: usize, const W: usize>(p: &Product) {
    let panel = W * L::N;
    for from in (0..p.b.columns).step_by(panel) {
        let b = p.b.data.at(from * p.b.rows);
        let left = p.b.columns - from;
        for row in (0..p.rows).step_by(M) {
            let (a, c) = (p.a.add(row * p.a_step), p.c.add(row * p.c_step + from));
            if left >= panel {
                tile::<L, M, W>(p.b.rows, a, p.a_step, b, c, p.c_step, p.add);
                continue;
            }
            // The last columns do not fill a tile.
            let mut part = [0f32; 1024];
            tile::<L, M, W>(p.b.rows, a, p.a_step, b, part.as_mut_ptr(), panel, false);
            for i in 0..M {
                for j in 0..left {
                    let to = c.add(i * p.c_step + j);
                    *to = part[i * panel + j] + if p.add { *to } else { 0.0 };
                }
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn cblas_sgemm(order: i32, turn_a: i32, turn_b: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, a_step: i32, b: *const f32, b_step: i32, beta: f32, c: *mut f32, c_step: i32);
}

/// The products by the system, the rest by the instructions that every processor of a Mac has.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe fn system(w: &Weights, room: &mut Room, bits: *const u32, n: usize) {
    #[inline(always)]
    unsafe fn product(p: &Product) {
        let [rows, inner, columns] = [p.rows, p.b.rows, p.b.columns].map(|x| x as i32);
        // Row after row, nothing turned over.
        cblas_sgemm(101, 111, 111, rows, columns, inner, 1.0, p.a, p.a_step as i32, p.b.data.at(0), columns, p.add as u8 as f32, p.c, p.c_step as i32)
    }
    #[cfg(target_arch = "aarch64")]
    through::<std::arch::aarch64::float32x4_t>(w, room, bits, n, |p| unsafe { product(p) });
    #[cfg(not(target_arch = "aarch64"))]
    through::<[f32; 4]>(w, room, bits, n, |p| unsafe { product(p) });
}

/// `V`, the matrix `F` without its factors (see `factor`): from 24 views, which come in four by four, to the entries of the
/// representations. Four views that a half turn exchanges give their sum and three differences; the sums give the first six entries,
/// the differences the two representations of dimension 3, two and two.
#[inline(always)]
unsafe fn entries<L: Lanes>(s: &[[L; 4]; 6]) -> [L; 24] {
    let (half, high) = (L::all(0.5), L::all(HIGH));
    let t = |i: usize| s[i][0];
    let (p, q) = (t(0).plus(t(2)), t(0).minus(t(2)));
    let (u, v, x, y) = (t(1).plus(t(5)), t(1).minus(t(5)), t(3).plus(t(4)), t(3).minus(t(4)));
    let (sum, gap, zero) = (u.plus(x), u.minus(x), L::all(0.0));
    let d = |i: usize, k: usize| s[i][k];
    [
        p.plus(sum),
        q.minus(gap),
        q.plus_product(half, gap),
        zero.plus_product(high, v.plus(y)),
        zero.plus_product(high, v.minus(y)),
        p.minus(zero.plus_product(half, sum)),
        d(0, 1).plus(d(1, 1)),
        d(2, 1).plus(d(3, 1)),
        d(4, 1).plus(d(5, 1)),
        d(2, 2).plus(d(4, 2)),
        d(0, 2).plus(d(5, 2)),
        d(1, 2).plus(d(3, 2)),
        d(3, 3).minus(d(5, 3)),
        d(4, 3).minus(d(1, 3)),
        d(0, 3).minus(d(2, 3)),
        d(0, 1).minus(d(1, 1)),
        d(3, 1).minus(d(2, 1)),
        d(4, 1).minus(d(5, 1)),
        d(4, 2).minus(d(2, 2)),
        d(0, 2).minus(d(5, 2)),
        d(3, 2).minus(d(1, 2)),
        d(3, 3).plus(d(5, 3)),
        d(1, 3).plus(d(4, 3)),
        d(0, 3).plus(d(2, 3)),
    ]
}

/// The way back, `V` turned over, but for the last step, which `four` does.
#[inline(always)]
unsafe fn views<L: Lanes>(e: &[L; 24]) -> [[L; 4]; 6] {
    let (half, high) = (L::all(0.5), L::all(HIGH));
    let (p, q, r, s) = (e[0].plus(e[1]), e[0].minus(e[1]), e[5].plus(e[2]), e[5].minus(e[2]));
    let zero = L::all(0.0);
    let (near, far) = (p.minus(zero.plus_product(half, r)), q.minus(zero.plus_product(half, s)));
    let (v, y) = (zero.plus_product(high, e[3].plus(e[4])), zero.plus_product(high, e[3].minus(e[4])));
    [
        [p.plus(r), e[6].plus(e[15]), e[10].plus(e[19]), e[14].plus(e[23])],
        [far.plus(v), e[6].minus(e[15]), e[11].minus(e[20]), e[22].minus(e[13])],
        [q.plus(s), e[7].minus(e[16]), e[9].minus(e[18]), e[23].minus(e[14])],
        [near.plus(y), e[7].plus(e[16]), e[11].plus(e[20]), e[12].plus(e[21])],
        [near.minus(y), e[8].plus(e[17]), e[9].plus(e[18]), e[13].plus(e[22])],
        [far.minus(v), e[8].minus(e[17]), e[10].minus(e[19]), e[21].minus(e[12])],
    ]
}

/// Sum and differences of four numbers; done twice it gives them back, four times as large.
#[inline(always)]
unsafe fn four<L: Lanes>(x: [L; 4]) -> [L; 4] {
    let (p, q, r, s) = (x[0].plus(x[1]), x[2].plus(x[3]), x[0].minus(x[1]), x[2].minus(x[3]));
    [p.plus(q), p.minus(q), r.plus(s), r.minus(s)]
}

/// Half the square root of 3.
const HIGH: f32 = 0.866_025_4;

/// What the rows of `V` are multiplied by to give those of `F`, for a representation of this dimension of a group of so many.
pub(super) fn factor(dim: usize, group: usize) -> f32 {
    (dim as f32 / group as f32).sqrt()
}

/// A network, its weights as the processor wants them. The factors of `F` are already in the matrices.
pub struct Weights {
    /// No other network gets this number, not even when this one is gone.
    id: usize,
    way: Way,
    shape: [usize; 6],
    /// First entry and dimension of every representation.
    parts: Vec<(usize, usize)>,
    /// For every layer its matrices, by representation: the first one, then two for every block.
    layers: Vec<Vec<Matrix>>,
    /// The last layer, by representation and row of it.
    last: Vec<Vec<Matrix>>,
    means: Vec<f32>,
    stats: Vec<Vec<f32>>,
    consts: Vec<Vec<f32>>,
    answers: Vec<f32>,
}

impl Weights {
    fn new(net: &Net, way: Way) -> Result<Weights, String> {
        let [g, k, s, h, m, blocks] = net.shape;
        check(net)?;
        let parts = net.parts();
        let layer = |name: &str, from: usize, to: usize| -> Vec<Matrix> {
            let all = [1, 2, 3].map(|d| net.get(&format!("{name}.{d}")).wide());
            let mut seen = [0; 3];
            parts
                .iter()
                .map(|&(_, d)| {
                    let (rows, columns) = (d * from, d * to);
                    let w = &all[d - 1][seen[d - 1] * rows * columns..][..rows * columns];
                    seen[d - 1] += 1;
                    Matrix::new(rows, columns, way.tile[1], |i, j| w[i * columns + j] * factor(d, g))
                })
                .collect()
        };
        let mut layers = vec![layer("in", k, s)];
        for q in 0..blocks {
            layers.push(layer(&format!("a{q}"), s, h));
            layers.push(layer(&format!("b{q}"), h, s));
        }
        let (w, columns) = (net.get("W").wide(), m.next_multiple_of(8));
        let row = |first: usize, d: usize| Matrix::new(d * s, m, way.tile[1], |i, j| w[(first * s + i) * columns + j]);
        static MADE: AtomicUsize = AtomicUsize::new(0);
        Ok(Weights {
            id: MADE.fetch_add(1, Relaxed),
            layers,
            last: parts.iter().map(|&(first, d)| (0..d).map(|r| row(first + r * d, d)).collect()).collect(),
            means: net.get("M").wide(),
            stats: (0..=blocks).map(|q| net.get(&format!("P{q}")).wide()).collect(),
            consts: (0..blocks).map(|q| net.get(&format!("C{q}")).wide()).collect(),
            answers: net.get("Q").wide(),
            shape: net.shape,
            parts,
            way,
        })
    }

    /// Where the numbers of entry `e` of the first of `n` states begin, and how far apart they are from state to state, in channels.
    fn place(&self, e: usize, n: usize) -> [usize; 2] {
        let (first, d) = self.parts.iter().copied().take_while(|p| p.0 <= e).last().unwrap();
        [first * n + e - first, d * d]
    }

    fn places(&self, n: usize) -> Vec<[usize; 2]> {
        (0..self.shape[0]).map(|e| self.place(e, n)).collect()
    }
}

/// Whether the views and the representations come in the order that `entries` takes them for.
pub(super) fn check(net: &Net) -> Result<(), String> {
    let f = net.get("F").wide();
    for view in 0..VIEWS {
        let one: [[[f32; 4]; 4]; 6] = std::array::from_fn(|i| std::array::from_fn(|j| [(4 * i + j == view) as u8 as f32; 4]));
        let column = unsafe { entries(&one.map(|x| four(x))) };
        for (e, (x, &(_, d))) in column.iter().zip(net.parts().iter().flat_map(|p| std::iter::repeat_n(p, p.1 * p.1))).enumerate() {
            if (x[0] * factor(d, VIEWS) - f[e * VIEWS + view]).abs() > 1e-3 {
                return Err("the views of this network come in an order that is not known here".into());
            }
        }
    }
    Ok(())
}

/// What a thread needs for the states that it works on.
struct Room {
    bits: Lines,
    stream: Lines,
    inner: Lines,
    answer: Lines,
    /// Mean and 1 / deviation of every state.
    spread: Vec<[f32; 2]>,
}

impl Room {
    fn new(w: &Weights) -> Room {
        let ([g, k, s, h, m, _], n) = (w.shape, w.way.piece);
        Room {
            bits: Lines::new(n * g * k),
            stream: Lines::new(n * g * s),
            inner: Lines::new(n * g * h),
            answer: Lines::new(n * m),
            spread: vec![[0.0; 2]; n],
        }
    }
}

/// States through the whole network: bits in, `room.answer` out. `n` is a multiple of the rows of a tile.
#[inline(always)]
unsafe fn through<L: Lanes>(w: &Weights, room: &mut Room, bits: *const u32, n: usize, product: impl Fn(&Product)) {
    let [_, k, s, h, m, blocks] = w.shape;
    let places = w.places(n);
    let layer = |at: usize, a: *const f32, c: *mut f32, [from, to]: [usize; 2], add: bool| {
        for (&(first, d), b) in w.parts.iter().zip(&w.layers[at]) {
            product(&Product { rows: n * d, a: a.add(first * n * from), a_step: d * from, b, c: c.add(first * n * to), c_step: d * to, add })
        }
    };
    enter::<L>(w, &places, bits, room.bits.at_mut(0), n);
    layer(0, room.bits.at(0), room.stream.at_mut(0), [k, s], false);
    for q in 0..blocks {
        spread::<L>(room, &places, s, &w.stats[q], n);
        layer(2 * q + 1, room.stream.at(0), room.inner.at_mut(0), [s, h], false);
        for state in 0..n {
            rectify::<L>(&places, room.inner.at_mut(0), state, h, room.spread[state], &w.consts[q]);
        }
        layer(2 * q + 2, room.inner.at(0), room.stream.at_mut(0), [h, s], true);
    }
    spread::<L>(room, &places, s, &w.stats[blocks], n);
    let mut add = false;
    for (&(first, d), rows) in w.parts.iter().zip(&w.last) {
        for (r, b) in rows.iter().enumerate() {
            product(&Product { rows: n, a: room.stream.at((first * n + r * d) * s), a_step: d * d * s, b, c: room.answer.at_mut(0), c_step: m, add });
            add = true;
        }
    }
}

/// The bits that the views see, less their usual value, to the representations.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn enter<L: Lanes>(w: &Weights, places: &[[usize; 2]], bits: *const u32, to: *mut f32, n: usize) {
    let (halves, k) = (w.shape[0] / VIEWS, w.shape[1]);
    for state in 0..n {
        for from in (0..k).step_by(L::N) {
            let mut x = [[L::all(0.0); VIEWS]; 2];
            for (half, x) in x.iter_mut().enumerate().take(halves) {
                let mut words = [0u32; WIDEST];
                for i in 0..L::N {
                    words[i] = *bits.add((state * k + from + i) * halves + half);
                }
                let see = |view: usize| {
                    let mut seen = [0f32; WIDEST];
                    for i in 0..L::N {
                        seen[i] = (words[i] >> view & 1) as f32;
                    }
                    L::load(seen.as_ptr())
                };
                *x = entries(&std::array::from_fn(|i| four(std::array::from_fn(|j| see(4 * i + j)))));
                // Every view less the mean: only the first entry, the sum of the views, feels it.
                x[0] = x[0].plus_product(L::all(-(VIEWS as f32)), L::load(w.means.as_ptr().add(from)));
            }
            put(&x, places, to, state, k, from, halves);
        }
    }
}

/// The entries of one half of the views, or of both, to their places. Of 48 views the second 24 are the first ones with the inversion,
/// and the representations come as even and odd ones: both are sums and differences of two halves.
#[inline(always)]
unsafe fn put<L: Lanes>(x: &[[L; VIEWS]; 2], places: &[[usize; 2]], to: *mut f32, state: usize, channels: usize, from: usize, halves: usize) {
    let at = |e: usize| to.add((places[e][0] + places[e][1] * state) * channels + from);
    for e in 0..VIEWS {
        let (a, b) = (x[0][e], x[1][e]);
        if halves == 1 {
            a.store(at(e));
        } else {
            a.plus(b).store(at(e));
            a.minus(b).store(at(e + VIEWS));
        }
    }
}

/// Mean and 1 / deviation of all the numbers of every state as the views hold them, read off the representations. `usual` is added to every view.
#[inline(always)]
unsafe fn spread<L: Lanes>(room: &mut Room, places: &[[usize; 2]], channels: usize, usual: &[f32], n: usize) {
    let g = places.len();
    let (root, all) = ((g as f32).sqrt(), (g * channels) as f32);
    for (state, out) in room.spread.iter_mut().enumerate().take(n) {
        let at = |e: usize| room.stream.at((places[e][0] + places[e][1] * state) * channels);
        let (mut sum, mut squares) = (L::all(0.0), L::all(0.0));
        for c in (0..channels).step_by(L::N) {
            let v = L::load(at(0).add(c)).plus_product(L::load(usual.as_ptr().add(c)), L::all(root));
            sum = sum.plus(v);
            squares = squares.plus_product(v, v);
        }
        for e in 1..g {
            let p = at(e);
            for c in (0..channels).step_by(L::N) {
                let v = L::load(p.add(c));
                squares = squares.plus_product(v, v);
            }
        }
        let total = |x: L| {
            let mut t = [0f32; WIDEST];
            x.store(t.as_mut_ptr());
            t.iter().sum::<f32>()
        };
        let mean = total(sum) * root / all;
        *out = [mean, 1.0 / (total(squares) / all - mean * mean + 1e-5).sqrt()];
    }
}

/// One state of an inner layer, in place: to the views, the constants, max(0, x), and back; the usual value of what comes out is taken
/// off the first entry, the sum of the views.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn rectify<L: Lanes>(places: &[[usize; 2]], x: *mut f32, state: usize, channels: usize, [mean, scale]: [f32; 2], consts: &[f32]) {
    let halves = places.len() / VIEWS;
    let constant = |i: usize, c: usize| L::load(consts.as_ptr().add(i * channels + c));
    let (k, ks, zero) = (L::all(scale), L::all(mean * scale), L::all(0.0));
    for c in (0..channels).step_by(L::N) {
        let add = constant(2, c).plus_product(constant(0, c), k).plus_product(constant(1, c), ks);
        let at = |e: usize| x.add((places[e][0] + places[e][1] * state) * channels + c);
        let mut e = [[zero; VIEWS]; 2];
        for i in 0..VIEWS {
            let a = L::load(at(i));
            if halves == 1 {
                e[0][i] = a;
            } else {
                let b = L::load(at(i + VIEWS));
                e[0][i] = a.plus(b);
                e[1][i] = a.minus(b);
            }
        }
        for half in 0..halves {
            let mut v = views(&e[half]);
            for i in 0..v.len() {
                let mut seen = four(v[i]);
                for j in 0..4 {
                    seen[j] = add.plus_product(k, seen[j]).max(zero);
                }
                v[i] = four(seen);
            }
            e[half] = entries(&v);
            e[half][0] = e[half][0].plus_product(L::all(-(VIEWS as f32)), constant(3, c));
        }
        put(&e, places, x, state, channels, c, halves);
    }
}

/// The norm and the constants of the answers, then the logarithms of their probabilities.
fn close(w: &Weights, [mean, scale]: [f32; 2], x: &[f32], out: &mut [f32]) {
    let m = x.len();
    let (by_mean, plain, before) = (&w.answers[..m], &w.answers[m..2 * m], &w.answers[2 * m..]);
    for i in 0..m {
        out[i] = (x[i] + before[i]) * scale + by_mean[i] * mean * scale + plain[i];
    }
    let top = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let all = out.iter().map(|o| (o - top).exp()).sum::<f32>().ln() + top;
    out.iter_mut().for_each(|o| *o -= all);
}

/// Memory that one side writes while nobody reads it, as `start` and `wait` are called.
pub struct Shared<X>(Vec<UnsafeCell<X>>);

unsafe impl<X: Send> Sync for Shared<X> {}

impl<X: Copy + Default> Shared<X> {
    pub fn new(numbers: usize) -> Shared<X> {
        Shared((0..numbers).map(|_| UnsafeCell::new(X::default())).collect())
    }

    pub fn at(&self) -> *mut X {
        self.0.as_ptr() as *mut X
    }

    #[allow(clippy::mut_from_ref)]
    pub fn slice(&self) -> &mut [X] {
        unsafe { std::slice::from_raw_parts_mut(self.at(), self.0.len()) }
    }
}

/// A batch of states that the threads take pieces of.
struct Job {
    net: Arc<Weights>,
    bits: *const u32,
    says: *mut f32,
    states: usize,
    next: AtomicUsize,
    /// States done, and when the last of them was.
    done: Mutex<(usize, Instant)>,
    ready: Condvar,
}

unsafe impl Send for Job {}
unsafe impl Sync for Job {}

thread_local! {
    /// Rooms are kept from one batch to the next.
    static ROOMS: std::cell::RefCell<Vec<(usize, Room)>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Job {
    /// Works on pieces until none is left.
    fn help(&self) {
        // Not the address of the network: the next one may lie at the same place.
        let (net, whose) = (&*self.net, self.net.id);
        let kept = ROOMS.with_borrow_mut(|r| r.iter().position(|x| x.0 == whose).map(|i| r.swap_remove(i).1));
        let mut room = kept.unwrap_or_else(|| Room::new(net));
        loop {
            let from = self.next.fetch_add(net.way.piece, Relaxed);
            if from >= self.states {
                break;
            }
            let n = net.way.piece.min(self.states - from);
            self.piece(&mut room, from, n);
            let mut done = self.done.lock().unwrap();
            *done = (done.0 + n, Instant::now());
            if done.0 == self.states {
                self.ready.notify_all();
            }
        }
        // Two networks are in use at a time; rooms of networks that are gone would stay for ever.
        ROOMS.with_borrow_mut(|r| {
            r.insert(0, (whose, room));
            r.truncate(2);
        });
    }

    fn piece(&self, room: &mut Room, from: usize, n: usize) {
        let (net, [g, k, _, _, m, _]) = (&*self.net, self.net.shape);
        let words = k * g / VIEWS;
        let whole = n.next_multiple_of(net.way.tile[0]);
        unsafe {
            let bits = self.bits.add(from * words);
            if whole == n {
                (net.way.run)(net, room, bits, n);
            } else {
                // States of no bits fill the last tile.
                let mut more = vec![0u32; whole * words];
                more[..n * words].copy_from_slice(std::slice::from_raw_parts(bits, n * words));
                (net.way.run)(net, room, more.as_ptr(), whole);
            }
            let out = std::slice::from_raw_parts_mut(self.says.add(from * m), n * m);
            for (i, out) in out.chunks_exact_mut(m).enumerate() {
                close(net, room.spread[i], std::slice::from_raw_parts(room.answer.at(i * m), m), out);
            }
        }
    }

    /// Until everything is done; when that was.
    fn wait(&self) -> Instant {
        // A thread of the pool must not sleep while work of the pool waits for it.
        if rayon::current_thread_index().is_some() {
            self.help();
        }
        let mut done = self.done.lock().unwrap();
        while done.0 < self.states {
            done = self.ready.wait(done).unwrap();
        }
        done.1
    }
}

/// A network on the processor, for states that lie anywhere.
pub struct Worker {
    net: Arc<Weights>,
    running: Mutex<Option<Arc<Job>>>,
}

impl Worker {
    /// By the fastest instructions of this processor, or the ones at place `way` of them.
    pub fn new(net: &Net, way: usize) -> Result<Worker, String> {
        let way = *all_ways().get(way).ok_or("no more ways on this processor")?;
        Ok(Worker { net: Arc::new(Weights::new(net, way)?), running: Mutex::new(None) })
    }

    pub fn name(&self) -> &'static str {
        self.net.way.name
    }

    /// Begins with `states` states and returns at once; the threads of the pool do the work.
    ///
    /// # Safety
    /// `bits` holds the states and `says` has room for the answers until `wait` returns, and nobody else uses them.
    pub unsafe fn start(&self, bits: *const u32, says: *mut f32, states: usize) {
        let mut running = self.running.lock().unwrap();
        assert!(running.is_none(), "the work before was not waited for");
        if states == 0 {
            return;
        }
        let job = Arc::new(Job { net: self.net.clone(), bits, says, states, next: AtomicUsize::new(0), done: Mutex::new((0, Instant::now())), ready: Condvar::new() });
        for _ in 0..rayon::current_num_threads().min(states.div_ceil(self.net.way.piece)) {
            let job = job.clone();
            rayon::spawn(move || job.help());
        }
        *running = Some(job);
    }

    /// Until the answers are there; when the last of them came, if anything was under way.
    pub fn wait(&self) -> Option<Instant> {
        let job = self.running.lock().unwrap().take();
        job.map(|job| job.wait())
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.wait();
    }
}

/// A network on the processor alone.
pub struct Runner {
    worker: Worker,
    input: Shared<u32>,
    output: Shared<f32>,
    words: usize,
    answers: usize,
}

impl Runner {
    pub fn new(net: &Net, room: usize, way: usize) -> Result<Runner, String> {
        let [g, k, _, _, m, _] = net.shape;
        let words = k * g / VIEWS;
        Ok(Runner { worker: Worker::new(net, way)?, input: Shared::new(room * words), output: Shared::new(room * m), words, answers: m })
    }

    pub fn name(&self) -> &'static str {
        self.worker.name()
    }

    /// The most states of a batch.
    pub fn room(&self) -> usize {
        self.input.0.len() / self.words
    }

    /// Only the part that works, for who brings the memory.
    pub fn into_worker(self) -> Worker {
        self.worker
    }

    #[allow(clippy::mut_from_ref)]
    pub fn input(&self) -> &mut [u32] {
        self.input.slice()
    }

    pub fn output(&self) -> &[f32] {
        self.output.slice()
    }

    /// Begins with the first `n` states of `input`; nothing may be written there before `wait`.
    pub fn start(&self, n: usize) {
        assert!(n * self.words <= self.input.0.len() && n * self.answers <= self.output.0.len());
        unsafe { self.worker.start(self.input.at(), self.output.at(), n) }
    }

    /// Until the answers are in `output`.
    pub fn wait(&self) {
        self.worker.wait();
    }
}
