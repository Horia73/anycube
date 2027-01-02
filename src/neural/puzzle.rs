//! The steps of a cube that are searched with a network, as puzzles of their own.

use super::beam::LONGEST;
use super::net::Net;

/// What every puzzle has: its turns, and how its states are shown to the network.
pub struct Book {
    /// Face (URFDLB), layers and quarter turns of every turn.
    pub moves: Vec<[u8; 3]>,
    /// By the turn before (the last row: none), the turns that may follow.
    pub after: Vec<u128>,
    /// The turn that takes every turn back.
    pub undo: Vec<u8>,
    /// The turns of the same axis as each.
    pub beside: Vec<u128>,
    /// Logarithm of the share of every answer in the walks the network learned from.
    pub prior: Vec<f32>,
    /// Input channels, and 32-bit words of a state as it is shown.
    pub channels: usize,
    pub words: usize,
    /// Answers of the network: one for each turn, and one more if it also tells how near a state is.
    pub answers: usize,
    /// Channel and bits of every input, and the inputs that are turned over.
    place: Vec<(u32, u64)>,
    flip: Vec<u64>,
}

impl Book {
    pub(super) fn of(net: &Net) -> Book {
        let [g, k, _, _, m, _] = net.shape;
        let seen = net.get("seen").shorts();
        let mut place = vec![(0u32, 0u64); net.get("flip").bytes().len()];
        for (i, &f) in seen.iter().enumerate() {
            let p = &mut place[f as usize];
            assert!(p.1 == 0 || p.0 as usize == i / g, "every input belongs to one channel");
            // 24 views to a word of 32 bits.
            *p = ((i / g) as u32, p.1 | 1 << (i % g / 24 * 32 + i % 24));
        }
        let mut flip = vec![0u64; k];
        for (f, _) in net.get("flip").bytes().iter().enumerate().filter(|x| *x.1 == 1) {
            flip[place[f].0 as usize] |= place[f].1;
        }
        let row = |bits: &[u8]| bits.iter().enumerate().fold(0u128, |a, (i, &b)| a | (b as u128) << i);
        let moves: Vec<[u8; 3]> = net.get("moves").bytes().chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let beside = moves.iter().map(|m| (0..moves.len()).filter(|&o| axis(moves[o][0]) == axis(m[0])).fold(0, |a, o| a | 1 << o)).collect();
        assert!(m == moves.len() || m == moves.len() + 1, "an answer for every turn");
        Book {
            after: net.get("fresh").bytes().chunks_exact(moves.len()).map(row).collect(),
            moves,
            beside,
            answers: m,
            undo: net.get("undo").bytes().to_vec(),
            prior: net.get("prior").floats().to_vec(),
            channels: k,
            words: k * g / 24,
            place,
            flip,
        }
    }

    /// For a puzzle without a network: turns of one axis come in one order only.
    pub(super) fn plain(moves: Vec<[u8; 3]>) -> Book {
        let all = || 0..moves.len();
        let set = |keep: &dyn Fn(usize) -> bool| all().filter(|&b| keep(b)).fold(0u128, |a, b| a | 1 << b);
        let after = |a: usize| set(&|b| axis(moves[b][0]) != axis(moves[a][0]) || (moves[b][0], moves[b][1]) > (moves[a][0], moves[a][1]));
        let undo = |a: usize| all().find(|&b| moves[b][..2] == moves[a][..2] && (moves[a][2] + moves[b][2]) % 4 == 0).expect("the turn back is one of them") as u8;
        Book {
            after: all().map(after).chain([set(&|_| true)]).collect(),
            undo: all().map(undo).collect(),
            beside: all().map(|a| set(&|b| axis(moves[b][0]) == axis(moves[a][0]))).collect(),
            prior: vec![0.0; moves.len()],
            channels: 0,
            words: 0,
            answers: moves.len(),
            place: Vec::new(),
            flip: Vec::new(),
            moves,
        }
    }

    pub fn count(&self) -> usize {
        self.moves.len()
    }

    /// The moves in the numbering of `cuben::Geometry`.
    pub fn named(&self, m: u8) -> usize {
        let [face, layers, turns] = self.moves[m as usize];
        (face as usize + 6 * (layers as usize - 1)) * 3 + turns as usize - 1
    }

    pub(super) fn set(&self, out: &mut [u64; 64], input: usize, on: bool) {
        let (k, bits) = self.place[input];
        out[k as usize & 63] |= bits & (on as u64).wrapping_neg();
    }

    /// Sets an input in the words of a state as it is shown, for networks of 24 views that turn no input over.
    #[inline]
    pub(super) fn put(&self, out: &mut [u32], input: usize) {
        let (k, bits) = self.place[input];
        out[k as usize] |= bits as u32;
    }

    pub(super) fn write(&self, set: &[u64; 64], out: &mut [u32]) {
        let two = self.words == 2 * self.channels;
        for (k, (v, f)) in set.iter().zip(&self.flip).enumerate() {
            if two {
                out[2 * k] = (v ^ f) as u32;
                out[2 * k + 1] = ((v ^ f) >> 32) as u32;
            } else {
                out[k] = (v ^ f) as u32;
            }
        }
    }
}

pub trait Puzzle: Send + Sync {
    type State: Copy + Default + PartialEq + Send + Sync;
    /// Room for the turns of the longest path.
    type Word: Copy + Send + Sync + AsRef<[u8]> + AsMut<[u8]>;
    const BLANK: Self::Word;
    fn book(&self) -> &Book;
    fn step(&self, s: &Self::State, m: usize) -> Self::State;
    fn hash(s: &Self::State) -> u64;
    fn goals(&self) -> Vec<Self::State>;
    fn is_goal(&self, s: &Self::State) -> bool;
    /// The state as the network takes it, `book().words` words.
    fn show(&self, s: &Self::State, out: &mut [u32]);
    /// Whether turn `m` just before a last turn `next` does nothing for the step.
    fn idle(&self, m: [u8; 3], next: [u8; 3]) -> bool;
    /// Whether turn `m` can be the last one.
    fn ends(&self, _: [u8; 3]) -> bool {
        true
    }
    /// A state from the numbers the network file holds.
    fn state(&self, x: &[u8]) -> Self::State;
}

/// 128-bit product folded onto 64 bits.
pub(super) fn fold(a: u64, b: u64) -> u64 {
    let p = a as u128 * b as u128;
    p as u64 ^ (p >> 64) as u64
}

pub(super) const KEYS: [u64; 4] = [0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB, 0xD6E8_FEB8_6659_FD93];

/// Different for different 3x3x3 cubes, but for chance.
pub fn small_hash(c: &crate::c3::C3) -> u64 {
    let nibble = |p: &[u8], o: &[u8]| p.iter().zip(o).fold(0u64, |a, (&p, &o)| a * 48 + (p as u64 * 3 + o as u64 % 3));
    // Eight corners of 24 and twelve edges of 24 in 48-ary digits.
    nibble(&c.cp, &c.co) ^ nibble(&c.ep[..10], &c.eo[..10]).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23)
}

fn word(b: &[u8; 24], i: usize) -> u64 {
    u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap())
}

/// A permutation of up to 48 bits, by bytes.
struct Shuffle(Box<[[u64; 256]; 6]>);

impl Shuffle {
    /// Bit `k` of the result is bit `from[k]` of what goes in.
    fn new(from: &[u8]) -> Shuffle {
        let mut t = Box::new([[0u64; 256]; 6]);
        for (b, table) in t.iter_mut().enumerate() {
            for (v, out) in table.iter_mut().enumerate() {
                *out = from.iter().enumerate().fold(0, |a, (k, &j)| a | ((j as usize / 8 == b && v >> (j % 8) & 1 == 1) as u64) << k);
            }
        }
        Shuffle(t)
    }

    fn of(&self, x: u64) -> u64 {
        (0..6).fold(0, |a, b| a | self.0[b][(x >> (8 * b) & 255) as usize])
    }
}

/// Slots and values of 24 pieces after a turn.
pub(super) struct Pieces {
    from: [u8; 24],
    becomes: [u8; 32],
}

impl Pieces {
    pub(super) fn of(&self, w: &[u8; 24]) -> [u8; 24] {
        std::array::from_fn(|k| self.becomes[(w[(self.from[k] & 31) as usize % 24] & 31) as usize])
    }
}

pub(super) fn pieces(net: &Net) -> Vec<Pieces> {
    let values = net.get("dst").bytes().chunks_exact(24);
    net.get("src")
        .bytes()
        .chunks_exact(24)
        .zip(values)
        .map(|(s, v)| Pieces { from: s.try_into().unwrap(), becomes: std::array::from_fn(|i| if i < 24 { v[i] } else { 0 }) })
        .collect()
}

fn axis(face: u8) -> u8 {
    face % 3
}

/// The 5x5x5 from centres on their axes to reduced, by turns of the faces and
/// half turns of two layers. A wing is where its middle edge will be: the
/// state holds, for each slot, the side of a middle edge the wing there
/// belongs beside, and for each centre whether it shows U, R or F.
pub struct Ring {
    book: Book,
    pieces: Vec<Pieces>,
    centres: Vec<Shuffle>,
    home: u64,
    mate: [u8; 24],
    touching: Vec<(u8, u8)>,
}

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct RingState {
    pub wings: [u8; 24],
    pub centres: u64,
}

fn bits(x: &[u8]) -> u64 {
    x.iter().enumerate().fold(0, |a, (i, &b)| a | (b as u64) << i)
}

/// Number of a pair of 24 things, as they are listed: 01, 02, .. 12, 13, ..
pub(super) fn pair(i: usize, j: usize) -> usize {
    let (i, j) = (i.min(j), i.max(j));
    i * 24 - i * (i + 1) / 2 + j - i - 1
}

impl Ring {
    pub fn new(net: &Net) -> Ring {
        Ring {
            book: Book::of(net),
            pieces: pieces(net),
            centres: net.get("cell").bytes().chunks_exact(48).map(Shuffle::new).collect(),
            home: bits(net.get("home").bytes()),
            mate: net.get("mate").bytes().try_into().unwrap(),
            touching: net.get("a").bytes().iter().copied().zip(net.get("b").bytes().iter().copied()).collect(),
        }
    }
}

impl Puzzle for Ring {
    type State = RingState;
    type Word = [u8; LONGEST];
    const BLANK: Self::Word = [0; LONGEST];

    fn book(&self) -> &Book {
        &self.book
    }

    fn step(&self, s: &RingState, m: usize) -> RingState {
        RingState { wings: self.pieces[m].of(&s.wings), centres: self.centres[m].of(s.centres) }
    }

    fn hash(s: &RingState) -> u64 {
        let a = fold(word(&s.wings, 0) ^ KEYS[0], word(&s.wings, 1) ^ KEYS[1]);
        fold(a ^ fold(word(&s.wings, 2) ^ KEYS[2], s.centres ^ KEYS[3]), KEYS[0])
    }

    fn goals(&self) -> Vec<RingState> {
        vec![RingState { wings: std::array::from_fn(|i| i as u8), centres: self.home }]
    }

    fn is_goal(&self, s: &RingState) -> bool {
        s.centres == self.home && s.wings.iter().enumerate().all(|(i, &w)| w as usize == i)
    }

    fn show(&self, s: &RingState, out: &mut [u32]) {
        let mut set = [0u64; 64];
        let mut at = [0u8; 24];
        for (i, &w) in s.wings.iter().enumerate() {
            self.book.set(&mut set, 24 * i + w as usize, true);
            at[w as usize % 24] = i as u8;
        }
        for (i, &w) in s.wings.iter().enumerate() {
            let j = at[self.mate[w as usize % 24] as usize % 24] as usize;
            if i < j {
                self.book.set(&mut set, 576 + pair(i, j), true);
            }
        }
        for k in 0..48 {
            self.book.set(&mut set, 576 + 276 + k, s.centres >> k & 1 == 1);
        }
        for (k, &(a, b)) in self.touching.iter().enumerate() {
            self.book.set(&mut set, 576 + 276 + 48 + k, (s.centres >> a ^ s.centres >> b) & 1 == 1);
        }
        self.book.write(&set, out);
    }

    /// Turns of a face keep a reduced cube reduced, before a turn of the same axis as after it.
    fn idle(&self, m: [u8; 3], next: [u8; 3]) -> bool {
        axis(m[0]) == axis(next[0]) && m[1] == 1
    }

    fn state(&self, x: &[u8]) -> RingState {
        RingState { wings: x[..24].try_into().unwrap(), centres: bits(&x[24..72]) }
    }
}

/// The 5x5x5 from anything to centres on their axes and an even permutation
/// of the wings, by all turns. The state is the cells that show colours of
/// the first and of the second axis, and the parity.
pub struct Axes {
    book: Book,
    cells: Vec<Shuffle>,
    odd: Vec<u64>,
    goal: AxesState,
    touching: Vec<(u8, u8)>,
}

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct AxesState {
    /// Cells of the first axis; above them the parity of the wings.
    pub first: u64,
    pub second: u64,
}

const CELLS: u64 = (1 << 48) - 1;
const ODD: u64 = 1 << 48;

impl Axes {
    pub fn new(net: &Net) -> Axes {
        let face = |q: u16| net.get("centre").shorts().iter().enumerate().fold(0u64, |a, (k, &c)| a | ((c / 25 % 3 == q) as u64) << k);
        let (a, b) = (net.get("a").bytes(), net.get("b").bytes());
        Axes {
            book: Book::of(net),
            cells: net.get("cell").bytes().chunks_exact(48).map(Shuffle::new).collect(),
            odd: net.get("odd").bytes().iter().map(|&o| o as u64 * ODD).collect(),
            goal: AxesState { first: face(0), second: face(1) },
            touching: a.iter().copied().zip(b.iter().copied()).collect(),
        }
    }
}

impl Puzzle for Axes {
    type State = AxesState;
    type Word = [u8; LONGEST];
    const BLANK: Self::Word = [0; LONGEST];

    fn book(&self) -> &Book {
        &self.book
    }

    fn step(&self, s: &AxesState, m: usize) -> AxesState {
        let t = &self.cells[m];
        AxesState { first: t.of(s.first & CELLS) | (s.first & ODD) ^ self.odd[m], second: t.of(s.second) }
    }

    fn hash(s: &AxesState) -> u64 {
        fold(fold(s.first ^ KEYS[0], s.second ^ KEYS[1]) ^ KEYS[2], KEYS[3])
    }

    fn goals(&self) -> Vec<AxesState> {
        vec![self.goal]
    }

    fn is_goal(&self, s: &AxesState) -> bool {
        *s == self.goal
    }

    fn show(&self, s: &AxesState, out: &mut [u32]) {
        let mut set = [0u64; 64];
        let planes = [s.first & CELLS, s.second, CELLS & !(s.first | s.second)];
        for (q, p) in planes.iter().enumerate() {
            let mut left = *p;
            while left != 0 {
                self.book.set(&mut set, 48 * q + left.trailing_zeros() as usize, true);
                left &= left - 1;
            }
        }
        let odd = s.first & ODD != 0;
        self.book.set(&mut set, 144, !odd);
        self.book.set(&mut set, 145, odd);
        // The inputs are numbered over all three planes.
        let on = |i: u8| planes[i as usize / 48] >> (i % 48) & 1;
        for (k, &(a, b)) in self.touching.iter().enumerate() {
            self.book.set(&mut set, 146 + k, on(a) != on(b));
        }
        self.book.write(&set, out);
    }

    /// Everything the next step turns by keeps the centres on their axes and the wings even.
    fn idle(&self, m: [u8; 3], next: [u8; 3]) -> bool {
        axis(m[0]) == axis(next[0]) && (m[1] == 1 || m[2] == 2)
    }

    fn state(&self, x: &[u8]) -> AxesState {
        AxesState { first: bits(&x[..48]) | (x[145] as u64 * ODD), second: bits(&x[48..96]) }
    }
}

/// The 4x4x4 up to a reduced cube in any of the 24 ways of holding it, by
/// turns of the faces and two-layer turns of U, R and F. The state holds the
/// slot of every wing's partner, the colours of the centres and the parity of
/// the wings. The other parity of a reduced 4x4x4 shows on the cube only.
pub struct Halves {
    book: Book,
    pieces: Vec<Pieces>,
    low: Vec<Shuffle>,
    high: Vec<Shuffle>,
    odd: Vec<u64>,
    mate: [u8; 24],
    goals: Vec<HalvesState>,
    /// The three centres around every corner, and which hand three colours have.
    around: Vec<[u8; 3]>,
    hand: Vec<u8>,
}

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct HalvesState {
    /// The slot of the partner of the wing in every slot.
    pub partner: [u8; 24],
    /// Bits 0 and 1 of the colours of the 24 centres.
    pub low: u64,
    /// Bit 2 of the colours; above it the parity of the wings.
    pub high: u64,
}

const HALF_ODD: u64 = 1 << 24;
const PLANE: u64 = (1 << 24) - 1;

/// What the colours U R F D L B (0 to 5) are called when the colour `a` is called U and `b`, which lies beside it, is called R.
fn names() -> Box<[[u8; 8]; 64]> {
    // The colours around U in order; a cube keeps this order whichever way it is held.
    const AROUND: [[u8; 4]; 6] = [[1, 2, 4, 5], [0, 5, 3, 2], [0, 1, 3, 4], [2, 1, 5, 4], [0, 2, 3, 5], [0, 4, 3, 1]];
    let mut t = Box::new([[0u8; 8]; 64]);
    for a in 0..6usize {
        for k in 0..4 {
            let at = |i: usize| AROUND[a][(k + i) % 4] as usize;
            let mut n = [6u8; 8];
            n[a] = 0;
            n[(a + 3) % 6] = 3;
            n[at(0)] = 1;
            n[at(1)] = 2;
            n[at(2)] = 4;
            n[at(3)] = 5;
            t[a * 8 + at(0)] = n;
        }
    }
    t
}

impl HalvesState {
    pub fn colour(&self, cell: usize) -> u8 {
        ((self.low >> cell & 1) | (self.low >> (24 + cell) & 1) << 1 | (self.high >> cell & 1) << 2) as u8
    }

    fn of(partner: [u8; 24], colours: &[u8], odd: bool) -> HalvesState {
        let plane = |b: u8| colours.iter().enumerate().fold(0u64, |a, (i, &c)| a | (c as u64 >> b & 1) << i);
        HalvesState { partner, low: plane(0) | plane(1) << 24, high: plane(2) | (odd as u64 * HALF_ODD) }
    }

    /// The cells of every colour.
    fn cells(&self) -> [u64; 6] {
        let (a, b, c) = (self.low & PLANE, self.low >> 24, self.high & PLANE);
        std::array::from_fn(|k| {
            let side = |x: u64, bit: usize| if k >> bit & 1 == 1 { x } else { !x };
            side(a, 0) & side(b, 1) & side(c, 2) & PLANE
        })
    }
}

impl Halves {
    pub fn new(net: &Net) -> Halves {
        let mate: [u8; 24] = net.get("mate").bytes().try_into().unwrap();
        let cells = || net.get("cell").bytes().chunks_exact(24);
        Halves {
            book: Book::of(net),
            pieces: pieces(net),
            low: cells().map(|c| Shuffle::new(&c.iter().copied().chain(c.iter().map(|&x| x + 24)).collect::<Vec<u8>>())).collect(),
            high: cells().map(|c| Shuffle::new(&c.iter().copied().chain([24]).collect::<Vec<u8>>())).collect(),
            odd: net.get("odd").bytes().iter().map(|&o| o as u64 * HALF_ODD).collect(),
            mate,
            goals: net.get("goals").bytes().chunks_exact(24).map(|c| HalvesState::of(mate, c, false)).collect(),
            around: net.get("tri").bytes().chunks_exact(3).map(|c| c.try_into().unwrap()).collect(),
            hand: net.get("hand").bytes().to_vec(),
        }
    }
}

impl Puzzle for Halves {
    type State = HalvesState;
    type Word = [u8; LONGEST];
    const BLANK: Self::Word = [0; LONGEST];

    fn book(&self) -> &Book {
        &self.book
    }

    fn step(&self, s: &HalvesState, m: usize) -> HalvesState {
        HalvesState { partner: self.pieces[m].of(&s.partner), low: self.low[m].of(s.low), high: self.high[m].of(s.high) ^ self.odd[m] }
    }

    /// The same for two states that differ only in how the cube that the colours come from is held: one is as far from its goal as the
    /// other and by the same turns.
    fn hash(s: &HalvesState) -> u64 {
        static NAMES: std::sync::LazyLock<Box<[[u8; 8]; 64]>> = std::sync::LazyLock::new(names);
        let cells = s.cells();
        // The colour of the first cell, and the first colour that lies beside it.
        let a = s.colour(0) as usize;
        let beside = PLANE & !(cells[a % 6] | cells[(a + 3) % 6]);
        let b = s.colour(beside.trailing_zeros() as usize % 24) as usize;
        let name = &NAMES[(a * 8 + b) & 63];
        let (mut low, mut high) = (0, s.high & HALF_ODD);
        for (c, &at) in cells.iter().enumerate() {
            let n = name[c];
            low |= (at * (n as u64 & 1)) | ((at * (n as u64 >> 1 & 1)) << 24);
            high |= at * (n as u64 >> 2 & 1);
        }
        let x = fold(word(&s.partner, 0) ^ KEYS[0], word(&s.partner, 1) ^ KEYS[1]);
        fold(x ^ fold(word(&s.partner, 2) ^ KEYS[2], low ^ KEYS[3]), high ^ KEYS[0])
    }

    /// One of the 24 is enough: the others have the same `hash`.
    fn goals(&self) -> Vec<HalvesState> {
        vec![self.goals[0]]
    }

    fn is_goal(&self, s: &HalvesState) -> bool {
        s.partner == self.mate && self.goals.iter().any(|g| g.low == s.low && g.high == s.high)
    }

    fn show(&self, s: &HalvesState, out: &mut [u32]) {
        let mut set = [0u64; 64];
        for (i, &j) in s.partner.iter().enumerate() {
            if i < j as usize {
                self.book.set(&mut set, pair(i, j as usize), true);
            }
        }
        let colours: [u8; 24] = std::array::from_fn(|c| s.colour(c));
        let mut of = [[0u8; 24]; 8];
        let mut count = [0usize; 8];
        for (c, &k) in colours.iter().enumerate() {
            self.book.set(&mut set, 276 + 6 * c + k as usize, true);
            of[k as usize][count[k as usize]] = c as u8;
            count[k as usize] += 1;
        }
        for k in 0..6 {
            let same = &of[k][..count[k]];
            for (x, &a) in same.iter().enumerate() {
                for &b in &same[x + 1..] {
                    self.book.set(&mut set, 420 + pair(a as usize, b as usize), true);
                }
                if k < 3 {
                    for &b in &of[k + 3][..count[k + 3]] {
                        self.book.set(&mut set, 696 + pair(a as usize, b as usize), true);
                    }
                }
            }
        }
        for (k, t) in self.around.iter().enumerate() {
            let hand = self.hand[t.iter().fold(0, |a, &c| a * 6 + colours[c as usize] as usize)];
            if hand != 0 {
                self.book.set(&mut set, 964 + 8 * hand as usize + k, true);
            }
        }
        self.book.set(&mut set, 988, s.high & HALF_ODD != 0);
        self.book.write(&set, out);
    }

    /// Turns of a face keep a reduced cube reduced.
    fn idle(&self, m: [u8; 3], next: [u8; 3]) -> bool {
        axis(m[0]) == axis(next[0]) && m[1] == 1
    }

    fn state(&self, x: &[u8]) -> HalvesState {
        HalvesState::of(x[..24].try_into().unwrap(), &x[24..48], x[48] == 1)
    }
}
