//! Search across the last wide turn of several complete answers. The
//! backwards index holds *words*, including different ways of reaching
//! the same pairing. They can leave very different 3x3x3s to finish.
use super::{core, verify, Search};
use crate::c3::C3;
use crate::c5::Cube5;
use crate::cube::{compose_src, inv_move, perm_parity, skip_move, tables, SOLVED_CT};
use crate::cuben::Geometry;
use crate::two3::Effort;
use rayon::prelude::*;
use std::collections::HashSet;
use std::time::{Duration, Instant};

const BACK: usize = 5;
const BITS: usize = 22;

#[derive(Clone, Copy)]
struct Pattern {
    mate: [u8; 24],
    centres: [u8; 24],
}

// On the four, each wing points to its partner's slot. On the five,
// it points to its middle edge's oriented slot. This does not depend
// on which outer turns will be needed after the last wide move.
struct Turns {
    five: bool,
    dest: [[u8; 24]; 36],
}

impl Turns {
    fn new(five: bool) -> Self {
        let t = tables();
        let dest = std::array::from_fn(|m| {
            let other = if five { m % 18 } else { m };
            t.ep_src[inv_move(other as u8) as usize]
        });
        Self { five, dest }
    }

    fn goal(&self) -> Pattern {
        let mate = std::array::from_fn(|i| {
            if self.five {
                i as u8
            } else {
                ((i + 12) % 24) as u8
            }
        });
        Pattern {
            mate,
            centres: SOLVED_CT,
        }
    }

    fn count(&self) -> u8 {
        // On the four the other three wide faces differ by rotations.
        if self.five {
            36
        } else {
            27
        }
    }

    #[inline]
    fn step(&self, x: &Pattern, m: u8) -> Pattern {
        let from = compose_src(&x.mate, &tables().ep_src[m as usize]);
        Pattern {
            mate: compose_src(&self.dest[m as usize], &from),
            centres: compose_src(&x.centres, &tables().ct_src[m as usize]),
        }
    }

    // Only the high 32 bits of the entry are a fingerprint. A collision
    // causes extra work, never a lost word or an unchecked solution.
    fn key(&self, x: &Pattern) -> u64 {
        let mut h = 0u64;
        for (&w, &c) in x
            .mate
            .as_chunks::<8>()
            .0
            .iter()
            .zip(x.centres.as_chunks::<8>().0)
        {
            let mut c = u64::from_le_bytes(c);
            if !self.five {
                // On an even cube the goal may be in any frame. Record
                // only which adjacent colours differ, invariant under
                // relabelling. The byte sums cannot carry (colours 0..5).
                c = ((c ^ c.rotate_left(8)) + 0x7f7f_7f7f_7f7f_7f7f) & 0x8080_8080_8080_8080;
            }
            h = (h ^ u64::from_le_bytes(w) ^ c.rotate_left(5)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        h & 0xffff_ffff_0000_0000
    }

    fn build(&self, x: Pattern, word: u32, len: usize, out: &mut Vec<u64>) {
        out.push(self.key(&x) | word as u64);
        if len == BACK {
            return;
        }
        let next = (word & 63) as u8 - 1;
        for m in 0..self.count() {
            if !skip_move(m, next) {
                self.build(
                    self.step(&x, inv_move(m)),
                    (word << 6) | (m as u32 + 1),
                    len + 1,
                    out,
                );
            }
        }
    }
}

/// Index the final five turns once per benchmark, starting at a paired
/// cube and undoing a wide turn first. Six bits per move, zero terminates.
pub struct Book {
    turns: Turns,
    entries: Vec<u64>,
    offsets: Vec<u32>,
}

impl Book {
    pub fn new(five: bool) -> Self {
        let turns = Turns::new(five);
        let mut entries = Vec::new();
        for m in 18..turns.count() {
            turns.build(
                turns.step(&turns.goal(), inv_move(m)),
                m as u32 + 1,
                1,
                &mut entries,
            );
        }
        entries.par_sort_unstable();
        let mut offsets = vec![0; (1 << BITS) + 1];
        for &v in &entries {
            offsets[(v >> (64 - BITS)) as usize + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        Self {
            turns,
            entries,
            offsets,
        }
    }

    fn matches(&self, x: &Pattern) -> impl Iterator<Item = u32> + '_ {
        let key = self.turns.key(x);
        let slot = (key >> (64 - BITS)) as usize;
        self.entries[self.offsets[slot] as usize..self.offsets[slot + 1] as usize]
            .iter()
            .filter(move |&&v| v >> 32 == key >> 32)
            .map(|&v| v as u32)
    }
}

fn reduced(c: &Cube5, five: bool) -> Option<C3> {
    if five {
        return (c.c4.ct == SOLVED_CT && c.t == SOLVED_CT && crate::edges5::is_reduced(c))
            .then(|| core(c));
    }
    let h = c.c4.with_home_centres()?;
    let c3 = C3::from_cube(&h)?;
    (perm_parity(&c3.cp) == perm_parity(&c3.ep) && c3.eo.iter().sum::<u8>() % 2 == 0).then_some(c3)
}

struct Arrival {
    path: Vec<u8>,
    cube: C3,
}

struct Probe<'a> {
    book: &'a Book,
    prefix: &'a [u8],
    at: Cube5,
    cap: usize,
    out: Vec<Arrival>,
}

impl Probe<'_> {
    fn check(&mut self, word: &[u8]) {
        let mut c = self.at;
        c.apply_seq(word);
        if let Some(cube) = reduced(&c, self.book.turns.five) {
            let mut path = self.prefix.to_vec();
            path.extend_from_slice(word);
            self.out.push(Arrival { path, cube });
        }
    }

    fn walk(&mut self, x: Pattern, depth: usize, path: &mut [u8; 10]) {
        // A shorter bridge is indexed in its entirety. For longer ones
        // only test a five-turn suffix, so each word has one split.
        for mut word in self.book.matches(&x) {
            let len = (32 - word.leading_zeros() as usize).div_ceil(6);
            if depth + len > self.cap || (depth > 0 && len != BACK) {
                continue;
            }
            if depth > 0 && skip_move(path[depth - 1], (word & 63) as u8 - 1) {
                continue;
            }
            for m in &mut path[depth..depth + len] {
                *m = (word & 63) as u8 - 1;
                word >>= 6;
            }
            self.check(&path[..depth + len]);
        }
        if depth + BACK >= self.cap {
            return;
        }
        for m in 0..self.book.turns.count() {
            if depth == 0 || !skip_move(path[depth - 1], m) {
                path[depth] = m;
                self.walk(self.book.turns.step(&x, m), depth + 1, path);
            }
        }
    }
}

impl Book {
    /// Alternative reductions of a solved 5x5x5 word, ending on a wide turn.
    /// The caller checks the seed and replays the chosen solution on its input.
    pub fn alternative_reductions5(
        &self,
        seed: &[u8],
        span: usize,
        slack: usize,
    ) -> Result<Vec<(Vec<u8>, C3)>, String> {
        if !self.turns.five
            || !(1..=10).contains(&span)
            || slack > 10
            || seed.iter().any(|&m| m >= 36)
        {
            return Err("invalid 5x5x5 word or late-turn budget".into());
        }
        Ok(self
            .arrivals(seed, span, slack)
            .into_iter()
            .map(|a| (a.path, a.cube))
            .collect())
    }

    fn arrivals(&self, seed: &[u8], span: usize, slack: usize) -> Vec<Arrival> {
        let split = seed.iter().rposition(|&m| m >= 18).map_or(0, |i| i + 1);
        let mut x = self.turns.goal();
        let mut at = Cube5::solved();
        // Undo the solution, never the scramble. The actual solved frame
        // is immaterial, and no identities are assigned to like centres.
        for &m in seed[split..].iter().rev() {
            at.apply(inv_move(m));
        }
        let mut out = Vec::new();
        for gap in 1..=span.min(split) {
            let cut = split - gap;
            let undo = inv_move(seed[cut]);
            x = self.turns.step(&x, undo);
            at.apply(undo);
            let mut probe = Probe {
                book: self,
                prefix: &seed[..cut],
                at,
                cap: span.min(gap + slack),
                out: Vec::new(),
            };
            probe.check(&[]);
            probe.walk(x, 0, &mut [0; 10]);
            out.extend(probe.out);
        }
        out
    }
}

/// Number of complete answers to revisit, furthest cut before the
/// last wide move, and extra turns allowed over the removed segment.
#[derive(Clone, Copy)]
pub struct Options {
    count: usize,
    span: usize,
    slack: usize,
}

impl Options {
    pub fn new(count: usize, span: usize, slack: usize) -> Result<Self, String> {
        if !(1..=8).contains(&count) || !(1..=10).contains(&span) || slack > 10 {
            return Err("expected 1..8 seeds, 1..10 span and 0..10 slack".into());
        }
        Ok(Self { count, span, slack })
    }
}

pub struct ResultLengths {
    pub normal: usize,
    pub seeds: usize,
    pub arrivals: usize,
    pub extra: Duration,
    pub moves: Vec<u8>,
}

impl Search<'_> {
    pub fn late_turns(
        &self,
        g: &Geometry,
        f: &[u8],
        book: &Book,
        options: Options,
    ) -> Result<ResultLengths, String> {
        let Options { count, span, slack } = options;
        let five = matches!(self, Self::Five { .. });
        if book.turns.five != five
            || g.n != if five { 5 } else { 4 }
            || f.len() != 6 * g.n * g.n
            || f.iter().any(|&v| v >= 6)
        {
            return Err("invalid cube for the late-turn search".into());
        }
        crate::api::check::validate(g.n, f).map_err(|e| e.message)?;
        if g.is_solved(f) {
            return Ok(ResultLengths {
                normal: 0,
                seeds: 0,
                arrivals: 0,
                extra: Duration::ZERO,
                moves: Vec::new(),
            });
        }
        let mut seeds = Vec::new();
        let (normal, t, two) = match self {
            Self::Four { solver, params, .. } => {
                let s = solver.solve_with_alternatives(
                    &crate::cube::Cube::from_facelets(&g.to_string(f))?,
                    params,
                    Some(&mut seeds),
                )?;
                (s.moves, &solver.t3, &solver.two)
            }
            Self::Five { solver, params, .. } => {
                let s = solver.solve_with_alternatives(f, params, &mut seeds)?;
                (s.moves, &solver.edges.t3, &solver.two)
            }
        };
        let now = Instant::now();
        seeds.insert(0, normal.clone());
        let mut seen = HashSet::new();
        seeds.retain(|s| seen.insert(s.clone()));
        seeds.truncate(count);
        let mut paths: Vec<_> = seeds
            .par_iter()
            .flat_map_iter(|s| book.arrivals(s, span, slack))
            .collect();
        paths.sort_by_key(|a| a.path.len());
        // Do not attribute a deeper search of an unchanged reduction
        // to the use of wide moves. Keep a strictly cheaper re-entry.
        let mut old = std::collections::HashMap::new();
        for s in &seeds {
            let k = s.iter().rposition(|&m| m >= 18).map_or(0, |i| i + 1);
            let mut end = Cube5::solved();
            end.apply_seq(&crate::cube::inv_seq(&s[k..]));
            old.entry(core(&end))
                .and_modify(|l: &mut usize| *l = (*l).min(k))
                .or_insert(k);
        }
        let mut unique = HashSet::new();
        paths.retain(|a| {
            old.get(&a.cube).is_none_or(|&k| k > a.path.len()) && unique.insert(a.cube)
        });
        let arrivals = paths.len();
        let best = paths
            .par_iter()
            .take(256)
            .enumerate()
            .filter_map(|(i, a)| {
                let room = normal.len().checked_sub(a.path.len() + 1)?;
                let tail = two.solve_within(
                    t,
                    &a.cube,
                    Effort {
                        depth: 11,
                        variants: 6,
                    },
                    room,
                )?;
                Some((a.path.len() + tail.len(), i, tail))
            })
            .min_by_key(|r| (r.0, r.1));
        let n = normal.len();
        let moves = if let Some((_, i, tail)) = best {
            let mut v = paths.swap_remove(i).path;
            v.extend(tail);
            v
        } else {
            normal
        };
        verify(g, f, &moves)?;
        Ok(ResultLengths {
            normal: n,
            seeds: seeds.len(),
            arrivals,
            extra: now.elapsed(),
            moves,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cube::{inv_seq, parse_moves};

    #[test]
    fn mates_track_the_actual_pieces() {
        for five in [false, true] {
            let turns = Turns::new(five);
            let mut mate = turns.goal();
            let mut c = Cube5::solved();
            for i in 0..180 {
                let m = ((i * 13 + i / 11) % 36) as u8;
                mate = turns.step(&mate, m);
                c.apply(m);
                assert_eq!(mate.centres, c.c4.ct);
                for (i, &w) in c.c4.ep.iter().enumerate() {
                    let actual = if five {
                        let j = c.mid.ep.iter().position(|&id| id == w % 12).unwrap();
                        j as u8 + 12 * (c.mid.eo[j] ^ (w / 12))
                    } else {
                        c.c4.ep.iter().position(|&id| id == (w + 12) % 24).unwrap() as u8
                    };
                    assert_eq!(mate.mate[i], actual);
                }
            }
        }
    }

    #[test]
    fn four_accepts_rotated_goal_colours_and_rejects_bad_parity() {
        let turns = Turns::new(false);
        for rot in &tables().rots {
            let mut c = Cube5::solved();
            c.c4 = rot.state;
            assert_eq!(reduced(&c, false), Some(C3::identity()));
            let mut x = turns.goal();
            let mut y = Pattern {
                centres: c.c4.ct,
                ..x
            };
            for m in parse_moves("U Rw D F2 Uw Fw'").unwrap() {
                x = turns.step(&x, m);
                y = turns.step(&y, m);
                assert_eq!(turns.key(&x), turns.key(&y));
            }
        }
        let mut c = Cube5::solved();
        c.c4.ep.swap(0, 12);
        assert!(reduced(&c, false).is_none());
        c.c4.ep.swap(0, 12);
        c.c4.ep.swap(0, 1);
        c.c4.ep.swap(12, 13);
        assert!(reduced(&c, false).is_none());
    }

    #[test]
    fn bridges_cover_both_sides_of_the_index_boundary() {
        for five in [false, true] {
            let book = Book::new(five);
            for text in ["Rw", "U' Rw F2 L Uw", "Rw F D L2 U Fw"] {
                let bridge = parse_moves(text).unwrap();
                // Plant two additional cancelling turns before the reduction.
                let mut seed = parse_moves("D D'").unwrap();
                seed.extend_from_slice(&bridge);
                let tail = parse_moves("R F2 L'").unwrap();
                seed.extend_from_slice(&tail);
                let mut expected = Cube5::solved();
                expected.apply_seq(&inv_seq(&tail));
                let paths = book.arrivals(&seed, bridge.len() + 2, 0);
                assert!(
                    paths
                        .iter()
                        .any(|a| a.path == bridge && a.cube == core(&expected)),
                    "{five} {text}"
                );
                // Every reported projection agrees with a separate replay on
                // the coloured cube, including rotated finishes on the four.
                for a in paths {
                    let mut c = Cube5::solved();
                    c.apply_seq(&inv_seq(&seed));
                    c.apply_seq(&a.path);
                    assert_eq!(reduced(&c, five), Some(a.cube));
                }
            }
        }
    }
}
