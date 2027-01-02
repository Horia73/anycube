//! The search with a network: a beam whose score says how many random walks
//! from the goal pass through a state.
//!
//! The network has learned, from cubes turned at random out of the goal,
//! which turn leads back. By Bayes' rule its answer for a turn, over the
//! share of that turn in all walks, is how many times more walks pass
//! through the state after the turn than through the one before. The
//! logarithms of these ratios add up along a path, and a level keeps the
//! states that most walks pass through. A state reached in several ways
//! gets the mean of what the ways say, and, once the network has been asked
//! about it, a share of what the state itself says about the turn that led
//! to it.
//!
//! Starts have no path behind them. A network may have one answer more, for
//! states that no walk has passed through: it tells how many times likelier
//! a state is on a walk than among all states, and that is the score a
//! start begins with, in the same measure as the scores of the paths. So
//! the near ones of very many starts are found at once. Without that answer
//! all starts begin alike.
//!
//! The last turns are exact: a table knows every state within `depth` turns
//! of the goal, and from every state kept all words of `depth + 1` turns
//! that end in the goal are listed. All ways into every state are
//! remembered, so the answer is not one path but as many as asked for.

use super::puzzle::{Puzzle, KEYS};
use super::Engine;
use crate::search::fetch_at;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU16, Ordering::Relaxed};

/// The most turns of a path through one search of a small cube; a puzzle may have longer ones (`Puzzle::Word`).
pub const LONGEST: usize = 48;
/// No turn before.
const START: u8 = 255;

/// Every state within `depth` turns of a goal, with its distance: a tag of 13 bits of the hash and 3 bits of distance + 1.
pub struct Near {
    slots: Vec<AtomicU16>,
    shift: u32,
    pub depth: usize,
    /// Different states by distance, but for the last.
    pub sizes: Vec<usize>,
}

impl Near {
    /// For a puzzle with too many goals to begin from: only the last turn is exact.
    pub fn none() -> Near {
        Near { slots: Vec::new(), shift: 0, depth: 0, sizes: Vec::new() }
    }

    pub fn new<P: Puzzle>(p: &P, depth: usize) -> Near {
        assert!((2..=6).contains(&depth));
        let turns = p.book().count();
        // The states one turn from all those of a level, each once, without those nearer.
        let children = |level: &[P::State]| -> Vec<(u64, P::State)> {
            level.par_iter().flat_map_iter(|s| (0..turns).map(move |m| p.step(s, m))).map(|s| (P::hash(&s), s)).collect()
        };
        let mut levels: Vec<Vec<(u64, P::State)>> = vec![p.goals().into_iter().map(|s| (P::hash(&s), s)).collect()];
        levels[0].sort_unstable_by_key(|x| x.0);
        for r in 1..depth {
            let mut next = children(&levels[r - 1].iter().map(|x| x.1).collect::<Vec<_>>());
            next.par_sort_unstable_by_key(|x| x.0);
            next.dedup_by_key(|x| x.0);
            let known = |h: u64| levels[r.saturating_sub(2)..r].iter().any(|l| l.binary_search_by_key(&h, |x| x.0).is_ok());
            next = next.into_par_iter().filter(|x| !known(x.0)).collect();
            levels.push(next);
        }
        let sizes: Vec<usize> = levels.iter().map(Vec::len).collect();
        // The last level grows like the one before it; a table a quarter full.
        let all = sizes.iter().sum::<usize>() + sizes[depth - 1] * turns;
        let bits = (all * 2).next_power_of_two().trailing_zeros().max(12);
        let near = Near { slots: (0..1usize << bits).into_par_iter().map(|_| AtomicU16::new(0)).collect(), shift: 64 - bits, depth, sizes };
        for (r, level) in levels.iter().enumerate() {
            level.par_iter().for_each(|x| near.put(x.0, r));
        }
        levels[depth - 1].par_iter().for_each(|(_, s)| (0..turns).for_each(|m| near.put(P::hash(&p.step(s, m)), depth)));
        near
    }

    fn tag(h: u64) -> u16 {
        (h as u16) & !7
    }

    fn put(&self, h: u64, distance: usize) {
        let (mut i, value) = ((h >> self.shift) as usize, Near::tag(h) | (distance + 1) as u16);
        loop {
            match self.slots[i].compare_exchange(0, value, Relaxed, Relaxed) {
                Ok(_) => return,
                Err(there) if there & !7 == value & !7 => return,
                Err(_) => i = (i + 1) & (self.slots.len() - 1),
            }
        }
    }

    /// Asks for the place of a hash, so that it is at hand when `get` looks.
    #[inline]
    fn fetch(&self, h: u64) {
        fetch_at(&self.slots[(h >> self.shift) as usize]);
    }

    /// Distance to the goal, if it is at most `depth`.
    fn get(&self, h: u64) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let (mut i, tag) = ((h >> self.shift) as usize, Near::tag(h));
        loop {
            let there = self.slots[i].load(Relaxed);
            if there == 0 {
                return None;
            }
            if there & !7 == tag {
                return Some((there & 7) as usize - 1);
            }
            i = (i + 1) & (self.slots.len() - 1);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    /// States kept on a level.
    pub width: usize,
    /// Searches side by side that know nothing of each other: each has an equal share of the width and every so many starts one, and ends
    /// by itself. One network asked about all of them together is much faster than one search after another.
    pub parts: usize,
    /// How much narrower each level is than the next, before the one of `full` turns: far from the goal the network knows little, and
    /// what it is asked there is better asked later.
    pub ramp: f32,
    pub full: usize,
    /// Children looked at on a level, in widths.
    pub over: f32,
    /// Share of a state's own opinion in its score.
    pub mix: f32,
    /// Weight of what a state one turn away on the same level says about it, against its own score.
    pub side: f32,
    /// Share of how near a state says it is, whatever the way to it, in its score, if the network can tell.
    pub sight: f32,
    /// No solution is looked for that is shorter.
    pub begin: usize,
    /// Solutions with fewer turns than this are passed by.
    pub least: usize,
    /// Levels searched after the first with a solution.
    pub slack: usize,
    /// Paths wanted of every length.
    pub limit: usize,
}

impl Settings {
    /// States kept after this many turns.
    fn width(&self, turns: usize) -> usize {
        let part = self.ramp.powi(-(self.full.saturating_sub(turns) as i32)).clamp(1.0 / 64.0, 64.0);
        (self.width as f32 * part) as usize / self.parts
    }
}

/// A way to the goal: its length with the cost of its start, the start, and the turns.
#[derive(Clone, Copy)]
pub struct Path<W = [u8; LONGEST]> {
    pub cost: u8,
    pub start: u32,
    pub length: u8,
    pub word: W,
}

impl<W: AsRef<[u8]>> Path<W> {
    pub fn turns(&self) -> &[u8] {
        &self.word.as_ref()[..self.length as usize]
    }
}

/// What a search did, level by level, for measurements.
#[derive(Default, Clone, Debug)]
pub struct Trace {
    /// Length, ways there are, and different ends of ways, for every length with solutions.
    pub ways: Vec<(usize, f64, usize)>,
    /// States the network was asked about.
    pub asked: usize,
    /// Seconds waited for the network, spent choosing, and looking for ends.
    pub clock: [f64; 3],
}

/// The edges into the states of a level, by the state they enter.
struct Edges {
    first: Vec<u32>,
    from: Vec<(u32, u8)>,
}

/// An end: the state it starts from and its turns.
type End = (u32, [u8; 8]);

pub struct Search<'a, P: Puzzle> {
    pub puzzle: &'a P,
    pub near: &'a Near,
    pub engine: &'a Engine,
}

/// The exact last turns of a puzzle.
pub struct Tails<'a, P: Puzzle> {
    pub puzzle: &'a P,
    pub near: &'a Near,
}

impl<P: Puzzle> Tails<'_, P> {
    /// All words of `length` turns, at most `depth + 1`, from some of the states to the goal, which no shorter part of them reaches.
    fn ends(&self, states: &[P::State], last: &[u8], some: &[u32], length: usize) -> Vec<End> {
        let book = self.puzzle.book();
        // The turns that may come last, by the turn before.
        let finish: Vec<u128> = (0..=book.count())
            .map(|a| {
                let useful = |b: usize| self.puzzle.ends(book.moves[b]) && (a == book.count() || !self.puzzle.idle(book.moves[a], book.moves[b]));
                (0..book.count()).filter(|&b| book.after[a] >> b & 1 == 1 && useful(b)).fold(0, |x, b| x | 1 << b)
            })
            .collect();
        some.par_chunks(64)
            .with_min_len(4)
            .flat_map_iter(|part| {
                let mut out = Vec::new();
                // On the way: a state, its first one, and the turns between them.
                let mut here: Vec<(P::State, u32, [u8; 8])> = part.iter().map(|&i| (states[i as usize], i, [0; 8])).collect();
                let before = |x: &(P::State, u32, [u8; 8]), k: usize| (if k == 0 { last[x.1 as usize] } else { x.2[k - 1] } as usize).min(book.count());
                for k in 0..length - 1 {
                    here = self.nearer(&here, k, length - 1 - k, |x| book.after[before(x, k)]);
                }
                for x in &here {
                    each(finish[before(x, length - 1)], |m| {
                        if self.puzzle.is_goal(&self.puzzle.step(&x.0, m)) {
                            let mut word = x.2;
                            word[length - 1] = m as u8;
                            out.push((x.1, word));
                        }
                    });
                }
                out
            })
            .collect()
    }

    /// The states one turn on that are at most `left` turns from the goal, and not at it. What is one turn on is looked up for several
    /// states together: the table is much larger than the caches, and a place that was asked for in time costs next to nothing.
    fn nearer(&self, here: &[(P::State, u32, [u8; 8])], k: usize, left: usize, free: impl Fn(&(P::State, u32, [u8; 8])) -> u128) -> Vec<(P::State, u32, [u8; 8])> {
        let mut next = Vec::new();
        let mut ahead: Vec<(u64, u8, u8)> = Vec::with_capacity(16 * self.puzzle.book().count());
        for group in here.chunks(16) {
            ahead.clear();
            for (j, x) in group.iter().enumerate() {
                each(free(x), |m| {
                    let h = P::hash(&self.puzzle.step(&x.0, m));
                    self.near.fetch(h);
                    ahead.push((h, j as u8, m as u8));
                });
            }
            for &(h, j, m) in &ahead {
                if self.near.get(h).is_some_and(|d| d >= 1 && d <= left) {
                    let x = &group[j as usize];
                    let mut word = x.2;
                    word[k] = m;
                    next.push((self.puzzle.step(&x.0, m as usize), x.1, word));
                }
            }
        }
        next
    }

    /// All words from a state to the goal that no shorter part of them ends at, each in one order of its turns if the puzzle's book has
    /// one: those of the fewest turns and up to `more` longer, as far as `deepest` turns before the table.
    pub fn ways(&self, start: P::State, more: usize, deepest: usize) -> Vec<Vec<u8>> {
        let (book, tail) = (self.puzzle.book(), self.near.depth + 1);
        let mut out: Vec<Vec<u8>> = Vec::new();
        if self.puzzle.is_goal(&start) {
            out.push(Vec::new());
        }
        let mut states = vec![start];
        let mut words: Vec<Vec<u8>> = vec![Vec::new()];
        for level in 0..=deepest {
            let last: Vec<u8> = words.iter().map(|w| w.last().copied().unwrap_or(START)).collect();
            let all: Vec<u32> = (0..states.len() as u32).collect();
            for length in if level == 0 { 1..=tail } else { tail..=tail } {
                let ends = self.ends(&states, &last, &all, length);
                out.extend(ends.iter().map(|(i, end)| words[*i as usize].iter().chain(&end[..length]).copied().collect()));
            }
            let least = out.iter().map(Vec::len).min();
            if level == deepest || least.is_some_and(|l| level + tail >= l + more) {
                break;
            }
            let next: Vec<(P::State, Vec<u8>)> = (0..states.len())
                .into_par_iter()
                .flat_map_iter(|i| {
                    let mut out = Vec::new();
                    each(book.after[(last[i] as usize).min(book.count())], |m| {
                        let s = self.puzzle.step(&states[i], m);
                        if !self.puzzle.is_goal(&s) {
                            out.push((s, words[i].iter().copied().chain([m as u8]).collect()));
                        }
                    });
                    out
                })
                .collect();
            (states, words) = next.into_iter().unzip();
        }
        let least = out.iter().map(Vec::len).min().unwrap_or(0);
        out.retain(|w| w.len() <= least + more);
        out
    }
}

impl<P: Puzzle> Search<'_, P> {
    fn tails(&self) -> Tails<'_, P> {
        Tails { puzzle: self.puzzle, near: self.near }
    }

    /// The ends that are to be looked for on a level: all words of `depth + 1` turns, from every state where a solution is expected and
    /// from the best ones before. And the shorter ones from starts, which nothing has led to.
    fn look(&self, states: &[P::State], last: &[u8], score: &[f32], old: usize, expected: bool) -> Vec<(usize, Vec<End>)> {
        const FEW: usize = 4096;
        let mut some: Vec<u32> = (0..states.len() as u32).collect();
        if !expected && some.len() > FEW {
            some.select_nth_unstable_by(FEW, |&a, &b| score[b as usize].total_cmp(&score[a as usize]).then(a.cmp(&b)));
            some.truncate(FEW);
            some.sort_unstable();
        }
        // Without a table only the goal itself is known.
        let away = |s: &P::State| if self.near.depth > 0 { self.near.get(P::hash(s)) } else { self.puzzle.is_goal(s).then_some(0) };
        let near: Vec<(u32, usize)> = (old..states.len()).into_par_iter().with_min_len(1024).filter_map(|i| Some((i as u32, away(&states[i])?))).collect();
        let mut out: Vec<(usize, Vec<End>)> = (0..=self.near.depth)
            .map(|length| {
                if length == 0 {
                    return (0, near.iter().filter(|x| x.1 == 0).map(|x| (x.0, [0; 8])).collect());
                }
                let some: Vec<u32> = near.iter().filter(|x| x.1 <= length).map(|x| x.0).collect();
                (length, self.tails().ends(states, last, &some, length))
            })
            .collect();
        out.push((self.near.depth + 1, self.tails().ends(states, last, &some, self.near.depth + 1)));
        out.retain(|x| !x.1.is_empty());
        out
    }

    /// Ways from the starts, each with the turns already spent on it, to the goal. At most `limit` of every length.
    pub fn run(&self, starts: &[(P::State, u8)], set: &Settings, trace: &mut Trace) -> Result<Vec<Path<P::Word>>, String> {
        let (p, book, engine) = (self.puzzle, self.puzzle.book(), self.engine);
        let (turns, answers, words, tail) = (book.count(), book.answers, book.words, self.near.depth + 1);
        let low = starts.iter().map(|s| s.1).min().ok_or("no states to start from")? as usize;
        let mut states: Vec<P::State> = Vec::new();
        // The scores of the level before, and the hashes of the states that came from it, in order.
        let (mut score, mut past, mut names, mut last): (Vec<f32>, Vec<f32>, Vec<u64>, Vec<u8>) = Default::default();
        let mut edges: Vec<Edges> = Vec::new();
        // By level: how many states were kept, and the starts that came after them.
        let mut came: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut hits: Vec<(usize, usize, Vec<End>)> = Vec::new();
        // The search that every state belongs to, and the last level of each.
        assert!(set.parts == 1 || set.parts <= 256 && set.side == 0.0, "what states say about others is not known apart");
        let mut part: Vec<u8> = Vec::new();
        let mut until: Vec<Option<usize>> = vec![None; set.parts];
        let mut seconds = std::time::Instant::now();
        let mut tick = |clock: &mut f64| {
            *clock += seconds.elapsed().as_secs_f64();
            seconds = std::time::Instant::now();
        };
        let longest = P::BLANK.as_ref().len();
        // The starts that join a level. What an engine has no room for is left out, and half of the room is for states that turns led to.
        let room = engine.room();
        let joining = |level: usize| (0..starts.len()).filter(move |&i| starts[i].1 as usize == low + level);
        for level in 0..longest + 1 - tail {
            let old = states.len();
            let new: Vec<u32> = joining(level).take(room - old).map(|i| i as u32).collect();
            states.extend(new.iter().map(|&i| starts[i as usize].0));
            score.resize(states.len(), 0.0);
            last.resize(states.len(), START);
            part.extend(new.iter().map(|&i| (i as usize % set.parts) as u8));
            came.push((old, new));
            let n = states.len();
            let over = |until: &[Option<usize>]| until.iter().all(|u| u.is_some_and(|u| level >= u));
            let final_level = over(&until);
            if n > 0 && !final_level {
                // The network works while the ends are looked for.
                engine.input()[..n * words].par_chunks_exact_mut(words).zip(&states).with_min_len(64).for_each(|(w, s)| p.show(s, w));
                engine.start(n)?;
                trace.asked += n;
            }
            tick(&mut trace.clock[1]);
            for (length, ends) in self.look(&states, &last, &score, old, low + level + tail >= set.begin) {
                if level + length < set.least {
                    continue;
                }
                // The level after which nothing is of use: as many more as `slack` past the first solution.
                let last = (level + length + set.slack).saturating_sub(tail);
                let mut by: Vec<Vec<End>> = vec![Vec::new(); set.parts];
                ends.into_iter().for_each(|e| by[part[e.0 as usize] as usize].push(e));
                for (ends, until) in by.into_iter().zip(&mut until).filter(|(e, u)| !e.is_empty() && u.is_none_or(|u| level <= u)) {
                    *until = Some(until.map_or(last, |u| u.min(last)).max(level));
                    hits.push((level, length, ends));
                }
            }
            tick(&mut trace.clock[2]);
            if over(&until) {
                engine.wait()?;
                break;
            }
            if n == 0 {
                edges.push(Edges { first: vec![0], from: Vec::new() });
                continue;
            }
            engine.wait()?;
            tick(&mut trace.clock[0]);
            let says = &engine.output()[..n * answers];
            // The share of the chances, as a logarithm, that the turns have among themselves: all, or what "from no walk" leaves.
            let walk = |i: usize| if answers > turns { (-says[i * answers + turns].exp()).ln_1p().max(-50.0) } else { 0.0 };
            // By how much more walks pass through the state after the turn, in the opinion of the one before it.
            let gain = |i: usize, m: usize| says[i * answers + m] - walk(i) - book.prior[m];
            // What a state says about the turns that led to it.
            if let Some(e) = edges.last() {
                score[..old].par_iter_mut().enumerate().with_min_len(1024).for_each(|(i, s)| {
                    let into = &e.from[e.first[i] as usize..e.first[i + 1] as usize];
                    let own = into.iter().map(|&(x, m)| past[x as usize] - gain(i, book.undo[m as usize] as usize)).sum::<f32>() / into.len() as f32;
                    *s = (1.0 - set.mix) * *s + set.mix * own;
                });
            }
            // And what the states one turn of the same axis away say about it.
            if set.side > 0.0 && old > 0 {
                let mut better = vec![0f32; old];
                better.par_chunks_mut(32).enumerate().with_min_len(8).for_each(|(c, better)| {
                    // Three rounds; the first two ask for what the next one reads.
                    let mut around: Vec<(usize, usize, u64)> = Vec::with_capacity(256);
                    for i in c * 32..c * 32 + better.len() {
                        each(book.beside[last[i] as usize], |m| {
                            let h = P::hash(&p.step(&states[i], m));
                            fetch_at(&names[place(&names, h)]);
                            around.push((i, m, h));
                        });
                    }
                    let found: Vec<(usize, usize, usize)> = around.iter().filter_map(|&(i, m, h)| Some((i, m, find(&names, h)?))).collect();
                    found.iter().for_each(|&(_, m, j)| {
                        fetch_at(&says[j * answers + book.undo[m] as usize]);
                        fetch_at(&score[j]);
                    });
                    let mut sums = [(0f32, 1f32); 32];
                    for (i, m, j) in found {
                        let sum = &mut sums[i - c * 32];
                        sum.0 += set.side * (score[j] + 0.5 * (gain(j, book.undo[m] as usize) - gain(i, m)));
                        sum.1 += set.side;
                    }
                    for (k, b) in better.iter_mut().enumerate() {
                        *b = (score[c * 32 + k] + sums[k].0) / sums[k].1;
                    }
                });
                score[..old].copy_from_slice(&better);
            }
            // How near the starts say they are, and what it weighs elsewhere.
            if answers > turns {
                score.par_iter_mut().enumerate().with_min_len(1024).for_each(|(i, s)| {
                    let share = if i < old { set.sight } else { 1.0 };
                    if share > 0.0 {
                        *s = (1.0 - share) * *s + share * (walk(i) - says[i * answers + turns]);
                    }
                });
            }
            let from: Vec<f32> = score.par_iter().enumerate().with_min_len(1024).map(|(i, s)| s - walk(i)).collect();
            let width = set.width(low + level + 1).min((room - joining(level + 1).count().min(room / 2)) / set.parts);
            let open: Vec<bool> = until.iter().map(|u| u.is_none_or(|u| level < u)).collect();
            let (chosen, tops) = choose(says, &from, &last, book, (width as f32 * set.over) as usize, &part, &open);
            let of = |c: u32| part[chosen[c as usize] as usize / turns] as usize;
            let mut children: Vec<(u64, u32)> = Vec::with_capacity(chosen.len());
            let next: Vec<P::State> = chosen.par_iter().with_min_len(256).map(|&c| p.step(&states[c as usize / turns], c as usize % turns)).collect();
            next.par_iter().enumerate().with_min_len(1024).map(|(i, s)| (P::hash(s) ^ (of(i as u32) as u64).wrapping_mul(KEYS[2]), i as u32)).collect_into_vec(&mut children);
            children.par_sort_unstable();
            // Every different state: where its ways are in `children`, the mean of their scores and the best of them.
            let mut groups: Vec<(u32, u32, f32, u32)> = Vec::with_capacity(children.len());
            let mut i = 0;
            while i < children.len() {
                let mut j = i;
                let (mut sum, mut lead) = (0f32, children[i].1);
                while j < children.len() && children[j].0 == children[i].0 {
                    let c = children[j].1;
                    sum += tops[c as usize];
                    if tops[c as usize] > tops[lead as usize] {
                        lead = c;
                    }
                    j += 1;
                }
                groups.push((i as u32, j as u32, sum / (j - i) as f32, lead));
                i = j;
            }
            if groups.len() > width {
                let mut by: Vec<Vec<(u32, u32, f32, u32)>> = vec![Vec::new(); set.parts];
                groups.into_iter().for_each(|g| by[of(g.3)].push(g));
                by.iter_mut().filter(|groups| groups.len() > width).for_each(|groups| {
                    groups.select_nth_unstable_by(width, |a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)));
                    groups.truncate(width);
                });
                groups = by.concat();
                groups.par_sort_unstable_by_key(|g| g.0);
            }
            let mut e = Edges { first: Vec::with_capacity(groups.len() + 1), from: Vec::with_capacity(children.len()) };
            e.first.push(0);
            for g in &groups {
                e.from.extend(children[g.0 as usize..g.1 as usize].iter().map(|c| {
                    let c = chosen[c.1 as usize] as usize;
                    ((c / turns) as u32, (c % turns) as u8)
                }));
                e.first.push(e.from.len() as u32);
            }
            edges.push(e);
            let lead = |g: &(u32, u32, f32, u32)| chosen[g.3 as usize] as usize;
            last = groups.iter().map(|g| (lead(g) % turns) as u8).collect();
            part = groups.iter().map(|g| of(g.3) as u8).collect();
            names = groups.iter().map(|g| children[g.0 as usize].0).collect();
            states = groups.iter().map(|g| next[g.3 as usize]).collect();
            past = std::mem::replace(&mut score, groups.iter().map(|g| g.2).collect());
            tick(&mut trace.clock[1]);
        }
        let paths = self.paths(&edges, &came, &hits, low, set.limit / set.parts, trace);
        tick(&mut trace.clock[1]);
        Ok(paths)
    }

    /// At most `limit` ways of every length, evenly spread over all there are.
    fn paths(&self, edges: &[Edges], came: &[(usize, Vec<u32>)], hits: &[(usize, usize, Vec<End>)], low: usize, limit: usize, trace: &mut Trace) -> Vec<Path<P::Word>> {
        let longest = P::BLANK.as_ref().len();
        let Some(top) = hits.last().map(|h| h.0) else { return Vec::new() };
        // How many ways lead into every state.
        let mut ways: Vec<Vec<f64>> = Vec::with_capacity(top + 1);
        for (level, (old, new)) in came.iter().enumerate().take(top + 1) {
            let mut w: Vec<f64> = if level == 0 { Vec::new() } else {
                let (e, before) = (&edges[level - 1], &ways[level - 1]);
                (0..*old).into_par_iter().with_min_len(1024).map(|i| e.from[e.first[i] as usize..e.first[i + 1] as usize].iter().map(|f| before[f.0 as usize]).sum()).collect()
            };
            w.resize(old + new.len(), 1.0);
            ways.push(w);
        }
        let mut out = Vec::new();
        for (level, tail, ends) in hits {
            let tail = *tail;
            let mut sums = Vec::with_capacity(ends.len());
            let mut all = 0.0;
            for (i, _) in ends {
                all += ways[*level][*i as usize];
                sums.push(all);
            }
            trace.ways.push((low + level + tail, all, ends.len()));
            let count = (limit as f64).min(all) as usize;
            out.par_extend((0..count).into_par_iter().with_min_len(256).map(|t| {
                // Way number `t`, counted back from its end.
                let mut number = ((t as f64 + 0.5) * all / count as f64).floor().min(all - 1.0);
                let at = sums.partition_point(|&s| s <= number).min(ends.len() - 1);
                let (mut i, end) = (ends[at].0 as usize, ends[at].1);
                number -= if at == 0 { 0.0 } else { sums[at - 1] };
                let mut path = P::BLANK;
                let word = path.as_mut();
                let (mut from, mut lv) = (longest - tail, *level);
                word[from..].copy_from_slice(&end[..tail]);
                while i < came[lv].0 {
                    let (e, before) = (&edges[lv - 1], &ways[lv - 1]);
                    let into = &e.from[e.first[i] as usize..e.first[i + 1] as usize];
                    let mut pick = into[into.len() - 1];
                    for &f in into {
                        if number < before[f.0 as usize] {
                            pick = f;
                            break;
                        }
                        number -= before[f.0 as usize];
                    }
                    from -= 1;
                    word[from] = pick.1;
                    i = pick.0 as usize;
                    lv -= 1;
                }
                word.copy_within(from.., 0);
                Path { cost: (low + level + tail) as u8, start: came[lv].1[i - came[lv].0], length: (longest - from) as u8, word: path }
            }));
        }
        out
    }
}

/// Calls with every turn of a set.
fn each(mut set: u128, mut f: impl FnMut(usize)) {
    while set != 0 {
        f(set.trailing_zeros() as usize);
        set &= set - 1;
    }
}

/// Where a hash should be in a list of them in order: they are spread evenly.
fn place(names: &[u64], h: u64) -> usize {
    ((h as u128 * names.len() as u128) >> 64) as usize
}

/// Where a hash is in a list of them in order.
fn find(names: &[u64], h: u64) -> Option<usize> {
    let mut i = place(names, h);
    while i > 0 && names[i] > h {
        i -= 1;
    }
    while i < names.len() && names[i] < h {
        i += 1;
    }
    (i < names.len() && names[i] == h).then_some(i)
}

/// The best children of a level, about `wanted` of them for every search that is still open, as parent x turns + turn, and their scores:
/// that of the parent in `score` and what it says of the turn.
fn choose(says: &[f32], score: &[f32], last: &[u8], book: &super::puzzle::Book, wanted: usize, part: &[u8], open: &[bool]) -> (Vec<u32>, Vec<f32>) {
    const RANGE: f32 = 128.0;
    const BINS: usize = 1 << 16;
    let (turns, answers, parts) = (book.count(), book.answers, open.len());
    let bins = (BINS / parts).max(1 << 12);
    let step = bins as f32 / RANGE;
    let each = |i: usize, f: &mut dyn FnMut(usize, f32)| {
        if !open[part[i] as usize] {
            return;
        }
        let mut free = book.after[(last[i] as usize).min(turns)];
        while free != 0 {
            let m = free.trailing_zeros() as usize;
            free &= free - 1;
            f(i * turns + m, score[i] + says[i * answers + m] - book.prior[m]);
        }
    };
    let pieces: Vec<std::ops::Range<usize>> = (0..score.len()).step_by(4096).map(|a| a..score.len().min(a + 4096)).collect();
    let best = |r: &std::ops::Range<usize>| {
        let mut top = vec![f32::NEG_INFINITY; parts];
        r.clone().for_each(|i| each(i, &mut |_, s| top[part[i] as usize] = top[part[i] as usize].max(s)));
        top
    };
    let top = pieces.par_iter().map(best).reduce(|| vec![f32::NEG_INFINITY; parts], |a, b| a.iter().zip(&b).map(|(a, b)| a.max(*b)).collect());
    let bin = |i: usize, s: f32| ((top[part[i] as usize] - s) * step).min(bins as f32 - 1.0) as usize;
    let counts = pieces
        .par_iter()
        .fold(
            || vec![0u32; parts * bins],
            |mut h, r| {
                r.clone().for_each(|i| each(i, &mut |_, s| h[part[i] as usize * bins + bin(i, s)] += 1));
                h
            },
        )
        .reduce(|| vec![0u32; parts * bins], |mut a, b| { a.iter_mut().zip(&b).for_each(|(x, y)| *x += y); a });
    let cuts: Vec<usize> = counts
        .chunks_exact(bins)
        .map(|counts| {
            let (mut cut, mut sum) = (0, 0usize);
            while cut < bins && sum < wanted {
                sum += counts[cut] as usize;
                cut += 1;
            }
            cut
        })
        .collect();
    let parts: Vec<(Vec<u32>, Vec<f32>)> = pieces
        .par_iter()
        .map(|r| {
            let (mut c, mut t) = (Vec::new(), Vec::new());
            r.clone().for_each(|i| each(i, &mut |k, s| if bin(i, s) < cuts[part[i] as usize] { c.push(k as u32); t.push(s) }));
            (c, t)
        })
        .collect();
    (parts.iter().flat_map(|p| p.0.iter().copied()).collect(), parts.iter().flat_map(|p| p.1.iter().copied()).collect())
}

#[cfg(test)]
mod tests {
    use super::super::{cpu, net::Net, puzzle::Axes};
    use super::*;

    /// Searches side by side answer for their own starts, and each ends by itself.
    #[test]
    fn every_search_finds_ways_from_its_own_start() {
        let net = Net::read(include_bytes!("nets/axes5.net")).unwrap();
        let (puzzle, engine) = (Axes::new(&net), Engine::Cpu(cpu::Runner::new(&net, 1100, 0).unwrap()));
        let near = Near::new(&puzzle, 3);
        // One is some turns from the goal and the other far more.
        let from = |turns: usize| (0..turns).fold(puzzle.goals()[0], |s, t| puzzle.step(&s, 7 * t * t % puzzle.book().count()));
        let starts = [(from(40), 0), (from(5), 0)];
        let set = Settings { width: 1024, parts: 2, ramp: 1.0, full: 0, over: 1.35, mix: 0.4, side: 0.0, sight: 0.0, begin: 0, least: 0, slack: 1, limit: 2000 };
        let paths = Search { puzzle: &puzzle, near: &near, engine: &engine }.run(&starts, &set, &mut Trace::default()).unwrap();
        let least = [0, 1].map(|i| paths.iter().filter(|p| p.start == i).map(|p| p.cost).min().expect("a way from every start"));
        assert!(least[1] <= 5 && least[0] > least[1]);
        for p in &paths {
            let end = p.turns().iter().fold(starts[p.start as usize].0, |s, &m| puzzle.step(&s, m as usize));
            assert!(puzzle.is_goal(&end) && p.turns().len() == p.cost as usize);
        }
    }
}
