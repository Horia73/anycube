//! Beam search, for the steps of the larger cubes whose lower bounds are far
//! below the true lengths.
//!
//! Three of those steps do two jobs that share few moves, so the larger of
//! the two bounds says little, and iterative deepening takes minutes where
//! it finishes at all. A beam search keeps a fixed number of states per
//! level, the ones a score likes best, and takes the first solutions it
//! reaches. They are not always the shortest: on the cubes compared, one
//! move longer than the exact search at 20,000 states per level, and
//! shorter again with more.

use crate::stage6::skip54;
use rayon::prelude::*;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const NONE: u8 = 255;

/// A fixed hash of a state. States with the same score are kept in the
/// order of their hashes, so that what the beam keeps of them is a sample;
/// in the order of the states themselves it would be a cluster of similar
/// ones. The sample depends on `salt`.
pub(crate) fn mixed<N: Hash>(n: &N, salt: u32) -> u32 {
    let mut h = Mixer(0x9E37_79B9_7F4A_7C15 ^ salt as u64);
    n.hash(&mut h);
    (h.finish() >> 32) as u32
}

/// A small multiplicative hasher: quality enough for a sample, and several
/// times quicker than the standard one on states of a few words.
struct Mixer(u64);

impl Hasher for Mixer {
    fn finish(&self) -> u64 {
        let x = self.0 ^ (self.0 >> 29);
        x.wrapping_mul(0xBF58_476D_1CE4_E5B9)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }

    fn write_u8(&mut self, x: u8) {
        self.write_u64(x as u64);
    }

    fn write_u16(&mut self, x: u16) {
        self.write_u64(x as u64);
    }

    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }

    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }

    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(23) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// The first results of a search that runs as jobs side by side, in the
/// order of the jobs: what the jobs would give run one after the other and
/// stopped at `cap` results, whichever of them gets there first on the
/// day. (Stopping all of them at the first `cap` results found anywhere
/// gives other results every run.)
///
/// Each job reports its results as it finds them (`add`), in an order of
/// its own that does not change, and stops when told to (`over`). The
/// jobs' results put together in the order of the jobs and cut at `cap`
/// are then the same every time: a job is only told to stop once it and
/// the jobs before it have `cap` results between them, and none of its
/// later ones could be among the first `cap`.
///
/// The jobs are started in their order, so that little is searched past
/// the job that fills the cap. Whoever wants results that differ from each
/// other gives many small jobs in a mixed order (`mixed_order`).
pub struct InOrder {
    cap: usize,
    found: Vec<AtomicUsize>,
    /// The results of all jobs so far.
    total: AtomicUsize,
    /// The first job that, with the ones before it, has `cap` results.
    full: AtomicUsize,
}

impl InOrder {
    /// Runs `jobs` jobs, each given its number and this, and returns the
    /// first `cap` of their results.
    pub fn run<T: Send>(jobs: usize, cap: usize, job: impl Fn(usize, &InOrder) -> Vec<T> + Sync) -> Vec<T> {
        let order = InOrder {
            cap,
            found: (0..jobs).map(|_| AtomicUsize::new(0)).collect(),
            total: AtomicUsize::new(0),
            full: AtomicUsize::new(if cap == 0 { 0 } else { usize::MAX }),
        };
        let next = AtomicUsize::new(0);
        let mut done: Vec<(usize, Vec<T>)> = (0..rayon::current_num_threads())
            .into_par_iter()
            .flat_map_iter(|_| {
                let mut mine = Vec::new();
                loop {
                    let j = next.fetch_add(1, Relaxed);
                    if j >= jobs || order.over(j) {
                        break;
                    }
                    let out = job(j, &order);
                    if !out.is_empty() {
                        mine.push((j, out));
                    }
                }
                mine
            })
            .collect();
        done.sort_by_key(|x| x.0);
        let mut all: Vec<T> = done.into_iter().flat_map(|x| x.1).collect();
        all.truncate(cap);
        all
    }

    /// A result of `job`; true if the job need not go on.
    pub fn add(&self, job: usize) -> bool {
        self.found[job].fetch_add(1, Relaxed);
        // Until all the jobs together have `cap` results, no part of them has.
        if self.total.fetch_add(1, Relaxed) + 1 >= self.cap {
            let mut sum = 0;
            for (i, found) in self.found.iter().enumerate() {
                sum += found.load(Relaxed);
                if sum >= self.cap {
                    self.full.fetch_min(i, Relaxed);
                    break;
                }
            }
        }
        self.over(job)
    }

    /// Whether `job` need not go on.
    #[inline(always)]
    pub fn over(&self, job: usize) -> bool {
        job >= self.full.load(Relaxed)
    }
}

/// Jobs side by side whose results count only up to the job at which
/// they add up to enough, in the order of the jobs: for a search with a
/// budget that is to return the same every run. Every job is started in
/// its order and runs to its end, returning its results and its weight
/// (positions visited, say); `enough` is asked after each job in turn,
/// with the weight and the number of results of the jobs up to it, and the
/// first time it says yes the jobs after that one are stopped (they ask
/// `Until::over`) and what they found is dropped. Returns the results that
/// count, their weight, and how many jobs they are of (all of them, if the
/// jobs were not cut short).
///
/// A budget that every thread counts down and that stops them all when
/// it runs out is simpler, and what the threads have reached by then is
/// different every run.
pub fn in_order_until<T: Send>(
    jobs: usize,
    enough: impl Fn(u64, usize) -> bool + Sync,
    job: impl Fn(usize, &Until) -> (Vec<T>, u64) + Sync,
) -> (Vec<T>, u64, usize) {
    struct Front {
        done: Vec<Option<(u64, usize)>>,
        at: usize,
        weight: u64,
        results: usize,
        cut: bool,
    }
    let until = Until { stop_at: AtomicUsize::new(usize::MAX) };
    let next = AtomicUsize::new(0);
    let front = std::sync::Mutex::new(Front { done: vec![None; jobs], at: 0, weight: 0, results: 0, cut: false });
    let mut parts: Vec<(usize, Vec<T>)> = (0..rayon::current_num_threads())
        .into_par_iter()
        .flat_map_iter(|_| {
            let mut mine = Vec::new();
            loop {
                let j = next.fetch_add(1, Relaxed);
                if j >= jobs || until.over(j) {
                    break;
                }
                let (out, weight) = job(j, &until);
                // The jobs done so far, as far as they are all done in their order.
                let mut front = front.lock().unwrap();
                front.done[j] = Some((weight, out.len()));
                while !front.cut && front.at < jobs {
                    let Some((weight, results)) = front.done[front.at] else { break };
                    front.weight += weight;
                    front.results += results;
                    front.at += 1;
                    if front.at < jobs && enough(front.weight, front.results) {
                        front.cut = true;
                        until.stop_at.fetch_min(front.at, Relaxed);
                    }
                }
                drop(front);
                mine.push((j, out));
            }
            mine
        })
        .collect();
    parts.sort_by_key(|part| part.0);
    let front = front.into_inner().unwrap();
    let upto = if front.cut { front.at } else { jobs };
    (parts.into_iter().filter(|part| part.0 < upto).flat_map(|part| part.1).collect(), front.weight, upto)
}

/// What a job of `in_order_until` asks whether to go on.
pub struct Until {
    stop_at: AtomicUsize,
}

impl Until {
    /// Whether `job` need not go on: enough was found before it.
    #[inline(always)]
    pub fn over(&self, job: usize) -> bool {
        job >= self.stop_at.load(Relaxed)
    }
}

/// The numbers below `n` in a fixed order that has nothing to do with
/// their size: for `InOrder`, whose first results should not all come
/// from the same corner of a search.
pub fn mixed_order(n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (mixed(&(i as u32), 0), i));
    order
}

/// A problem for `beam`: a state and the moves allowed.
pub trait Problem: Sync {
    type Node: Copy + Send + Sync;
    /// Moves of the cube (`face * 3 + power`, plus 18 per extra layer).
    fn moves(&self) -> &[u8];
    /// The state after the `k`-th of `moves`.
    fn next(&self, n: &Self::Node, k: usize) -> Self::Node;
    /// Successors of the same state, in move-list order. Mask-based
    /// problems can apply every move to the same bytes in a single pass.
    #[inline(always)]
    fn children(&self, n: &Self::Node, indices: &[usize], out: &mut Vec<(usize, Self::Node)>) {
        for &k in indices {
            let c = self.next(n, k);
            self.prefetch(&c);
            out.push((k, c));
        }
    }
    /// Never more than the moves still needed.
    fn bound(&self, n: &Self::Node) -> usize;
    /// Asked only where the bound is 0.
    fn done(&self, n: &Self::Node) -> bool;
    /// Asks for the table entries that `bound` and the score of this state
    /// will read (see `fetch`). Where the tables are far larger than the
    /// cache, a state is mostly waiting for memory; asked for a few states
    /// ahead, the entries are there when they are read.
    #[inline(always)]
    fn prefetch(&self, _: &Self::Node) {}
    /// Whether the state is a solution. A problem with a cheap sign of
    /// "certainly not" can give it here and spare the bound, which the
    /// beam asks of every state and almost always in vain.
    #[inline(always)]
    fn solved(&self, n: &Self::Node) -> bool {
        self.bound(n) == 0 && self.done(n)
    }
    /// Levels on which every state kept may have one and the same score
    /// before the beam gives up. Most problems cross such plateaus on their
    /// way (the matching of a long row of centres does for many levels) and
    /// say nothing here. A problem that is known to fill up with states
    /// that look close and are not, and does not leave them, says how soon
    /// to stop: its caller does better with another start.
    #[inline(always)]
    fn patience(&self) -> usize {
        usize::MAX
    }
}

/// Tells the processor that `table[index]` will be read soon.
#[inline(always)]
pub fn fetch(table: &[u8], index: usize) {
    debug_assert!(index < table.len());
    fetch_ptr(table.as_ptr().wrapping_add(index));
}

/// Keep the pointer raw. A table entry may be an atomic that another
/// worker is updating, so its bytes must not be borrowed as a slice.
#[inline(always)]
fn fetch_ptr(address: *const u8) {
    // A hint only: it reads nothing and cannot fault.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) address, options(nostack, preserves_flags, readonly));
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(address.cast(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = address;
}

/// `fetch` for an entry of a table of anything.
#[inline(always)]
pub fn fetch_at<T>(entry: &T) {
    fetch_ptr(std::ptr::from_ref(entry).cast());
}

/// States made and asked for (`Problem::prefetch`) before the first of them is scored.
const AHEAD: usize = 54;

/// Smallest score that admits the requested number of candidates. The
/// sentinel is always excluded. Count scores below 256 directly and
/// group the rest by their high byte. The cube searches normally need
/// only the first pass, even with millions of skipped moves.
pub(crate) fn beam_cut(scores: &[u16], most: usize) -> u16 {
    const LAST: u16 = u16::MAX - 1;
    if most == 0 {
        return 0;
    }
    if scores.len() < most {
        return LAST;
    }
    let counts = scores.par_chunks(1 << 16).map(|chunk| {
        let mut bins = [0usize; 512];
        for &s in chunk {
            let i = if s < 256 { s } else { 256 + (s >> 8) };
            bins[i as usize] += 1;
        }
        bins
    }).reduce(|| [0; 512], |mut a, b| {
        for (x, y) in a.iter_mut().zip(b) {
            *x += y;
        }
        a
    });
    let mut left = most;
    let mut select = |counts: &[usize]| {
        for (i, &count) in counts.iter().enumerate() {
            if left <= count {
                return i as u16;
            }
            left -= count;
        }
        unreachable!("the candidate rank is within the score array")
    };
    let bucket = select(&counts);
    if bucket < 256 {
        return bucket;
    }
    let hi = bucket - 256;
    let low = scores.par_chunks(1 << 16).map(|chunk| {
        let mut bins = [0usize; 256];
        for &s in chunk {
            if s >> 8 == hi {
                bins[(s & 255) as usize] += 1;
            }
        }
        bins
    }).reduce(|| [0; 256], |mut a, b| {
        for (x, y) in a.iter_mut().zip(b) {
            *x += y;
        }
        a
    });
    ((hi << 8) | select(&low)).min(LAST)
}

/// Level by level, only the `width` states with the lowest `score` are
/// continued (states reached twice count once). Returns up to `cap`
/// solutions of the first length at which any is found, or nothing if there
/// is none within `max_len` moves.
///
/// Which of the states with the same score are kept depends on `salt`.
/// Searches that differ only in it find solutions a move or two apart, so
/// a few of them are worth more than one search a few times as wide.
pub fn beam<P: Problem>(
    p: &P,
    root: &P::Node,
    score: impl Fn(&P::Node) -> u32 + Sync,
    width: usize,
    cap: usize,
    max_len: usize,
    salt: u32,
) -> Vec<Vec<u8>>
where
    P::Node: Ord + Hash,
{
    beam_from(p, std::slice::from_ref(root), score, width, cap, max_len, salt, &|_| true)
}

/// `beam` from several states of the same cube at once (the same position
/// seen with different aims), with `accept` deciding on each solution from
/// its moves: a state that is done but not accepted is dropped and the
/// search goes on.
#[allow(clippy::too_many_arguments)]
pub fn beam_from<P: Problem>(
    p: &P,
    roots: &[P::Node],
    score: impl Fn(&P::Node) -> u32 + Sync,
    width: usize,
    cap: usize,
    max_len: usize,
    salt: u32,
    accept: &(dyn Fn(&[u8]) -> bool + Sync),
) -> Vec<Vec<u8>>
where
    P::Node: Ord + Hash,
{
    beam_longer(p, roots, score, width, cap, max_len, salt, accept, 0)
}

/// `beam_from` that goes on for `more` levels after the first one with a
/// solution and returns the solutions of all those lengths (up to `cap` of
/// each), shortest first. For a step whose results are judged together with
/// the step after it: a solution one move longer may leave less to do.
#[allow(clippy::too_many_arguments)]
pub fn beam_longer<P: Problem>(
    p: &P,
    roots: &[P::Node],
    score: impl Fn(&P::Node) -> u32 + Sync,
    width: usize,
    cap: usize,
    max_len: usize,
    salt: u32,
    accept: &(dyn Fn(&[u8]) -> bool + Sync),
    more: usize,
) -> Vec<Vec<u8>>
where
    P::Node: Ord + Hash,
{
    let roots: Vec<(P::Node, usize)> = roots.iter().map(|root| (*root, 0)).collect();
    beam_roots(p, &roots, score, width, cap, max_len, salt, accept, more).into_iter().map(|found| found.1).collect()
}

/// Sorted children: score, tie-breaking hash, position, parent and move.
type BeamChild<N> = (u32, u32, N, u32, u8);

fn solved_paths<N: Eq>(
    goals: &[BeamChild<N>], trail: &[Vec<(u32, u8)>], cap: usize,
    accept: &(dyn Fn(&[u8]) -> bool + Sync),
) -> Vec<(usize, Vec<u8>)> {
    // One way to each solved state first, then a second one, and so on.
    let mut order = Vec::with_capacity(goals.len());
    let mut nth = 0;
    for (j, goal) in goals.iter().enumerate() {
        nth = if j > 0 && goal.2 == goals[j - 1].2 { nth + 1 } else { 0 };
        order.push((nth, j));
    }
    order.sort_unstable();
    order.into_iter().filter_map(|(_, j)| {
        let (_, _, _, parent, m) = goals[j];
        let mut path = vec![m];
        let mut at = parent as usize;
        for step in trail.iter().rev() {
            let (parent, m) = step[at];
            if m == NONE {
                path.reverse();
                return accept(&path).then_some((parent as usize, path));
            }
            path.push(m);
            at = parent as usize;
        }
        unreachable!("every path in the beam starts at a root")
    }).take(cap).collect()
}

/// One beam search for several cubes at once: each root with the number of
/// moves already spent on it beyond the least of them, so that the states of
/// a level are the same number of moves from the start whichever root they
/// come from, and the beam keeps the best of all of them. A root that is
/// `late` moves behind joins at that level. Returns the solutions as
/// `beam_longer` does, each with the number of its root.
///
/// One search this way does the work of one search per root in a fraction
/// of the time, and spends its width on the roots that turn out well.
#[allow(clippy::too_many_arguments)]
pub fn beam_roots<P: Problem>(
    p: &P,
    roots: &[(P::Node, usize)],
    score: impl Fn(&P::Node) -> u32 + Sync,
    width: usize,
    cap: usize,
    max_len: usize,
    salt: u32,
    accept: &(dyn Fn(&[u8]) -> bool + Sync),
    more: usize,
) -> Vec<(usize, Vec<u8>)>
where
    P::Node: Ord + Hash,
{
    let ready: Vec<(usize, Vec<u8>)> =
        (0..roots.len()).filter(|&i| p.solved(&roots[i].0)).map(|i| (i, Vec::new())).collect();
    if !ready.is_empty() && accept(&[]) {
        return ready;
    }
    let last_root = roots.iter().map(|r| r.1).max().unwrap_or(0);
    let mut all: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut left = more;
    // Per level: each state's parent in the level before and the move that
    // led to it; for a root, its number and no move.
    let mut trail: Vec<Vec<(u32, u8)>> = Vec::new();
    let mut level: Vec<(P::Node, u8)> = Vec::new();
    let mut scores = Vec::<u16>::new();
    let moves = p.moves();
    let count = moves.len();
    let mut followers: [Vec<usize>; 256] = std::array::from_fn(|_| Vec::new());
    for &last in moves.iter().chain([&NONE]) {
        followers[last as usize] = (0..count).filter(|&k| last == NONE || !skip54(last, moves[k])).collect();
    }

    let mut kept: Vec<(u32, u8)> = Vec::new();
    // The score every state kept had on the last level, if they all had the
    // same one, and for how many levels running that has been so.
    let (mut flat, mut flat_for) = (u32::MAX, 0);
    for depth in 0..max_len + last_root {
        for (i, root) in roots.iter().enumerate() {
            if root.1 == depth {
                level.push((root.0, NONE));
                kept.push((i as u32, NONE));
            }
        }
        trail.push(std::mem::take(&mut kept));
        if level.is_empty() && depth >= last_root {
            break;
        }
        // The score of every state one move on; 0 marks a solution, the
        // largest value a move that need not be tried.
        if count == 0 {
            level.clear();
            continue;
        }
        let most = width + width / 2;
        // A goal among the leading parents means the beam can often finish
        // this level outright. Check every possible one-move finish, preserving
        // the ordinary ranking, without scoring the millions of other children.
        let last_level = left == 0 && level.iter().take(16).any(|(n, last)| {
            p.bound(n) <= 1 && followers[*last as usize].iter().any(|&k| p.solved(&p.next(n, k)))
        });
        if last_level {
            let mut goals: Vec<BeamChild<P::Node>> = level.par_iter().enumerate()
                .filter(|(_, (n, _))| p.bound(n) <= 1)
                .flat_map_iter(|(i, (n, last))| {
                    followers[*last as usize].iter().filter_map(move |&k| {
                        let child = p.next(n, k);
                        p.solved(&child).then(|| (0, mixed(&child, salt), child, i as u32, moves[k]))
                    })
                }).collect();
            if goals.len() > most {
                goals.select_nth_unstable(most);
                goals.truncate(most);
            }
            goals.par_sort_unstable();
            let found = solved_paths(&goals, &trail, cap, accept);
            if !found.is_empty() {
                all.extend(found);
                return all;
            }
        }
        scores.resize(level.len() * count, u16::MAX);
        scores.par_chunks_mut(256 * count).zip(level.par_chunks(256))
            .for_each(|(out, chunk)| {
                out.fill(u16::MAX);
                let mut kids: Vec<(usize, P::Node)> = Vec::with_capacity(AHEAD);
                for (i, (n, last)) in chunk.iter().enumerate() {
                    for indices in followers[*last as usize].chunks(AHEAD) {
                        kids.clear();
                        p.children(n, indices, &mut kids);
                        for (k, c) in &kids {
                            out[i * count + k] = match p.solved(c) {
                                true => 0,
                                false => (1 + score(c)).min(u16::MAX as u32 - 1) as u16,
                            };
                        }
                    }
                }
            });
        let cut = beam_cut(&scores, most);
        // Only the states up to that score are built: (score, hash, state, parent, move).
        let mut next: Vec<BeamChild<P::Node>> = scores.par_chunks_exact(count)
            .zip(level.par_iter())
            .enumerate()
            .flat_map_iter(|(i, (row, (n, _)))| {
                row.iter().enumerate().filter_map(move |(k, &s)| {
                    if s > cut {
                        return None;
                    }
                    let c = p.next(n, k);
                    Some((s as u32, mixed(&c, salt), c, i as u32, moves[k]))
                })
            })
            .collect();
        // Where many share the last score, a sample of them stays. A state
        // reached twice has the same score and hash both times, so its
        // copies end up side by side.
        if next.len() > most {
            next.select_nth_unstable(most);
            next.truncate(most);
        }
        next.par_sort_unstable();
        // A state that is solved stays once for every way it was reached:
        // where a state is only part of the cube (a goal that is one state,
        // say), the ways end in different cubes, and whoever comes next
        // wants to choose among them.
        next.dedup_by(|x, y| x.0 != 0 && x.2 == y.2);
        let solved = next.iter().take_while(|x| x.0 == 0).count();
        if solved > 0 {
            if !last_level {
                let found = solved_paths(&next[..solved], &trail, cap, accept);
                let any = !found.is_empty();
                all.extend(found);
                if any && left == 0 {
                    return all;
                }
            }
            next.drain(..solved);
        }
        if !all.is_empty() {
            if left == 0 {
                return all;
            }
            left -= 1;
        }
        next.truncate(width);
        if std::env::var_os("CUBE_BEAM_TRACE").is_some() {
            eprintln!(
                "      level {:2}: {} kept, scores {} to {}, cut {}",
                depth + 1,
                next.len(),
                next.first().map_or(0, |x| x.0),
                next.last().map_or(0, |x| x.0),
                cut
            );
        }
        // See `Problem::patience`.
        match (next.first(), next.last()) {
            (Some(a), Some(b)) if a.0 == b.0 && a.0 == flat => flat_for += 1,
            (Some(a), Some(b)) if a.0 == b.0 => (flat, flat_for) = (a.0, 1),
            _ => (flat, flat_for) = (u32::MAX, 0),
        }
        if flat_for >= p.patience() {
            return all;
        }
        kept = next.iter().map(|x| (x.3, x.4)).collect();
        level = next.iter().map(|x| (x.2, x.4)).collect();
    }
    all
}

/// `beam`, run again with other ties if it comes back empty: on rare
/// states every state kept looks close and none can be finished.
pub fn beam_again<P: Problem>(
    p: &P,
    root: &P::Node,
    score: impl Fn(&P::Node) -> u32 + Sync,
    width: usize,
    cap: usize,
    max_len: usize,
    salt: u32,
) -> Vec<Vec<u8>>
where
    P::Node: Ord + Hash,
{
    beam_again_longer(p, root, score, width, cap, max_len, salt, 0)
}

/// `beam_again` with the solutions of `more` further lengths (see `beam_longer`).
#[allow(clippy::too_many_arguments)]
pub fn beam_again_longer<P: Problem>(
    p: &P,
    root: &P::Node,
    score: impl Fn(&P::Node) -> u32 + Sync,
    width: usize,
    cap: usize,
    max_len: usize,
    salt: u32,
    more: usize,
) -> Vec<Vec<u8>>
where
    P::Node: Ord + Hash,
{
    (0..4)
        .map(|again| beam_longer(p, std::slice::from_ref(root), &score, width, cap, max_len, salt + 1000 * again, &|_| true, more))
        .find(|sols| !sols.is_empty())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cutoff_matches_sorted_scores_including_ties_and_skipped_moves() {
        let scores = [65535, 256, 0, 0, 65433, 617, 65433, 255, 65535, 3, 65534, 256];
        let mut ordered = scores;
        ordered.sort_unstable();
        assert_eq!(beam_cut(&scores, 0), 0);
        assert_eq!(beam_cut(&[], 1), u16::MAX - 1);
        for most in 1..=ordered.len() + 1 {
            assert_eq!(beam_cut(&scores, most), ordered.get(most - 1).copied().unwrap_or(u16::MAX).min(u16::MAX - 1));
        }
    }

    #[test]
    fn cutoff_combines_low_bytes_across_chunk_boundaries() {
        let chunk = 1 << 16;
        let mut scores = vec![65535; 2 * chunk + 1];
        scores[0] = 1001;
        scores[chunk - 1] = 999;
        scores[chunk] = 1000;
        scores[2 * chunk] = 999;
        assert_eq!(beam_cut(&scores, 2), 999);
        assert_eq!(beam_cut(&scores, 3), 1000);
        assert_eq!(beam_cut(&scores, 4), 1001);
        assert_eq!(beam_cut(&scores, 5), u16::MAX - 1);
    }

    /// A point on a grid: U steps right, R steps up, and the goal is (3, 3).
    struct Grid;

    impl Problem for Grid {
        type Node = (i32, i32);

        fn moves(&self) -> &[u8] {
            &[0, 3]
        }

        fn next(&self, n: &(i32, i32), k: usize) -> (i32, i32) {
            match k {
                0 => (n.0 + 1, n.1),
                _ => (n.0, n.1 + 1),
            }
        }

        fn bound(&self, n: &(i32, i32)) -> usize {
            ((3 - n.0).abs() + (3 - n.1).abs()) as usize
        }

        fn done(&self, _: &(i32, i32)) -> bool {
            true
        }
    }

    fn score(n: &(i32, i32)) -> u32 {
        ((3 - n.0).abs() + (3 - n.1).abs()) as u32
    }

    /// Jobs that find their results at different speeds give the same
    /// first results every time: those of the jobs in their order.
    #[test]
    fn the_first_results_of_jobs_side_by_side_are_those_of_the_jobs_in_order() {
        for _ in 0..20 {
            let found = InOrder::run(40, 10, |job, order| {
                let mut out = Vec::new();
                // Job 3 has two results, every job from 7 up three; the early ones are the slow ones.
                let mine = if job == 3 { 2 } else if job >= 7 { 3 } else { 0 };
                for i in 0..mine {
                    std::thread::sleep(std::time::Duration::from_micros(if job < 10 { 300 } else { 1 }));
                    if order.over(job) {
                        break;
                    }
                    out.push((job, i));
                    if order.add(job) {
                        break;
                    }
                }
                out
            });
            assert_eq!(found, [(3, 0), (3, 1), (7, 0), (7, 1), (7, 2), (8, 0), (8, 1), (8, 2), (9, 0), (9, 1)]);
        }
    }

    /// A budget kept in the order of the jobs cuts at the same job however
    /// long each of them takes.
    #[test]
    fn a_budget_is_kept_in_the_order_of_the_jobs() {
        for round in 0..20u64 {
            let (found, weight, jobs) = in_order_until(
                50,
                |weight, _| weight >= 100,
                |job, until| {
                    // Slow and fast jobs in turn, differently every round.
                    std::thread::sleep(std::time::Duration::from_micros((job as u64 * 37 + round * 11) % 5 * 100));
                    if until.over(job) {
                        return (Vec::new(), 0);
                    }
                    (vec![job], 9)
                },
            );
            assert_eq!((found, weight, jobs), ((0..12).collect::<Vec<_>>(), 108, 12));
        }
    }

    #[test]
    fn a_late_root_wins_when_it_is_shorter_in_total() {
        // Six moves from the first root; four from the second, which is one move behind.
        let found = beam_roots(&Grid, &[((0, 0), 0), ((1, 1), 1)], score, 100, 10, 20, 0, &|_| true, 0);
        assert!(!found.is_empty());
        for (root, path) in &found {
            assert_eq!((*root, path.len()), (1, 4));
            let end = path.iter().fold((1, 1), |n, &m| Grid.next(&n, (m / 3) as usize));
            assert_eq!(end, (3, 3));
        }
        // Two moves behind, the two are level, and the second root is a
        // state the first one passes through: either may be the one kept.
        let found = beam_roots(&Grid, &[((0, 0), 0), ((1, 1), 2)], score, 100, 100, 20, 0, &|_| true, 0);
        assert!(!found.is_empty() && found.iter().all(|x| matches!((x.0, x.1.len()), (0, 6) | (1, 4))));
        // Further behind still, only the first root is.
        let found = beam_roots(&Grid, &[((0, 0), 0), ((1, 1), 3)], score, 100, 10, 20, 0, &|_| true, 0);
        assert!(!found.is_empty() && found.iter().all(|x| x.0 == 0 && x.1.len() == 6));
    }

    #[test]
    fn every_way_to_a_solved_state_is_kept() {
        // Right then up, or up then right: two ways to the one goal.
        let found = beam_roots(&Grid, &[((2, 2), 0)], score, 100, 100, 20, 0, &|_| true, 0);
        assert_eq!(found.len(), 2);
        assert_ne!(found[0].1, found[1].1);
    }

    #[test]
    fn a_rejected_one_move_finish_leaves_later_roots_in_the_beam() {
        let roots = [((2, 3), 0), ((2, 2), 1)];
        let accept = |moves: &[u8]| moves.len() == 2;
        let found = beam_roots(&Grid, &roots, score, 100, 2, 5, 0, &accept, 0);
        let through_next_level = beam_roots(&Grid, &roots, score, 100, 2, 5, 0, &accept, 1);
        assert_eq!(found, through_next_level);
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|(root, _)| *root == 1));
    }

    #[test]
    fn one_more_length_on_request() {
        // The same point by two routes that differ in length cannot exist on
        // this grid, so the next length holds nothing and the first is all.
        let found = beam_longer(&Grid, &[(0, 0)], score, 100, 100, 20, 0, &|_| true, 1);
        assert!(!found.is_empty() && found.iter().all(|path| path.len() == 6));
    }
}
