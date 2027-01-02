//! The shortest solution of one 3x3x3, proven: is there one of so many moves, from the least that the sets of `far3.rs` allow on, on all
//! threads. Nearly all the time goes into the last numbers, each of which takes thirteen times as long as the one before. So on the
//! way there tries are made that find a solution of the next number for many a cube and take little: the two-phase solver with first
//! phases of fixed lengths, and what the search for one move less leaves behind.

use crate::c3::{C3, T3};
use crate::far3::{Both, Far3, Hunt, Kept, Node, FAR};
use crate::two3::{Effort, Two3};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// No cube needs more.
const MOST: usize = 20;

/// The best solution so far.
struct Goal {
    length: AtomicUsize,
    best: Mutex<Option<Vec<u8>>>,
}

impl Goal {
    fn length(&self) -> usize { self.length.load(Relaxed) }

    fn reach(&self, moves: Vec<u8>) {
        let mut best = self.best.lock().unwrap();
        if moves.len() < self.length() {
            self.length.store(moves.len(), Relaxed);
            *best = Some(moves);
        }
    }
}

/// One search for the shortest solution.
struct Job<'a> {
    far: &'a Far3,
    both: Both,
    low: [u8; 2],
    /// The moves that a solution may be taken to begin with: a pattern has the same solution many ways round.
    firsts: u32,
    goal: Goal,
    threads: usize,
    over: &'a (dyn Fn() -> bool + Sync),
}

/// The first moves of a search for `total` moves, and what each of them left behind.
struct Left {
    /// Moves after the first ones.
    to: usize,
    roots: Vec<Node>,
    kept: Vec<(u32, Kept)>,
}

/// The shortest solution of a cube that face turns can solve, and whether that is proven: it is unless it was `over` before. None only
/// if that was so before there was any solution.
pub(crate) fn shortest(t3: &T3, far: &Far3, two: Option<&Two3>, cube: &C3, threads: usize, over: &(dyn Fn() -> bool + Sync)) -> Option<(Vec<u8>, bool)> {
    if *cube == C3::identity() { return Some((Vec::new(), true)); }
    let both = far.both(cube);
    let job = Job { far, low: far.lows(&both), both, firsts: far.firsts(cube), goal: Goal { length: AtomicUsize::new(usize::MAX), best: Mutex::new(None) }, threads: threads.max(1), over };
    let goal = &job.goal;
    let (trace, begun) = (std::env::var_os("CUBE3_TRACE").is_some(), Instant::now());
    let say = |what: &str| if trace { eprintln!("  {:8.4} s: {what}, best {}", begun.elapsed().as_secs_f64(), goal.length() as isize); };
    if let Some(two) = two { goal.reach(two.solve(t3, cube, Effort::FAST)); }
    // Tries of the two-phase solver for a solution of `total` moves: the moves of the first phase, and how many of them come before the cube.
    let tries = |some: &[(usize, usize)], total: usize| {
        let Some(two) = two else { return };
        for &(first, before) in some {
            if goal.length() <= total || over() { return; }
            if let Some(found) = two.solve_split(t3, cube, first, before, total) { goal.reach(found); }
        }
    };
    let mut looked = false;
    for total in (job.low[0].max(job.low[1]) as usize).max(1)..=MOST {
        if goal.length() <= total { break; }
        let left = job.pass(total, looked);
        say(&format!("{total} moves"));
        if goal.length() <= total { break; }
        if over() { return job.goal.best.into_inner().unwrap().map(|m| (m, false)); }
        looked = false;
        let Some(left) = left else { continue };
        // Few, and they have a good part of the solutions.
        job.later(&left, 1, total + 1);
        match total {
            16 => tries(&[(9, 1), (10, 1), (11, 1), (10, 2)], 18),
            17 => tries(&[(13, 0)], 18),
            18 => tries(&[(12, 0), (13, 0)], 20),
            _ => {}
        }
        // The rest takes about as long as the search before it. After 16 moves that pays only if the next search can be shorter for it,
        // and not after 18: whoever needs 19 has many solutions of so many, or 19 are known already.
        if total < 16 || total == 17 || total == 16 && goal.length() == 18 {
            job.later(&left, 0, total + 1);
            looked = true;
        }
        if total == 17 { tries(&[(13, 0)], 19); }
        say("tries");
    }
    job.goal.best.into_inner().unwrap().map(|m| (m, true))
}

impl Job<'_> {
    /// Looks for a solution of `total` moves. `looked`: those with a half turn before the last `FAR` moves have been looked for.
    /// Gives what `later` needs to do that for one move more, if no solution of so many is known.
    fn pass(&self, total: usize, looked: bool) -> Option<Left> {
        let to = total.min(total.saturating_sub(4).max(FAR + 4));
        let mut first = Hunt::new(self.far);
        first.add(&self.both, self.low, total, 0);
        let mut roots = first.split(to);
        roots.retain(|x| x.first().is_none_or(|m| self.firsts >> m & 1 == 1));
        let keep = (FAR + 2..=FAR + 4).contains(&to) && self.goal.length() > total + 1;
        let all = Mutex::new(Vec::new());
        self.share(roots.len(), total, |h, part| {
            // A search that is to leave something behind has to ask about those half turns too.
            h.quarters = looked && !keep;
            if let Some(i) = part {
                h.take(&roots[i..=i], to);
                if keep { h.kept = Some(Kept::default()); }
            }
            self.finish(h, total, part.is_none());
            if let (Some(i), Some(mut k)) = (part, h.kept.take()) {
                // Of so many only the few.
                if total > 17 { k[0] = Vec::new(); }
                all.lock().unwrap().push((i as u32, k));
            }
        });
        keep.then(|| Left { to, roots, kept: all.into_inner().unwrap() })
    }

    /// Looks for the solutions of `total` moves with a half turn before the last `FAR` moves, where a search for one move less left
    /// something behind: of the sort that the second largest set refuses (0) or not (1).
    fn later(&self, left: &Left, sort: usize, total: usize) {
        self.share(left.kept.len(), total, |h, part| {
            if let Some((i, kept)) = part.map(|i| &left.kept[i]) { h.later(&left.roots[*i as usize], left.to - FAR, &kept[sort], sort == 1); }
            self.finish(h, total, part.is_none());
        });
    }

    fn end(&self, total: usize) -> bool { self.goal.length() <= total || (self.over)() }

    /// Goes on with what waits; `all`: to the end.
    fn finish(&self, h: &mut Hunt, total: usize, all: bool) {
        while let Some(f) = h.work(all, &|| self.end(total)) { self.goal.reach(f.moves); }
    }

    /// Has the threads do `n` parts, and after them what is left over (`None`), until there is a solution of `total` moves.
    fn share(&self, n: usize, total: usize, one: impl Fn(&mut Hunt, Option<usize>) + Sync) {
        let next = AtomicUsize::new(0);
        let work = |_| {
            let mut h = Hunt::new(self.far);
            while !self.end(total) {
                let i = next.fetch_add(1, Relaxed);
                one(&mut h, (i < n).then_some(i));
                if i >= n { return; }
            }
        };
        if n < 2 { work(0) } else { (0..self.threads).into_par_iter().with_max_len(1).for_each(work) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::far3::tests::{random, Near};

    #[test]
    #[ignore = "makes the sets, ten seconds of all cores and 400 MB"]
    fn nothing_is_shorter() {
        let (t, near) = (T3::new(), Near::new());
        let (far, two) = (Far3::load(&t, 300), Two3::load(&t));
        let cube = |moves: &[usize]| moves.iter().fold(C3::identity(), |c, &m| c.mul(&t.moves[m]));
        let home = |c: &C3, s: &[u8]| s.iter().fold(*c, |c, &m| c.mul(&t.moves[m as usize])) == C3::identity();
        let mut seed = 3;
        for n in 0..=10 {
            for two in [None, Some(&two)] {
                let c = cube(&random(&mut seed, n));
                let (s, proven) = shortest(&t, &far, two, &c, 4, &|| false).unwrap();
                assert!(proven && home(&c, &s));
                assert_eq!(Some(s.len()), near.distance(&c));
            }
        }
        // Random cubes, whose lengths another solver has found too, and a pattern that is the same from every side.
        for (scramble, length) in [
            ("R L U2 F U' D F2 R2 B2 L U2 F' B' U R2 D F2 U R2 U", 20),
            ("R' U2 R' L F' L R F' L2 D R2 L R L' D' L R' B' L2 U' F' D2 R2 L D' B' L' U2 D' L' B2 F R2 F' R F L' B' D B2", 18),
            ("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2", 19),
        ] {
            let c = cube(&crate::cube::parse_moves(scramble).unwrap().into_iter().map(|m| m as usize).collect::<Vec<_>>());
            let (s, proven) = shortest(&t, &far, Some(&two), &c, rayon::current_num_threads(), &|| false).unwrap();
            assert!(proven && home(&c, &s));
            assert_eq!(s.len(), length);
        }
        // Without any time it has what the two-phase solver finds, or nothing.
        let c = cube(&random(&mut seed, 30));
        assert!(shortest(&t, &far, Some(&two), &c, 4, &|| true).is_some_and(|(s, proven)| home(&c, &s) && !proven));
        assert!(shortest(&t, &far, None, &c, 4, &|| true).is_none());
    }
}
