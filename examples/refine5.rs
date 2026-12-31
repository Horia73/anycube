//! Search alternative endings for a set of already solved 5x5x5 words.
//! One TSV row per case, scramble first and at least one verified word.
use anycube::big2::Big2;
use anycube::c3::C3;
use anycube::c5::{tables5, Cube5};
use anycube::cube::{format_moves, parse_moves, skip_move};
use anycube::edges5::{is_reduced, Limits, Start, E_MOVES};
use anycube::lift::late::Book;
use anycube::opt3::{Opt3, Outcome};
use anycube::solver5::Solver5;
use anycube::stage5::Stage5;
use anycube::two3::Effort;
use rayon::prelude::*;
use std::collections::HashSet;
use std::io::{self, BufRead, Write};
use std::sync::atomic::AtomicI64;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Word = Vec<u8>;
type Reduction = (Word, C3);

fn split(word: &[u8]) -> usize {
    word.iter().rposition(|&m| m >= 18).map_or(0, |k| k + 1)
}

// The four moves about one axis commute. Put wide turns first so that
// commuting face turns can move into the outer-only finish.
fn clean(word: &[u8]) -> Word {
    let mut groups: Vec<(u8, [u8; 4])> = Vec::new();
    for &m in word {
        let axis = m / 3 % 3;
        let slot = (m / 9) as usize;
        if groups.last().is_none_or(|x| x.0 != axis) {
            groups.push((axis, [0; 4]));
        }
        let g = &mut groups.last_mut().unwrap().1;
        g[slot] = (g[slot] + m % 3 + 1) % 4;
        if *g == [0; 4] {
            groups.pop();
        }
    }
    let mut out = Vec::new();
    for (axis, group) in groups {
        for k in [2, 3, 0, 1] {
            if group[k] != 0 {
                out.push(9 * k as u8 + 3 * axis + group[k] - 1);
            }
        }
    }
    out
}

fn replay(input: &[u8], word: &[u8]) -> Result<()> {
    let g = &tables5().geometry;
    let mut at = input.to_vec();
    g.apply_seq(
        &mut at,
        &word.iter().map(|&m| m as usize).collect::<Vec<_>>(),
    );
    if !g.is_solved(&at) {
        return Err("failed 150-sticker check".into());
    }
    Ok(())
}

fn reduced(root: Cube5, path: Word) -> Result<Reduction> {
    let mut c = root;
    c.apply_seq(&path);
    if !is_reduced(&c) {
        return Err("invalid reduction".into());
    }
    Ok((path, C3::from_cube(&c.c4).ok_or("unpaired edges")?))
}

// A legal E entry has the two wing halves split consistently with the
// middle edges, with all four middle-slice triples already paired.
fn eligible(c: &Cube5) -> bool {
    if !Stage5::is_staged(c) {
        return false;
    }
    let mut flips = [0u8; 12];
    for (i, &e) in c.mid.ep.iter().enumerate() {
        flips[e as usize] = c.mid.eo[i];
    }
    for s in 0..12 {
        let a = c.c4.ep[s];
        let b = c.c4.ep[s + 12];
        if flips[(a % 12) as usize] != a / 12 || flips[(b % 12) as usize] == b / 12 {
            return false;
        }
        if s >= 8 && (a % 12 != c.mid.ep[s] || b % 12 != c.mid.ep[s]) {
            return false;
        }
    }
    true
}

struct Entry {
    path: Word,
    frame: usize,
    start: Start,
}

fn reopen_edges(
    solver: &Solver5,
    f: &[u8],
    root: Cube5,
    seeds: &[Word],
    cutoff: usize,
    free: usize,
) -> Result<(usize, Vec<Reduction>)> {
    let g = &tables5().geometry;
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    let mut maps = Vec::new();
    for (frame, turns) in g.holds().into_iter().enumerate() {
        let map: Word = g.frame_moves(&turns).into_iter().map(|m| m as u8).collect();
        let mut inv = [0u8; 36];
        for (i, &m) in map.iter().enumerate() {
            inv[m as usize] = i as u8;
        }
        let start = Cube5::from_facelets(&g.reframe(f, &turns))?;
        for seed in seeds {
            let at = split(seed);
            let mut c = start;
            for k in 0..at {
                if (7..=18).contains(&(at - k)) && k + 6 <= cutoff && Stage5::is_staged(&c) {
                    let before = if k == 0 {
                        255
                    } else {
                        inv[seed[k - 1] as usize]
                    };
                    // Allow cancellations at either join. Normalization preserves
                    // the physical state, so the E entry cost may decrease.
                    let mut add = |cube: Cube5, extra: &[u8]| {
                        if !eligible(&cube) {
                            return;
                        }
                        let mut path = seed[..k].to_vec();
                        path.extend(extra.iter().map(|&m| map[m as usize]));
                        let path = clean(&path);
                        if !seen.insert((frame, path.clone())) {
                            return;
                        }
                        let cost = path.len();
                        entries.push(Entry {
                            path,
                            frame,
                            start: Start {
                                cube,
                                cost,
                                last: 255,
                            },
                        });
                    };
                    add(c, &[]);
                    if free > 0 {
                        for a in 0..36 {
                            if before != 255 && skip_move(before, a) {
                                continue;
                            }
                            let mut c1 = c;
                            c1.apply(a);
                            if !E_MOVES[..14].contains(&a) {
                                add(c1, &[a]);
                            }
                            if free < 2 {
                                continue;
                            }
                            for b in 0..36 {
                                if skip_move(a, b) || E_MOVES[..14].contains(&b) {
                                    continue;
                                }
                                let mut c2 = c1;
                                c2.apply(b);
                                add(c2, &[a, b]);
                            }
                        }
                    }
                }
                c.apply(inv[seed[k] as usize]);
            }
        }
        maps.push(map);
    }
    let starts: Vec<_> = entries.iter().map(|e| e.start).collect();
    let limits = Limits {
        keep: 256,
        cap: 512,
        per_node: 16,
        deadline: None,
        floor: 0,
    };
    let mut paths = Vec::new();
    for found in solver.edges.phase_e_within(&starts, &limits, cutoff) {
        let entry = &entries[found.start];
        let mut path = entry.path.clone();
        path.extend(found.moves.iter().map(|&m| maps[entry.frame][m as usize]));
        let mut path = clean(&path);
        path.truncate(split(&path));
        paths.push(reduced(root, path)?);
    }
    Ok((entries.len(), paths))
}

fn dedup(mut rows: Vec<Reduction>) -> Vec<Reduction> {
    rows.sort_by_key(|r| r.0.len());
    let mut seen = HashSet::new();
    rows.retain(|(_, c)| seen.insert(*c));
    rows
}

fn improve(solver: &Solver5, ends: &[Reduction], best: &mut Word, depth: usize) {
    let bound = best.len();
    let hit = ends
        .par_iter()
        .enumerate()
        .filter_map(|(i, (prefix, c))| {
            let room = bound.checked_sub(prefix.len() + 1)?;
            let tail = solver.two.solve_within(
                &solver.edges.t3,
                c,
                Effort { depth, variants: 6 },
                room,
            )?;
            let word = clean(&[prefix.as_slice(), &tail].concat());
            Some((i, word))
        })
        .min_by_key(|(i, w)| (w.len(), *i));
    if let Some((_, word)) = hit {
        *best = word;
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let span: usize = args.next().ok_or("expected span 1..10")?.parse()?;
    let free: usize = args.next().ok_or("expected free turns 0..2")?.parse()?;
    let budget: i64 = args.next().ok_or("expected node allowance")?.parse()?;
    if !(1..=10).contains(&span)
        || free > 2
        || !(0..=1_000_000_000).contains(&budget)
        || args.next().is_some()
    {
        return Err("invalid search settings".into());
    }
    let start = Instant::now();
    let solver = Solver5::load();
    let book = Book::new(true);
    let table = Big2::load(&solver.edges.t3);
    let opt = Opt3::new(&solver.edges.t3, &table);
    let g = &tables5().geometry;
    let mut out = io::BufWriter::new(io::stdout().lock());
    eprintln!("ready in {:.3}s", start.elapsed().as_secs_f64());
    writeln!(out,"case\traw\tclean\tseed_count\ttail_count\texact_hits\truled_out\taborted\tafter_exact\tlate_count\tafter_late\tentries\tedge_count\tafter_edges\tmoves\texact_us\tlate_us\tedges_us\tdeep_us\tword")?;
    for (case, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let mut cols = line.split('\t');
        let mut f = g.solved();
        g.apply_seq(&mut f, &g.parse_moves(cols.next().ok_or("empty case")?)?);
        let root = Cube5::from_facelets(&f)?;
        let mut seeds = Vec::new();
        let mut raw = usize::MAX;
        for col in cols {
            let word = parse_moves(col)?;
            replay(&f, &word)?;
            raw = raw.min(word.len());
            let w = clean(&word);
            replay(&f, &w)?;
            if !seeds.contains(&w) {
                seeds.push(w);
            }
        }
        let mut best = seeds
            .iter()
            .min_by_key(|s| s.len())
            .ok_or("missing initial answer")?
            .clone();
        let cleaned = best.len();
        let first = Instant::now();
        let roots = seeds
            .iter()
            .map(|s| reduced(root, s[..split(s)].to_vec()))
            .collect::<Result<Vec<_>>>()?;
        let roots = dedup(roots);
        let bound = best.len();
        let exact: Vec<_> = roots
            .par_iter()
            .map(|(p, c)| {
                let limit = bound.saturating_sub(p.len() + 1);
                opt.solve(&opt.prepare(c), 0, limit, &AtomicI64::new(budget))
            })
            .collect();
        let (mut hits, mut none, mut aborted) = (0, 0, 0);
        for ((p, _), outcome) in roots.iter().zip(exact) {
            match outcome {
                Outcome::Solved(tail) => {
                    hits += 1;
                    let word = clean(&[p.as_slice(), &tail].concat());
                    if word.len() < best.len() {
                        best = word;
                    }
                }
                Outcome::Aborted => aborted += 1,
                Outcome::None => none += 1,
            }
        }
        replay(&f, &best)?;
        let exact_us = first.elapsed().as_micros();
        let after_exact = best.len();
        let now = Instant::now();
        let mut paths = Vec::new();
        for seed in &seeds {
            for (p, _) in book.alternative_reductions5(seed, span, 1)? {
                let mut p = clean(&p);
                p.truncate(split(&p));
                if p.len() + 12 < best.len() {
                    paths.push(reduced(root, p)?);
                }
            }
        }
        let mut paths = dedup(paths);
        paths.retain(|(p, c)| !roots.iter().any(|(q, d)| c == d && q.len() <= p.len()));
        let late_count = paths.len();
        improve(&solver, &paths[..late_count.min(192)], &mut best, 11);
        replay(&f, &best)?;
        let after_late = best.len();
        let late_us = now.elapsed().as_micros();
        let now = Instant::now();
        let min = roots[0].0.len();
        let cutoff = best.len().saturating_sub(15).min(min + 1);
        let (entries, edges) = reopen_edges(&solver, &f, root, &seeds, cutoff, free)?;
        let edges = dedup(edges);
        let edge_count = edges.len();
        improve(&solver, &edges, &mut best, 11);
        replay(&f, &best)?;
        let after_edges = best.len();
        let edges_us = now.elapsed().as_micros();
        let now = Instant::now();
        paths.extend(edges);
        paths.extend(roots.iter().cloned());
        let paths = dedup(paths);
        for (depth, cap) in [(12, 48), (13, 6)] {
            improve(&solver, &paths[..paths.len().min(cap)], &mut best, depth);
        }
        replay(&f, &best)?;
        let deep_us = now.elapsed().as_micros();
        let n = case + 1;
        let moves = best.len();
        let count = seeds.len();
        let tail_count = roots.len();
        writeln!(out,"{n}\t{raw}\t{cleaned}\t{count}\t{tail_count}\t{hits}\t{none}\t{aborted}\t{after_exact}\t{late_count}\t{after_late}\t{entries}\t{edge_count}\t{after_edges}\t{moves}\t{exact_us}\t{late_us}\t{edges_us}\t{deep_us}\t{}",format_moves(&best))?;
        out.flush()?;
        eprintln!("{n} {raw} {after_exact} {late_count} {after_late} {entries} {edge_count} {after_edges} {moves} {:.3}s",first.elapsed().as_secs_f64());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_cleanup_preserves_every_turn_pair_and_nested_cancellations() {
        for a in 0..36 {
            for b in 0..36 {
                let input = [a, b, 23, 21];
                let out = clean(&input);
                assert_eq!(clean(&out), out);
                let mut expected = Cube5::solved();
                let mut actual = expected;
                expected.apply_seq(&input);
                actual.apply_seq(&out);
                assert_eq!(expected, actual);
            }
        }
        let mixed = parse_moves("Uw U D U' Rw Rw' Uw'").unwrap();
        assert_eq!(format_moves(&clean(&mixed)), "D");
        assert_eq!(format_moves(&clean(&parse_moves("F Fw").unwrap())), "Fw F");
    }

    #[test]
    fn e_eligibility_checks_oriented_middle_edges() {
        let mut c = Cube5::solved();
        for m in E_MOVES[..14].iter().cycle().take(78) {
            c.apply(*m);
            assert!(eligible(&c));
        }
        c.mid.eo[9] ^= 1;
        assert!(!eligible(&c));
    }

    #[test]
    fn tails_are_compared_at_identical_outer_positions() {
        let root = Cube5::solved();
        let best = reduced(root, vec![]).unwrap();
        let same = reduced(root, vec![18, 20]).unwrap();
        let other = reduced(root, vec![1]).unwrap();
        let out = dedup(vec![same, best.clone(), other.clone()]);
        assert_eq!(out, vec![best, other]);
        assert!(reduced(root, vec![18]).is_err());
    }

    #[test]
    #[ignore = "builds the late-turn word index"]
    fn late_reductions_match_the_scrambled_input() {
        let book = Book::new(true);
        assert!(book.alternative_reductions5(&[36], 8, 1).is_err());
        assert!(book.alternative_reductions5(&[18], 11, 1).is_err());
        let seed = parse_moves("Rw F2 Uw2 D B'").unwrap();
        let mut root = Cube5::solved();
        root.apply_seq(&anycube::cube::inv_seq(&seed));
        let paths = book.alternative_reductions5(&seed, 4, 1).unwrap();
        assert!(!paths.is_empty());
        for (path, cube) in paths {
            assert_eq!(reduced(root, path).unwrap().1, cube);
        }
    }

    #[test]
    #[ignore = "requires the 5x5 and 3x3 caches"]
    fn bounded_e_search_checks_the_entire_prefix_cost() {
        let solver = Solver5::load();
        let mut cube = Cube5::solved();
        cube.apply(22);
        let starts = [Start {
            cube,
            cost: 12,
            last: 255,
        }];
        let limits = Limits {
            keep: 1,
            cap: 5,
            per_node: 3,
            deadline: None,
            floor: 0,
        };
        assert!(solver.edges.phase_e_within(&starts, &limits, 12).is_empty());
        let alternatives = solver.edges.phase_e_within(&starts, &limits, 13);
        assert!(alternatives.iter().any(|a| a.moves == [22]));
    }
}
