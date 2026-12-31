//! Evaluate an existing native or generic prefix using a 5x5x5 outer search.
//! Inputs, commands and reproducible baseline fixtures are in bench/transfer67.md.
use anycube::c3::C3;
use anycube::c5::{tables5, Cube5};
use anycube::cube::format_moves;
use anycube::cuben::Geometry;
use anycube::edges5::is_reduced;
use anycube::solver5::{Params5, Solver5};
use anycube::two3::Effort;
use rayon::prelude::*;
use std::io::{self, BufRead, Write};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn apply(g: &Geometry, before: &[u8], word: &str) -> Result<Vec<u8>> {
    let mut at = before.to_vec();
    g.apply_seq(&mut at, &g.parse_moves(word)?);
    Ok(at)
}

fn collapse(g: &Geometry, state: &[u8], n: usize) -> Result<Vec<u8>> {
    let raw = g.sub_facelets(state, &[0, 1, (n - 1) / 2, n - 2, n - 1]);
    let project = |i: usize| match i {
        0 | 1 => i,
        _ if i >= n - 2 => i + 5 - n,
        _ => 2,
    };
    for (i, &color) in state.iter().enumerate() {
        let j = i / (n * n) * 25 + project(i / n % n) * 5 + project(i % n);
        if color != raw[j] {
            return Err("inner layers are not a single 5x5x5 block".into());
        }
    }
    let centres: std::collections::HashSet<_> = (0..6).map(|k| raw[25 * k + 12]).collect();
    if centres.len() != 6 {
        return Err("invalid centre colours".into());
    }
    Ok(tables5().geometry.reframe(&raw, &[]))
}

fn project(cube: Cube5) -> Result<(C3, String)> {
    if !is_reduced(&cube) {
        return Err("incomplete edge reduction".into());
    }
    Ok((
        C3::from_cube(&cube.c4).ok_or("unpaired edges")?,
        cube.c4.to_facelets(),
    ))
}

fn generate(g: &Geometry, n: usize, solver: &Solver5, count: usize) -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let (scramble, prefix) = line
            .split_once('\t')
            .ok_or("expected scramble and fixed prefix")?;
        let start = apply(g, &g.solved(), scramble)?;
        let clock = Instant::now();
        let five = collapse(g, &apply(g, &start, prefix)?, n)?;
        let cube = Cube5::from_facelets(&five)?;
        let params = Params5 {
            e_keep: count,
            ..Params5::normal()
        };
        let mut seen = std::collections::HashSet::new();
        let mut rows = Vec::new();
        for path in solver.reduction_prefixes(&five, &params)? {
            let mut end = cube;
            end.apply_seq(&path);
            let (c, input) = project(end)?;
            if seen.insert(c) {
                let d = solver
                    .two
                    .domino_distance(&solver.edges.t3, &c, 20)
                    .ok_or("missing distance")?;
                let word = format!("{} {}", prefix, format_moves(&path));
                rows.push((input, d, word));
            }
        }
        let elapsed = clock.elapsed().as_micros();
        writeln!(out, "{}\t{}\t{}\t{}", i + 1, rows.len(), elapsed, scramble)?;
        for (input, d, word) in &rows {
            writeln!(out, "{input}\t{d}\t{}", word.trim())?;
        }
        out.flush()?;
        eprintln!("{} {} {elapsed}", i + 1, rows.len());
    }
    Ok(())
}

fn finish(g: &Geometry, n: usize, solver: &Solver5, depth: usize, bounded: bool) -> Result<()> {
    let mut lines = io::stdin().lock().lines();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut number = 0usize;
    while let Some(header) = lines.next() {
        let header = header?;
        let cols: Vec<_> = header.split('\t').collect();
        number += 1;
        if cols.len() != 4 || cols[0].parse::<usize>()? != number {
            return Err("unmatched case".into());
        }
        let count = cols[1].parse::<usize>()?;
        let start = apply(g, &g.solved(), cols[2])?;
        if !g.is_solved(&apply(g, &start, cols[3])?) {
            return Err("invalid native solution".into());
        }
        let bound = g.parse_moves(cols[3])?.len();
        let mut jobs = Vec::new();
        for _ in 0..count {
            let line = lines.next().ok_or("incomplete job list")??;
            let (expected, path) = line.split_once('\t').ok_or("bad job")?;
            let at = apply(g, &start, path)?;
            let (c, input) = project(Cube5::from_facelets(&collapse(g, &at, n)?)?)?;
            if expected != input {
                return Err("incorrect projection".into());
            }
            jobs.push((path.to_owned(), g.parse_moves(path)?.len(), c));
        }
        let clock = Instant::now();
        let words: Vec<Option<String>> = jobs
            .par_iter()
            .map(|(path, len, c)| {
                let effort = Effort { depth, variants: 6 };
                let tail = if bounded {
                    let limit = bound.checked_sub(len + 1)?;
                    solver
                        .two
                        .solve_within(&solver.edges.t3, c, effort, limit)?
                } else {
                    solver.two.solve(&solver.edges.t3, c, effort)
                };
                Some(format!("{} {}", path, format_moves(&tail)))
            })
            .collect();
        let elapsed = clock.elapsed().as_micros();
        writeln!(out, "{number}\t{count}\t{elapsed}")?;
        for answer in words {
            if let Some(word) = answer {
                if !g.is_solved(&apply(g, &start, &word)?)
                    || (bounded && g.parse_moves(&word)?.len() >= bound)
                {
                    return Err("bad continuation on the original cube".into());
                }
                writeln!(out, "{}", word.trim())?;
            } else {
                writeln!(out, "-")?;
            }
        }
        out.flush()?;
        eprintln!("{number} {count} {elapsed}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let command = args.next().ok_or("expected generate, quick or finish")?;
    let n: usize = args.next().ok_or("missing size")?.parse()?;
    let k: usize = args.next().ok_or("missing budget")?.parse()?;
    if !(6..=100).contains(&n) || args.next().is_some() {
        return Err("invalid size or arguments".into());
    }
    let g = Geometry::new(n);
    match command.as_str() {
        "generate" if (1..=100_000).contains(&k) => generate(&g, n, &Solver5::load(), k),
        "quick" | "finish" if (1..=16).contains(&k) => {
            finish(&g, n, &Solver5::load(), k, command == "finish")
        }
        _ => Err("invalid command or budget".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_commutes_with_all_outer_moves() {
        let five = &tables5().geometry;
        for n in 6..=9 {
            let g = Geometry::new(n);
            let scramble = "B Rw2 Fw Dw' U Lw2 R'";
            let large = apply(&g, &g.solved(), scramble).unwrap();
            let small = apply(five, &five.solved(), scramble).unwrap();
            for m in 0..36 {
                let mut a = large.clone();
                let mut b = small.clone();
                g.apply(&mut a, m);
                five.apply(&mut b, m);
                assert_eq!(collapse(&g, &a, n).unwrap(), b);
            }
        }
    }

    #[test]
    fn a_hidden_sticker_blocks_projection() {
        for n in 6..=9 {
            let g = Geometry::new(n);
            let mut corrupted = g.solved();
            corrupted.swap(n - 3, n * n + n - 3);
            assert!(collapse(&g, &corrupted, n).is_err());
            assert!(collapse(&g, &apply(&g, &g.solved(), "3Uw").unwrap(), n).is_err());
        }
    }

    #[test]
    fn even_centres_are_renamed_before_solving() {
        let g = Geometry::new(6);
        let mut f = g.solved();
        for c in &mut f {
            *c = (*c + 2) % 6;
        }
        assert_eq!(collapse(&g, &f, 6).unwrap(), tables5().geometry.solved());
        f[2 * 6 + 2] = 4;
        assert!(collapse(&g, &f, 6).is_err());
    }
}
