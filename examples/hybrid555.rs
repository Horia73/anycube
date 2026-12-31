//! Offer reduced 5x5x5 positions to an outer-turn model, then evaluate
//! its selections on the full sticker cube. See bench/hybrid555.md.
use anycube::c3::C3;
use anycube::c5::{tables5, Cube5};
use anycube::cube::format_moves;
use anycube::edges5::is_reduced;
use anycube::solver5::{Params5, Solver5};
use anycube::two3::Effort;
use rayon::prelude::*;
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn reduced(start: Cube5, moves: &[u8]) -> Result<(C3, String), String> {
    let mut at = start;
    at.apply_seq(moves);
    if !is_reduced(&at) {
        return Err("unreduced position".into());
    }
    let cube = C3::from_cube(&at.c4).ok_or("unpaired edges")?;
    Ok((cube, at.c4.to_facelets()))
}

fn stickers(scramble: &str) -> Result<Vec<u8>, String> {
    let g = &tables5().geometry;
    let mut f = g.solved();
    g.apply_seq(&mut f, &g.parse_moves(scramble)?);
    Ok(f)
}

fn generate(solver: &Solver5, params: Params5) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let f = stickers(&line)?;
        let c = Cube5::from_facelets(&f)?;
        let clock = Instant::now();
        let paths = solver.reduction_prefixes(&f, &params)?;
        let mut seen = std::collections::HashSet::new();
        let mut rows = Vec::new();
        for path in paths {
            let (cube, input) = reduced(c, &path)?;
            if seen.insert(cube) {
                let d = solver
                    .two
                    .domino_distance(&solver.edges.t3, &cube, 20)
                    .ok_or("missing distance")?;
                rows.push((input, d, format_moves(&path)));
            }
        }
        let elapsed = clock.elapsed().as_micros();
        writeln!(out, "{}\t{}\t{}\t{}", i + 1, rows.len(), elapsed, line)?;
        for (input, d, word) in &rows {
            writeln!(out, "{input}\t{d}\t{word}")?;
        }
        out.flush()?;
        eprintln!("{} {} {elapsed}", i + 1, rows.len());
    }
    Ok(())
}

fn check(state: &[u8], word: &str) -> Result<usize, String> {
    let g = &tables5().geometry;
    let mut copy = state.to_vec();
    let moves = g.parse_moves(word)?;
    g.apply_seq(&mut copy, &moves);
    if !g.is_solved(&copy) {
        return Err("solution failed sticker replay".into());
    }
    Ok(moves.len())
}

fn row(lines: &mut impl Iterator<Item = io::Result<String>>) -> Result<String, io::Error> {
    lines
        .next()
        .unwrap_or_else(|| Err(io::Error::new(io::ErrorKind::UnexpectedEof, "missing row")))
}

fn finish(solver: &Solver5, depth: usize, bounded: bool) -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = io::stdin().lock().lines();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut n = 0usize;
    while let Some(header) = lines.next() {
        let header = header?;
        let fields: Vec<_> = header.split('\t').collect();
        n += 1;
        if fields.len() != 4 || fields[0].parse::<usize>()? != n {
            return Err("invalid input header".into());
        }
        let count = fields[1].parse::<usize>()?;
        let state = stickers(fields[2])?;
        let root = Cube5::from_facelets(&state)?;
        let bound = check(&state, fields[3])?;
        let mut jobs = Vec::new();
        for _ in 0..count {
            let line = row(&mut lines)?;
            let (facelets, word) = line.split_once('\t').ok_or("bad selection")?;
            let path = anycube::cube::parse_moves(word)?;
            let (c, seen) = reduced(root, &path)?;
            if seen != facelets {
                return Err("selection does not match input".into());
            }
            jobs.push((path, c));
        }
        let clock = Instant::now();
        let answers: Vec<Option<String>> = jobs
            .par_iter()
            .map(|(path, c)| {
                let effort = Effort { depth, variants: 6 };
                let end = if bounded {
                    let max = bound.checked_sub(path.len() + 1)?;
                    solver.two.solve_within(&solver.edges.t3, c, effort, max)?
                } else {
                    solver.two.solve(&solver.edges.t3, c, effort)
                };
                Some(format_moves(&[path.as_slice(), &end].concat()))
            })
            .collect();
        let elapsed = clock.elapsed().as_micros();
        writeln!(out, "{n}\t{count}\t{elapsed}")?;
        for answer in answers {
            if let Some(word) = answer {
                let len = check(&state, &word)?;
                if bounded && len >= bound {
                    return Err("incorrect bound".into());
                }
                writeln!(out, "{word}")?;
            } else {
                writeln!(out, "-")?;
            }
        }
        out.flush()?;
        eprintln!("{n} {count} {elapsed}");
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let command = args
        .next()
        .ok_or("expected generate|wide <phase E count>, quick <depth> or finish <depth>")?;
    let n: usize = args.next().ok_or("missing limit")?.parse()?;
    if args.next().is_some() {
        return Err("unexpected extra argument".into());
    }
    match command.as_str() {
        "generate" | "wide" if (1..=100_000).contains(&n) => {
            let mut params = if command == "wide" {
                Params5::full()
            } else {
                Params5::normal()
            };
            params.e_keep = n;
            generate(&Solver5::load(), params)
        }
        "quick" if (1..=16).contains(&n) => finish(&Solver5::load(), n, false),
        "finish" if (1..=16).contains(&n) => finish(&Solver5::load(), n, true),
        _ => Err("invalid command or budget".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_requires_a_true_reduction() {
        let cube = Cube5::solved();
        let (outer, facelets) = reduced(cube, &[18, 20]).unwrap();
        assert_eq!(outer, C3::identity());
        assert_eq!(facelets, cube.c4.to_facelets());
        assert!(reduced(cube, &[18]).is_err());
        let mut hidden = cube;
        hidden.t.swap(0, 4);
        assert_eq!(hidden.c4, cube.c4);
        assert!(reduced(hidden, &[]).is_err());
    }

    #[test]
    fn replay_checks_the_original_sticker_cube() {
        let state = stickers("Uw R2 F").unwrap();
        assert_eq!(state.len(), 150);
        assert!(check(&state, "F' R2 U'").is_err());
        assert_eq!(check(&state, "F' R2 Uw'").unwrap(), 3);
        let cube = Cube5::from_facelets(&state).unwrap();
        let prefix = anycube::cube::parse_moves("F' R2 Uw' L").unwrap();
        let (end, _) = reduced(cube, &prefix).unwrap();
        assert_ne!(end, C3::identity());
    }

    #[test]
    #[ignore = "requires 5x5 solver tables"]
    fn ordered_reductions_replay_in_the_input_frame() {
        let solver = Solver5::load();
        let state = stickers("Uw R2 F Lw Fw D2 L D' Lw B2 Rw Uw' L' B D2 Fw2 Lw F' B U'").unwrap();
        let cube = Cube5::from_facelets(&state).unwrap();
        let paths = solver.reduction_prefixes(&state, &Params5::fast()).unwrap();
        assert!(!paths.is_empty());
        assert!(paths.windows(2).all(|p| p[0].len() <= p[1].len()));
        for path in paths {
            reduced(cube, &path).unwrap();
        }
    }
}
