//! Collect a fixed-cost outer search for real sibling reductions of 4x4 inputs.
//! Input: one tab-separated line per cube. Append space-separated prefixes
//! as extra fields. Each valid row emits six by eight six-byte feature
//! records followed by a tab-separated replay line.
use anycube::c3::{C3, T3};
use anycube::cube::{format_moves, parse_moves, Cube};
use anycube::two3::{Effort, Two3};
use rayon::prelude::*;
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let depth = args
        .next()
        .ok_or("need first phase depth")?
        .parse::<usize>()?;
    if !(9..=13).contains(&depth) || args.next().is_some() {
        return Err("supply depth 9..13".into());
    }
    let t = T3::new();
    let engine = Two3::load(&t);
    let mut out = io::BufWriter::new(io::stdout().lock());
    let start = Instant::now();
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let mut fields = line.split('\t');
        let root = fields.next().ok_or("empty input")?;
        let cube = Cube::from_facelets(root)?;
        cube.validate()?;
        let paths = fields.map(parse_moves).collect::<Result<Vec<_>, _>>()?;
        let build = Instant::now();

        let data: Result<Vec<_>, String> = paths
            .par_iter()
            .map(|prefix| {
                let mut end = cube;
                end.apply_seq(prefix);
                let aligned = end.with_home_centres().ok_or("unsolved centres")?;
                let c = C3::from_cube(&aligned).ok_or("not paired")?;
                let features = engine.domino_probes(&t, &c);
                let suffix = engine.solve(&t, &c, Effort { depth, variants: 6 });
                end.apply_seq(&suffix);
                if !end.is_solved() || suffix.iter().any(|&m| m >= 18) {
                    return Err("failed physical replay".into());
                }
                Ok((aligned.to_facelets(), features, suffix))
            })
            .collect();
        let data = data?;
        let best = paths
            .iter()
            .zip(&data)
            .map(|(p, (_, _, s))| p.len() + s.len())
            .min()
            .ok_or("no candidate")?;
        for (prefix, (state, features, suffix)) in paths.iter().zip(data) {
            for axis in features {
                for way in axis {
                    out.write_all(&way)?;
                }
            }
            writeln!(
                out,
                "{i}\t{root}\t{state}\t{}\t{}",
                format_moves(prefix),
                format_moves(&suffix)
            )?;
        }
        out.flush()?;
        eprintln!(
            "{} {} {} {:.4} {:.3}",
            i + 1,
            paths.len(),
            best,
            build.elapsed().as_secs_f64(),
            start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
