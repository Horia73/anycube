//! Score reduced projections in input order. Teacher mode also solves each
//! projection independently with the same fixed two-phase search budget.
use anycube::c3::{C3, T3};
use anycube::cube::{format_moves, perm_parity, Cube};
use anycube::two3::{Effort, Two3};
use rayon::prelude::*;
use std::io::{self, BufRead, Write};

fn parse(input: &str) -> Result<(Cube, C3), String> {
    let x = Cube::from_facelets(input)?;
    x.validate()?;
    let c = C3::from_cube(&x).ok_or("unpaired edges")?;
    if x.ct != Cube::solved().ct
        || perm_parity(&c.cp) != perm_parity(&c.ep)
        || c.eo.iter().sum::<u8>() % 2 != 0
    {
        return Err("invalid or unaligned projection".into());
    }
    Ok((x, c))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let depth = match std::env::args().nth(1).as_deref() {
        Some("probe") => None,
        Some("quick") => Some(10),
        Some("deep") => Some(12),
        _ => return Err("pass probe, quick or deep".into()),
    };
    let t = T3::new();
    let engine = Two3::load(&t);
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut stream = io::stdin().lock().lines();
    let mut n = 0;
    let clock = std::time::Instant::now();
    loop {
        let inputs = stream.by_ref().take(1024).collect::<io::Result<Vec<_>>>()?;
        if inputs.is_empty() {
            break;
        }
        let scored: Result<Vec<_>, String> = inputs
            .par_iter()
            .map(|line| {
                let (mut x, c) = parse(line)?;
                let p = engine.domino_probes(&t, &c);
                let word = if let Some(depth) = depth {
                    let path = engine.solve(&t, &c, Effort { depth, variants: 6 });
                    x.apply_seq(&path);
                    if !x.is_solved() {
                        return Err("teacher replay failed".into());
                    }
                    format_moves(&path)
                } else {
                    String::new()
                };
                Ok((p, word))
            })
            .collect();
        for (p, word) in scored? {
            for side in p {
                for row in side {
                    out.write_all(&row)?;
                }
            }
            writeln!(out, "{word}")?;
            n += 1;
        }
        out.flush()?;
    }
    eprintln!(
        "{n} projected endpoints in {:.3} s",
        clock.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_unreduced_inputs_and_measure_solved_in_all_frames() {
        let (_, c) = parse(&Cube::solved().to_facelets()).unwrap();
        assert!(parse(&Cube::from_moves(&[18]).to_facelets()).is_err());
        let t = T3::new();
        let engine = Two3::load(&t);
        for row in engine.domino_probes(&t, &c) {
            assert_eq!(row[0][..4], [0; 4]);
            assert_eq!(row[1..], [[255; 6]; 7]);
        }
    }
}
