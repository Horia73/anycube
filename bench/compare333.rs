//! Paired normal-mode control. Build and run as described in RESULTS.md.
use anycube::c3::{C3, T3};
use anycube::cube::{format_moves, parse_moves, Cube};
use anycube::cuben::Geometry;
use anycube::two3::{Effort, Two3};
use std::time::Instant;

fn main() -> Result<(), String> {
    let file = std::env::args().nth(1).ok_or("expected a scramble file")?;
    let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    let g = Geometry::new(3);
    let t = T3::new();
    let two = Two3::load(&t);
    two.warm();
    let run = |cube: &C3, adaptive: bool| {
        let start = Instant::now();
        let (word, probes) = if adaptive {
            two.balanced(&t, cube)
        } else {
            two.solve_counted(&t, cube, Effort::NORMAL)
        };
        (word, probes, start.elapsed().as_micros())
    };
    let warmup = Cube::from_moves(&parse_moves(
        "R F2 U' L B2 F R2 D' B2 R F L' D2 R2 U2 L B F D2 R'",
    )?);
    for mode in [false, true] {
        run(&C3::from_cube(&warmup).unwrap(), mode);
    }

    println!("case\tfixed\tbalanced\tfixed_us\tbalanced_us\tfixed_probes\tbalanced_probes\tfixed_word\tbalanced_word");
    for (i, scr) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let cube = C3::from_cube(&Cube::from_moves(&parse_moves(scr)?)).ok_or("invalid cube")?;
        let mut start = g.solved();
        g.apply_seq(&mut start, &g.parse_moves(scr)?);
        let fixed_first = i % 2 == 0;
        let first = run(&cube, !fixed_first);
        let second = run(&cube, fixed_first);
        let (a, b) = if fixed_first {
            (first, second)
        } else {
            (second, first)
        };
        let check = |moves: &[u8]| -> Result<String, String> {
            let mut end = start.clone();
            let word = format_moves(moves);
            g.apply_seq(&mut end, &g.parse_moves(&word)?);
            if !g.is_solved(&end) {
                return Err(format!("invalid solution for case {i}"));
            }
            Ok(word)
        };
        println!(
            "{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            a.0.len(),
            b.0.len(),
            a.2,
            b.2,
            a.1,
            b.1,
            check(&a.0)?,
            check(&b.0)?
        );
    }
    Ok(())
}
