//! Finish verified G2 alternatives under one fixed outer-turn budget.
//! Each input line contains the 96 original stickers, the frozen prefix,
//! and a proposed G2 continuation. The output is one outer suffix per row.
use anycube::c3::C3;
use anycube::cube::{format_moves, parse_moves, Cube};
use anycube::solver::Solver;
use anycube::two3::Effort;
use std::io::{self, BufRead, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let solver = Solver::new();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split('\t');
        let mut cube = Cube::from_facelets(fields.next().ok_or("missing cube")?)?;
        let prefix = parse_moves(fields.next().ok_or("missing prefix")?)?;
        let path = parse_moves(fields.next().ok_or("missing middle")?)?;
        if fields.next().is_some() || path.iter().any(|&m| m >= 18 && m % 3 != 1) {
            return Err("invalid middle proposal".into());
        }
        cube.apply_seq(&prefix);
        cube.apply_seq(&path);
        let reduced = C3::from_cube(&cube.with_home_centres().ok_or("centres")?).ok_or("wings")?;
        let tail = solver.two.solve(&solver.t3, &reduced, Effort::FAST);
        cube.apply_seq(&tail);
        if !cube.is_solved() || tail.iter().any(|&m| m >= 18) {
            return Err("invalid outer solution".into());
        }
        writeln!(out, "{}", format_moves(&tail))?;
    }
    Ok(())
}
