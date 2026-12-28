//! Write incomplete 4x4 paths for an independent neural search.
//! Each input line is a scramble or 96 facelets. Each output line has
//! the facelets and then tab-separated prefixes in the same frame.
use anycube::c3::C3;
use anycube::cube::{format_moves, parse_moves, Cube};
use anycube::solver::{Params, Solver};
use rayon::prelude::*;
use std::io::{self, BufRead, Write};

fn export(solver: &Solver, p: &Params, s: &str) -> Result<String, String> {
    let c = if s.len() == 96 && s.bytes().all(|b| b"URFDLB".contains(&b)) {
        Cube::from_facelets(s)?
    } else {
        Cube::from_moves(&parse_moves(s)?)
    };
    let mut line = c.to_facelets();
    let paths = solver.reduction_prefixes(&c, p)?;
    if paths.is_empty() {
        return Err("no reduction candidates".into());
    }
    for path in paths {
        let mut reached = c;
        reached.apply_seq(&path);
        if reached
            .with_home_centres()
            .and_then(|h| C3::from_cube(&h))
            .is_none()
        {
            return Err("invalid prefix in input frame".into());
        }
        line.push('\t');
        line.push_str(&format_moves(&path));
    }
    Ok(line)
}

fn main() -> Result<(), String> {
    let mut p = Params::default();
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--wide" => {
                p.n2 = 50_000;
                p.k3 = p.n2;
                p.joint_nodes = 120_000_000;
            }
            "--extra" => p.extra3 = 2,
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let solver = Solver::new();
    let mut input = io::stdin().lock().lines();
    let mut output = io::stdout().lock();
    loop {
        let chunk = input
            .by_ref()
            .take(8)
            .collect::<io::Result<Vec<_>>>()
            .map_err(|e| e.to_string())?;
        if chunk.is_empty() {
            return Ok(());
        }
        let lines: Vec<_> = chunk
            .par_iter()
            .map(|s| export(&solver, &p, s.trim()))
            .collect();
        for line in lines {
            writeln!(output, "{}", line?).map_err(|e| e.to_string())?;
        }
        output.flush().map_err(|e| e.to_string())?;
    }
}
