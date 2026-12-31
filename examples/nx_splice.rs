//! Stage a batch of facelet strings for the neural matching pass.
use anycube::{cuben::Geometry, nnn::SolverN};
use std::io::{self, BufRead};
use std::time::Instant;

fn main() -> Result<(), String> {
    let cuts = std::env::args()
        .nth(1)
        .ok_or("usage: nx_splice VARIANTS [WIDTH [BEAM]] < facelets.txt")?
        .parse()
        .map_err(|_| "invalid count")?;
    let mut solver = SolverN::load();
    if let Some(width) = std::env::args().nth(2) {
        solver.staging.width = width.parse().map_err(|_| "invalid width")?;
    }
    if let Some(beam) = std::env::args().nth(3) {
        solver.staging.beam = beam.parse().map_err(|_| "invalid beam")?;
    }
    if solver.staging.width == 0 || solver.staging.beam == 0 {
        return Err("both beam and width must be positive".into());
    }
    for line in io::stdin().lock().lines() {
        let text = line.map_err(|e| e.to_string())?;
        let n = (8..=100)
            .find(|n| 6 * n * n == text.len())
            .ok_or("invalid size")?;
        let g = Geometry::new(n);
        let f = g.from_string(&text)?;
        anycube::api::check::validate(n, &f).map_err(|e| e.message)?;
        let start = Instant::now();
        let path = solver.stage_with_splices(&g, &f, cuts)?;
        let word = path
            .iter()
            .map(|&m| g.move_name(m))
            .collect::<Vec<_>>()
            .join(" ");
        println!("{n}\t{:.6}\t{word}", start.elapsed().as_secs_f64());
    }
    Ok(())
}
