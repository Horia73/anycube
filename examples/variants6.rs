//! Compare projected continuations of a verified six-layer prefix.
//! Each TSV row contains a scramble followed by one or more pairs of columns.
//! Each pair holds the three space-separated prefix costs and the prefix word.
//! Set VARIANTS_INSPECT=1 to replay just the prefixes without loading the solver tables.
//! VARIANTS_STAGED=1 requests only zero-turn centre staging for these roots.
//! Example: cargo run --release --no-default-features --example variants6 -- 0 64 < inputs.tsv
pub use anycube::{c5, cube, cuben, stage5};
#[path = "../src/solver6/variants.rs"]
mod variants;
use anycube::solver5::Solver5;
use anycube::solver6::Params6;
use std::io::{self, BufRead};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let g = cuben::Geometry::new(6);
    let target: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().unwrap())
        .collect();
    let solver = std::env::var_os("VARIANTS_INSPECT")
        .is_none()
        .then(Solver5::load);
    let mut p = Params6::normal().outer;
    if std::env::var_os("VARIANTS_STAGED").is_some() {
        p.stage_extra = 0;
    }
    if target.is_empty() {
        return Err("supply one or more numbers of additional candidates".into());
    }
    for (case, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let mut cols = line.split('\t');
        let mut root = g.solved();
        g.apply_seq(
            &mut root,
            &g.parse_moves(cols.next().ok_or("missing scramble")?)?,
        );
        let mut pool = Vec::new();
        while let Some(c) = cols.next() {
            let costs: Vec<usize> = c
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<_, _>>()?;
            let costs: [usize; 3] = costs
                .try_into()
                .map_err(|_| "expected three prefix lengths")?;
            let path = g.parse_moves(cols.next().ok_or("missing prefix")?)?;
            assert_eq!(path.len(), costs.iter().sum::<usize>());
            let mut end = root.clone();
            g.apply_seq(&mut end, &path);
            pool.push((
                0,
                (
                    path.iter().map(|&m| m as u8).collect::<Vec<_>>(),
                    costs,
                    end,
                ),
            ));
        }
        if pool.is_empty() {
            return Err("missing prefix columns".into());
        }
        for &extra in &target {
            let mut cands = pool.clone();
            let clock = Instant::now();
            variants::expand(&g, &mut cands, extra);
            let overhead = clock.elapsed().as_micros();
            for (_, (word, steps, goal)) in &cands {
                let mut end = root.clone();
                g.apply_seq(
                    &mut end,
                    &word.iter().map(|&x| x as usize).collect::<Vec<_>>(),
                );
                assert_eq!(&end, goal);
                assert_eq!(word.len(), steps.iter().sum::<usize>());
            }
            let views: Vec<_> = cands
                .iter()
                .map(|(_, x)| {
                    (
                        c5::tables5()
                            .geometry
                            .reframe(&g.sub_facelets(&x.2, &[0, 1, 2, 4, 5]), &[]),
                        x.0.len(),
                    )
                })
                .collect();
            let Some(solver) = solver.as_ref() else {
                let mut counts = std::collections::BTreeMap::new();
                for (_, cost) in &views {
                    *counts.entry(cost).or_insert(0) += 1;
                }
                println!(
                    "case {case} extra {extra} pool {} time {overhead}us distribution {:?}",
                    cands.len(),
                    counts
                );
                continue;
            };
            let t = Instant::now();
            let (which, sol) = solver.solve_any(&views, &p)?;
            let outer = t.elapsed().as_millis();
            let mut end = cands[which].1 .2.clone();
            g.apply_seq(
                &mut end,
                &sol.moves.iter().map(|&x| x as usize).collect::<Vec<_>>(),
            );
            assert!(g.is_solved(&end));
            let paid = views[which].1;
            let changed = !pool.iter().any(|base| base.1 .0 == cands[which].1 .0);
            let edge = paid + sol.moves.len() - sol.lens[5];
            println!("case {case} extra {extra} pool {} time {overhead}us + {outer}ms selected {which} changed {changed} cost {paid} + {:?}, reduced {edge}, total {}", cands.len(),sol.lens, paid+sol.moves.len());
        }
    }
    Ok(())
}
