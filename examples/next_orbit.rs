//! Reopen one earlier wing orbit and solve all remaining orbits on the full cube.
//! stdin: scramble TAB centre length TAB native solution. Output records both the next projection
//! and the fully replayable continuation of each candidate.
use anycube::c5::{tables5, Cube5};
use anycube::cuben::Geometry;
use anycube::solver5::{Params5, Solver5};
use std::io::{self, BufRead, Write};

fn project(g: &Geometry, f: &[u8], k: usize) -> Result<Vec<u8>, String> {
    let n = g.n;
    let mid = (n - 1) / 2;
    if k == 0 || k >= mid {
        return Err("invalid orbit".into());
    }
    let raw = g.sub_facelets(f, &[0, k, mid, n - 1 - k, n - 1]);
    let mut centers = [false; 6];
    for face in 0..6 {
        centers[raw[face * 25 + 12] as usize] = true;
    }
    if centers.contains(&false) {
        return Err("invalid centre frame".into());
    }
    let five = tables5().geometry.reframe(&raw, &[]);
    Cube5::from_facelets(&five)?;
    Ok(five)
}

fn lift(path: &[u8], k: usize) -> Vec<usize> {
    path.iter()
        .map(|&m| {
            if m < 18 {
                m as usize
            } else {
                18 * k + (m as usize % 18)
            }
        })
        .collect()
}

fn words(g: &Geometry, moves: &[usize]) -> String {
    moves
        .iter()
        .map(|&m| g.move_name(m))
        .collect::<Vec<_>>()
        .join(" ")
}

fn finish(solver: &Solver5, g: &Geometry, mut f: Vec<u8>, k: usize) -> Result<Vec<usize>, String> {
    let mut suffix = Vec::new();
    let cheap = Params5 {
        c_keep: 800,
        p_keep: 128,
        e_keep: 20,
        pool: 10,
        depth: 10,
        ..Params5::fast()
    };
    for j in (1..k).rev() {
        let five = project(g, &f, j)?;
        let step = if j == 1 {
            solver.solve(&five, &cheap)?.moves
        } else {
            solver.reduce(&five, &cheap)?
        };
        let path = lift(&step, j);
        g.apply_seq(&mut f, &path);
        suffix.extend(path);
    }
    if !g.is_solved(&f) {
        return Err("unresolved hidden layer".into());
    }
    Ok(suffix)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n: usize = std::env::args().nth(1).ok_or("size")?.parse()?;
    if !(8..=64).contains(&n) {
        return Err("requires at least eight layers".into());
    }
    let g = Geometry::new(n);
    let solver = Solver5::load();
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(
        output,
        "case\torbit\tindex\tcut\tstep\tleft\tprojection\tword"
    )?;
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let (a, rest) = line.split_once('\t').ok_or("missing native solution")?;
        let (c, b) = rest.split_once('\t').ok_or("missing centre cut")?;
        let centres = c.parse::<usize>()?;
        let moves = g.parse_moves(b)?;
        if centres >= moves.len() {
            return Err("invalid centre cut".into());
        }
        let mut start = g.solved();
        g.apply_seq(&mut start, &g.parse_moves(a)?);
        let mut check = start.clone();
        g.apply_seq(&mut check, &moves);
        if !g.is_solved(&check) {
            return Err("baseline failed replay".into());
        }
        let inner = (n - 1) / 2 - 1;
        for k in (2..=inner).filter(|&j| j <= 4 || j == inner) {
            // An odd cube has no wider turn than the innermost step.
            let cut = moves
                .iter()
                .rposition(|&m| m / 18 > k)
                .map_or(centres, |i| (i + 1).max(centres));
            let mut x = start.clone();
            g.apply_seq(&mut x, &moves[..cut]);
            let current = project(&g, &x, k)?;
            let settings = Params5 {
                e_keep: 64,
                p_entry: 1,
                c_keep: 3000,
                ..Params5::fast()
            };
            let pool = solver.reduction_prefixes(&current, &settings)?;
            let mut seen = std::collections::HashSet::new();
            for candidate in pool {
                let step = lift(&candidate, k);
                let mut y = x.clone();
                g.apply_seq(&mut y, &step);
                if !seen.insert(y.clone()) {
                    continue;
                }
                let next = project(&g, &y, k - 1)?;
                let view = Cube5::from_facelets(&next)?.c4.to_facelets();
                let tail = finish(&solver, &g, y, k)?;
                let word = [&moves[..cut], &step, &tail].concat();
                let mut verified = start.clone();
                g.apply_seq(&mut verified, &word);
                if !g.is_solved(&verified) {
                    return Err("full path failed replay".into());
                }
                writeln!(
                    output,
                    "{}\t{k}\t{}\t{cut}\t{}\t{}\t{view}\t{}",
                    i + 1,
                    seen.len(),
                    step.len(),
                    tail.len(),
                    words(&g, &word)
                )?;
                if seen.len() >= 8 {
                    break;
                }
            }
            if seen.is_empty() {
                return Err("no alternatives".into());
            }
            output.flush()?;
            eprintln!(
                "{n} case {} orbit {k} first {cut} candidates {}",
                i + 1,
                seen.len()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifted_moves_act_like_five_on_every_available_orbit() {
        let five = &tables5().geometry;
        for n in 6..=12 {
            let g = Geometry::new(n);
            for k in 1..(n - 1) / 2 {
                let mut f = g.solved();
                let mut x = five.solved();
                for m in 0..36 {
                    g.apply_seq(&mut f, &lift(&[m], k));
                    five.apply(&mut x, m as usize);
                    assert_eq!(project(&g, &f, k).unwrap(), x);
                }
            }
        }
    }
}
