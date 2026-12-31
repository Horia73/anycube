//! Exact labels for the last reduction phase, in its own 17-move frame.
//! Input is the nine-column output of `anycube bench`, with no header.
//! An optional output filename records up to eight completions at each
//! of the two depths, with the same outer-turn search at every endpoint.
use anycube::c3::C3;
use anycube::cube::{format_moves, parse_moves, tables, Cube};
use anycube::free::is_reduced;
use anycube::solver::Solver;
use anycube::tables::{axis_masks, edges_pairable, P3_MOVES};
use anycube::two3::Effort;
use std::io::{self, BufRead, BufWriter, Write};

fn apply(mut c: Cube, word: &[u8]) -> Cube {
    c.apply_seq(word);
    c
}

fn valid(c: &Cube) -> bool {
    axis_masks(c) == axis_masks(&Cube::solved()) && c.wing_parity() == 0 && edges_pairable(c)
}

/// Resolve the frame ambiguity using the supplied reduction. This makes
/// the known phase a valid witness before calling the bounded search.
fn identify(s: &Solver, at: Cube, known: &[u8]) -> Result<(Cube, usize, Vec<u8>), String> {
    let t = tables();
    for (v, f) in s.variant_cubes(&at) {
        if !valid(&v) {
            continue;
        }
        let local: Vec<u8> = known
            .iter()
            .map(|&m| t.relabel[t.rot_inv[f]][m as usize])
            .collect();
        if local.iter().all(|m| P3_MOVES.contains(m)) && is_reduced(&apply(v, &local)) {
            return Ok((v, f, local));
        }
    }
    Err(format!(
        "no matching phase-3 frame for {}",
        format_moves(known)
    ))
}

fn lesson(
    s: &Solver,
    index: usize,
    line: &str,
    choices: Option<&mut dyn Write>,
) -> Result<String, String> {
    let r: Vec<_> = line.split('\t').collect();
    if r.len() != 9 {
        return Err("need native nine-column benchmark".into());
    }
    let mut n = [0usize; 6];
    for (i, d) in n.iter_mut().enumerate() {
        *d = r[i].parse().map_err(|_| "invalid column")?;
    }
    let cube = Cube::from_facelets(r[7])?;
    cube.validate()?;
    let word = parse_moves(r[8])?;
    if n[0] != index
        || n[5] != word.len()
        || n[1..5].iter().sum::<usize>() != word.len()
        || n[3] > 13
        || !apply(cube, &word).is_solved()
    {
        return Err("invalid case, length or reference solution".into());
    }
    let cut = n[1] + n[2];
    let start = apply(cube, &word[..cut]);
    let (v, frame, old) = identify(s, start, &word[cut..cut + n[3]])?;
    let shorter = old
        .len()
        .checked_sub(1)
        .and_then(|cap| s.phase3_length(&v, cap));
    let label = match shorter {
        None => old.clone(),
        Some(d) => s.phase3_paths(&v, d, 1).pop().ok_or("lost shortest path")?,
    };
    let physical = |word: &[u8]| {
        word.iter()
            .map(|&m| tables().relabel[frame][m as usize])
            .collect::<Vec<_>>()
    };
    let path = physical(&label);
    let reached = apply(start, &path);
    if !is_reduced(&reached) {
        return Err("reduction failed in original frame".into());
    }
    // An alternative reduction changes the final problem. Give each
    // reduction the same independent six-variant two-phase search.
    let finish = |st: Cube| -> Result<Vec<u8>, String> {
        let c = C3::from_cube(&st.with_home_centres().ok_or("invalid centres")?)
            .ok_or("invalid pairs")?;
        let sol = s.two.solve(&s.t3, &c, Effort::FAST);
        if !apply(st, &sol).is_solved() {
            return Err("invalid outer solution".into());
        }
        Ok(sol)
    };
    let old_reached = apply(start, &word[cut..cut + n[3]]);
    let a = finish(old_reached)?;
    let b = if old == label {
        a.clone()
    } else {
        finish(reached)?
    };
    if let Some(out) = choices {
        for extra in 0..=1 {
            let paths = s.phase3_paths(&v, label.len() + extra, 8);
            if extra == 0 && paths.is_empty() {
                return Err("missing shortest candidate".into());
            }
            for (i, p) in paths.iter().enumerate() {
                let moves = physical(p);
                let state = apply(start, &moves);
                if !is_reduced(&state) {
                    return Err("candidate did not reduce".into());
                }
                let sol = if *p == old {
                    a.clone()
                } else if *p == label {
                    b.clone()
                } else {
                    finish(state)?
                };
                writeln!(
                    out,
                    "{}\t{extra}\t{}\t{}\t{}\t{}\t{}",
                    index + 1,
                    i + 1,
                    format_moves(p),
                    format_moves(&moves),
                    format_moves(&sol),
                    cut + p.len() + sol.len()
                )
                .map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(format!(
        "{}\t{}\t{cut}\t{frame}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        index + 1,
        v.to_facelets(),
        old.len(),
        format_moves(&old),
        label.len(),
        format_moves(&label),
        cut + old.len() + a.len(),
        format_moves(&a),
        cut + label.len() + b.len(),
        format_moves(&b),
        format_moves(&path),
        r[7]
    ))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut choices = std::env::args()
        .nth(1)
        .map(std::fs::File::create)
        .transpose()?
        .map(BufWriter::new);
    if let Some(out) = &mut choices {
        writeln!(out, "case\textra\trank\twitness\tphysical\tfinish\ttotal")?;
    }
    let solver = Solver::new();
    let mut out = io::stdout().lock();
    writeln!(out,"case\tfacelets\tcut\tframe\told\told_word\tdistance\twitness\told_total\told_finish\tnew_total\tnew_finish\tphysical\torigin")?;
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        writeln!(
            out,
            "{}",
            lesson(
                &solver,
                i,
                &line,
                choices.as_mut().map(|w| w as &mut dyn Write)
            )
            .map_err(|e| format!("line {}: {e}", i + 1))?
        )?;
        out.flush()?;
    }
    if let Some(out) = &mut choices {
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_invalid_frame() {
        assert!(valid(&Cube::solved()));
        assert!(!valid(&apply(Cube::solved(), &[18])));
        for m in P3_MOVES {
            assert!(valid(&apply(Cube::solved(), &[m])));
        }
    }

    #[test]
    #[ignore = "uses the native phase tables"]
    fn all_two_turn_roots_agree_with_full_sticker_search() {
        let s = Solver::new();
        let goal = Cube::solved();
        assert!(s.phase3_paths(&goal, 0, 0).is_empty());
        assert!(s.phase3_paths(&goal, 65, 1).is_empty());
        for m in P3_MOVES {
            for n in P3_MOVES {
                let c = apply(goal, &[m, n]);
                let d = if is_reduced(&c) {
                    0
                } else if P3_MOVES.iter().any(|&a| is_reduced(&apply(c, &[a]))) {
                    1
                } else {
                    2
                };
                assert_eq!(s.phase3_length(&c, 2), Some(d));
                let paths = s.phase3_paths(&c, d, 8);
                assert!((1..=8).contains(&paths.len()));
                assert_eq!(s.phase3_paths(&c, d, 1), paths[..1]);
                for p in paths {
                    assert_eq!(p.len(), d);
                    assert!(p.iter().all(|a| P3_MOVES.contains(a)));
                    assert!(is_reduced(&apply(c, &p)));
                }
            }
        }
    }
}
