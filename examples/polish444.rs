//! Improve verified 4x4 paths by restarting only a suffix, never from scratch.
//! Read a TSV with case, facelets, wide, wide_word. Write all attempts for replay.
use anycube::c3::C3;
use anycube::cube::{format_moves, parse_moves, Cube};
use anycube::opt3::{Opt3, Outcome};
use anycube::solver::{Params, Solver};
use anycube::two3::Effort;
use std::io::{self, BufRead, Write};
use std::sync::atomic::AtomicI64;
use std::time::Instant;

fn at(mut cube: Cube, word: &[u8]) -> Cube {
    cube.apply_seq(word);
    cube
}

fn verify(cube: Cube, word: &[u8]) -> Result<(), String> {
    if at(cube, word).is_solved() {
        Ok(())
    } else {
        Err("solution fails sticker replay".into())
    }
}

fn last_wide(word: &[u8], quarters: bool) -> usize {
    word.iter()
        .rposition(|&m| m >= 18 && (!quarters || m % 3 != 1))
        .map_or(0, |i| i + 1)
}

fn keep(best: &mut Vec<u8>, candidate: &[u8]) {
    if candidate.len() < best.len() {
        *best = candidate.to_vec();
    }
}

/// Keep the entire 4x4 prefix. Only the part after the last wide move can change.
/// The optimality flag concerns outer turns of this particular reduced position.
fn outer(s: &Solver, cube: Cube, word: &[u8]) -> Result<(Vec<u8>, bool), String> {
    let w = last_wide(word, false);
    let home = at(cube, &word[..w]).with_home_centres().ok_or("centres")?;
    let c = C3::from_cube(&home).ok_or("edges")?;
    let mut best = word[w..].to_vec();
    if let Some(shorter) = s
        .two
        .solve_within(&s.t3, &c, Effort::FAST, best.len().saturating_sub(1))
    {
        keep(&mut best, &shorter);
    }
    let opt = Opt3::new(&s.t3, &s.big2);
    let proven = if best.is_empty() {
        true
    } else {
        let room = best.len() - 1;
        let result = opt.solve(&opt.prepare(&c), 0, room.min(20), &AtomicI64::new(200_000));
        match result {
            Outcome::Solved(w) => {
                keep(&mut best, &w);
                true
            }
            Outcome::None => room <= 20,
            Outcome::Aborted => false,
        }
    };
    let path = [&word[..w], &best].concat();
    verify(cube, &path)?;
    Ok((path, proven))
}

/// The native solver may choose a new reduction as well as a new finish.
/// Always leave at least one move of the supplied word intact.
fn rejoin(s: &Solver, cube: Cube, seed: &[u8], cut: usize) -> Result<Vec<u8>, String> {
    if cut == 0 || cut >= seed.len() {
        return Ok(seed.to_vec());
    }
    let p = Params {
        n2: 200,
        k3: 200,
        n3: 120,
        joint_nodes: 1_000_000,
        ..Params::fast()
    };
    let root = at(cube, &seed[..cut]);
    let suffix = s.solve(&root, &p)?.moves;
    let path = [&seed[..cut], &suffix].concat();
    verify(cube, &path)?;
    Ok(path)
}

fn improve(s: &Solver, index: usize, facelets: &str, seed: &[u8]) -> Result<String, String> {
    let cube = Cube::from_facelets(facelets)?;
    cube.validate()?;
    verify(cube, seed)?;
    let start = Instant::now();
    let w = last_wide(seed, false);
    let q = last_wide(seed, true);
    let (end, proven) = outer(s, cube, seed)?;
    let t1 = start.elapsed().as_micros();
    let middle = rejoin(s, cube, seed, q)?;
    let mut best = end.clone();
    keep(&mut best, &middle);
    let t2 = start.elapsed().as_micros();
    // Step back four moves from the incumbent's final wide quarter turn.
    // Stay strictly before the first restart.
    let cut = last_wide(&best, true)
        .saturating_sub(4)
        .max(1)
        .min(q.saturating_sub(1));
    let early = if cut > 0 {
        rejoin(s, cube, &best, cut)?
    } else {
        best.clone()
    };
    let first = best.len();
    keep(&mut best, &early);
    let t3 = start.elapsed().as_micros();
    Ok(format!(
        "{index}\t{facelets}\t{}\t{}\t{q}\t{w}\t{}\t{}\t{}\t{}\t{}\t{first}\t{cut}\t{}\t{}\t{}\t{}\t{t1}\t{t2}\t{t3}",
        seed.len(), format_moves(seed), end.len(), format_moves(&end), u8::from(proven),
        middle.len(), format_moves(&middle), early.len(), format_moves(&early), best.len(), format_moves(&best)
    ))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = io::stdin().lock().lines();
    let header = input.next().ok_or("missing header")??;
    let find = |name| {
        header
            .split('\t')
            .position(|field| field == name)
            .ok_or("invalid header")
    };
    let cols = [
        find("case")?,
        find("facelets")?,
        find("wide")?,
        find("wide_word")?,
    ];
    let solver = Solver::new();
    let mut out = io::stdout().lock();
    writeln!(out,"case\tfacelets\tseed\tseed_word\tq\tw\touter\touter_word\touter_optimal\tmiddle\tmiddle_word\tfirst\tcut\tearly\tearly_word\tbest\tbest_word\touter_us\tfirst_us\ttotal_us")?;
    for (i, line) in input.enumerate() {
        let line = line?;
        let row: Vec<_> = line.split('\t').collect();
        let [id, faces, count, word] = cols.map(|at| row.get(at).copied().unwrap_or(""));
        let seed = parse_moves(word)?;
        if id.parse::<usize>()? != i + 1 || count.parse::<usize>()? != seed.len() {
            return Err("wrong case or length".into());
        }
        writeln!(out, "{}", improve(&solver, i + 1, faces, &seed)?)?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_after_wide_quarters_or_all_wide_turns() {
        let word = parse_moves("D Fw' U Dw2 L2").unwrap();
        assert_eq!(last_wide(&word, true), 2);
        assert_eq!(last_wide(&word, false), 4);
        assert_eq!(last_wide(&word[2..], true), 0);
        assert_eq!(last_wide(&[], false), 0);
    }

    #[test]
    fn only_keep_strict_improvements() {
        let cube = at(Cube::solved(), &[0]);
        let mut seed = vec![0, 0, 0];
        verify(cube, &seed).unwrap();
        assert!(verify(cube, &[1]).is_err());
        keep(&mut seed, &[1, 0, 1]);
        assert_eq!(seed, vec![0, 0, 0]);
        keep(&mut seed, &[2]);
        verify(cube, &seed).unwrap();
        assert_eq!(seed, vec![2]);
    }

    #[test]
    #[ignore = "uses the native reduction and finish tables"]
    fn solved_and_outer_only_have_no_wide_restart() {
        let s = Solver::new();
        for word in [vec![], vec![0, 0, 0]] {
            let cube = at(Cube::solved(), &anycube::cube::inv_seq(&word));
            let row = improve(&s, 1, &cube.to_facelets(), &word).unwrap();
            let r: Vec<_> = row.split('\t').collect();
            assert_eq!(r[12], "0");
            assert_eq!(r[8], "1");
            assert_eq!(r[15], if word.is_empty() { "0" } else { "1" });
        }
    }
}
