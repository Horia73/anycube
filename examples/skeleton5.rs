//! Feed one verified 5x5x5 solution per line. Scrambles are not inputs.
//! The cut state is exactly the state reached by undoing its solved suffix.
use anycube::c3::{C3, T3};
use anycube::c5::{tables5, Cube5};
use anycube::cube::{format_moves, inv_seq, parse_moves};
use anycube::lift::{recover_widths, Widths, DEFAULT_WIDTH_BUDGET};
use anycube::two3::{Candidates, Two3};
use rayon::prelude::*;
use std::io::{self, BufRead, Write};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn state(suffix: &[u8]) -> Vec<u8> {
    let g = &tables5().geometry;
    let mut at = g.solved();
    g.apply_seq(
        &mut at,
        &inv_seq(suffix)
            .into_iter()
            .map(usize::from)
            .collect::<Vec<_>>(),
    );
    at
}

fn replay(at: &[u8], word: &[u8]) -> bool {
    let g = &tables5().geometry;
    let mut f = at.to_vec();
    g.apply_seq(
        &mut f,
        &word.iter().copied().map(usize::from).collect::<Vec<_>>(),
    );
    g.is_solved(&f)
}

fn core(at: &[u8]) -> Result<C3> {
    let c = Cube5::from_facelets(at)?;
    Ok(C3 {
        cp: c.c4.cp,
        co: c.c4.co,
        ep: c.mid.ep,
        eo: c.mid.eo,
    })
}

fn project(word: &[u8]) -> Vec<u8> {
    word.iter().map(|m| m % 18).collect()
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let depth: usize = args.next().ok_or("expected phase depth")?.parse()?;
    let count: usize = args.next().ok_or("expected candidate limit")?.parse()?;
    if !(1..=16).contains(&depth) || !(1..=100_000).contains(&count) || args.next().is_some() {
        return Err("invalid limits".into());
    }
    let t = T3::new();
    let two = Two3::load(&t);
    let g = &tables5().geometry;
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out,"case\tgap\tcut\told_tail\tgenerated\tshorter\tmin_core\timpossible\texhausted\tfound\tgen_us\twidth_us\tmoves\tword")?;
    for (index, line) in io::stdin().lock().lines().enumerate() {
        let seed = parse_moves(&line?)?;
        let split = seed
            .iter()
            .rposition(|&m| m >= 18)
            .ok_or("missing wide turn")?
            + 1;
        let original = state(&seed);
        let start = Instant::now();
        for gap in [2, 4, 6, 8] {
            let cut = split.checked_sub(gap).ok_or("prefix too short")?;
            let suffix = &seed[cut..];
            let at = state(suffix);
            let c = core(&at)?;
            let cube = Cube5::from_facelets(&at)?;
            match recover_widths(g, &at, &project(suffix), DEFAULT_WIDTH_BUDGET)? {
                Widths::Found(w) if replay(&at, &w) => {}
                _ => return Err("known projected suffix could not be lifted".into()),
            }
            let now = Instant::now();
            let mut candidates = two.candidates(
                &t,
                &c,
                Candidates {
                    depth,
                    slack: 4,
                    max: count,
                    deadline: None,
                    phase2: 4,
                    seed: Some(suffix.len()),
                },
            );
            let generated = candidates.len();
            candidates.retain(|w| w.len() < suffix.len());
            candidates.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
            candidates.dedup();
            let gen_us = now.elapsed().as_micros();
            let now = Instant::now();
            let attempts: std::result::Result<Vec<_>, String> = candidates
                .par_iter()
                .map(|w| {
                    // Reject a generator mismatch independently of width recovery.
                    let mut moved = cube;
                    moved.apply_seq(w);
                    let end = C3 {
                        cp: moved.c4.cp,
                        co: moved.c4.co,
                        ep: moved.mid.ep,
                        eo: moved.mid.eo,
                    };
                    if end != C3::identity() {
                        return Err("word missed core".into());
                    }
                    recover_widths(g, &at, w, DEFAULT_WIDTH_BUDGET)
                })
                .collect();
            let mut best = seed.clone();
            let (mut no, mut unknown, mut hits) = (0, 0, 0);
            for attempt in attempts? {
                match attempt {
                    Widths::Impossible => no += 1,
                    Widths::BudgetExhausted => unknown += 1,
                    Widths::Found(tail) => {
                        let word = [&seed[..cut], &tail].concat();
                        if !replay(&original, &word) {
                            return Err("bad full word".into());
                        }
                        hits += 1;
                        if word.len() < best.len() {
                            best = word;
                        }
                    }
                }
            }
            let width_us = now.elapsed().as_micros();
            let min_core = candidates
                .first()
                .map_or_else(String::new, |w| w.len().to_string());
            writeln!(out,"{}\t{gap}\t{cut}\t{}\t{generated}\t{}\t{min_core}\t{no}\t{unknown}\t{hits}\t{gen_us}\t{width_us}\t{}\t{}",index+1,suffix.len(),candidates.len(),best.len(),format_moves(&best))?;
            out.flush()?;
        }
        eprintln!("{} {:.4}s", index + 1, start.elapsed().as_secs_f64());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inverse_suffix_gives_the_exact_cut_state() {
        let s = parse_moves("Uw B Lw2 R2 U2 Bw D2 L").unwrap();
        let mut at = state(&s);
        let g = &tables5().geometry;
        for (i, &m) in s.iter().enumerate() {
            assert_eq!(at, state(&s[i..]));
            g.apply(&mut at, m as usize);
        }
        assert!(g.is_solved(&at));
    }

    #[test]
    fn positive_and_negative_width_controls() {
        let s = parse_moves("Rw U Fw2 D B").unwrap();
        let at = state(&s);
        let g = &tables5().geometry;
        assert!(matches!(
            recover_widths(g, &at, &project(&s), 1000).unwrap(),
            Widths::Found(_)
        ));
        assert_eq!(
            recover_widths(g, &at, &[], 1000).unwrap(),
            Widths::Impossible
        );
    }
}
