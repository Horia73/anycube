//! Run the pre-pairing study on one 4×4 scramble per input line.
use anycube::cube::{format_moves, parse_moves, Cube};
use anycube::solver::{
    early::{self, Budget, Ranker},
    Params, Solver,
};
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut out = io::BufWriter::new(io::stdout().lock());
    if let [mode, net, data] = args.as_slice() {
        if mode == "predict" {
            let ranker = Ranker::from_bytes(&std::fs::read(net)?)?;
            let labels = std::fs::read(data)?;
            if labels.len() % 136 != 0 {
                return Err("truncated rows".into());
            }
            for row in labels.as_chunks::<136>().0 {
                let f =
                    std::array::from_fn(|i| u16::from_le_bytes([row[8 + 2 * i], row[9 + 2 * i]]));
                for v in ranker.logits(&f) {
                    out.write_all(&v.to_le_bytes())?;
                }
            }
            out.flush()?;
            return Ok(());
        }
    }
    let mut s = Solver::new();
    if args.first().is_some_and(|x| {
        matches!(
            x.as_str(),
            "index" | "indexed" | "guarded" | "solve" | "compare"
        )
    }) {
        let then = Instant::now();
        s.index_pairing();
        eprintln!(
            "Loaded pairing moves in {:.3}s",
            then.elapsed().as_secs_f64()
        );
        if args[0] == "index" {
            return Ok(());
        }
    }
    if args.first().is_some_and(|x| x == "solve") {
        let choice = args.get(1).map(String::as_str).unwrap_or("quality");
        if args.len() > 2 || !matches!(choice, "normal" | "rapid" | "quality") {
            return Err("use solve [normal|rapid|quality]".into());
        }
        for line in io::stdin().lock().lines() {
            let start = line?;
            let scramble = match parse_moves(&start) {
                Ok(word) => word,
                Err(e) if std::io::IsTerminal::is_terminal(&io::stdin()) => {
                    eprintln!("Amestecare invalidă. {e}");
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            let cube = Cube::from_moves(&scramble);
            let now = Instant::now();
            let word = if choice == "quality" || cube.is_solved() {
                early::solve_word(&s, &cube)?
            } else {
                let p = Params {
                    neural_width: if choice == "rapid" { 256 } else { 0 },
                    ..Params::default()
                };
                s.solve(&cube, &p)?.moves
            };
            writeln!(out, "{}", format_moves(&word))?;
            out.flush()?;
            eprintln!("{} OBTM {:.3}s", word.len(), now.elapsed().as_secs_f64());
        }
        return Ok(());
    }
    let start = Instant::now();
    if let [mode, nodes, amount] = args.as_slice() {
        if mode == "compare" {
            writeln!(out, "case\tbranches\tpaths\tstandard_ms\tindexed_ms")?;
            for (i, line) in io::stdin().lock().lines().enumerate() {
                let cube = Cube::from_moves(&parse_moves(&line?)?);
                let (n, h, [a, b]) =
                    early::compare(&mut s, &cube, nodes.parse()?, amount.parse()?, i % 2 == 1)?;
                writeln!(out, "{}\t{n}\t{h}\t{a:.3}\t{b:.3}", i + 1)?;
                out.flush()?;
            }
            return Ok(());
        }
        if mode == "collect" {
            for (i, line) in io::stdin().lock().lines().enumerate() {
                let cube = Cube::from_moves(&parse_moves(&line?)?);
                let now = Instant::now();
                let (rows, count, n) =
                    early::collect(&s, &cube, i, nodes.parse()?, amount.parse()?, &mut out)?;
                out.flush()?;
                eprintln!(
                    "{} {} {} {} {:.3} {:.3}",
                    i + 1,
                    rows,
                    count,
                    n,
                    now.elapsed().as_secs_f64(),
                    start.elapsed().as_secs_f64()
                );
            }
            return Ok(());
        }
    }
    let [mode, model, nodes, stage, pair, finish, limit, price, methods] = args.as_slice() else {
        return Err("use collect NODES COUNT, predict NET DATA or bench NET NODES STAGE_MS PAIR_MS FINISH_MS CAP PRICE METHODS".into());
    };
    if !matches!(mode.as_str(), "bench" | "indexed" | "guarded") {
        return Err("unknown command".into());
    }
    let ranker = if methods.split(',').any(|m| m == "early") {
        Some(Ranker::from_bytes(&std::fs::read(model)?)?)
    } else {
        None
    };
    let budget = Budget {
        nodes: nodes.parse()?,
        interruptible: mode == "guarded",
        staging_ms: stage.parse()?,
        pairing_ms: pair.parse()?,
        finish_ms: finish.parse()?,
        shortlist: limit.parse()?,
        price: price.parse()?,
    };
    let mut arms: Vec<_> = methods.split(',').collect();
    writeln!(out,"case\tmethod\tmoves\tms\tstage\tcut\tstaged\tbranches\tproductive\troots\tlate\tchecked\tstage_ms\tpair_ms\trank_ms\tfinish_ms\tscramble\tsolution")?;
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        let cube = Cube::from_moves(&parse_moves(&line)?);
        for &arm in &arms {
            let now = Instant::now();
            let (word, first, paid, stats) = match arm {
                "normal" | "rapid" | "normal_ix" | "rapid_ix" => {
                    let p = Params {
                        neural_width: if arm.starts_with("rapid") { 256 } else { 0 },
                        ..Params::default()
                    };
                    let sol = if arm.ends_with("_ix") {
                        if mode == "bench" {
                            return Err("indexed method requires index".into());
                        }
                        s.solve(&cube, &p)?
                    } else {
                        early::without_index(&mut s, |x| x.solve(&cube, &p))?
                    };
                    let first = sol.lens[0] + sol.lens[1];
                    (
                        sol.moves,
                        first,
                        first + sol.lens[2],
                        String::from("0\t0\t0\t0\t0\t0\t0\t0\t0\t0"),
                    )
                }
                "plain" | "early" => {
                    let trial = early::solve(
                        &s,
                        &cube,
                        if arm == "early" {
                            ranker.as_ref()
                        } else {
                            None
                        },
                        budget,
                    )?;
                    let [a, b, c, d] = trial.times;
                    (
                        trial.moves,
                        trial.prefix,
                        trial.paid,
                        format!(
                            "{}\t{}\t{}\t{}\t{}\t{}\t{a:.2}\t{b:.2}\t{c:.2}\t{d:.2}",
                            trial.staged,
                            trial.branches,
                            trial.productive,
                            trial.roots,
                            trial.late,
                            trial.checked
                        ),
                    )
                }
                _ => return Err("unknown method".into()),
            };
            let mut check = cube;
            check.apply_seq(&word);
            if !check.is_solved() {
                return Err("unsolved cube".into());
            }
            let ms = 1000. * now.elapsed().as_secs_f64();
            writeln!(
                out,
                "{}\t{arm}\t{}\t{ms:.3}\t{first}\t{paid}\t{stats}\t{line}\t{}",
                i + 1,
                word.len(),
                format_moves(&word)
            )?;
            out.flush()?;
            eprintln!(
                "{} {arm} {} {ms:.0} {paid} {:.2}",
                i + 1,
                word.len(),
                start.elapsed().as_secs_f64()
            );
        }
        arms.rotate_left(1);
    }
    Ok(())
}
