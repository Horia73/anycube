//! Check saved native 4x4x4 words against the original indexed stickers.
//! Does not construct a solver or load any search tables.
use anycube::cuben::Geometry;
use std::fs;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let states = fs::read_to_string(args.next().ok_or("expected the indexed input file")?)
        .map_err(|e| e.to_string())?;
    let g = Geometry::new(4);
    let mut best = Vec::<usize>::new();
    for path in args {
        let data = fs::read_to_string(&path).map_err(|e| format!("{path} {e}"))?;
        let mut lines = data.lines();
        let header: Vec<_> = lines.next().ok_or("missing header")?.split('\t').collect();
        let column = |name| {
            header
                .iter()
                .position(|&s| s == name)
                .ok_or_else(|| format!("missing {name}"))
        };
        let (case, word, prefix, ending) = (
            column("case")?,
            column("native_word")?,
            column("prefix")?,
            column("ending")?,
        );
        let total = column("native").or_else(|_| column("exact_pass"))?;
        let mut inputs = states.lines();
        let mut lengths = Vec::new();
        for (i, row) in lines.enumerate() {
            let fields: Vec<_> = row.split('\t').collect();
            let mut input = inputs.next().ok_or("too few states")?.split_whitespace();
            let index = input.next().and_then(|s| s.parse::<usize>().ok());
            let mut cube = g.from_string(input.next().ok_or("missing stickers")?)?;
            if fields.len() != header.len()
                || input.next().is_some()
                || index != Some(i)
                || fields[case].parse::<usize>() != Ok(i)
            {
                return Err(format!("{path} unexpected row {i}"));
            }
            let number = |j: usize| {
                fields[j]
                    .parse::<usize>()
                    .map_err(|_| format!("{path} invalid count on row {i}"))
            };
            let moves = g.parse_moves(fields[word])?;
            g.apply_seq(&mut cube, &moves);
            if !g.is_solved(&cube)
                || moves.len() != fields[word].split_whitespace().count()
                || number(prefix)?.checked_add(number(ending)?) != Some(moves.len())
                || number(total)? != moves.len()
            {
                return Err(format!("{path} invalid solution on row {i}"));
            }
            lengths.push(moves.len());
        }
        if lengths.is_empty() || (!best.is_empty() && lengths.len() != best.len()) {
            return Err(format!("{path} missing or mismatched rows"));
        }
        println!(
            "{path} verified {} words, mean {:.3}",
            lengths.len(),
            mean(&lengths)
        );
        if best.is_empty() {
            best = lengths;
        } else {
            for (prev, len) in best.iter_mut().zip(lengths) {
                *prev = (*prev).min(len);
            }
        }
    }
    if best.is_empty() {
        return Err("expected at least one result file".into());
    }
    println!("mean of the shortest verified words {:.3}", mean(&best));
    Ok(())
}

fn mean(values: &[usize]) -> f64 {
    values.iter().sum::<usize>() as f64 / values.len() as f64
}
