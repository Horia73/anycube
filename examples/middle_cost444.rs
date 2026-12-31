//! Price both endpoints of shortened G2 witnesses under identical outer search.
use anycube::c3::C3;
use anycube::cube::{format_moves, parse_moves, Cube};
use anycube::solver::Solver;
use anycube::two3::Effort;
use std::io::{BufWriter, Write};

fn apply(mut x: Cube, word: &[u8]) -> Cube {
    x.apply_seq(word);
    x
}

fn price(solver: &Solver, x: Cube, path: &[u8]) -> Vec<u8> {
    assert!(path.iter().all(|&m| m < 18 || m % 3 == 1));
    let end = apply(x, path);
    let pos = C3::from_cube(&end.with_home_centres().expect("centres")).expect("pairs");
    let word = solver.two.solve(&solver.t3, &pos, Effort::FAST);
    assert!(word.iter().all(|&m| m < 18));
    assert!(apply(end, &word).is_solved());
    word
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let bank = std::fs::read_to_string(args.next().expect("training TSV"))?;
    let data = std::fs::read_to_string(args.next().expect("labels TSV"))?;
    let mut refs = bank.lines();
    let mut labels = data.lines();
    assert_eq!(refs.next(), Some("case\tfacelets\tsingle\tsingle_word"));
    assert_eq!(
        labels.next(),
        Some("case\tq\tbefore\tlower\toptimal\tmoves\troot\tword")
    );
    let solver = Solver::new();
    let mut out = BufWriter::new(std::io::stdout().lock());
    writeln!(
        out,
        "case\tq\tbefore\tafter\told_middle\told_finish\tnew_finish\told_total\tnew_total"
    )?;
    for (i, line) in labels.enumerate() {
        let w: Vec<_> = line.split('\t').collect();
        let r: Vec<_> = refs
            .next()
            .expect("missing source row")
            .split('\t')
            .collect();
        assert_eq!(r.len(), 4);
        assert_eq!(w.len(), 8);
        assert_eq!(w[0], r[0]);
        assert_eq!(w[0].parse::<usize>()?, i + 1);
        let source = Cube::from_facelets(r[1])?;
        source.validate()?;
        let full = parse_moves(r[3])?;
        assert_eq!(full.len(), r[2].parse::<usize>()?);
        assert!(apply(source, &full).is_solved());
        let q = full
            .iter()
            .rposition(|&m| m >= 18 && m % 3 != 1)
            .map_or(0, |k| k + 1);
        let last = full.iter().rposition(|&m| m >= 18).map_or(0, |k| k + 1);
        let root = apply(source, &full[..q]);
        assert_eq!(root, Cube::from_facelets(w[6])?);
        let old = &full[q..last];
        let new = parse_moves(w[7])?;
        assert_eq!(q, w[1].parse::<usize>()?);
        assert_eq!(old.len(), w[2].parse::<usize>()?);
        assert_eq!(w[4], "1");
        assert_eq!(w[3], w[5]);
        assert_eq!(new.len(), w[5].parse::<usize>()?);
        assert!(new.len() <= old.len());
        if new.len() == old.len() {
            assert_eq!(old, new);
            continue;
        }
        let a = price(&solver, root, old);
        let b = price(&solver, root, &new);
        writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            i + 1,
            q,
            old.len(),
            new.len(),
            format_moves(old),
            format_moves(&a),
            format_moves(&b),
            q + old.len() + a.len(),
            q + new.len() + b.len()
        )?;
    }
    assert!(refs.next().is_none(), "extra source cases");
    out.flush()?;
    Ok(())
}
