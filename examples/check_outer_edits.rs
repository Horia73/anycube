//! Bound or improve an edited 4x4 reduction after any number of outer turns.
//! Input from four_edits.py --tsv. Replay the prefix independently of Python.
use anycube::big2::Big2;
use anycube::c3::{C3, T3};
use anycube::cube::{format_moves, parse_moves, perm_parity, Cube};
use anycube::opt3::{Opt3, Outcome};
use rayon::prelude::*;
use std::io::{self, BufRead};
use std::sync::atomic::AtomicI64;

fn reduced(start: Cube, prefix: &[u8]) -> Option<C3> {
    let mut x = start;
    x.apply_seq(prefix);
    let r = C3::from_cube(&x.with_home_centres()?)?;
    (r.eo.iter().sum::<u8>() % 2 == 0 && perm_parity(&r.cp) == perm_parity(&r.ep)).then_some(r)
}

fn check(opt: &Opt3, line: &str, nodes: i64) -> String {
    let v: Vec<_> = line.split('\t').collect();
    let [id, number, best, scramble, prefix] = v[..] else {
        panic!("expected five columns")
    };
    let best = best.parse::<usize>().unwrap();
    let mut start = Cube::from_moves(&parse_moves(scramble).unwrap());
    let mut word = parse_moves(prefix).unwrap();
    let root = opt.prepare(&reduced(start, &word).expect("invalid reduction"));
    assert!(best > word.len() && best - word.len() <= 32);
    let limit = best - word.len() - 1;
    let (status, solution) = match opt.solve(&root, 0, limit, &AtomicI64::new(nodes)) {
        Outcome::None => ("excluded", String::new()),
        Outcome::Aborted => ("unknown", String::new()),
        Outcome::Solved(tail) => {
            word.extend(tail);
            start.apply_seq(&word);
            assert!(start.is_solved() && word.len() < best);
            ("improved", format_moves(&word))
        }
    };
    format!("{id}\t{number}\t{limit}\t{status}\t{solution}")
}

fn main() {
    let nodes = std::env::args()
        .nth(1)
        .map(|s| s.parse::<i64>().unwrap())
        .unwrap_or(i64::MAX);
    assert!(nodes > 0);
    let t = T3::new();
    let big = Big2::load(&t);
    let opt = Opt3::new(&t, &big);
    let lines = io::stdin()
        .lock()
        .lines()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    println!("case\tcandidate\tlimit\tstatus\tword");
    for batch in lines.chunks(32) {
        let answers: Vec<_> = batch
            .par_iter()
            .map(|line| check(&opt, line, nodes))
            .collect();
        for row in answers {
            println!("{row}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_requires_a_reduction() {
        let scramble = Cube::from_moves(&parse_moves("R Fw").unwrap());
        assert!(reduced(scramble, &[]).is_none());
        let r = reduced(scramble, &parse_moves("Fw'").unwrap()).unwrap();
        assert_eq!(
            r,
            C3::from_cube(&Cube::from_moves(&parse_moves("R").unwrap())).unwrap()
        );
    }
}
