//! Replay the 4x4 training and calibration words with independent cubie coordinates.
use anycube::c3::C3;
use anycube::cube::{parse_moves, perm_parity, Cube};

fn main() {
    let paths = std::env::args().skip(1);
    assert!(paths.len() > 0, "pass one or more teacher TSVs");
    for path in paths {
        let data = std::fs::read_to_string(&path).unwrap();
        let mut lines = data.lines();
        let middle = match lines.next() {
            Some("case\tq\tbefore\tlower\toptimal\tmoves\troot\tword") => true,
            Some("case\tmoves\tseconds\tattempts\troot\tword") => false,
            _ => panic!("unrecognised header in {path}"),
        };
        let mut checked = 0;
        let mut missing = 0;
        for (i, line) in lines.enumerate() {
            let row = line.split('\t').collect::<Vec<_>>();
            assert_eq!(row.len(), if middle { 8 } else { 6 });
            let number = |j: usize| row[j].parse::<usize>().unwrap();
            assert_eq!(number(0), i + 1);
            let mut cube = Cube::from_facelets(row[row.len() - 2]).unwrap();
            cube.validate().unwrap();
            let word = parse_moves(row[row.len() - 1]).unwrap();
            if middle {
                assert!(word.iter().all(|&m| m < 18 || m % 3 == 1));
                assert!(number(3) <= word.len() && word.len() <= number(2));
                assert_eq!(number(4), usize::from(number(3) == word.len()));
                assert_eq!(number(5), word.len());
            } else if row[1].is_empty() {
                assert!(word.is_empty());
                missing += 1;
                continue;
            } else {
                assert_eq!(number(1), word.len());
            }
            cube.apply_seq(&word);
            if !middle {
                assert!(cube.is_solved(), "full case {}", i + 1);
            }
            let reduced = C3::from_cube(&cube.with_home_centres().unwrap()).unwrap();
            assert_eq!(reduced.co.iter().sum::<u8>() % 3, 0);
            assert_eq!(reduced.eo.iter().sum::<u8>() % 2, 0);
            assert_eq!(perm_parity(&reduced.cp), perm_parity(&reduced.ep));
            checked += 1;
        }
        assert!(checked + missing > 0);
        println!("{path} — {checked} checked, {missing} missing");
    }
}
