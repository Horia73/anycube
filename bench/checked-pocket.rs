// Compare the public, in-process 2x2x2 API in two release builds.
// Arguments are the input kind (moves, stickers or core) and the output file for exact replay comparison.
use anycube::{
    api::{self, Input, Mode},
    cuben::Geometry,
};
use std::{env, fs, hint::black_box, time::Instant};

fn main() {
    let args: Vec<_> = env::args().collect();
    assert!(args.len() == 3 && matches!(args[1].as_str(), "moves" | "stickers" | "core"));
    if args[1] == "core" {
        return core(&args[2]);
    }
    let stickers = args[1] == "stickers";
    let geometry = Geometry::new(2);
    let scrambles = fs::read_to_string("bench/scrambles222-100.txt").unwrap();
    let cases: Vec<_> = scrambles
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            if stickers {
                let cube = api::check(2, Input::Moves(line), 2).unwrap();
                geometry.to_string(&cube.facelets)
            } else {
                line.to_owned()
            }
        })
        .collect();
    let solve = |case: &str| {
        let input = if stickers {
            Input::Facelets(case)
        } else {
            Input::Moves(case)
        };
        api::solve(&api::check(2, input, 2).unwrap(), Mode::Normal).unwrap()
    };

    let mut words = String::new();
    for case in &cases {
        words.push_str(&solve(case).solution);
        words.push('\n');
    }
    fs::write(&args[2], words).unwrap();
    let repetitions = 240;
    let start = Instant::now();
    for _ in 0..repetitions {
        for case in &cases {
            black_box(solve(black_box(case)));
        }
    }
    let micros = start.elapsed().as_secs_f64() * 1e6 / (repetitions * cases.len()) as f64;
    println!("{micros:.4}");
}

// Exclude input parsing, verification and loading. Print CPU and wall
// microseconds for one solve. Vary the working set with a file on stdin.
fn core(output: &str) {
    use anycube::c2::T2;
    use anycube::clock::cpu_ms;
    use anycube::cube::{format_moves, parse_moves, Cube};

    let table = T2::load();
    let g = Geometry::new(2);
    let mut cases = Vec::new();
    let mut words = String::new();
    for line in std::io::stdin().lines() {
        let line = line.unwrap();
        let cube = Cube::from_moves(&parse_moves(&line).unwrap());
        let solution = format_moves(&table.solve(&cube));
        let mut f = g.solved();
        for word in [&line, &solution] {
            g.apply_seq(&mut f, &g.parse_moves(word).unwrap());
        }
        assert!(g.is_solved(&f));
        words.push_str(&solution);
        words.push('\n');
        cases.push(cube);
    }
    assert!(!cases.is_empty());
    fs::write(output, words).unwrap();
    let repetitions = 128;
    let start = Instant::now();
    let cpu = cpu_ms();
    for _ in 0..repetitions {
        for case in &cases {
            black_box(table.solve(black_box(case)));
        }
    }
    let n = (cases.len() * repetitions) as f64;
    let cpu = (cpu_ms() - cpu) * 1e3 / n;
    let wall = start.elapsed().as_secs_f64() * 1e6 / n;
    println!("{cpu:.4}\t{wall:.4}");
}
