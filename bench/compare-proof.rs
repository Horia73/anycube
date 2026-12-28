//! Paired, bounded optimal searches. Run with a scramble file and a depth.
use anycube::big2::Big2;
use anycube::c3::{C3, T3};
use anycube::clock::cpu_ms;
use anycube::cube::{format_moves, parse_moves, Cube};
use anycube::cuben::Geometry;
use anycube::opt3::{Opt3, Outcome, Root};
use anycube::two3::Two3;
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};
use std::time::Instant;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let file = args.next().ok_or("expected a file of 3x3x3 scrambles")?;
    let depth = args
        .next()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n <= 20)
        .ok_or("expected a depth in the range 0..=20")?;
    let lines = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    let t = T3::new();
    let two = Two3::load(&t);
    let big = Big2::load(&t);
    let forward = Opt3::new(&t, &big);
    let reverse = Opt3::new(&t, &big).with_inverse(&two);
    let g = Geometry::new(3);
    let run = |o: &Opt3, root: &Root| {
        let budget = AtomicI64::new(i64::MAX);
        let cpu = cpu_ms();
        let start = Instant::now();
        let result = o.solve(root, 0, depth, &budget);
        let elapsed = start.elapsed().as_micros();
        let used = cpu_ms() - cpu;
        let word = match result {
            Outcome::Solved(w) => Some(w),
            Outcome::None => None,
            Outcome::Aborted => panic!("unlimited probe aborted"),
        };
        (word, i64::MAX - budget.load(Relaxed), elapsed, used)
    };
    let warmup = Cube::from_moves(&parse_moves(
        "R F2 U' L B2 F R2 D' B2 R F L' D2 R2 U2 L B F D2 R'",
    )?);
    let root = forward.prepare(&C3::from_cube(&warmup).unwrap());
    for engine in [&forward, &reverse] {
        run(engine, &root);
    }

    println!("case\tdepth\tresult\tforward_nodes\tinverse_nodes\tforward_us\tinverse_us\tforward_cpu_ms\tinverse_cpu_ms");
    for (i, scr) in lines.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let cube = C3::from_cube(&Cube::from_moves(&parse_moves(scr)?)).ok_or("invalid cube")?;
        let root = forward.prepare(&cube);
        let (a, b) = if i % 2 == 0 {
            (run(&forward, &root), run(&reverse, &root))
        } else {
            let b = run(&reverse, &root);
            (run(&forward, &root), b)
        };
        assert_eq!(a.0, b.0, "searches disagree on case {i}");
        let result = if let Some(word) = a.0 {
            let mut end = g.solved();
            g.apply_seq(&mut end, &g.parse_moves(scr)?);
            g.apply_seq(&mut end, &g.parse_moves(&format_moves(&word))?);
            assert!(g.is_solved(&end));
            word.len().to_string()
        } else {
            format!(">{depth}")
        };
        println!(
            "{i}\t{depth}\t{result}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}",
            a.1, b.1, a.2, b.2, a.3, b.3
        );
    }
    Ok(())
}
