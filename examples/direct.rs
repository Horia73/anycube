//! How far from solved a cube may be for the straight way back: N SEARCHES COUNT MOVES...
use anycube::{cuben::Geometry, direct::Direct};
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
    let (g, turns) = (Geometry::new(a[0]), 18 * (a[0] / 2));
    let d = Direct::new(&g);
    let mut x = 88172645463325252u64;
    let mut below = |n: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 20) as usize % n };
    for &many in &a[3..] {
        let (mut found, mut moves, mut pairs, mut longer, mut shortest, mut most, mut told) = (0, 0, 0, 0, 0, 0f64, 0);
        let begun = Instant::now();
        for _ in 0..a[2] {
            let (mut f, mut last) = (g.solved(), 9);
            for _ in 0..many {
                let m = loop { let m = below(turns); if m / 3 % 3 != last { break m } };
                last = m / 3 % 3;
                g.apply(&mut f, m);
            }
            let p = d.count(&f);
            pairs += p;
            told += (p >= 9 * a[0] * (a[0] - 1)) as usize;
            let t = Instant::now();
            if let Some((w, whole)) = d.solve(&f, a[1]) {
                g.apply_seq(&mut f, &w);
                assert!(g.is_solved(&f));
                (found, moves, longer, shortest) = (found + 1, moves + w.len(), longer + (w.len() > many) as usize, shortest + whole as usize);
            }
            most = most.max(t.elapsed().as_secs_f64());
        }
        println!("{} after {many}, {} searches: {found} of {}, mean {:.2}, {longer} longer, {shortest} proven, {told} not tried, {:.0} pairs of {}, {:.3} s, most {most:.3}", a[0], a[1], a[2],
            moves as f64 / found.max(1) as f64, pairs as f64 / a[2] as f64, 10 * a[0] * (a[0] - 1), begun.elapsed().as_secs_f64() / a[2] as f64);
    }
}
