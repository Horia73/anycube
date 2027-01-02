//! finish MEGABYTES SECONDS TIMES FILE...: the smallest total of lists of 3x3x3 cubes with costs,
//! or the shortest solution of each cube of a file of scrambles (.txt).
//! FILE: "L3C1", u32 n, n x i32 cost, n x 54 stickers 0..5 in the order U R F D L B.
use anycube::{c3::{C3, T3}, cube::parse_moves, far3::Far3, finish3::{Finish3, Reader}, two3::Two3};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Seconds of processor time, divided by the threads.
fn cpu() -> f64 {
    extern "C" { fn clock() -> u64; }
    unsafe { clock() as f64 * 1e-6 / rayon::current_num_threads() as f64 }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (megabytes, seconds, times): (usize, f64, usize) = (a[0].parse().unwrap(), a[1].parse().unwrap(), a[2].parse().unwrap());
    let t3 = T3::new();
    let now = Instant::now();
    let far = Far3::load(&t3, megabytes);
    let two = (std::env::var("NO_TRIES").is_err()).then(|| Two3::load(&t3));
    far.warm();
    if let Some(t) = &two { t.warm(); }
    eprintln!("tables in memory after {:.1} s", now.elapsed().as_secs_f64());
    let finish = Finish3 { t3: &t3, far: &far, two: two.as_ref() };
    let (reader, threads) = (Reader::new(3), rayon::current_num_threads());
    let mut all = Vec::new();
    for f in a[3..].iter().filter(|f| f.ends_with(".txt")) {
        for (i, line) in std::fs::read_to_string(f).unwrap().lines().filter(|l| !l.is_empty()).enumerate() {
            let cube = parse_moves(line).unwrap().iter().fold(C3::identity(), |c, &m| c.mul(t3.turn(m as usize)));
            let (now, from) = (Instant::now(), cpu());
            let (moves, proven) = finish.optimal(&cube, (seconds > 0.0).then(|| now + Duration::from_secs_f64(seconds))).unwrap();
            let (s, cpu) = (now.elapsed().as_secs_f64(), cpu() - from);
            assert_eq!(moves.iter().fold(cube, |c, &m| c.mul(t3.turn(m as usize))), C3::identity());
            println!("cube {i} {}{} {s:.3} s, {cpu:.3} s of each thread", moves.len(), if proven { "" } else { "?" });
            all.push(cpu);
        }
    }
    for f in a[3..].iter().filter(|f| !f.ends_with(".txt")) {
        let b = std::fs::read(f).unwrap();
        assert_eq!(&b[..4], b"L3C1");
        let n = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let read = Instant::now();
        let list: Vec<(C3, u8)> = (0..n).into_par_iter().with_min_len(1024).map(|i| {
            let cost = i32::from_le_bytes(b[8 + 4 * i..][..4].try_into().unwrap());
            (reader.read(&b[8 + 4 * n + 54 * i..][..54]).expect("a cube"), cost as u8)
        }).collect();
        let read = read.elapsed().as_secs_f64();
        for _ in 0..times {
            let (now, from) = (Instant::now(), cpu());
            let deadline = (seconds > 0.0).then(|| now + Duration::from_secs_f64(seconds));
            let r = finish.best(&list, threads, deadline, &AtomicBool::new(false)).expect("a solvable cube");
            let (s, cpu) = (now.elapsed().as_secs_f64(), cpu() - from);
            assert_eq!(r.moves.iter().fold(list[r.index].0, |c, &m| c.mul(t3.turn(m as usize))), C3::identity());
            assert_eq!(list[r.index].1 as usize + r.moves.len(), r.total);
            println!("{} {}{} {} {:.3} s, {cpu:.3} s of each thread, {n} cubes read in {read:.3}", f.rsplit('/').next().unwrap(), r.total, if r.least { "" } else { "?" }, r.index, s);
            all.push(cpu);
        }
    }
    all.sort_by(f64::total_cmp);
    println!("{} lists, time of each thread: mean {:.3} s, half within {:.3}, nine of ten within {:.3}, at most {:.3}", all.len(), all.iter().sum::<f64>() / all.len() as f64, all[all.len() / 2], all[all.len() * 9 / 10], all[all.len() - 1]);
}
