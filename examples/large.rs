//! Cubes of 6x6x6 and up: random positions, and the solvers on them.
//! large make N COUNT SEED OUT.bin   positions after 200 N random turns of any width, a byte a sticker
//! large entry N CUBES.bin OUT.txt classic|neural fast|normal|deep [first= count=]   lengths of the steps, moves, seconds, the word
//! large middle N CUBES.bin OUT.txt AXES.net RING.net MERGE.net[,MERGE.net] [first= count= net= own= last= block= join= ring= tries= starts= slack0= slack1= words= parts= keep= width= many=]
//!                                   the same by the middle that grows, with settings of its own; the last five for every cube with further layers
use anycube::cuben::Geometry;
use anycube::neural::{middle::*, net::*};
use anycube::{far3::Far3, finish3::Finish3, two3::Two3};
use std::{io::Write, time::Instant};

/// Solves some of the cubes, writes a line for each and says what they come to. `solve`: the word and a text about it.
fn run(a: &[String], g: &Geometry, mut solve: impl FnMut(&[u8]) -> (Vec<usize>, String)) {
    let (cubes, mut out) = (std::fs::read(&a[3]).unwrap(), std::fs::File::create(&a[4]).unwrap());
    let (mut sum, mut secs, mut count) = (0, 0.0, 0);
    for (i, f) in cubes.chunks_exact(6 * g.n * g.n).enumerate().skip(value(a, "first", 0.0) as usize).take(value(a, "count", 10.0) as usize) {
        let t = Instant::now();
        let (word, text) = solve(f);
        let s = t.elapsed().as_secs_f64();
        let mut y = f.to_vec();
        g.apply_seq(&mut y, &word);
        assert!(g.is_solved(&y), "not solved");
        let names: Vec<String> = word.iter().map(|&m| g.move_name(m)).collect();
        writeln!(out, "{i}\t{}\t{s:.2}\t{text}\t{}", word.len(), names.join(" ")).unwrap();
        eprintln!("cube {i}: {} in {s:.1} s: {text}", word.len());
        (sum, secs, count) = (sum + word.len(), secs + s, count + 1);
    }
    println!("{}: {count} cubes, mean {:.2}, {:.2} s each", g.n, sum as f64 / count as f64, secs / count as f64);
}

fn value(a: &[String], name: &str, d: f64) -> f64 {
    a.iter().find_map(|x| x.strip_prefix(name)?.strip_prefix('=')?.parse().ok()).unwrap_or(d)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[2].parse().unwrap();
    let g = Geometry::new(n);
    let t = Instant::now();
    match a[1].as_str() {
        "make" => {
            let (count, mut seed) = (a[3].parse::<usize>().unwrap(), a[4].parse::<u64>().unwrap().wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ n as u64);
            let mut draw = |m: usize| {
                seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = seed;
                z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ z >> 31) % m as u64) as usize
            };
            let mut out = Vec::new();
            for _ in 0..count {
                let mut f = g.solved();
                for _ in 0..200 * n {
                    g.apply(&mut f, draw(g.move_count()));
                }
                out.extend(f);
            }
            std::fs::write(&a[5], out).unwrap();
        }
        "entry" => {
            use anycube::api::{check::{check, Input}, solve::{load_for, solve_with, Engine, Mode}};
            let (engine, mode) = (Engine::parse(&a[5]).unwrap(), Mode::parse(&a[6]).unwrap());
            load_for(n, engine, mode);
            eprintln!("ready in {:.1} s", t.elapsed().as_secs_f64());
            run(&a, &g, |f| {
                let cube = check(n, Input::Facelets(&g.to_string(f)), 64).unwrap();
                let x = solve_with(&cube, engine, mode).unwrap();
                let parts: Vec<String> = x.parts.iter().map(|p| format!("{} {}", p.0, p.1)).collect();
                (x.moves, format!("{} {}", x.engine.name(), parts.join(", ")))
            });
        }
        "middle" => {
            let set = |name: &str, x: &mut usize| *x = value(&a, name, *x as f64) as usize;
            let mut e = Effort::of(n, value(&a, "net", 1.0), value(&a, "own", 1.0), value(&a, "last", 0.5));
            set("block", &mut e.block);
            set("join", &mut e.join);
            set("ring", &mut e.ring);
            set("tries", &mut e.tries);
            set("starts", &mut e.starts);
            set("slack0", &mut e.slack[0]);
            set("slack1", &mut e.slack[1]);
            for f in e.further.iter_mut().flatten() {
                set("words", &mut f.words);
                set("parts", &mut f.parts);
                set("keep", &mut f.strips.keep);
                set("width", &mut f.strips.width);
                set("many", &mut f.strips.many);
            }
            eprintln!("{e:?}");
            let t3 = anycube::c3::T3::new();
            let (far, two) = (Far3::load(&t3, anycube::far3::usual()), Two3::load(&t3));
            far.warm();
            two.warm();
            let finish = Finish3 { t3: &t3, far: &far, two: Some(&two) };
            let nets: Vec<Net> = a[5..8].iter().flat_map(|x| x.split(',')).map(|p| Net::read(&std::fs::read(p).unwrap()).unwrap()).collect();
            let mut middle = Middle::new(&nets[0], &nets[1], &e).unwrap();
            nets[2..].iter().for_each(|net| middle.learn(net).unwrap());
            eprintln!("ready in {:.1} s", t.elapsed().as_secs_f64());
            run(&a, &g, |f| {
                let (word, said) = middle.solve(&g, f, &e, &finish).unwrap();
                let mut before = 0;
                let steps: Vec<String> = said.steps.iter().map(|d| {
                    let own = d.turns - std::mem::replace(&mut before, d.turns);
                    format!("{} {} {own} ({:.1})", d.what, d.size, d.seconds)
                }).collect();
                (word, format!("{}; asked {}", steps.join(", "), said.asked))
            });
        }
        _ => panic!("make, entry or middle"),
    }
}
