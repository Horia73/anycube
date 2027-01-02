//! Whole 5x5x5 cubes: lengths up to the reduced cube, what the 3x3x3 left would bring on average, the real total, seconds.
//! five CUBES.bin AXES.net RING.net [w1=65536 w2=65536 first=0 count=32 starts=100000 ways=400000 ms=0 slack1=3 slack2=5 over1= over2= mix1= mix2= side1= side2= sight=0 ramp1= ramp2= full1= full2=]
use anycube::neural::{beam::*, five::*, net::*, Engine};
use anycube::{far3::Far3, finish3::Finish3, two3::Two3};
use std::{sync::atomic::AtomicBool, time::{Duration, Instant}};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let value = |name: &str, d: f64| a.iter().find_map(|x| x.strip_prefix(name)?.strip_prefix('=')?.parse().ok()).unwrap_or(d);
    let number = |name: &str, d: usize| value(name, d as f64) as usize;
    let read = |p: &str| Net::read(&std::fs::read(p).unwrap()).unwrap();
    let (cubes, axes, ring) = (std::fs::read(&a[1]).unwrap(), read(&a[2]), read(&a[3]));
    let (w1, w2, first, count, starts) = (number("w1", 65536), number("w2", 65536), number("first", 0), number("count", 32), number("starts", 100_000));
    let t = Instant::now();
    let t3 = anycube::c3::T3::new();
    let (far, two) = (Far3::load(&t3, anycube::far3::usual()), Two3::load(&t3));
    far.warm();
    two.warm();
    let (limit, patience) = (number("ways", 400_000), number("ms", 0));
    let finish = Finish3 { t3: &t3, far: &far, two: Some(&two) };
    // The widest level of each search.
    let most = |w: usize, k: &str, first: usize| (w as f64 * value(&format!("ramp{k}"), 1.0).powi(-(number(&format!("full{k}"), 0).saturating_sub(first) as i32)).clamp(1.0, 64.0)) as usize;
    let engines = [Engine::open(&axes, most(w1, "1", 3) + 64).unwrap(), Engine::open(&ring, most(w2, "2", 15) + starts).unwrap()];
    let five = Five::new(&axes, &ring, engines);
    println!("ready in {:.2} s", t.elapsed().as_secs_f64());
    let e = Effort { axes_width: w1, ring_width: w2, starts, ways: [1_000_000, limit], slack: [number("slack1", 3), number("slack2", 5)], over: [value("over1", 1.35) as f32, value("over2", 1.35) as f32], mix: [value("mix1", 0.4) as f32, value("mix2", 0.4) as f32], side: [value("side1", 0.0) as f32, value("side2", 0.0) as f32], sight: value("sight", 0.0) as f32, ramp: [value("ramp1", 1.0) as f32, value("ramp2", 1.0) as f32], full: [number("full1", 0), number("full2", 0)], begin: 40 };
    let (mut sum, mut low, mut time, mut n, mut whole) = (0.0, 0, [0.0; 2], 0, Vec::new());
    for f in cubes.chunks_exact(150).skip(first).take(count) {
        let odd = anycube::c5::Cube5::from_facelets(f).unwrap().c4.wing_parity() == 1;
        let t = Instant::now();
        let (mut t1, mut t2) = (Trace::default(), Trace::default());
        let (one, begins) = five.first(f, odd, &e, &t3, &mut t1).unwrap();
        let s1 = t.elapsed().as_secs_f64();
        let (second, all) = five.second(&begins, &e, &t3, &mut t2).unwrap();
        let s = t.elapsed().as_secs_f64();
        let list: Vec<_> = all.iter().map(|r| (r.small, r.cost)).collect();
        let best = finish.best(&list, rayon::current_num_threads(), (patience > 0).then(|| Instant::now() + Duration::from_millis(patience as u64)), &AtomicBool::new(false)).unwrap();
        let end = t.elapsed().as_secs_f64() - s;
        let count = |it: Box<dyn Iterator<Item = u8>>| { let mut c = std::collections::BTreeMap::new(); it.for_each(|x| *c.entry(x).or_insert(0) += 1); c };
        let x = expected(all.iter().map(|r| r.cost));
        println!("{}{} {x:.2} {s:.2} s + {end:.2} (first {s1:.2}) cubes {} asked {} {} clock {:.2?} {:.2?}\n   ways {:?}\n   begins {:?} reduced {:?}", best.total, if best.least { "" } else { "?" }, all.len(), t1.asked, t2.asked, t1.clock, t2.clock, t2.ways, count(Box::new(begins.iter().map(|b| b.cost))), count(Box::new(all.iter().map(|r| r.cost))));
        // The whole word on the stickers.
        let g = anycube::cuben::Geometry::new(5);
        let mut word = five.word(&all[best.index], &one, &second);
        word.extend(best.moves.iter().map(|&m| m as usize));
        assert_eq!(word.len(), best.total);
        let mut y = f.to_vec();
        g.apply_seq(&mut y, &word);
        assert!(y.chunks(25).all(|face| face.iter().all(|&c| c == face[0])), "not solved");
        sum += x; low += all[0].cost as usize; time[0] += s; time[1] += end; n += 1; whole.push(best.total);
    }
    println!("{n} cubes, reduced {:.2}, whole expected {:.3}, whole {:.3}, {:.2} s + {:.2} s each: {whole:?}", low as f64 / n as f64, sum / n as f64, whole.iter().sum::<usize>() as f64 / n as f64, time[0] / n as f64, time[1] / n as f64);
}
