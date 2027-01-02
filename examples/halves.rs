//! Whole 4x4x4 cubes with the network: halves CUBES.bin NET.net[,NET2.net...] [w=65536 first=0 count=32 slack=4 ways=400000 ms=0 over=1.35 mix=0.4 side=0 ramp=1 full=0 near=5]
use anycube::neural::{beam::*, four::*, net::*, Engine};
use anycube::{far3::Far3, finish3::Finish3, two3::Two3};
use std::{sync::atomic::AtomicBool, time::{Duration, Instant}};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let value = |name: &str, d: f64| a.iter().find_map(|x| x.strip_prefix(name)?.strip_prefix('=')?.parse().ok()).unwrap_or(d);
    let number = |name: &str, d: usize| value(name, d as f64) as usize;
    let cubes = std::fs::read(&a[1]).unwrap();
    // With more networks than one: a search with each, and all their reduced cubes together.
    let nets: Vec<Net> = a[2].split(',').map(|n| Net::read(&std::fs::read(n).unwrap()).unwrap()).collect();
    let (width, first, count, patience) = (number("w", 65536), number("first", 0), number("count", 32), number("ms", 0));
    let effort = Effort { width, slack: number("slack", 4), ways: number("ways", 400_000), over: value("over", 1.35) as f32, mix: value("mix", 0.4) as f32, side: value("side", 0.0) as f32, ramp: value("ramp", 1.0) as f32, full: number("full", 0) };
    let t3 = anycube::c3::T3::new();
    let (far, two) = (Far3::load(&t3, anycube::far3::usual()), Two3::load(&t3));
    far.warm();
    two.warm();
    let finish = Finish3 { t3: &t3, far: &far, two: Some(&two) };
    let t = Instant::now();
    // The widest level.
    let most = (width as f64 * value("ramp", 1.0).powi(-(number("full", 0).saturating_sub(3) as i32)).clamp(1.0, 64.0)) as usize;
    let fours: Vec<Four> = nets.iter().map(|net| Four::new(net, Engine::open(net, most + 64).unwrap(), number("near", 5))).collect();
    println!("ready in {:.2} s", t.elapsed().as_secs_f64());
    let g = anycube::cuben::Geometry::new(4);
    let (mut whole, mut low, mut sum, mut time) = (Vec::new(), 0, 0.0, [0.0; 2]);
    for f in cubes.chunks_exact(96).skip(first).take(count) {
        let (t, mut trace) = (Instant::now(), Trace::default());
        let mut many: Vec<(Vec<Path>, Vec<Reduced>)> = fours.iter().map(|four| four.reduce(f, &effort, &mut trace).unwrap()).collect();
        // The cheapest of each, and which search it is from.
        let mut first = std::collections::HashMap::new();
        for (k, (_, all)) in many.iter().enumerate() {
            for (i, r) in all.iter().enumerate() {
                let at = first.entry(anycube::neural::puzzle::small_hash(&r.small)).or_insert((r.cost, k, i));
                if r.cost < at.0 { *at = (r.cost, k, i); }
            }
        }
        let mut from: Vec<(u8, usize, usize)> = first.into_values().collect();
        from.sort_unstable();
        let all: Vec<Reduced> = from.iter().map(|&(_, k, i)| many[k].1[i]).collect();
        let s = t.elapsed().as_secs_f64();
        let list: Vec<_> = all.iter().map(|r| (r.small, r.cost)).collect();
        let best = finish.best(&list, rayon::current_num_threads(), (patience > 0).then(|| Instant::now() + Duration::from_millis(patience as u64)), &AtomicBool::new(false)).unwrap();
        let end = t.elapsed().as_secs_f64() - s;
        let mut by = std::collections::BTreeMap::new();
        all.iter().for_each(|r| *by.entry(r.cost).or_insert(0) += 1);
        let x = five_expected(all.iter().map(|r| r.cost));
        println!("{}{} {x:.2} {s:.2} s + {end:.2} cubes {} asked {} clock {:.2?} ways {:?} reduced {by:?}", best.total, if best.least { "" } else { "?" }, all.len(), trace.asked, trace.clock, trace.ways);
        let search = from[best.index].1;
        let mut word = fours[search].word(&all[best.index], &many.swap_remove(search).0);
        word.extend(best.moves.iter().map(|&m| m as usize));
        assert_eq!(word.len(), best.total);
        let mut y = f.to_vec();
        g.apply_seq(&mut y, &word);
        assert!(y.chunks(16).all(|face| face.iter().all(|&c| c == face[0])), "not solved");
        low += all[0].cost as usize; sum += x; time[0] += s; time[1] += end; whole.push(best.total);
    }
    let n = whole.len() as f64;
    println!("{n} cubes, reduced {:.2}, whole expected {:.3}, whole {:.3}, {:.2} s + {:.2} s each: {whole:?}", low as f64 / n, sum / n, whole.iter().sum::<usize>() as f64 / n, time[0] / n, time[1] / n);
}

fn five_expected(costs: impl Iterator<Item = u8>) -> f64 {
    anycube::neural::five::expected(costs)
}
