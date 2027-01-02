//! Every engine of this machine against the answers stored with a network, and its speed: engines ring|axes|halves FILE.net [NAMES, e.g. gpu,both,cpu0]
#[cfg(target_os = "macos")]
use anycube::neural::metal::{Gpu, Runner};
use anycube::neural::both::Both;
use anycube::neural::{cpu, net::*, opencl, puzzle::*, Engine};
#[cfg(target_os = "macos")]
use std::sync::Arc;
use std::time::Instant;

const ROOM: usize = 1 << 16;

/// From the environment, e.g. CHUNK=2048 BESIDE=2 CUTS=8x8/8x4,8x8/8x4,8x8/8x4,8x8/8x4; what is not there as the program would have it.
fn shape(card: &opencl::Card, net: &Net) -> opencl::Shape {
    let read = |name: &str| std::env::var(name).ok();
    let mut s = if read("CUTS").is_some() { opencl::Shape::default() } else { opencl::Shape::of(card, net) };
    if let Some(x) = read("CHUNK") { s.chunk = x.parse().unwrap() }
    if let Some(x) = read("BESIDE") { s.beside = x.parse().unwrap() }
    s.single = read("SINGLE").is_some();
    if let Some(x) = read("CUTS") {
        let two = |x: &str| -> [usize; 2] { let (a, b) = x.split_once('x').unwrap(); [a.parse().unwrap(), b.parse().unwrap()] };
        let all: Vec<_> = x.split(',').map(|c| { let (i, g) = c.split_once('/').unwrap(); opencl::Cut { item: two(i), group: two(g) } }).collect();
        s.cuts = std::array::from_fn(|i| all[i.min(all.len() - 1)]);
    }
    s
}

fn engines(net: &Net, names: &str) -> Vec<(String, Engine)> {
    let wanted = |n: &str| names.is_empty() || names.split(',').any(|x| x == n);
    let own = || cpu::Runner::new(net, 1, 0).unwrap().into_worker();
    let mut all = Vec::new();
    #[cfg(target_os = "macos")]
    if let Some(gpu) = Gpu::open().map(Arc::new) {
        let card = || Engine::Gpu(Runner::new(gpu.clone(), net, ROOM).unwrap());
        if wanted("gpu") { all.push((format!("gpu: {}", gpu.name), card())) }
        if wanted("both") { all.push(("both: the GPU and the processor".into(), Engine::Both(Both::new(card(), own(), net, [2.0, 1.0])))) }
    }
    for (i, card) in opencl::cards().iter().enumerate() {
        if wanted(&format!("cl{i}")) {
            let t = Instant::now();
            match opencl::Runner::new(card, net, ROOM, &shape(card, net), true) {
                Ok(r) => all.push((format!("cl{i}: {} {:?}, ready in {:.2} s", card.name, card.units, t.elapsed().as_secs_f64()), Engine::OpenCl(r))),
                Err(e) => println!("cl{i}: {} {e}", card.name),
            }
        }
        if wanted(&format!("clboth{i}")) {
            let r = opencl::Runner::new(card, net, ROOM, &shape(card, net), false).unwrap();
            all.push((format!("clboth{i}: {} and the processor", card.name), Engine::Both(Both::new(Engine::OpenCl(r), own(), net, [2.0, 1.0]))));
        }
    }
    for way in 0.. {
        let Ok(r) = cpu::Runner::new(net, ROOM, way) else { break };
        if wanted(&format!("cpu{way}")) { all.push((format!("cpu{way}: {}", r.name()), Engine::Cpu(r))) }
    }
    all
}

fn run<P: Puzzle>(p: P, net: &Net, names: &str) {
    let (b, m) = (p.book(), net.shape[4]);
    let (x, y) = (net.get("test.x").bytes(), net.get("test.y").floats());
    let n = y.len() / m;
    let states: Vec<P::State> = x.chunks_exact(x.len() / n).map(|x| p.state(x)).collect();
    println!("shape {:?}, {} threads", net.shape, rayon::current_num_threads());
    for (name, e) in engines(net, names) {
        for (i, w) in e.input().chunks_exact_mut(b.words).enumerate().take(ROOM) { p.show(&states[i % n], w) }
        // Many copies of the states, so that every part of an engine has some.
        let all = 16384 / n * n;
        for _ in 0..3 { e.start(all).unwrap(); e.wait().unwrap(); }
        let gaps = || e.output()[..all * m].iter().zip(y.iter().cycle()).map(|(a, b)| ((a - b).abs(), *b));
        let (gap, near) = (gaps().map(|x| x.0).fold(0f32, f32::max), gaps().filter(|x| x.1 > -6.0).map(|x| x.0).fold(0f32, f32::max));
        print!("{name}: largest gap of log p {gap:.4}, {near:.4} where it matters\n   ");
        for k in [1024usize, 4096, 16384, 65536] {
            let t = Instant::now(); let mut done = 0;
            while t.elapsed().as_secs_f64() < 0.5 { e.start(k).unwrap(); e.wait().unwrap(); done += k }
            print!(" {k}: {:.0}k a second{}", done as f64 / t.elapsed().as_secs_f64() / 1e3, if let Engine::Both(b) = &e { format!(" ({:.2} of it the processor)", b.share()) } else { String::new() });
        }
        println!();
        if let Engine::OpenCl(r) = &e {
            r.spent(); e.start(ROOM).unwrap(); e.wait().unwrap();
            let all = r.spent();
            println!("    one batch of {ROOM}: {:.1} ms on the card: {}", all.iter().map(|x| x.1).sum::<f64>() * 1e3, all.iter().map(|x| format!("{} {:.2}", x.0, x.1 * 1e3)).collect::<Vec<_>>().join(", "));
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let net = Net::read(&std::fs::read(&a[2]).unwrap()).unwrap();
    let names = a.get(3).map_or("", |x| x);
    match a[1].as_str() { "ring" => run(Ring::new(&net), &net, names), "axes" => run(Axes::new(&net), &net, names), _ => run(Halves::new(&net), &net, names) }
}
