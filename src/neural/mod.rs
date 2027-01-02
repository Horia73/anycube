//! The neural engine: steps of a cube searched with a network that has
//! learned, from cubes turned at random out of the solved ones, which turn
//! leads back.

pub mod beam;
pub mod both;
pub mod chain;
pub mod cpu;
pub mod five;
pub mod four;
mod maps;
pub mod merge;
pub mod middle;
pub mod net;
pub mod opencl;
pub mod puzzle;
pub mod solve;
pub mod strips;
#[cfg(target_os = "macos")]
pub mod metal;

use net::Net;
use puzzle::{Axes, Halves, Puzzle, Ring};
use merge::Merge;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// How far an answer may be from the stored one: logarithms of probabilities that are not tiny, above e^-6.
const GAP: f32 = 0.2;
const TINY: f32 = -6.0;
/// States that an engine is tried with: enough for every part of it to get some.
const TRIED: usize = 4096;
/// What the slower one of a card and the processor must add to the speed of the other: the searches need the processor for themselves.
const WORTH: f64 = 0.15;

/// What the network runs on. There is one for a network: its size does not matter.
#[allow(clippy::large_enum_variant)]
pub enum Engine {
    #[cfg(target_os = "macos")]
    Gpu(metal::Runner),
    OpenCl(opencl::Runner),
    Cpu(cpu::Runner),
    Both(both::Both),
}

/// Which parts of a machine work on a network.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Use {
    Card,
    Own,
    Both,
}

impl Use {
    /// What `ANYCUBE_ENGINE` names.
    fn named() -> Result<Option<Use>, String> {
        match std::env::var("ANYCUBE_ENGINE").as_deref().unwrap_or("") {
            "" => Ok(None),
            "gpu" => Ok(Some(Use::Card)),
            "cpu" => Ok(Some(Use::Own)),
            "both" => Ok(Some(Use::Both)),
            x => Err(format!("ANYCUBE_ENGINE is gpu, cpu or both, not {x}")),
        }
    }

    /// The best for a card and a processor that get through so many states a second.
    fn of([card, own]: [f64; 2]) -> Use {
        if own < WORTH * card {
            Use::Card
        } else if card < WORTH * own {
            Use::Own
        } else {
            Use::Both
        }
    }
}

/// States stored with a network, as an engine sees them, and what the trained network says of them.
struct Tests {
    count: usize,
    words: Vec<u32>,
    says: Vec<f32>,
}

impl Tests {
    fn of(net: &Net) -> Tests {
        fn shown<P: Puzzle>(p: P, net: &Net) -> Tests {
            let (says, x) = (net.get("test.y").floats().to_vec(), net.get("test.x").bytes());
            let (count, size) = (says.len() / net.shape[4], p.book().words);
            let mut words = vec![0; count * size];
            words.chunks_exact_mut(size).zip(x.chunks_exact(x.len() / count)).for_each(|(w, x)| p.show(&p.state(x), w));
            Tests { count, words, says }
        }
        // Every kind of puzzle stores something that the others do not have.
        if net.has("goals") {
            shown(Halves::new(net), net)
        } else if net.has("home") {
            shown(Ring::new(net), net)
        } else if net.has("merge") {
            shown(Merge::new(net), net)
        } else {
            shown(Axes::new(net), net)
        }
    }
}

impl Engine {
    /// The fastest engine of this machine that gives the answers stored with the network, with room for so many states: a graphics card,
    /// the processor, or both where each adds enough to the other. `ANYCUBE_ENGINE` names one: gpu, cpu or both.
    pub fn open(net: &Net, room: usize) -> Result<Engine, String> {
        // What was best for the first network.
        static FOUND: OnceLock<Use> = OnceLock::new();
        let named = Use::named()?;
        let wanted = named.or(FOUND.get().copied());
        let (tests, mut wrong) = (Tests::of(net), Vec::new());
        let card = if wanted == Some(Use::Own) { None } else { Engine::card(net, room, &tests, &mut wrong) };
        let alone = named == Some(Use::Card) || wanted == Some(Use::Card) && card.is_some();
        let own = if alone { None } else { Engine::own(net, room, &tests, &mut wrong) };
        match (card, own) {
            (Some(card), Some(own)) => {
                // On a Mac both are of use; the shares follow from the first batches. A card that fails now is none.
                let speeds = if wanted.is_some() || cfg!(target_os = "macos") { [2.0, 1.0] } else { [card.speed().unwrap_or(0.0), own.speed()?] };
                let best = wanted.unwrap_or_else(|| *FOUND.get_or_init(|| Use::of(speeds)));
                Ok(match (best, own) {
                    (Use::Both, Engine::Cpu(own)) => Engine::Both(both::Both::new(card, own.into_worker(), net, speeds)),
                    (Use::Own, own) => own,
                    _ => card,
                })
            }
            (Some(one), None) | (None, Some(one)) if named != Some(Use::Both) => {
                wrong.iter().for_each(|w| eprintln!("warning: {w}"));
                Ok(one)
            }
            _ if wrong.is_empty() => Err("this machine has no graphics card that a network could run on".into()),
            _ => Err(wrong.join("; ")),
        }
    }

    /// The first graphics card that gives the right answers, the fastest ones first. One with too little memory gets less room: the
    /// searches are then as wide as that allows.
    fn card(net: &Net, room: usize, tests: &Tests, wrong: &mut Vec<String>) -> Option<Engine> {
        const LEAST: usize = 1 << 15;
        let rooms = || std::iter::successors(Some(room), |r| Some(r / 2)).take_while(move |&r| r == room || r >= LEAST);
        #[cfg(target_os = "macos")]
        let all = metal::Gpu::open().map(std::sync::Arc::new).into_iter().flat_map(|g| rooms().map(move |r| metal::Runner::new(g.clone(), net, r).map(Engine::Gpu)));
        #[cfg(not(target_os = "macos"))]
        let all = opencl::cards().into_iter().flat_map(|c| rooms().map(move |r| opencl::Runner::open(&c, net, r).map(Engine::OpenCl)));
        Engine::first(all, tests, wrong)
    }

    /// The processor, the fastest way that gives the right answers.
    fn own(net: &Net, room: usize, tests: &Tests, wrong: &mut Vec<String>) -> Option<Engine> {
        Engine::first((0..cpu::ways()).map(|way| cpu::Runner::new(net, room, way).map(Engine::Cpu)), tests, wrong)
    }

    /// The first engine that gives the right answers; why the ones before it were not taken goes to `wrong`.
    fn first(mut all: impl Iterator<Item = Result<Engine, String>>, tests: &Tests, wrong: &mut Vec<String>) -> Option<Engine> {
        all.find_map(|e| e.and_then(|e| e.check(tests).map(|()| e)).map_err(|x| wrong.push(x)).ok())
    }

    /// Whether the engine gives the stored answers.
    fn check(&self, tests: &Tests) -> Result<(), String> {
        let (words, answers) = (tests.words.len() / tests.count, tests.says.len() / tests.count);
        let n = self.room().min(TRIED);
        self.input().chunks_exact_mut(words).take(n).zip(tests.words.chunks_exact(words).cycle()).for_each(|(to, w)| to.copy_from_slice(w));
        self.start(n)?;
        self.wait()?;
        let gaps = self.output()[..n * answers].iter().zip(tests.says.iter().cycle()).filter(|x| *x.1 > TINY).map(|(a, b)| (a - b).abs());
        // What is not a number is as wrong as can be.
        let gap = gaps.fold(0f32, |most, g| if g.is_nan() { f32::INFINITY } else { most.max(g) });
        if gap < GAP { Ok(()) } else { Err(format!("{} gives other answers than the trained network, {gap:.2} off", self.name())) }
    }

    /// Whether it no longer answers, as a graphics card whose driver was exchanged.
    pub fn is_lost(&self) -> bool {
        self.start(1).and_then(|()| self.wait()).is_err()
    }

    /// States a second, measured with what lies in `input`: batches twice as large until one takes long enough, then again until they get
    /// no faster, because a card that was idle may be slow at first.
    pub fn speed(&self) -> Result<f64, String> {
        const MOST: usize = 1 << 15;
        let (most, begun) = (self.room().min(MOST), Instant::now());
        let (mut n, mut best, mut still) = (most.min(2048), 0f64, 0);
        while still < 2 && begun.elapsed() < Duration::from_millis(400) {
            let t = Instant::now();
            self.start(n)?;
            self.wait()?;
            let t = t.elapsed();
            let now = n as f64 / t.as_secs_f64();
            still = if now > 1.03 * best { 0 } else { still + 1 };
            best = best.max(now);
            if t < Duration::from_millis(20) && n < most {
                (n, still) = ((2 * n).min(most), 0);
            }
        }
        Ok(best)
    }

    pub fn name(&self) -> String {
        match self {
            #[cfg(target_os = "macos")]
            Engine::Gpu(r) => r.name().into(),
            Engine::OpenCl(r) => r.name().into(),
            Engine::Cpu(r) => r.name().into(),
            Engine::Both(r) => r.name(),
        }
    }

    /// Whether a graphics card has a part in it.
    pub fn has_card(&self) -> bool {
        !matches!(self, Engine::Cpu(_))
    }

    /// Whether the processor has other work from now on, so that a card does all of this if there is one.
    pub fn busy(&self, yes: bool) {
        if let Engine::Both(r) = self {
            r.busy(yes);
        }
    }

    /// The most states of a batch.
    pub fn room(&self) -> usize {
        match self {
            #[cfg(target_os = "macos")]
            Engine::Gpu(r) => r.room(),
            Engine::OpenCl(r) => r.room(),
            Engine::Cpu(r) => r.room(),
            Engine::Both(r) => r.room(),
        }
    }

    /// Where the states go in.
    #[allow(clippy::mut_from_ref)]
    pub fn input(&self) -> &mut [u32] {
        match self {
            #[cfg(target_os = "macos")]
            Engine::Gpu(r) => r.input(),
            Engine::OpenCl(r) => r.input(),
            Engine::Cpu(r) => r.input(),
            Engine::Both(r) => r.input(),
        }
    }

    /// Begins with the first `n` states of `input`.
    pub fn start(&self, n: usize) -> Result<(), String> {
        match self {
            #[cfg(target_os = "macos")]
            Engine::Gpu(r) => r.start(n),
            Engine::OpenCl(r) => r.start(n)?,
            Engine::Cpu(r) => r.start(n),
            Engine::Both(r) => r.start(n)?,
        }
        Ok(())
    }

    /// Until the answers are in `output`.
    pub fn wait(&self) -> Result<(), String> {
        match self {
            #[cfg(target_os = "macos")]
            Engine::Gpu(r) => r.wait()?,
            Engine::OpenCl(r) => r.wait()?,
            Engine::Cpu(r) => r.wait(),
            Engine::Both(r) => r.wait()?,
        }
        Ok(())
    }

    pub fn output(&self) -> &[f32] {
        match self {
            #[cfg(target_os = "macos")]
            Engine::Gpu(r) => r.output(),
            Engine::OpenCl(r) => r.output(),
            Engine::Cpu(r) => r.output(),
            Engine::Both(r) => r.output(),
        }
    }

    /// Seconds a card spent on the last batch, where it can tell.
    pub fn took(&self) -> Option<f64> {
        match self {
            #[cfg(target_os = "macos")]
            Engine::Gpu(r) => Some(r.took()),
            Engine::OpenCl(r) => Some(r.took()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AXES: &[u8] = include_bytes!("nets/axes5.net");
    const RING: &[u8] = include_bytes!("nets/ring5.net");
    const HALVES: &[u8] = include_bytes!("nets/halves4.net");
    const EVEN: &[u8] = include_bytes!("nets/merge6.net");
    const ODD: &[u8] = include_bytes!("nets/merge7.net");
    /// Room for the stored states and not much more, so that the slowest way takes no longer than a moment.
    const ROOM: usize = 70;

    fn read(bytes: &[u8]) -> (Net, Tests) {
        let net = Net::read(bytes).unwrap();
        let tests = Tests::of(&net);
        (net, tests)
    }

    #[test]
    fn every_way_of_the_processor_gives_the_stored_answers() {
        for (net, tests) in [AXES, RING, HALVES, EVEN, ODD].map(read) {
            for way in 0..cpu::ways() {
                Engine::Cpu(cpu::Runner::new(&net, ROOM, way).unwrap()).check(&tests).unwrap();
            }
        }
    }

    /// Networks that come and go may lie at the same place in memory: what the threads keep from batch to batch must not be mistaken for
    /// that of another one.
    #[test]
    fn networks_follow_each_other() {
        let all = [HALVES, AXES, RING, AXES].map(read);
        for (net, tests) in all.iter().cycle().take(24) {
            Engine::Cpu(cpu::Runner::new(net, ROOM, 0).unwrap()).check(tests).unwrap();
        }
    }

    /// On a machine without any this tests nothing.
    #[test]
    fn every_card_gives_the_stored_answers() {
        for (net, tests) in [AXES, RING, HALVES, EVEN, ODD].map(read) {
            for card in opencl::cards() {
                Engine::OpenCl(opencl::Runner::new(&card, &net, TRIED, &Default::default(), false).unwrap()).check(&tests).unwrap();
            }
            #[cfg(target_os = "macos")]
            if let Some(gpu) = metal::Gpu::open() {
                Engine::Gpu(metal::Runner::new(std::sync::Arc::new(gpu), &net, TRIED).unwrap()).check(&tests).unwrap();
            }
        }
    }

    #[test]
    fn two_share_a_batch() {
        let (net, tests) = read(AXES);
        let own = || cpu::Runner::new(&net, ROOM, 0).unwrap();
        let both = both::Both::new(Engine::Cpu(own()), own().into_worker(), &net, [3.0, 2.0]);
        assert!((both.share() - 0.4).abs() < 1e-9);
        let both = Engine::Both(both);
        // The shares change from batch to batch.
        for _ in 0..3 {
            both.check(&tests).unwrap();
        }
    }

    #[test]
    fn wrong_answers_are_noticed() {
        let (net, mut tests) = read(RING);
        let engine = Engine::Cpu(cpu::Runner::new(&net, ROOM, 0).unwrap());
        let i = tests.says.iter().position(|&x| x > TINY).unwrap();
        tests.says[i] += 2.0 * GAP;
        assert!(engine.check(&tests).is_err());
        // A network whose answers are no numbers: the first constant of the last layer.
        let mut bytes = RING.to_vec();
        let numbers = (3 * net.shape[4] as u32).to_le_bytes();
        let at = bytes.windows(7).position(|w| w[..3] == [1, b'Q', 1] && w[3..] == numbers).unwrap() + 7;
        bytes[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let (net, tests) = read(&bytes);
        assert!(Engine::Cpu(cpu::Runner::new(&net, ROOM, 0).unwrap()).check(&tests).is_err());
    }

    #[test]
    fn the_slower_part_must_be_worth_it() {
        assert_eq!(Use::of([1000.0, 100.0]), Use::Card);
        assert_eq!(Use::of([1000.0, 400.0]), Use::Both);
        assert_eq!(Use::of([300.0, 400.0]), Use::Both);
        assert_eq!(Use::of([20.0, 400.0]), Use::Own);
    }
}
