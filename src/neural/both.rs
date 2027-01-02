//! A graphics card and the processor on the same batch.
//!
//! The card takes the first states and the processor the last ones, both from
//! the moment the batch is handed in. How many go to each follows from how
//! long the two took for the batch before. What counts for the processor is
//! when it was done with everything, the search's own work included: that
//! runs on the same threads.

use super::cpu::Worker;
use super::net::Net;
use super::Engine;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// Fewer states than this all go to the card.
const FEW: usize = if cfg!(test) { 16 } else { 1024 };

/// What is under way: when it began and how many states went to the card and to the processor.
struct Batch {
    begun: Instant,
    parts: [usize; 2],
}

pub struct Both {
    card: Box<Engine>,
    worker: Worker,
    words: usize,
    answers: usize,
    /// States a second of the card and of the processor, as they were last.
    speeds: Mutex<[f64; 2]>,
    running: Mutex<Option<Batch>>,
    /// Whether the processor has other work.
    busy: AtomicBool,
}

impl Both {
    /// `speeds`: states a second of the card and of the processor, as far as is known; only the first batch goes by them.
    pub fn new(card: Engine, worker: Worker, net: &Net, speeds: [f64; 2]) -> Both {
        let [g, k, _, _, m, _] = net.shape;
        Both { card: Box::new(card), worker, words: k * g / 24, answers: m, speeds: Mutex::new(speeds), running: Mutex::new(None), busy: AtomicBool::new(false) }
    }

    pub fn name(&self) -> String {
        format!("{} and {}", self.card.name(), self.worker.name())
    }

    /// The most states of a batch.
    pub fn room(&self) -> usize {
        self.card.room()
    }

    #[allow(clippy::mut_from_ref)]
    pub fn input(&self) -> &mut [u32] {
        self.card.input()
    }

    pub fn output(&self) -> &[f32] {
        self.card.output()
    }

    /// Whether all goes to the card from now on, because the processor has other work.
    pub fn busy(&self, yes: bool) {
        self.busy.store(yes, Relaxed);
    }

    /// Share of the processor in a batch.
    pub fn share(&self) -> f64 {
        let [card, own] = *self.speeds.lock().unwrap();
        own / (card + own)
    }

    pub fn start(&self, n: usize) -> Result<(), String> {
        let own = if n < FEW || self.busy.load(Relaxed) { 0 } else { (n as f64 * self.share()) as usize };
        let (card, begun) = (n - own, Instant::now());
        assert!(n * self.words <= self.input().len() && n * self.answers <= self.output().len());
        self.card.start(card)?;
        unsafe { self.worker.start(self.input().as_ptr().add(card * self.words), (self.output().as_ptr() as *mut f32).add(card * self.answers), own) }
        *self.running.lock().unwrap() = Some(Batch { begun, parts: [card, own] });
        Ok(())
    }

    pub fn wait(&self) -> Result<(), String> {
        let Some(batch) = self.running.lock().unwrap().take() else { return self.card.wait() };
        // The processor was busy with work of the search until now, if it was not with this.
        let asked = Instant::now();
        let own = self.worker.wait().map_or(asked, |t| t.max(asked)) - batch.begun;
        self.card.wait()?;
        let card = self.card.took().unwrap_or_else(|| batch.begun.elapsed().as_secs_f64());
        if batch.parts[1] > 0 {
            let mut speeds = self.speeds.lock().unwrap();
            for (v, (n, t)) in speeds.iter_mut().zip(batch.parts.iter().zip([card, own.as_secs_f64()])) {
                *v = *n as f64 / t.max(1e-6);
            }
            // Never so few that there is nothing to measure.
            let least = speeds[0] * 0.05;
            speeds[1] = speeds[1].max(least);
        }
        Ok(())
    }
}
