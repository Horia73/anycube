//! Compact reverse search. A fingerprint is only a candidate, so both
//! callers replay the decoded moves against the actual cubies.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub struct Index {
    slots: Vec<AtomicU64>,
}
impl Index {
    pub fn new() -> Self {
        Self {
            slots: (0..1 << 24).map(|_| AtomicU64::new(0)).collect(),
        }
    }
    pub fn add(&self, h: u64, code: u32) {
        let mask = self.slots.len() - 1;
        let mut i = h as usize & mask;
        let data = h & 0xffff_ffff_0000_0000 | code as u64;
        loop {
            let slot = &self.slots[i];
            match slot.compare_exchange(0, data, Relaxed, Relaxed) {
                Ok(_) => break,
                // Smaller codes always have shorter or equal length.
                Err(a) if (a ^ data) >> 32 == 0 => {
                    slot.fetch_min(data, Relaxed);
                    break;
                }
                _ => i = (i + 1) & mask,
            }
        }
    }
    pub fn get(&self, h: u64) -> Option<u32> {
        let mask = self.slots.len() - 1;
        let mut i = h as usize & mask;
        loop {
            let v = self.slots[i].load(Relaxed);
            if v == 0 {
                return None;
            }
            if (v ^ h) >> 32 == 0 {
                return Some(v as u32);
            }
            i = (i + 1) & mask;
        }
    }
}
