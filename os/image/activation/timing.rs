// SPDX-License-Identifier: MIT
//! Observations of the serialized owner's existing Ops, never readiness policy.
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};

// Submit CPU intervals, data Op occupancy, MMU Op wall time, MMU fence waits.
static OPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) fn observe(kind: usize, ns: u64) { OPS[kind].fetch_add(ns, Relaxed); }
fn snapshot() -> [u64; 4] { core::array::from_fn(|i| OPS[i].load(Relaxed)) }

#[derive(Clone, Copy, Default)]
pub(crate) struct Timing {
    pub(crate) began: u64,
    elapsed: [u64; 4],
    checkpoint: [u64; 4],
    // Offsets from began: tensor upload fenced, Resources fenced; 0 is unset.
    marks: [u64; 2],
}
impl Timing {
    pub(crate) fn begin(now: u64) -> Self {
        Self { began: now, elapsed: [0; 4], checkpoint: snapshot(), marks: [0; 2] }
    }
    pub(crate) fn mark(&mut self, i: usize, now: u64) {
        if self.marks[i] == 0 { self.marks[i] = now.saturating_sub(self.began); }
    }
    pub(crate) fn resume(&mut self) { self.checkpoint = snapshot(); }
    pub(crate) fn collect(&mut self) {
        let now = snapshot();
        for i in 0..4 { self.elapsed[i] += now[i].wrapping_sub(self.checkpoint[i]); }
        self.checkpoint = now;
    }
    pub(crate) fn finish(&self, instance: u64, park: bool, initial: bool, end: u64, ready: u64) {
        crate::log::note(b"ROLE_LIFECYCLE instance=", &[
            (b"", instance), (b" park=", u64::from(park)), (b" initial=", u64::from(initial)),
            (b" start_ns=", self.began), (b" end_ns=", end),
            (b" submit_ns=", self.elapsed[0]), (b" copy_ns=", self.elapsed[1]),
            (b" map_ns=", self.elapsed[2]), (b" fence_ns=", self.elapsed[3]), (b" ready_ns=", ready),
            (b" uploaded_ns=", self.marks[0]), (b" resourced_ns=", self.marks[1]),
        ]);
    }
}
