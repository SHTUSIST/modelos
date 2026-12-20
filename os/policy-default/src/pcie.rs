// SPDX-License-Identifier: MIT
//! Strata's refinement of the PCIe share of missed Experts for one Request
//! (`PcieAuto`, `src/program/generate.cpp`, Strata 0.1.45.3): the balance
//! share is link / (link + 1.85 x the CPU pool's rate), the pool's rate being
//! the Expert bytes over its wall time per missed Expert. It reads after 48
//! decode windows, then after 96 and 96 more, rounds to 0.05 within 0.10 to
//! 0.60, and moves only by a full step (`docs/algorithms.md` F4).

/// Parameters that define a single measurement epoch.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Calibration {
    pub factor_pct: u32,
    pub first: u32,
    pub next: u32,
    pub min_jobs: u32,
    pub idle: u32,
    pub updates: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PcieAuto {
    pub calibration: Calibration,
    on: bool,
    link_gbps: f64,
    blob_bytes: f64,
    mark_ns: u64,
    mark_jobs: u64,
    acc_windows: u32,
    updates: u32,
}

impl PcieAuto {
    /// Off until `start` names the link and the Experts' blob size.
    pub const fn new() -> Self {
        Self {
            calibration: Calibration { factor_pct: 185, first: 48, next: 96, min_jobs: 300, idle: 2000, updates: 3 },
            on: false,
            link_gbps: 0.0,
            blob_bytes: 0.0,
            mark_ns: 0,
            mark_jobs: 0,
            acc_windows: 0,
            updates: 0,
        }
    }
    /// Start reading: the probed link (GB/s) and an Expert blob's bytes,
    /// from the pool's counters as they stand.
    pub fn start(&mut self, link_gbps: f64, blob_bytes: f64, pool_ns: u64, jobs: u64) {
        *self = Self::new();
        self.on = link_gbps > 0.0 && blob_bytes > 0.0;
        self.link_gbps = link_gbps;
        self.blob_bytes = blob_bytes;
        self.mark_ns = pool_ns;
        self.mark_jobs = jobs;
    }
    /// After a decode window, the pool's cumulative wall time and missed
    /// Experts: the new share in twentieths when it moves by a full step
    /// from `current` (twentieths too), else `None`.
    pub fn window(&mut self, pool_ns: u64, jobs: u64, current: u32) -> Option<u32> {
        let config = self.calibration;
        if !self.on {
            return None;
        }
        self.acc_windows += 1;
        if self.acc_windows < if self.updates == 0 { config.first } else { config.next } {
            return None;
        }
        // Too few missed Experts to read the pool's speed: look again.
        let count = jobs.saturating_sub(self.mark_jobs);
        if count < u64::from(config.min_jobs) {
            if self.acc_windows >= config.idle {
                self.on = false;
            }
            return None;
        }
        let tc_us = pool_ns.saturating_sub(self.mark_ns) as f64 / 1000.0 / count as f64;
        self.mark_ns = pool_ns;
        self.mark_jobs = jobs;
        self.acc_windows = 0;
        self.updates += 1;
        if self.updates >= config.updates {
            self.on = false;
        }
        if !(tc_us > 1.0) {
            return None;
        }
        let rate = self.blob_bytes / (tc_us * 1e-6) / 1e9;
        let factor = f64::from(config.factor_pct) / 100.0;
        let balance = self.link_gbps / (self.link_gbps + factor * rate);
        // Rounded to the nearest 0.05 (twentieths), within 0.10 and 0.60.
        let twentieths = ((balance * 20.0 + 0.5) as u32).clamp(2, 12);
        (twentieths != current).then_some(twentieths)
    }
}

impl Default for PcieAuto {
    fn default() -> Self {
        Self::new()
    }
}

/// A share in twentieths as Strata's `pcie_num` (the share x 256, rounded).
pub fn pcie_num(twentieths: u32) -> u32 {
    (twentieths * 256 + 10) / 20
}

/// Strata's `pcie_num` as the nearest twentieths.
pub fn twentieths(pcie_num: u32) -> u32 {
    (pcie_num * 20 + 128) / 256
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Strata's measured case (`docs/DETAILS.md`, "The PCIe share of the
    /// missed experts"): an RTX 3060 whose pool takes 32-37 us per IQ3_XXS
    /// Expert refines 0.55 to 0.20.
    #[test]
    fn a_fast_pool_takes_most_misses_back() {
        let mut auto = PcieAuto::new();
        // A ~13 GB/s link (the 3060's x16 Gen3 probe) and ~1.5 MB blobs.
        auto.start(13.0, 1.5e6, 0, 0);
        let (mut ns, mut jobs) = (0u64, 0u64);
        // rate = 1.5e6 / 35e-6 / 1e9 = 42.9 GB/s; 13 / (13 + 79.3) = 0.14.
        for w in 1..=300 {
            ns += 35_000 * 10;
            jobs += 10;
            let got = auto.window(ns, jobs, 11);
            assert_eq!(got, if [48, 144, 240].contains(&w) { Some(3) } else { None });
        }
    }

    #[test]
    fn nothing_moves_before_48_windows_or_without_misses() {
        let mut auto = PcieAuto::new();
        auto.start(50.0, 2.6e6, 0, 0);
        for w in 1..48u64 {
            assert_eq!(auto.window(w * 1_000_000, w * 10, 11), None);
        }
        let mut idle = PcieAuto::new();
        idle.start(50.0, 2.6e6, 0, 0);
        for w in 1..=2000u64 {
            assert_eq!(idle.window(w, 0, 11), None, "no missed Expert, no reading");
        }
        assert!(!idle.on);
    }

    #[test]
    fn twentieths_and_pcie_num_round_trip() {
        assert_eq!(pcie_num(11), 141);
        assert_eq!(twentieths(141), 11);
        assert_eq!(pcie_num(4), 51);
        assert_eq!(twentieths(pcie_num(12)), 12);
    }
}
