// SPDX-License-Identifier: MIT
//! Policy tables and the loaded objects that write them between Steps.
//! The mechanism supplies measurements and request facts; the default object
//! (`os/policy-default`) publishes placement, Join, draft, route and plan tables.

pub mod admission;
pub mod batch;
pub mod budget;
#[cfg(test)]
mod kv;
pub(crate) mod knobs;
pub mod loaded;
pub mod schedule;

// The default policy object's own modules (`os/policy-default`), so their
// Strata cases run with this crate's tests.
#[cfg(test)]
#[path = "../policy-default/src/adapt.rs"]
mod adapt;
#[cfg(test)]
#[path = "../policy-default/src/draft.rs"]
mod draft;
#[cfg(test)]
#[path = "../policy-default/src/pcie.rs"]
mod pcie;


#[cfg(test)]
#[path = "../policy-default/src/join.rs"]
mod join;

/// The interface a run-time policy is built against and this build loads it
/// through (`loaded`): the tables, the hooks and the one entry.
pub use modelos_policy_abi as abi;

/// The records the mechanism and every policy object read alike: what the
/// model's placement mechanism counted since its Instance started (Strata's
/// `ms_run` and `multi_misses` among them), the queue and the request the
/// `plan` hook sizes a Step from, its answer, and what a lone Request's last
/// decode window did.
pub use abi::{Counters, DraftOutcome, Plan, Queue, Request};

/// `mos_select_variant`: WAIT is not a tier a member can be routed to.
pub const SELECT_GPU: usize = 1;
/// The CPU tier's slot, the other tier a member may be routed to.
pub const SELECT_CPU: usize = 3;
/// Returned when the caller's capacity is too small.
pub const CAPACITY: i32 = -28;

/// What the mechanism measured since the last Step. `observe` writes these
/// into the table the other hooks read, so every policy sees the same numbers
/// rather than re-measuring.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Observation {
    /// Tokens the last Step produced.
    pub tokens: u32,
    /// Wall time the last Step took.
    pub elapsed_ns: u64,
    /// Time the device was busy inside it.
    pub busy_ns: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn costs(latencies: [u64; 4]) -> abi::Tier {
        abi::Tier {
            bytes: 0,
            latency_ns: latencies,
            bytes_per_second: [0; 4],
            variants: 4,
            choice: -1,
        }
    }

    /// The route the default policy object picks.
    pub(super) fn route_cheapest(costs: Option<&abi::Tier>) -> Option<usize> {
        let policy = loaded::Policy::new(loaded::DEFAULT).unwrap();
        costs.and_then(|costs| policy.route(costs))
    }

    #[test]
    fn route_picks_the_cheapest_measured_tier() {
        // index: 0 WAIT, 1 GPU, 2 PCIE, 3 CPU
        assert_eq!(route_cheapest(Some(&costs([1, 900, 400, 300]))), Some(3));
        assert_eq!(route_cheapest(Some(&costs([1, 100, 400, 900]))), Some(1));
        assert_eq!(route_cheapest(Some(&costs([1, 900, 200, 900]))), Some(2));
    }

    #[test]
    fn a_zero_latency_is_unknown_not_free() {
        // Only the GPU is measured; an unmeasured tier must not win.
        assert_eq!(route_cheapest(Some(&costs([0, 800, 0, 0]))), Some(1));
        // The CPU is measured and cheaper.
        assert_eq!(route_cheapest(Some(&costs([0, 800, 0, 50]))), Some(3));
    }

    #[test]
    fn a_tie_keeps_the_gpu_because_a_move_costs_a_copy() {
        assert_eq!(route_cheapest(Some(&costs([0, 300, 0, 300]))), Some(1));
    }

    #[test]
    fn nothing_measured_leaves_the_mechanism_its_choice() {
        assert_eq!(route_cheapest(Some(&costs([0; 4]))), None);
        assert_eq!(route_cheapest(None), None);
    }

    #[test]
    fn wait_is_never_a_route_target() {
        // WAIT's slot is cheapest, and it is still not chosen.
        assert_eq!(route_cheapest(Some(&costs([1, 500, 0, 0]))), Some(1));
        assert_eq!(route_cheapest(Some(&costs([1, 0, 0, 0]))), None);
    }
}
#[cfg(test)]
mod hook_tests {
    use super::*;
    use super::tests::route_cheapest;
    use crate::engine::objects::tests::instance;

    #[test]
    fn observe_stores_the_latency_route_compares() {
        let mut model = instance(crate::Policy::Deadline, 1);
        model.observe(
            &Observation {
                tokens: 4,
                elapsed_ns: 1000,
                busy_ns: 700,
            },
        );
        assert_eq!(model.tier.latency_ns[SELECT_GPU], 250);
        assert_eq!(route_cheapest(Some(&model.tier)), Some(SELECT_GPU));
    }

    #[test]
    fn a_step_with_no_token_never_stores_a_zero_latency() {
        // Zero means "unknown" to `route`; a division by zero must not look
        // like an unmeasured tier, and must not be stored as free.
        let mut model = instance(crate::Policy::Deadline, 1);
        model.observe(
            &Observation {
                tokens: 0,
                elapsed_ns: 5000,
                busy_ns: 900,
            },
        );
        assert_eq!(model.tier.latency_ns[SELECT_GPU], 0);
        assert_eq!(route_cheapest(Some(&model.tier)), None, "still unmeasured");
        assert_eq!(
            model.tier.bytes_per_second[SELECT_GPU], 900,
            "busy time was kept"
        );
    }

    #[test]
    fn a_measured_tier_is_never_free() {
        let mut model = instance(crate::Policy::Deadline, 1);
        model.observe(
            &Observation {
                tokens: 1000,
                elapsed_ns: 100,
                busy_ns: 0,
            },
        );
        assert_eq!(model.tier.latency_ns[SELECT_GPU], 1, "sub-nanosecond is one");
    }
}

/// The keep share every policy writes (`Placement::ram_keep`): a quarter of
/// the RAM tier's pool, 64 of 256, for the profile's ranked seed (F3), and
/// three quarters for the clock. The clock is the only RAM cache of the
/// Experts the seed leaves unkept (Strata reads those through the OS page
/// cache; ModelOS has none), and a decode working set spans many rounds, so
/// the share is sized for that working set to stay in RAM. Measured on the
/// Part-12 scene flash-sharegpt-1client (0.6B and Flash, one slot):
///
/// - 256, all but one miss set (the rule before this share): 6,351 of 6,656
///   slots kept, decode misses cycling through the other 305 and read from
///   disk again each round (19 to 345 parts at about 2.6 ms each), about
///   430 ms a token (`bench-flash-sharegpt-1client-1795634078369469322`).
/// - 0, every slot on the clock, as on 11-22: 5,632 slots, 82% of the
///   pool's lookups after the first 20 rounds hit (88,373 against 19,239
///   blob reads), 49 ms a token (`...-1795323243055384228`). Since
///   `f4a907728` the GPU reads in place only a kept blob, so this share also
///   leaves the PCIe share of a layer's misses with no blob to take.
/// - 64: today's 6,656 slots keep the profile's hottest 1,664 and leave
///   4,992 on the clock, 16 times the 305 that cycled and 89% of the clock
///   that served 11-22's decode at 49 ms, with the hottest keys held apart
///   so they take none of it; the kept quarter is Strata's pinned set for
///   the GPU's in-place reads.
pub const RAM_KEEP: u32 = 64;

/// The round the `batch` hook planned for a Step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepRound {
    /// One Request's rows in the model's window round.
    Window,
    /// One Request's rows in the model's prefill round.
    Prefill,
    /// Several live Requests in one shared round. Their exact useful tokens
    /// and independent physical pass rows come from the supplied facts.
    Slots,
}
