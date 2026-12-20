// SPDX-License-Identifier: MIT
//! The policy every Instance loads when it is registered: Strata's run-time
//! rules as one policy object (design.md: "A policy is loaded into a running
//! Instance and attached to its hooks; it runs between Steps and only writes
//! tables"). `os/build.rs` builds this crate the way any policy is built
//! (`#![no_std]`, `-nostartfiles`, `panic = "abort"`) and the OS loads the
//! result through `policy::loaded`, the same loader a control-port policy
//! goes through; a control-port `attach` replaces it.
//!
//! - placement: `PcieAuto` refines the one-Request PCIe share from the CPU
//!   pool's rate (`pcie`, `docs/algorithms.md` F4), and every `adapt::EVERY`
//!   decode windows the adaptive tier writes its swaps (`adapt`, F2);
//! - draft: the lookup-or-MTP choice for a lone Request's window (`draft`, F6);
//! - route: the cheapest measured tier.
//!
//! - Join: publish the dictionary split before each Step; workers only read it.
//! - plan: order ready rows for each Step.
//! - schedule: the owner's cross-Instance Step pacing and High runlist
//!   (`schedule`), served from the owner's own mapping of this object.
//!
//! What it learns lives in this object's own `.bss`. The loader maps one copy
//! per Instance and maps it again when a new model binds, so every Instance
//! starts from nothing and keeps its own counts.

#![no_std]

extern crate compiler_builtins;

pub mod adapt;
pub mod draft;
pub mod join;
pub mod pcie;
pub mod schedule;

use core::cell::UnsafeCell;
use modelos_policy_abi::tuning::{Parameter, Registration, EXTENDED_PARAMETERS};
use modelos_policy_abi::{
    Context, Counters, Drafts, Join, Placement, Plan, Swaps, Tier, HOOK_DRAFT, HOOK_PLACEMENT, HOOK_PLAN, HOOK_ROUTE,
    HOOK_SCHEDULE, HOOK_TIER, HOOK_JOIN, JOIN_BITS, OK, SWAPS,
};

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

/// The ABI this object was built against.
#[no_mangle]
pub static mos_policy_version: u32 = modelos_policy_abi::VERSION;

/// The hooks this object serves, including admission sizing.
#[no_mangle]
pub static mos_policy_hooks: u32 = HOOK_PLACEMENT | HOOK_TIER | HOOK_DRAFT | HOOK_ROUTE | HOOK_JOIN | HOOK_PLAN | HOOK_SCHEDULE;

/// Version 1 keeps [paced Step time in ns, number of measured Steps] by id.
#[no_mangle]
pub static mos_schedule_state_version: u32 = 1;

/// Per-mapping scalars live outside the migrated observations. The owner
/// validates the complete patch before editing the value slots between hooks.
macro_rules! parameters {
    ($($id:ident => $field:expr,)+) => {
        enum Setting { $($id,)+ }
        static mut SETTINGS: Registration<EXTENDED_PARAMETERS> = Registration::new(&[$($field,)+]);
    };
}
parameters! {
    AdaptEvery => Parameter::integer("adapt_every", adapt::EVERY as i64, 1, 65535),
    AdaptDecay => Parameter::integer("adapt_decay_pct", (adapt::DECAY * 100.0) as i64, 0, 100),
    AdaptCandidate => Parameter::integer("adapt_candidate", adapt::CANDIDATE as i64, 1, 65535),
    AdaptGain => Parameter::integer("adapt_gain_pct", (adapt::MIN_GAIN * 100.0) as i64, 1, 65535),
    SwapBudget => Parameter::integer("swap_budget", SWAPS as i64, 1, SWAPS as i64),
    SwapExpiry => Parameter::integer("swap_expiry", 8, 1, 65535),
    PoolFactor => Parameter::integer("pool_factor_pct", 185, 1, 65535),
    PcieFirst => Parameter::integer("pcie_first_windows", 48, 1, 65535),
    PcieNext => Parameter::integer("pcie_next_windows", 96, 1, 65535),
    PcieMinJobs => Parameter::integer("pcie_min_jobs", 300, 1, 65535),
    PcieIdle => Parameter::integer("pcie_idle_windows", 2000, 1, 65535),
    PcieUpdates => Parameter::integer("pcie_updates", 3, 1, 65535),
    DraftCost => Parameter::integer("draft_cost_pct", 10, 1, 100),
    DraftTokens => Parameter::integer("draft_token_pct", 5, 1, 100),
    DraftDecay => Parameter::integer("draft_decay_pct", 97, 0, 100),
    DraftMargin => Parameter::integer("draft_margin_pct", 3, 0, 100),
    DraftConfidence => Parameter::integer("draft_confidence_pct", 85, 0, 100),
    DraftProbes => Parameter::integer("draft_probes", 3, 0, 65535),
    DraftStale => Parameter::integer("draft_stale", 300, 1, 65535),
    DraftPrior => Parameter::integer("draft_prior", 4, 1, 65535),
    DraftWidth => Parameter::integer("draft_width", draft::MAX_T as i64, 1, draft::MAX_T as i64),
    DraftMinMatch => Parameter::integer("draft_min_match", draft::MIN_MATCH as i64, draft::MIN_MATCH as i64, draft::MAX_MATCH as i64),
}

/// Expose this Instance's adaptive tier, link and draft policy parameters.
#[no_mangle]
pub extern "C" fn mos_policy_tuning_v2() -> *mut Registration<EXTENDED_PARAMETERS> {
    core::ptr::addr_of_mut!(SETTINGS)
}

fn setting(index: Setting) -> u32 {
    // Safety: the single owner serializes settings publication and hooks.
    unsafe { SETTINGS.fields[index as usize].value as u32 }
}

/// What the object keeps between rounds: `PcieAuto` and the windows it has
/// read, the decode windows the adaptive tier has counted, and the draft
/// policy's learned costs.
#[repr(C)]
struct State {
    pcie: pcie::PcieAuto,
    pcie_started: bool,
    // Count actual rounds. Changing the period never backdates a queued swap.
    round: u32,
    alone: u64,
    decode: u64,
    draft: draft::DraftPolicy,
}

/// One Instance's state: the owner core runs one round at a time.
struct Shared(UnsafeCell<State>);
unsafe impl Sync for Shared {}

static STATE: Shared = Shared(UnsafeCell::new(State {
    pcie: pcie::PcieAuto::new(),
    pcie_started: false, round: 0,
    alone: 0,
    decode: 0,
    draft: draft::DraftPolicy::new(draft::MAX_T),
}));

/// The counters and learned costs have no references into the old mapping.
/// Bump the low word for any change to State, PcieAuto or DraftPolicy.
#[no_mangle]
pub extern "C" fn mos_policy_state_v1() -> modelos_policy_abi::StateRegion {
    modelos_policy_abi::StateRegion {
        schema: 0x4d4f5344_00000002,
        data: STATE.0.get().cast(),
        bytes: core::mem::size_of::<State>(),
    }
}

#[no_mangle]
pub extern "C" fn mos_policy(context: *mut Context) -> i32 {
    // Safety: the loader hands a live context for the call's duration, and
    // the owner core runs one round at a time.
    let (context, state) = unsafe { (&mut *context, &mut *STATE.0.get()) };
    if context.hooks & HOOK_PLAN != 0 {
        if let Some(batch) = unsafe { context.batch.as_mut() } {
            let ready = unsafe { core::slice::from_raw_parts_mut(batch.ready, context.queue.waiting as usize) };
            let order = &mut batch.order;
            for r in ready.iter_mut().filter(|r| r.work.position < r.work.count) {
                r.ready_tokens = r.ready_tokens.min(order.budget.prefill_tokens);
            }
            let rank = |slot: u32| ((slot as usize) < order.cursor, slot);
            let first = ready.iter().filter(|r| r.ready_tokens != 0).min_by_key(|r| {
                let priority = if order.mixed { r.work.position >= r.work.count }
                    else { order.max_batch > 1 && order.last_phase == u32::from(r.work.position >= r.work.count) };
                let deadline = if order.policy == 1 { r.deadline } else { 0 };
                (deadline, priority, rank(r.work.handle.slot))
            }).copied();
            batch.len = 0;
            if let Some(first) = first {
                batch.first = first.work.handle.slot;
                let mixing = order.mixed && !(first.work.position < first.work.count && first.deadline < context.request.deadline) && (first.work.position < first.work.count || ready.iter().filter(|r| r.ready_tokens != 0 && r.work.position >= r.work.count).count().min(order.budget.decode_batch) < order.max_batch);
                // Causal native rows consume the decode prefix before prompt rows.
                ready.sort_unstable_by_key(|r| {
                    (r.ready_tokens == 0 || !mixing && (r.work.position < r.work.count) != (first.work.position < first.work.count),
                     mixing && r.work.position < r.work.count,
                     if order.policy == 1 { r.deadline } else { 0 }, rank(r.work.handle.slot))
                });
                batch.len = ready.iter().take_while(|r| r.ready_tokens != 0 && (mixing || (r.work.position < r.work.count) == (first.work.position < first.work.count))).count() as u32;
                order.budget.decode_batch = order.budget.decode_batch.min(if mixing { order.max_batch.saturating_sub(1) } else { order.max_batch });
            }
        }
        context.plan = Plan::default();
    }
    if context.hooks & HOOK_PLACEMENT != 0 {
        if context.block_len != 0 {
            let blocks = unsafe { core::slice::from_raw_parts_mut(context.blocks, context.block_len as usize) };
            blocks.sort_unstable_by_key(|row| (core::cmp::Reverse(row.heat), row.tier != 1, row.index));
            let mut room = context.block_room;
            for row in blocks.iter_mut() {
                row.target = u32::from(row.bytes <= room && (row.tier == 1 || row.heat != 0));
                if row.target == 1 { room -= row.bytes; }
            }
        }
        let swaps = if context.hooks & HOOK_TIER != 0 {
            unsafe { context.swaps.as_mut().map(|table| (table, &*context.resident, &*context.at_hand)) }
        } else {
            None
        };
        context.placement_out =
            state.place(context.placement, context.counters, context.link, swaps);
    }
    if context.hooks & HOOK_JOIN != 0 {
        if let Some(table) = unsafe { context.join.as_mut() } {
            join::publish(table, unsafe { &*context.resident }, unsafe { &*context.at_hand }, context.placement, context.counters.pcie_image);
        }
    }
    if context.hooks & HOOK_DRAFT != 0 {
        if let Some(drafts) = unsafe { context.drafts.as_mut() } {
            state.draft(drafts);
        }
    }
    if context.hooks & HOOK_ROUTE != 0 {
        if let Some(tier) = unsafe { context.tier.as_mut() } {
            route(tier);
        }
    }
    if context.hooks & HOOK_SCHEDULE != 0 {
        if let Some(table) = unsafe { context.schedule.as_mut() } {
            schedule::choose(table);
        }
    }
    OK
}

impl State {
    /// After a Step fenced: what the mechanism counted and the link's
    /// measured rate (bytes a second, 0 while unmeasured). Returns the table
    /// the mechanism reads next.
    fn place(
        &mut self,
        mut table: Placement,
        seen: Counters,
        link: u64,
        swaps: Option<(&mut Swaps, &[u8; JOIN_BITS], &[u8; JOIN_BITS])>,
    ) -> Placement {
        // `PcieAuto`, unless the table fixes the share: it starts at a
        // one-Request window once the link is measured and reads every
        // window after.
        let calibration = pcie::Calibration {
            factor_pct: setting(Setting::PoolFactor),
            first: setting(Setting::PcieFirst),
            next: setting(Setting::PcieNext),
            min_jobs: setting(Setting::PcieMinJobs),
            idle: setting(Setting::PcieIdle),
            updates: setting(Setting::PcieUpdates),
        };
        if self.pcie.calibration != calibration {
            // The old automatic share was estimated under different settings.
            // Start from fresh cumulative counter marks even after the final update.
            self.pcie_started = false;
            table.pcie_auto = -1;
        }
        if table.share().is_none() {
            for _ in self.alone..seen.alone_windows {
                if !self.pcie_started {
                    if link == 0 || seen.blob_bytes == 0 {
                        break;
                    }
                    self.pcie.start(
                        link as f64 / 1e9,
                        seen.blob_bytes as f64,
                        seen.pool_ns,
                        seen.pool_jobs,
                    );
                    self.pcie.calibration = calibration;
                    self.pcie_started = true;
                } else {
                    let current = table.automatic().map_or(seen.pcie_image, u32::from);
                    if let Some(share) =
                        self.pcie
                            .window(seen.pool_ns, seen.pool_jobs, pcie::twentieths(current))
                    {
                        table.pcie_auto = pcie::pcie_num(share) as i32;
                    }
                }
            }
        }
        self.alone = seen.alone_windows;
        if let Some((swaps, resident, at_hand)) = swaps {
            let every = u64::from(setting(Setting::AdaptEvery));
            for window in self.decode..seen.decode_windows {
                if (window + 1) % every == 0 {
                    self.round = self.round.wrapping_add(1).max(1);
                    adapt_round(swaps, self.round, resident, at_hand);
                }
            }
        }
        self.decode = seen.decode_windows;
        table
    }

    /// Learn from the last window, then propose the next window's lookup
    /// from the Request's history; where the MTP's own first guess agrees
    /// (or the window has no MTP drafts) and the lookup is expected to give
    /// more tokens a millisecond, write the lookup's drafts.
    fn draft(&mut self, drafts: &mut Drafts) {
        let fraction = |key| f64::from(setting(key)) / 100.0;
        let options = draft::Options {
            cost_alpha: fraction(Setting::DraftCost),
            token_alpha: fraction(Setting::DraftTokens),
            decay: fraction(Setting::DraftDecay),
            margin: fraction(Setting::DraftMargin),
            confidence: fraction(Setting::DraftConfidence),
            probes: f64::from(setting(Setting::DraftProbes)),
            stale: f64::from(setting(Setting::DraftStale)),
            prior: f64::from(setting(Setting::DraftPrior)),
            width: setting(Setting::DraftWidth) as usize,
        };
        let o = drafts.outcome;
        // A window always has rows; none means there was no window.
        if o.rows != 0 {
            self.draft.observe_with(&options,
                o.lookup(),
                o.rows as usize,
                o.accepted as usize,
                o.matched as usize,
                o.ms,
            );
        }
        // Safety: the loader hands the window's history for this call.
        let history = if drafts.history.is_null() { &[][..] } else {
            unsafe { core::slice::from_raw_parts(drafts.history, drafts.history_len as usize) }
        };
        let mut proposal = [0u32; draft::MAX_T];
        let (k, matched) = draft::propose_with(
            history,
            (drafts.widest as usize).min(draft::MAX_T - 1),
            setting(Setting::DraftMinMatch) as usize,
            draft::MAX_MATCH,
            &mut proposal,
        );
        let mut t_mtp = 1 + drafts.mtp_len.min(drafts.widest) as usize;
        let pick = self.draft.choose_with(&options, &mut t_mtp, k, matched, drafts.mtp[0] == proposal[0]);
        drafts.mtp_len = (t_mtp - 1) as u32;
        if pick.lookup {
            let len = pick.t - 1;
            drafts.lookup[..len].copy_from_slice(&proposal[..len]);
            drafts.lookup_len = len as u32;
            drafts.matched = matched as u32;
        }
    }
}

/// One round of the adaptive tier: an entry waiting eight rounds is
/// dropped, a pending swap's Experts are left alone, the best swaps fill
/// the free entries (`adapt::choose`), then every count decays.
fn adapt_round(t: &mut Swaps, round: u32, resident: &[u8; JOIN_BITS], at_hand: &[u8; JOIN_BITS]) {
    let (layers, experts) = (t.layers, t.experts);
    if experts == 0 || experts as usize > adapt::MAX_EXPERTS {
        return;
    }
    // Keys a pending swap holds: its incoming and outgoing Experts.
    let key =
        |layer: u32, expert: u32| (layer as usize % 64) * adapt::MAX_EXPERTS + expert as usize;
    let mut busy = [0u64; 64 * adapt::MAX_EXPERTS / 64];
    let expiry = setting(Setting::SwapExpiry);
    let mut free = 0usize;
    for i in 0..SWAPS {
        let swap = unsafe { t.current(i) };
        if swap.round == 0 {
            free += 1;
        } else if round.wrapping_sub(swap.round) >= expiry {
            t.set(i, adapt::Swap::default());
            free += 1;
        } else {
            for e in [swap.incoming, swap.outgoing] {
                let k = key(swap.layer, e);
                busy[k / 64] |= 1 << (k % 64);
            }
        }
    }
    let held = |layer: u32, expert: u32| {
        let k = key(layer, expert);
        busy[k / 64] & (1 << (k % 64)) != 0
    };
    // The owner lends these counts between Steps; later rounds read the cumulative decay.
    let usage = unsafe { core::slice::from_raw_parts(t.usage, t.usage_len as usize) };
    let mut out = [adapt::Swap::default(); SWAPS];
    let chosen = adapt::choose_with_thresholds(
        usage, t.decay, setting(Setting::AdaptCandidate) as f32, setting(Setting::AdaptGain) as f32 / 100.0,
        layers,
        experts,
        |l, e| !held(l, e) && Join::fact(resident, l, e),
        |l, e| !held(l, e) && Join::fact(at_hand, l, e),
        &mut out[..free.min(setting(Setting::SwapBudget) as usize)],
    );
    let mut next = 0usize;
    for swap in &out[..chosen] {
        while unsafe { t.current(next) }.round != 0 {
            next += 1;
        }
        t.set(next, adapt::Swap { round, ..*swap });
    }
    t.decay *= setting(Setting::AdaptDecay) as f32 / 100.0;
}

/// The cheapest tier whose cost is measured. A zero latency is unknown, not
/// free, so an unmeasured tier is never chosen; a tie keeps the GPU, because
/// the member is already there and a move costs a copy. Nothing measured
/// leaves the mechanism's own choice.
fn route(tier: &mut Tier) {
    let mut best = -1i32;
    let mut best_ns = 0u64;
    for at in 1..tier.latency_ns.len() {
        let ns = tier.latency_ns[at];
        if ns != 0 && (best < 0 || ns < best_ns) {
            best = at as i32;
            best_ns = ns;
        }
    }
    tier.choice = best;
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use modelos_policy_abi::DraftOutcome;

    fn state() -> State {
        State {
            pcie: pcie::PcieAuto::new(),
            pcie_started: false, round: 0,
            alone: 0,
            decode: 0,
            draft: draft::DraftPolicy::new(draft::MAX_T),
        }
    }

    fn tier(latency_ns: [u64; 4]) -> Tier {
        Tier {
            bytes: 0,
            latency_ns,
            bytes_per_second: [0; 4],
            variants: 4,
            choice: -2,
        }
    }

    #[test]
    fn route_takes_the_cheapest_measured_tier_and_a_tie_keeps_the_first() {
        let mut t = tier([9, 0, 5, 7]);
        route(&mut t);
        assert_eq!(t.choice, 2, "a zero latency is unknown, not free");
        let mut t = tier([0, 5, 5, 0]);
        route(&mut t);
        assert_eq!(t.choice, 1);
        let mut t = tier([3, 0, 0, 0]);
        route(&mut t);
        assert_eq!(t.choice, -1, "nothing measured leaves the mechanism's choice");
    }

    /// Windows the one Request ran alone, as the pool counted them: 35 us a
    /// missed Expert on a 13 GB/s link with 1.5 MB blobs.
    fn window(w: u64) -> Counters {
        Counters {
            alone_windows: w,
            pool_ns: w * 350_000,
            pool_jobs: w * 10,
            blob_bytes: 1_500_000,
            pcie_image: pcie::pcie_num(11),
            ..Counters::default()
        }
    }

    #[test]
    fn pcie_auto_starts_on_a_measured_link_and_refines_after_48_windows() {
        let mut s = state();
        let table = Placement::NONE;
        // An unmeasured link starts nothing.
        let out = s.place(table, window(1), 0, None);
        assert_eq!((out, s.pcie_started), (table, false));
        let mut s = state();
        let mut out = s.place(table, window(1), 13_000_000_000, None);
        assert!(s.pcie_started);
        assert_eq!(out, table, "the first window only starts the reading");
        for w in 2..=49 {
            out = s.place(out, window(w), 13_000_000_000, None);
        }
        assert_eq!(out.pcie_auto, pcie::pcie_num(3) as i32);
    }

    #[test]
    fn a_fixed_share_is_never_refined() {
        let mut s = state();
        let table = Placement {
            pcie_num: 141,
            ..Placement::NONE
        };
        let mut out = table;
        for w in 1..=60 {
            out = s.place(out, window(w), 13_000_000_000, None);
        }
        assert_eq!(out, table);
        assert!(!s.pcie_started);
    }

    #[test]
    fn the_adaptive_tier_swaps_every_fourth_decode_window_and_decays_its_counts() {
        let mut usage = [3.0, 0.5, 5.0, 1.0];
        let mut pending = [adapt::Swap::default(); SWAPS];
        let mut swaps = Swaps {
            layers: 1,
            experts: 4,
            usage: usage.as_ptr(), usage_len: usage.len() as u32, decay: 1.0,
            updates: [adapt::Swap::default(); SWAPS],
            pending: pending.as_ptr(), changed: [0; 2],
        };
        let (mut resident, mut at_hand) = ([0; JOIN_BITS], [0; JOIN_BITS]);
        (resident[0], at_hand[0]) = (0b0011, 0b1100);
        let mut s = state();
        let seen = |decode_windows| Counters {
            decode_windows,
            ..Counters::default()
        };
        s.place(Placement::NONE, seen(3), 0, Some((&mut swaps, &resident, &at_hand)));
        assert!(swaps.changed == [0; 2], "three windows are not a round");
        s.place(Placement::NONE, seen(4), 0, Some((&mut swaps, &resident, &at_hand)));
        assert_eq!(unsafe { swaps.current(0) }.round, 1);
        assert_eq!(
            swaps.updates[0],
            adapt::Swap {
                gain: 4.5,
                layer: 0,
                incoming: 2,
                outgoing: 1, round: 1, ..Default::default()
            }
        );
        assert_eq!((swaps.decay, usage[2]), (0.7, 5.0), "only the owner decays the counts");
        pending[0] = swaps.updates[0];
        swaps.changed = [0; 2];
        // The pending swap holds its Experts: the next round writes nothing new.
        s.place(Placement::NONE, seen(8), 0, Some((&mut swaps, &resident, &at_hand)));
        assert_eq!(swaps.changed, [0; 2]);
        // A swap that waited eight rounds is dropped and its entry freed.
        usage.fill(0.0);
        adapt_round(&mut swaps, 9, &resident, &at_hand);
        assert_eq!(unsafe { swaps.current(0) }.round, 0);
    }

    fn drafts(history: &[u32], mtp: &[u32], outcome: DraftOutcome) -> Drafts {
        let mut d = Drafts::EMPTY;
        d.history = history.as_ptr();
        d.history_len = history.len() as u32;
        d.mtp[..mtp.len()].copy_from_slice(mtp);
        d.mtp_len = mtp.len() as u32;
        d.widest = 8;
        d.outcome = outcome;
        d
    }

    #[test]
    fn the_draft_hook_learns_and_writes_a_lookup_only_where_the_mtp_agrees() {
        let history = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3];
        let outcome = DraftOutcome {
            flags: DraftOutcome::LOOKUP,
            rows: 3,
            accepted: 2,
            matched: 8,
            ms: 0.0,
        };
        let mut s = state();
        let before = s.draft.lookup_rate(8);
        let mut d = drafts(&history, &[4], outcome);
        s.draft(&mut d);
        assert!(s.draft.lookup_rate(8) > before, "an accepted lookup raises its bucket's rate");
        assert!(d.lookup_len > 0 && d.matched >= 3);
        assert_eq!(d.lookup[0], 4, "what followed the earlier 1, 2, 3");
        // The MTP's first guess disagrees: no lookup is written.
        let mut d = drafts(&history, &[9], DraftOutcome::default());
        s.draft(&mut d);
        assert_eq!(d.lookup_len, 0);
        // A window with no MTP drafts needs no agreement.
        let mut d = drafts(&history, &[], DraftOutcome::default());
        s.draft(&mut d);
        assert!(d.lookup_len > 0);
        // No history means no next window.
        let mut d = Drafts::EMPTY;
        s.draft(&mut d);
        assert_eq!(d.lookup_len, 0);
    }
}
