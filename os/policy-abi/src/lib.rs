// SPDX-License-Identifier: MIT
//! The interface a run-time policy is built against and the OS loads it
//! through (docs/todo.md item 4a).
//!
//! A policy is an ELF shared object loaded between Steps. It reads model
//! counters and writes tables off the token path; both sides use these
//! `#[repr(C)]` records and the same entry point.
//!
//! Nothing here allocates or names `std`; a policy is tables and arithmetic.

#![no_std]
// Shared build slots must track the checkout supplying this ABI.
const _: &str = env!("CARGO_MANIFEST_DIR");

/// The ABI's version. A loader refuses a policy built for a different one:
/// the tables' layout is the contract.
pub const VERSION: u32 = 21;

/// OK, and the tables it was handed are the ones the mechanism reads now.
pub const OK: i32 = 0;
/// The tables are inconsistent (a length beyond its array, a zero shape).
pub const INVALID: i32 = 1;
/// A hook this policy does not serve (a table the mechanism does not have).
pub const UNSUPPORTED: i32 = 2;

/// Swap entries an adaptive-tier policy may write: the mechanism's own
/// table size.
pub const SWAPS: usize = 96;
/// The widest draft table a policy reads and writes.
pub const DRAFTS: usize = 8;

/// Bits of `Context::hooks`: which of the Instance's tables this round asks
/// the policy to write.
pub const HOOK_PLACEMENT: u32 = 1;
pub const HOOK_TIER: u32 = 2;
pub const HOOK_DRAFT: u32 = 4;
pub const HOOK_JOIN: u32 = 8;
pub const HOOK_ROUTE: u32 = 16;
pub const HOOK_PLAN: u32 = 32;
/// The owner's cross-Instance Step schedule (`Schedule`), asked only of the
/// owner's own object.
pub const HOOK_SCHEDULE: u32 = 64;
/// Optional u32 export. Matching nonzero values declare compatible meanings
/// for both Contender.kept words across an owner-object replacement.
pub const SCHEDULE_STATE_SYMBOL: &str = "mos_schedule_state_version";

/// One mechanism's counter row: what the model reported of one Object's own
/// accesses, not every access and not an ownership grant.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub notifications: u64,
    pub accesses: u64,
    pub subregions: u32,
}

/// The native KV pool's last observation (`memory::access::Usage`), when the
/// model published one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvRow {
    pub object_namespace: u64,
    pub object_slot: u32,
    pub version: u64,
    pub counts: Counts,
}

/// One physical state view's counter row: a
/// consecutive interval of one exact Object version, in physical
/// Object-relative offsets.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateRow {
    pub object_namespace: u64,
    pub object_slot: u32,
    pub version: u64,
    pub offset: u64,
    pub bytes: u64,
    pub bank: u32,
    pub role: u32,
    pub layer: u32,
    pub counts: Counts,
}

/// One independently movable KV tail block. The owner supplies its mapping
/// index, charged bytes, decayed heat and current tier (RAM = 0, VRAM = 1).
/// Object/version identifies the same physical backing as a StateRow.
/// Placement may reorder rows and writes `target` using the same tier values.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Block {
    pub index: u32,
    pub object_namespace: u64,
    pub object_slot: u32,
    pub version: u64,
    pub bytes: u64,
    pub heat: u64,
    pub tier: u32,
    pub target: u32,
}

/// The name a loader looks the entry up by.
pub const ENTRY: &str = "mos_policy";
/// The symbol a policy exports the ABI version it was built against under.
pub const VERSION_SYMBOL: &str = "mos_policy_version";
/// The symbol a policy exports the `HOOK_*` bits it serves under: a round
/// asks only for those, and fills no table for a hook the policy does not read.
pub const HOOKS_SYMBOL: &str = "mos_policy_hooks";

/// What a model's placement mechanism counted since its Instance started.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub alone_windows: u64,
    pub decode_windows: u64,
    pub pool_ns: u64,
    pub pool_jobs: u64,
    pub blob_bytes: u64,
    pub pcie_image: u32,
}

/// One tier's measured cost, and the tier a policy routes to.
///
/// `latency_ns` is per token and indexed by variant, so a policy never
/// learns a second order; `choice` is the variant (`-1`: the mechanism's
/// own choice stands). A zero latency is unknown, not free.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Tier {
    pub bytes: u64,
    pub latency_ns: [u64; 4],
    pub bytes_per_second: [u64; 4],
    pub variants: u32,
    pub choice: i32,
}
/// What the queue holds, as the `fill` half of `HOOK_PLAN` sees it: the
/// Requests waiting for the model and the rows they would take, beside the
/// model's own row capacity for one Step.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Queue {
    pub waiting: u32,
    pub rows: u64,
    pub capacity: u64,
}

/// The request being admitted, as the mechanism knows it at that point.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Request {
    pub request: u64,
    pub instance: u64,
    pub deadline: u64,
    pub work: u64,
}

/// The admission plan: nonzero `tokens` caps the Request's output budget.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub tokens: u32,
}

/// Request identity local to its owning Instance/pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Handle {
    /// Owner-assigned Request table index.
    pub slot: u32,
}

/// One Request's row in a Step: the slot it owns, the next token to emit and
/// the prompt span. `position < count` marks a prefill row, otherwise decode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Work {
    pub handle: Handle,
    pub request: u32,
    pub position: u32,
    pub token: u32,
    pub count: u32,
}
/// Owner-ready candidates and useful progress for the current turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ReadyRequest {
    pub work: Work,
    /// Useful progress of the exact next action whose pass costs are listed.
    pub ready_tokens: u32,
    /// Policy cap on extra verification rows; zero keeps only target progress.
    pub proposals: u32,
    pub deadline: u64,
}

/// Owner-selected limits for the NEXT round; changing them cannot mutate a
/// posted Step or its progress. Image bounds limit capacity, not serving policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct StepBudget {
    pub prefill_tokens: u32,
    pub prefill_batch: usize,
    pub decode_batch: usize,
}
/// Owner policy inputs for the same turn as the physical pass budget.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct RowPolicy {
    pub cursor: usize,
    pub policy: u32, // Round robin = 0, deadline = 1, LRU = 2.
    pub last_phase: u32, // Prefill = 0, decode = 1, no preceding Step = 2.
    pub mixed: bool,
    pub max_batch: usize,
    pub budget: StepBudget,
}

/// HOOK_PLAN's ready queue, in place. The object publishes `len` candidates
/// in dispatch order, their useful progress, phase, anchor and row limits.
#[repr(C)]
pub struct Batch {
    pub ready: *mut ReadyRequest, // queue.waiting input rows; len output rows.
    pub len: u32,
    pub order: RowPolicy,
    pub first: u32,
}

/// One Instance the owner may post a Step for, as `HOOK_SCHEDULE` sees it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Contender {
    pub id: u64,
    /// Latency = 0, Batch = 1.
    pub class: u32,
    /// Ready or Quiescing: it may post.
    pub ready: u32,
    /// Its Step's device channel; -1 when the Step may take the captured path.
    pub channel: i32,
    /// Its Steps that have not fenced.
    pub in_flight: u32,
    /// Its channel's runlist serves the Compute engine.
    pub compute: u32,
    /// The object writes nonzero to let it post now. The owner still holds it
    /// back while another Step runs on a channel it shares.
    pub dispatch: u32,
    /// The owner-measured post-to-fence time of its last Step that emitted,
    /// and how many such Steps it has measured.
    pub step_ns: u64,
    pub observed: u64,
    /// Its earliest token deadline and earliest one still on time; 0 for none.
    pub due_first: u64,
    pub due_next: u64,
    /// Bit c: its runlist preempts channel c's on the device, both runlist
    /// priority and compute preemption enabled.
    pub preempts: u64,
    /// The last accepted words for this id. Initially zero unless both
    /// owner objects declare the same nonzero schedule state version.
    pub kept: [u64; 2],
}

/// `HOOK_SCHEDULE`'s table: every contender in, the dispatch bits and the
/// contender whose Compute runlist runs High out.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    pub contenders: *mut Contender,
    pub len: u32,
    pub now: u64,
    /// An index into `contenders`, or -1 for no change of runlist priority.
    pub high: i32,
}

/// The placement table a mechanism reads. No `Option`, so a policy writes
/// every field and the record is the whole layout: a share is -1 until it
/// names one.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The RAM tier scans in the walk's order instead of the mechanism's draw.
    pub lru: u32,
    /// The fixed PCIe share, or -1.
    pub pcie_num: i32,
    /// The share `PcieAuto` refined, or -1.
    pub pcie_auto: i32,
    /// The owner may run a Step's prompt rows as the model's prefill.
    pub prefill: u32,
    /// The route rank from which a missed Expert is neither read nor computed.
    pub tail_skip: u32,
    /// The share of the RAM tier's pool the ranked seed may keep, in 256ths.
    pub ram_keep: u32,
}
impl Placement {
    /// A table with no field set: what a fresh policy is handed.
    pub const NONE: Self = Self {
        lru: 0,
        pcie_num: -1,
        pcie_auto: -1,
        prefill: 0,
        tail_skip: 0,
        ram_keep: 0,
    };
    /// The share `pcie_num` names, if it names one.
    pub fn share(self) -> Option<u16> {
        u16::try_from(self.pcie_num).ok()
    }
    /// The share `pcie_auto` refined, if it refined one.
    pub fn automatic(self) -> Option<u16> {
        u16::try_from(self.pcie_auto).ok()
    }
    /// The keep share, at most the whole pool (256).
    pub fn keep(self) -> u16 {
        self.ram_keep.min(256) as u16
    }
}

/// One adaptive-tier swap: `incoming` takes `outgoing`'s VRAM slot in `layer`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Swap {
    pub gain: f32,
    pub layer: u32,
    pub incoming: u32,
    pub outgoing: u32,
    pub slot: u32,
    /// Writing round; zero means free.
    pub round: u32,
}

/// What one Request's preceding decode window did, as its draft policy reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DraftOutcome {
    /// Bit 0 (`LOOKUP`): the window carried a lookup draft.
    pub flags: u32,
    pub rows: u32,
    pub accepted: u32,
    pub matched: u32,
    /// The window's measured time.
    pub ms: f64,
}
impl DraftOutcome {
    pub const LOOKUP: u32 = 1;
    pub fn lookup(self) -> bool {
        self.flags & Self::LOOKUP != 0
    }
}

/// The adaptive tier's counts and pending swaps. Source facts are borrowed
/// through `Context`, shared with the Join hook.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Swaps {
    /// Layers and Experts a layer.
    pub layers: u32,
    pub experts: u32,
    /// Read-only routing counts in (layer, Expert) order, borrowed for this call.
    pub usage: *const f32,
    pub usage_len: u32,
    /// Output multiplier applied to the original counts only after a successful hook; starts at 1.
    pub decay: f32,
    /// Current worker records, borrowed read-only between Steps.
    pub pending: *const Swap,
    /// Only entries named by `changed` are output, including round zero to clear.
    pub updates: [Swap; SWAPS],
    pub changed: [u64; 2],
}

impl Swaps {
    /// Read this hook's latest record, including an earlier change in the same call.
    /// # Safety
    /// `i < SWAPS`; `pending` names SWAPS live records, read-only until the hook returns.
    pub unsafe fn current(&self, i: usize) -> Swap {
        if self.changed[i / 64] & (1 << (i % 64)) != 0 { self.updates[i] }
        else { *self.pending.add(i) }
    }
    pub fn set(&mut self, i: usize, swap: Swap) {
        self.updates[i] = swap;
        self.changed[i / 64] |= 1 << (i % 64);
    }
}

/// One ready Request's next decode window and preceding fenced outcome.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Drafts {
    /// What the last window did; the loader fills it once.
    pub outcome: DraftOutcome,
    /// The Request's history through the token the window feeds, read-only
    /// for the call; null when there is no next window.
    pub history: *const u32,
    pub history_len: u32,
    /// The MTP's own drafts for it, empty when it has none.
    pub mtp: [u32; DRAFTS],
    /// Available MTP drafts on entry; the policy may shorten them to zero.
    pub mtp_len: u32,
    /// The most drafts the window carries.
    pub widest: u32,
    /// What a policy writes: the lookup drafts and their match length.
    pub lookup: [u32; DRAFTS],
    pub lookup_len: u32,
    pub matched: u32,
}
impl Drafts {
    pub const EMPTY: Self = Self {
        outcome: DraftOutcome {
            flags: 0,
            rows: 0,
            accepted: 0,
            matched: 0,
            ms: 0.0,
        },
        history: core::ptr::null(),
        history_len: 0,
        mtp: [0; DRAFTS],
        mtp_len: 0,
        widest: 0,
        lookup: [0; DRAFTS],
        lookup_len: 0,
        matched: 0,
    };
}

/// Layers a Join table may carry, and entries a layer may have: the Join
/// bank's own bound (`os/model/join.rs`), one u32 destination per entry.
pub const JOIN_LAYERS: usize = 64;
pub const JOIN_ENTRIES: usize = 512;
/// Bits a facts array holds, one per (layer, entry).
pub const JOIN_BITS: usize = JOIN_LAYERS * JOIN_ENTRIES / 8;

/// The composed prompt's Join sizing and destinations for one publication.
/// Source facts are borrowed through `Context`, shared with the tier hook.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Join {
    pub layers: u32,
    pub entries: u32,
    /// Input facts: one-Request window and PCIe group support for this Step.
    pub window: u32,
    pub pcie_supported: u32,
    /// Per layer: the strategy its dispatch follows (a `Strategy` value).
    pub strategy: [u32; JOIN_LAYERS],
    /// Compact layer-major sources: `layers * entries` Target values, stride `entries`.
    pub targets: [u32; JOIN_LAYERS * JOIN_ENTRIES],
    /// PCIe fraction (out of 256) of routed misses and staging quota.
    pub pcie: u32,
    pub room: u32,
    /// The policy sets this to 1 to publish its tables; 0 keeps the last table.
    pub publish: u32,
}
impl Join {
    /// Whether `bits` holds (layer, key).
    pub fn fact(bits: &[u8; JOIN_BITS], layer: u32, key: u32) -> bool {
        let at = layer as usize * JOIN_ENTRIES + key as usize;
        at < JOIN_LAYERS * JOIN_ENTRIES && bits[at / 8] & (1 << (at % 8)) != 0
    }
    /// Record that `bits` holds (layer, key).
    pub fn set_fact(bits: &mut [u8; JOIN_BITS], layer: u32, key: u32, held: bool) {
        let at = layer as usize * JOIN_ENTRIES + key as usize;
        if at >= JOIN_LAYERS * JOIN_ENTRIES {
            return;
        }
        let mask = 1 << (at % 8);
        if held {
            bits[at / 8] |= mask;
        } else {
            bits[at / 8] &= !mask;
        }
    }
}

/// What a policy is handed for one round: the tables it may write and what
/// the mechanism measured.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Context {
    /// The ABI this loader speaks; a policy may refuse a different one.
    pub version: u32,
    /// Which hooks this round asks for (the `HOOK_*` bits).
    pub hooks: u32,
    pub counters: Counters,
    /// Non-null owner-held bitmaps, valid and read-only for this call, indexed
    /// with `JOIN_ENTRIES` stride. Resident takes precedence over mapped RAM.
    pub resident: *const [u8; JOIN_BITS],
    /// Retained RAM blobs with a current GPU alias.
    pub at_hand: *const [u8; JOIN_BITS],
    /// The link's measured rate in bytes a second; 0 while unmeasured.
    pub link: u64,
    /// The placement table the mechanism reads now, and the one it reads next.
    pub placement: Placement,
    pub placement_out: Placement,
    /// The swap table, when the model has one and `HOOK_TIER` is set.
    pub swaps: *mut Swaps,
    /// The draft table, when the model has one and `HOOK_DRAFT` is set.
    pub drafts: *mut Drafts,
    /// The native KV pool's last observation, and whether the model
    /// published one (`kv_present != 0`).
    pub kv: KvRow,
    pub kv_present: u32,
    /// The model's retained state-view counter rows: `state_len` of
    /// `states` are live, the rest zero.
    pub states: *const StateRow,
    pub state_len: u32,
    /// HOOK_PLACEMENT's KV destinations and VRAM room after mandatory backing.
    pub blocks: *mut Block,
    pub block_len: u32,
    pub block_room: u64,
    /// The composed prompt's Join table, when the model has one and
    /// `HOOK_JOIN` is set: the mechanism's facts in, the policy's
    /// destinations out.
    pub join: *mut Join,
    /// The tier costs, when the model measured one and `HOOK_ROUTE` is set:
    /// the numbers in, the chosen variant out.
    pub tier: *mut Tier,
    /// The admission sizing, when `HOOK_PLAN` is set: the queue and the
    /// request in, the Step's plan out.
    pub queue: Queue,
    pub request: Request,
    /// The mechanism's available work budget for `HOOK_PLAN`.
    pub budget: u64,
    pub plan: Plan,
    pub batch: *mut Batch,
    /// The owner's schedule table when `HOOK_SCHEDULE` is set.
    pub schedule: *mut Schedule,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            version: VERSION,
            hooks: 0,
            counters: Counters::default(),
            resident: &[0; JOIN_BITS],
            at_hand: &[0; JOIN_BITS],
            link: 0,
            placement: Placement::NONE,
            placement_out: Placement::NONE,
            swaps: core::ptr::null_mut(),
            drafts: core::ptr::null_mut(),
            kv: KvRow::default(),
            kv_present: 0,
            states: core::ptr::null(),
            state_len: 0,
            blocks: core::ptr::null_mut(),
            block_len: 0,
            block_room: 0,
            join: core::ptr::null_mut(),
            tier: core::ptr::null_mut(),
            queue: Queue::default(),
            request: Request::default(),
            budget: 0,
            plan: Plan::default(),
            batch: core::ptr::null_mut(),
            schedule: core::ptr::null_mut(),
        }
    }
}

/// The one entry a policy exports: `mos_policy`.
///
/// It reads `context` and returns `OK`, `INVALID` or `UNSUPPORTED`. A policy
/// that cannot serve a hook leaves that hook's table as it found it.
pub type Entry = extern "C" fn(context: *mut Context) -> i32;

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    #[test]
    fn placement_shares_name_only_what_fits() {
        let none = Placement::NONE;
        assert_eq!((none.share(), none.automatic()), (None, None));
        let set = Placement { pcie_num: 40, pcie_auto: 65535, ..none };
        assert_eq!((set.share(), set.automatic()), (Some(40), Some(65535)));
        let wide = Placement { pcie_num: 65536, pcie_auto: -2, ..none };
        assert_eq!((wide.share(), wide.automatic()), (None, None));
    }

    #[test]
    fn keep_is_at_most_the_whole_pool() {
        let keep = |ram_keep| Placement { ram_keep, ..Placement::NONE }.keep();
        assert_eq!((keep(0), keep(255), keep(256), keep(u32::MAX)), (0, 255, 256, 256));
    }

    #[test]
    fn draft_outcome_reads_the_lookup_bit_only() {
        let flags = |flags| DraftOutcome { flags, ..Default::default() }.lookup();
        assert!(!flags(0));
        assert!(flags(DraftOutcome::LOOKUP));
        assert!(flags(DraftOutcome::LOOKUP | 2));
        assert!(!flags(2));
    }

    #[test]
    fn join_facts_set_clear_and_ignore_out_of_range() {
        let mut bits = [0u8; JOIN_BITS];
        Join::set_fact(&mut bits, 2, 5, true);
        assert!(Join::fact(&bits, 2, 5));
        assert!(!Join::fact(&bits, 2, 4));
        assert!(!Join::fact(&bits, 1, 5));
        assert_eq!(bits[(2 * JOIN_ENTRIES + 5) / 8], 1 << 5);
        Join::set_fact(&mut bits, 2, 6, true);
        Join::set_fact(&mut bits, 2, 5, false);
        assert!(!Join::fact(&bits, 2, 5) && Join::fact(&bits, 2, 6));
        // Past the table: reads false and writes change nothing.
        let last = JOIN_LAYERS as u32 - 1;
        Join::set_fact(&mut bits, last, JOIN_ENTRIES as u32 - 1, true);
        assert!(Join::fact(&bits, last, JOIN_ENTRIES as u32 - 1));
        let before = bits;
        Join::set_fact(&mut bits, JOIN_LAYERS as u32, 0, true);
        Join::set_fact(&mut bits, 0, (JOIN_LAYERS * JOIN_ENTRIES) as u32, true);
        assert_eq!(bits, before);
        assert!(!Join::fact(&bits, JOIN_LAYERS as u32, 0));
    }

    #[test]
    fn default_context_carries_the_version_and_no_tables() {
        let context = Context::default();
        assert_eq!((context.version, context.hooks), (VERSION, 0));
        assert!(context.swaps.is_null() && context.drafts.is_null());
        assert!(context.join.is_null() && context.states.is_null() && context.blocks.is_null());
        assert_eq!(context.placement, Placement::NONE);
        assert_eq!(context.placement_out, Placement::NONE);
    }
}
