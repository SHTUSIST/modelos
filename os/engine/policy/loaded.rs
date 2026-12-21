// SPDX-License-Identifier: MIT
//! A policy that is an ELF shared object, loaded into a running Instance
//! (docs/todo.md 4a; quote 399).
//!
//! The OS has no dynamic loader of its own (no Linux modules, no user mode),
//! so `elf_loader` maps the object's segments, relocates them and resolves
//! its imports; the mapping, the symbol scope and the ABI are ours. The
//! object is built against `modelos-policy-abi`, exports one entry
//! (`mos_policy`) and the version it was built for (`mos_policy_version`),
//! and imports nothing: the loader resolves a name only against what this
//! module exports, and refuses an object that wants anything else.
//!
//! The object runs between Steps, on the owner core, and only writes the
//! tables it is handed. Nothing here is on a token path.

use crate::engine::policy::abi;
use alloc::boxed::Box;
use core::alloc::Layout;
use core::ffi::c_void;
use core::ptr::NonNull;
use elf_loader::{
    mmap::{MapFlags, Mmap, ProtFlags},
    Loader, RelocatedDylib,
};

/// Page size the loader's own segment arithmetic assumes.
const PAGE: usize = 0x1000;

/// The one page mapping the host and the guest each provide.
///
/// The guest's direct map is writable and executable RAM, so a segment needs
/// no protection change; a host build's heap is not executable, so it marks
/// each fresh mapping executable before calling into it. Both
/// cases are the same `Mmap`: allocate the whole segment space, let the
/// loader copy each segment in, and release it when the object drops.
struct Map;

impl Mmap for Map {
    unsafe fn mmap(
        addr: Option<usize>,
        len: usize,
        _prot: ProtFlags,
        _flags: MapFlags,
        _offset: usize,
        _fd: Option<i32>,
        need_copy: &mut bool,
    ) -> elf_loader::Result<NonNull<c_void>> {
        *need_copy = true;
        if let Some(addr) = addr {
            // A later segment of the same object: the loader placed the
            // object's whole span at the first call, so this is inside it.
            return Ok(NonNull::new_unchecked(addr as *mut c_void));
        }
        let layout = Layout::from_size_align_unchecked(len, PAGE);
        let memory = alloc::alloc::alloc(layout);
        if memory.is_null() {
            return Err(elf_loader::Error::ParseEhdrError {
                msg: "policy segment space".into(),
            });
        }
        // The guest's direct map is executable; host heap pages need mprotect.
        #[cfg(not(target_os = "none"))]
        {
            extern "C" {
                fn mprotect(address: *mut c_void, len: usize, prot: i32) -> i32;
            }
            let _ = mprotect(memory.cast(), len, 0x1 | 0x2 | 0x4);
        }
        Ok(NonNull::new_unchecked(memory.cast()))
    }
    unsafe fn mmap_anonymous(
        addr: usize,
        len: usize,
        _prot: ProtFlags,
        _flags: MapFlags,
    ) -> elf_loader::Result<NonNull<c_void>> {
        let at = addr as *mut u8;
        // A `.bss` tail inside the object's own span, already zeroed here by
        // the loader's first mapping; clearing again keeps the contract.
        core::slice::from_raw_parts_mut(at, len).fill(0);
        Ok(NonNull::new_unchecked(at.cast()))
    }
    unsafe fn munmap(addr: NonNull<c_void>, len: usize) -> elf_loader::Result<()> {
        alloc::alloc::dealloc(
            addr.as_ptr().cast(),
            Layout::from_size_align_unchecked(len, PAGE),
        );
        Ok(())
    }
    unsafe fn mprotect(
        _addr: NonNull<c_void>,
        _len: usize,
        _prot: ProtFlags,
    ) -> elf_loader::Result<()> {
        Ok(())
    }
}

/// The object's bytes, read by offset.
///
/// `elf_loader`'s own `ElfBinary` slices its input directly, so an object
/// whose header names a section past the bytes it carries panics inside the
/// loader instead of failing the load. A control port carries whatever a
/// client sent, so the read is bounds-checked here and a short object is a
/// refusal.
struct Bytes<'a> {
    data: &'a [u8],
}

impl elf_loader::object::ElfObject for Bytes<'_> {
    fn file_name(&self) -> &core::ffi::CStr {
        // A name for the loader's own diagnostics; it opens no file.
        c"policy"
    }
    fn read(&mut self, buf: &mut [u8], offset: usize) -> elf_loader::Result<()> {
        let end = offset
            .checked_add(buf.len())
            .filter(|end| *end <= self.data.len())
            .ok_or(elf_loader::Error::ParseEhdrError {
                msg: "policy shorter than its header names".into(),
            })?;
        buf.copy_from_slice(&self.data[offset..end]);
        Ok(())
    }
    fn as_fd(&self) -> Option<i32> {
        None
    }
}

/// One loaded policy: its mapped object, its entry, and the ABI it names.
struct Loaded {
    /// Kept, never read: it owns the mapping `entry` points into, and a
    /// policy's code lives in those segments, not in this module's.
    _object: RelocatedDylib<'static>,
    entry: abi::Entry,
    /// The `HOOK_*` bits the object serves.
    hooks: u32,
}

impl Loaded {
    /// Map, relocate and look up one policy object.
    ///
    /// The object must be `ET_DYN`, export `mos_policy_version` as its ABI
    /// version, `mos_policy_hooks` as the hooks it serves and `mos_policy` as
    /// its one entry. Anything else is `Invalid`;
    /// nothing is retained on a refusal.
    fn new(bytes: &[u8]) -> crate::Result<Self> {
        if bytes.len() < 4 || bytes[..4] != [0x7f, b'E', b'L', b'F'] {
            return Err(crate::Error::Invalid);
        }
        let mut loader = Loader::<Map>::new();
        let input = Bytes { data: bytes };
        let object = loader
            .easy_load_dylib(input)
            .map_err(|_| crate::Error::Invalid)?;
        // Nothing to resolve against: a policy imports nothing, and a shared
        // object scope of one object is this object itself.
        let scope = core::iter::empty::<&'static RelocatedDylib<'static>>();
        let object = object
            .easy_relocate(scope, &|_| None)
            .map_err(|_| crate::Error::Invalid)?;
        // Safety: the object stays mapped in `self` for as long as either
        // symbol is read, and both are the object's own definitions.
        let version = unsafe { object.get::<u32>(abi::VERSION_SYMBOL) }
            .map(|symbol| unsafe { *(symbol.into_raw() as *const u32) })
            .ok_or(crate::Error::Invalid)?;
        if version != abi::VERSION {
            return Err(crate::Error::Invalid);
        }
        let hooks = unsafe { object.get::<u32>(abi::HOOKS_SYMBOL) }
            .map(|symbol| unsafe { *(symbol.into_raw() as *const u32) })
            .ok_or(crate::Error::Invalid)?;
        let entry = unsafe { object.get::<abi::Entry>(abi::ENTRY) }
            .map(|symbol| *symbol)
            .ok_or(crate::Error::Invalid)?;
        Ok(Self {
            _object: object,
            entry,
            hooks,
        })
    }
    /// Whether the object serves `hook`.
    fn serves(&self, hook: u32) -> bool {
        self.hooks & hook != 0
    }
}

/// The policy every Instance loads at registration (`os/policy-default`,
/// built by `os/build.rs`): Strata's run-time rules. A control-port attach
/// replaces it.
pub const DEFAULT: &[u8] = include_bytes!(env!("MODELOS_DEFAULT_POLICY"));

/// One Instance's policy object and the adaptive tier's scratch table.
///
/// `Swaps` borrows the mechanism's counts and pending records during the hook.
/// Only the hook's changed entries and decay publish after a successful call.
pub struct Policy {
    object: Loaded,
    pub(crate) knobs: super::knobs::Knobs,
    /// The object's bytes, to map it again when a new model binds.
    image: Box<[u8]>,
    swaps: Box<abi::Swaps>,
    /// The Join table a round hands the object: the mechanism's facts in,
    /// the policy's destinations out. Boxed because it is the largest table
    /// the ABI carries, and retained because a round runs once a Step.
    join: Box<abi::Join>,
}

impl Policy {
    /// Load an object for an Instance.
    pub fn new(bytes: &[u8]) -> crate::Result<Self> {
        let object = Loaded::new(bytes)?;
        let knobs = unsafe { super::knobs::Knobs::load(&object._object, abi::tuning::SYMBOL)? };
        let image = bytes.into();
        let swaps = Box::<abi::Swaps>::new_zeroed();
        let join = Box::<abi::Join>::new_zeroed();
        // Both are plain data, so all-zero is the empty table.
        Ok(Self {
            object,
            knobs,
            image,
            swaps: unsafe { swaps.assume_init() },
            join: unsafe { join.assume_init() },
        })
    }
    /// The ABI version the object was built for.
    pub fn version(&self) -> u32 {
        abi::VERSION
    }
    /// Bytes the object's segments occupy.
    pub fn bytes(&self) -> usize {
        self.object._object.map_len()
    }
    /// A newly bound model counts from zero, so the object starts over: a
    /// fresh mapping of the same bytes, with nothing it learned.
    pub(crate) fn restart(&mut self) -> crate::Result<()> {
        let object = Loaded::new(&self.image)?;
        let mut knobs = unsafe { super::knobs::Knobs::load(&object._object, abi::tuning::SYMBOL)? };
        knobs.copy_from(&self.knobs)?;
        self.knobs = knobs;
        self.object = object;
        Ok(())
    }
    fn region(&self) -> crate::Result<Option<abi::StateRegion>> {
        let map = &self.object._object;
        // As with mos_policy, a trusted provider supplies the declared function ABI.
        let Some(export) = (unsafe { map.get::<abi::StateExport>(abi::STATE_SYMBOL) }) else {
            return Ok(None);
        };
        let region = export();
        if region.schema == 0 || region.bytes == 0
            || !super::knobs::writable(map, region.data as usize, region.bytes)
            || self.knobs.overlaps(region.data as usize, region.bytes)
        {
            return Err(crate::Error::Invalid);
        }
        Ok(Some(region))
    }

    /// Called once at the fence, so a waiting candidate gets the latest state.
    /// Either side can opt out. Two providers that opt in must agree exactly.
    pub(crate) fn migrate_from(&mut self, previous: &Self) -> crate::Result<bool> {
        let Some(to) = self.region()? else { return Ok(false) };
        let Some(from) = previous.region()? else { return Ok(false) };
        if (from.schema, from.bytes) != (to.schema, to.bytes) {
            return Err(crate::Error::Invalid);
        }
        // Distinct mappings, both still owned. Copying as bytes preserves padding.
        unsafe { core::ptr::copy_nonoverlapping(from.data, to.data, to.bytes) };
        Ok(true)
    }

    /// The placement and tier hooks, in one round between Steps.
    ///
    /// The mechanism's counted state fills the ABI tables, the object runs
    /// once, and what it wrote becomes the mechanism's next table. A refusal
    /// (`INVALID`/`UNSUPPORTED` from the object) leaves both as they were.
    #[cfg(test)]
    pub(crate) fn place(
        &mut self,
        placement: crate::engine::policy::abi::Placement,
        counters: crate::engine::policy::Counters,
        link: u64,
        table: Option<&dyn crate::model::Runtime<'_>>,
        inputs: &mut Inputs,
    ) -> Option<crate::engine::policy::abi::Placement> {
        self.try_place(placement, counters, link, table, inputs).ok().flatten()
    }

    pub(crate) fn try_place(
        &mut self,
        placement: crate::engine::policy::abi::Placement,
        counters: crate::engine::policy::Counters,
        link: u64,
        table: Option<&dyn crate::model::Runtime<'_>>,
        inputs: &mut Inputs,
    ) -> crate::Result<Option<abi::Placement>> {
        let mut context = abi::Context {
            placement,
            placement_out: placement,
            counters,
            link,
            blocks: inputs.blocks.as_mut_ptr(),
            block_len: inputs.blocks.len() as u32,
            block_room: inputs.block_room,
            ..inputs.context(abi::HOOK_PLACEMENT)
        };
        if !self.object.serves(abi::HOOK_PLACEMENT) {
            inputs.blocks.clear();
            return Ok(None);
        }
        let table = table.filter(|_| self.object.serves(abi::HOOK_TIER))
            .filter(|table| table.read_swaps(&mut self.swaps));
        if let Some(table) = table {
            (context.resident, context.at_hand) = table.policy_sources();
            context.hooks |= abi::HOOK_TIER;
            context.swaps = &mut *self.swaps as *mut abi::Swaps;
        }
        if (self.object.entry)(&mut context) != abi::OK
            || inputs.blocks.iter().any(|row| row.target > 1 || row.index as usize >= inputs.blocks.len()) {
            inputs.blocks.clear();
            return Err(crate::Error::Invalid);
        }
        if let Some(table) = table {
            table.write_swaps(&self.swaps);
        }
        let next = context.placement_out;
        Ok((next != placement).then_some(next))
    }
    /// Run the loaded Join policy once after batch planning, before any Step
    /// reader exists. Workers only borrow the resulting per-layer tables.
    pub(crate) fn join(&mut self, runtime: &dyn crate::model::Runtime<'_>, batch: &[crate::Work], plan: super::batch::BatchIntent<'_>, placement: abi::Placement, inputs: &Inputs) -> crate::Result<()> {
        let Some(bank) = runtime.join_policy().filter(|_| self.object.serves(abi::HOOK_JOIN)) else {
            return Ok(());
        };
        let (layers, entries) = (bank.layers() as usize, bank.entries() as usize);
        if layers > abi::JOIN_LAYERS || entries > abi::JOIN_ENTRIES {
            return Err(crate::Error::Capacity);
        }
        let join = &mut *self.join;
        join.layers = layers as u32;
        join.entries = entries as u32;
        join.window = 0;
        join.pcie_supported = 0;
        join.pcie = 0;
        join.room = 0;
        join.publish = 0;
        runtime.read_join(join, batch, plan);
        let (resident, at_hand) = runtime.policy_sources();
        let mut context = abi::Context {
            join,
            resident, at_hand,
            placement, placement_out: placement,
            counters: runtime.placement_counters().unwrap_or_default(),
            ..inputs.context(abi::HOOK_JOIN)
        };
        if (self.object.entry)(&mut context) == abi::OK && self.join.publish != 0 {
            if self.join.layers != layers as u32 || self.join.entries != entries as u32 {
                return Err(crate::Error::Invalid);
            }
            // External policy output is checked once at publication.
            unsafe { bank.publish(&self.join.strategy[..layers], &self.join.targets[..layers * entries], self.join.pcie, self.join.room) }?;
        }
        Ok(())
    }
    /// One plan hook publishes admission sizing or the ready batch table.
    pub(crate) fn plan(&self, context: &mut abi::Context) -> bool {
        context.hooks = abi::HOOK_PLAN;
        self.object.serves(abi::HOOK_PLAN) && (self.object.entry)(context) == abi::OK
    }
    /// Order candidates; work is the owner's slot-indexed boundary scratch/output.
    pub(crate) fn order(
        &self, ready: &mut [super::batch::ReadyRequest], work: &mut [crate::Work],
        order: super::batch::RowPolicy,
    ) -> crate::Result<Option<abi::Batch>> {
        let mut batch = abi::Batch {
            ready: ready.as_mut_ptr(), len: 0,
            order,
            first: 0,
        };
        let mut context = abi::Context { hooks: abi::HOOK_PLAN, batch: &mut batch,
            request: abi::Request { deadline: crate::platform::envelope::now_ns(), ..Default::default() },
            queue: abi::Queue { waiting: ready.len() as u32, rows: ready.iter().map(|r| u64::from(r.ready_tokens)).sum(), capacity: order.max_batch as u64 },
            ..Default::default() };
        if !self.plan(&mut context) || batch.len == 0 {
            return Ok(None);
        }
        // The loaded object's output crosses the boundary once, before any indexing.
        let count = batch.len as usize;
        if count > ready.len() || !ready[..count].iter().any(|r| r.work.handle.slot == batch.first) {
            return Err(crate::Error::Invalid);
        }
        // An external object may narrow the owner's Step limits or ignore
        // them (the sample just reverses the queue). Enforce them here too.
        batch.order.max_batch = batch.order.max_batch.min(order.max_batch);
        let budget = &mut batch.order.budget;
        budget.decode_batch = budget.decode_batch.min(order.budget.decode_batch);
        budget.prefill_batch = budget.prefill_batch.min(order.budget.prefill_batch);
        for r in &mut ready[..count] {
            let w = work.get_mut(r.work.handle.slot as usize).filter(|w| **w == r.work
                && r.ready_tokens != 0
                && r.ready_tokens <= w.count.saturating_sub(w.position).max(1))
                .ok_or(crate::Error::Invalid)?;
            if w.position < w.count {
                r.ready_tokens = r.ready_tokens.min(order.budget.prefill_tokens);
            }
            w.handle.slot = u32::MAX; // Reject a repeated external row without another table.
        }
        Ok(Some(batch))
    }
    /// The route hook: the tier costs the mechanism measured, and the
    /// variant this object picks for them.
    ///
    /// `None` (nothing measured, or an object without the hook) leaves the
    /// mechanism's own choice. The record is small, so it is built on this
    /// call's stack: a route runs on activation, not per token.
    pub(crate) fn route(&self, tier: &abi::Tier) -> Option<usize> {
        if !self.object.serves(abi::HOOK_ROUTE) {
            return None;
        }
        let mut tier = abi::Tier { choice: -1, ..*tier };
        let mut context = abi::Context {
            hooks: abi::HOOK_ROUTE,
            tier: &mut tier as *mut abi::Tier,
            ..abi::Context::default()
        };
        if (self.object.entry)(&mut context) != abi::OK {
            return None;
        }
        let choice = usize::try_from(tier.choice).ok()?;
        (choice < tier.latency_ns.len()).then_some(choice)
    }
    /// Run the draft hook for each ready Request before C4 allocates pass rows.
    pub(crate) fn draft(
        &mut self,
        table: &mut dyn crate::model::Runtime<'_>,
        ready: &mut [crate::engine::policy::batch::ReadyRequest],
        inputs: &Inputs,
    ) {
        let queue = crate::engine::policy::Queue { waiting: ready.len() as u32, rows: ready.iter().map(|r| u64::from(r.ready_tokens)).sum(), capacity: ready.len() as u64 };
        for ready in ready {
            let work = ready.work;
            let mut drafts = table.drafts(work);
            let available = drafts.mtp_len;
            let history_len = drafts.history_len;
            let mut context = abi::Context {
                queue,
                request: crate::engine::policy::Request { request: u64::from(work.request), work: u64::from(ready.ready_tokens), ..Default::default() },
                drafts: &mut drafts,
                ..inputs.context(abi::HOOK_DRAFT)
            };
            if self.object.serves(abi::HOOK_DRAFT) && (self.object.entry)(&mut context) == abi::OK {
                let len = (drafts.lookup_len as usize).min(abi::DRAFTS);
                if len != 0 && drafts.matched <= history_len {
                    table.set_lookup(work, &drafts.lookup[..len], drafts.matched as usize);
                    ready.proposals = len as u32;
                } else { ready.proposals = drafts.mtp_len.min(available); }
            } else { ready.proposals = available; }
        }
    }

}

/// The owner schedules all Instances through one mapping. Only the last
/// accepted answer supplies per-Instance state to a later call.
pub struct OwnerPolicy {
    object: Loaded,
    schema: u32,
    pub(crate) knobs: super::knobs::Knobs,
    pending: Option<(u64, Loaded, u32, super::knobs::Knobs)>,
    backup: Option<(u64, Loaded, u32, super::knobs::Knobs, alloc::vec::Vec<abi::Contender>)>,
    facts: alloc::vec::Vec<abi::Contender>,
    view: alloc::vec::Vec<abi::Contender>,
    last: alloc::vec::Vec<abi::Contender>,
    /// Calls the object refused, or whose output broke the contract.
    pub refusals: u64,
}

impl OwnerPolicy {
    /// Load an owner object. State migration is optional even at the same ABI.
    pub fn new(bytes: &[u8]) -> crate::Result<Self> {
        let object = Loaded::new(bytes)?;
        if !object.serves(abi::HOOK_SCHEDULE) {
            return Err(crate::Error::Invalid);
        }
        // The exported u32 belongs to this live mapping, like mos_policy_hooks.
        let schema = unsafe { object._object.get::<u32>(abi::SCHEDULE_STATE_SYMBOL) }
            .map_or(0, |symbol| unsafe { *(symbol.into_raw() as *const u32) });
        Ok(Self {
            knobs: unsafe { super::knobs::Knobs::load(&object._object, abi::tuning::SCHEDULE_SYMBOL)? },
            object, schema, pending: None, backup: None, refusals: 0,
            facts: Default::default(), view: Default::default(), last: Default::default(),
        })
    }
    /// Bytes the object's segments occupy.
    pub fn bytes(&self) -> usize {
        self.object._object.map_len()
    }
    /// Keep the incumbent until a real contender table accepts the new object.
    pub(crate) fn stage(&mut self, ticket: u64, next: Self) {
        self.pending = Some((ticket, next.object, next.schema, next.knobs));
    }
    pub(crate) fn previous(&self) -> Option<u64> {
        self.backup.as_ref().map(|b| b.0)
    }
    pub(crate) fn cancel_trial(&mut self) {
        self.pending = None;
    }
    pub(crate) fn restore(&mut self) -> Option<u64> {
        let (ticket, object, schema, knobs, last) = self.backup.take()?;
        (self.object, self.schema, self.knobs, self.last) = (object, schema, knobs, last);
        Some(ticket)
    }
    /// Refuse edits to parameters that are about to be superseded.
    pub(crate) fn replacing(&self) -> bool {
        self.pending.is_some() || crate::engine::owner_loop::install_waiting()
    }
    /// The hook may write dispatch, kept and high. Compare the rest with the
    /// owner's copy, so a hook cannot make a Copy channel eligible for High.
    fn decide(&mut self, entry: abi::Entry, migrate: bool, now: u64) -> Option<Option<usize>> {
        self.view.clear();
        self.view.extend_from_slice(&self.facts);
        if migrate {
            for row in &mut self.view {
                if let Some(old) = self.last.iter().find(|old| old.id == row.id) {
                    row.kept = old.kept;
                }
            }
        }
        let mut schedule = abi::Schedule {
            contenders: self.view.as_mut_ptr(), len: self.view.len() as u32, now, high: -1,
        };
        let mut context = abi::Context { hooks: abi::HOOK_SCHEDULE, schedule: &mut schedule, ..Default::default() };
        let decided = entry(&mut context) == abi::OK;
        let high = usize::try_from(schedule.high).ok();
        if !decided || schedule.now != now || schedule.len as usize != self.view.len()
            || schedule.contenders != self.view.as_mut_ptr() || schedule.high < -1
            || high.is_some_and(|at| self.facts.get(at).is_none_or(|c| c.compute == 0))
            || self.view.iter().zip(&self.facts).any(|(row, facts)| {
                *row != abi::Contender { dispatch: row.dispatch, kept: row.kept, ..*facts }
            })
        {
            self.refusals += 1;
            return None;
        }
        core::mem::swap(&mut self.view, &mut self.last);
        Some(high)
    }
    /// A refused trial leaves both the incumbent mapping and its state intact.
    /// Retry that pass on the incumbent. Only its own refusal reaches Table.
    pub(crate) fn schedule(&mut self, view: impl Iterator<Item = abi::Contender>, now: u64) -> Option<(&[abi::Contender], Option<usize>)> {
        self.facts.clear();
        self.facts.extend(view);
        if self.facts.is_empty() {
            self.last.clear();
            return Some((&[], None));
        }
        if let Some((ticket, next, schema, knobs)) = self.pending.take() {
            let high = self.decide(next.entry, schema != 0 && schema == self.schema, now);
            if let Some(high) = high {
                // decide swapped the old accepted rows into view. Retain them
                // together with the exact mapping and its writable parameters.
                use core::mem::{replace, take};
                self.backup = Some((crate::engine::owner_loop::install_status().1,
                    replace(&mut self.object, next), replace(&mut self.schema, schema),
                    replace(&mut self.knobs, knobs), take(&mut self.view)));
                crate::engine::owner_loop::finish_install(ticket, true);
                return Some((&self.last, high));
            }
            crate::engine::owner_loop::finish_install(ticket, false);
        }
        let high = self.decide(self.object.entry, true, now)?;
        Some((&self.last, high))
    }
}

/// The default object (`DEFAULT`) as the owner's.
impl Default for OwnerPolicy {
    fn default() -> Self {
        Self::new(DEFAULT).expect("the default owner object loads")
    }
}

/// Retained staging for the model counters and movable KV destinations.
#[derive(Clone, Default)]
pub struct Inputs {
    pub kv: Option<abi::KvRow>,
    pub states: alloc::vec::Vec<abi::StateRow>,
    pub blocks: alloc::vec::Vec<abi::Block>,
    pub block_room: u64,
}

impl Inputs {
    fn context(&self, hooks: u32) -> abi::Context {
        abi::Context { hooks, kv: self.kv.unwrap_or_default(), kv_present: u32::from(self.kv.is_some()),
            states: self.states.as_ptr(), state_len: self.states.len() as u32, ..Default::default() }
    }
    /// Read what the Instance's engine kept for a between-Steps round.
    pub(crate) fn refresh(&mut self, kv: Option<crate::memory::access::Usage>, states: Option<&[crate::memory::access::StateCounter]>) {
        self.kv = kv.map(|usage| abi::KvRow {
            object_namespace: usage.object.namespace,
            object_slot: usage.object.slot,
            version: usage.version,
            counts: usage.counts,
        });
        self.states.clear();
        if let Some(rows) = states {
            self.states.extend(rows.iter().flat_map(crate::memory::access::StateCounter::rows));
        }
    }
}

#[cfg(test)]
#[path = "loaded_tests.rs"]
pub(crate) mod tests;
