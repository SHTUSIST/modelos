// SPDX-License-Identifier: MIT
//! KV access observations belong to the same Object and placement version.
//! Caller charges one row per observed KV Object; these rows are policy data,
//! not a cache, placement table or independent allocator.
use crate::memory::{Error, Kind, ObjectId, Result};
use modelos_policy_abi::StateRow;
/// Owner-clock time over which a row's heat halves. A KV whose Instance
/// stopped running with heat `h` stays hot for `log2(h) + 1` half-lives: an
/// agent's tool call shorter than that keeps its KV in VRAM ahead of every
/// colder one.
pub const HALF_LIFE_NS: u64 = 1_000_000_000;

/// Used for both observation decay and the owner's next placement scan.
pub(crate) fn half_life_ns() -> u64 {
    crate::tuning::HALF_LIFE.get() as u64 * 1_000_000
}

/// `heat` after `elapsed_ns` of owner time: halved once per whole half-life.
pub fn decay(heat: u64, elapsed_ns: u64) -> u64 {
    let halvings = elapsed_ns / half_life_ns();
    if halvings >= u64::from(u64::BITS) {
        0
    } else {
        heat >> halvings
    }
}

/// One retained KV owner's access heat as of `at_ns`. It is hot while
/// its heat at the reading instant is nonzero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Heat {
    heat: u64,
    at_ns: u64,
}

impl Heat {
    pub const EMPTY: Self = Self { heat: 0, at_ns: 0 };
    /// The heat at `now`, decayed since the last observation.
    pub fn at(&self, now: u64) -> u64 {
        decay(self.heat, now.saturating_sub(self.at_ns))
    }
    /// Add this publication's raw notification counts, already accumulated
    /// across all retained KV Objects. Object counters remain cumulative policy
    /// inputs; switching between them cannot recount an earlier sample here.
    pub fn observe(&mut self, accesses: u64, now: u64) {
        self.heat = self.at(now).saturating_add(accesses);
        self.at_ns = self.at_ns.max(now);
    }
}

pub use modelos_policy_abi::Counts;
/// Read-only policy input for one exact KV Object/placement version. These
/// are sums of reported counter values since the Object was allocated, not a count
/// of every memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub object: ObjectId,
    pub version: u64,
    pub counts: Counts,
}
/// Consume one sample against an actual retained KV Mapping and canonical
/// Object pin. There is no source acquisition, placement or policy choice.
/// # Safety
/// The interval is already filtered by access::sampled. Same channel/PDB and active clear/drain as access::attribute, which the owner invalidates on a mapping change;
/// all mapping owners stay retained through the enclosing owner callback.
pub unsafe fn observe<'a, const O: usize, const R: usize>(
    memory: &mut crate::memory::ObjectMemory<O, R>,
    mappings: impl IntoIterator<Item = &'a crate::gpu::page_tables::Mapping>,
    event: crate::gpu::access::Event,
    range: (u64, u64),
) -> Result<Option<Usage>> {
    let Some(mapping) = crate::gpu::access::attribute(range, mappings)?
    else {
        return Ok(None);
    };
    let object = memory.get(mapping.owner().object())?;
    let entry = &mut memory.entries[object.id.slot as usize];
    if object.kind != Kind::KvBlock {
        return Ok(None);
    }
    let counts = &mut entry.counts;
    counts.notifications = counts.notifications.saturating_add(1);
    counts.accesses = counts.accesses.saturating_add(u64::from(event.count));
    counts.subregions |= event.subregions;
    entry.heat.observe(u64::from(event.count), crate::platform::envelope::now_ns());
    Ok(Some(Usage {
        object: object.id,
        version: object.version,
        counts: *counts,
    }))
}

impl<const O: usize, const R: usize> crate::memory::ObjectMemory<O, R> {
    pub(crate) fn block_heat(&self, id: ObjectId, now: u64) -> u64 {
        self.entries[id.slot as usize].heat.at(now)
    }
}

/// A model-declared state view in its selected bank's original Mapping.
/// The backing Object may also contain weights or other state; its Kind is
/// unchanged. This view grants neither initialization nor source ownership.
pub struct StateView<'a> {
    pub range: crate::memory::state::transfer::MappedRange<'a>,
    pub bank: u32,
    pub role: u32,
    pub layer: u32,
    /// This model's charged row, if it retains a complete per-view table.
    /// Without one, the single observation row is used instead.
    pub counter: Option<&'a StateCounter>,
}
/// The most Objects one state view runs through: a KV's extents.
const VIEW_OBJECTS: usize = crate::memory::state::kv::KV_EXTENTS;
/// One caller-charged counter row a view, with one entry for each Object the
/// view runs through, in VA order (a KV's extents; one entry for a view inside
/// one Mapping). Only the serialized attribution mechanism writes it; a
/// policy borrows its read-only value between Steps. A row lives in the
/// activation's composition and is rebuilt with it, so it ends with the Objects
/// it names, as an Object's own access counts do.
pub struct StateCounter([core::cell::Cell<Option<StateRow>>; VIEW_OBJECTS]);
impl StateCounter {
    pub const fn new() -> Self {
        Self([const { core::cell::Cell::new(None) }; VIEW_OBJECTS])
    }
    /// The view's interval in each Object it was observed in, in VA order.
    pub fn rows(&self) -> impl Iterator<Item = StateRow> + '_ {
        self.0.iter().filter_map(core::cell::Cell::get)
    }
}
/// Attribute only a complete granule within a model-declared state view.
/// Unlike native KV-pool accounting, this does not classify the entire
/// enclosing Tensor Object as KV. No mapping, allocation or policy changes.
/// A view across a KV's extents counts the granule toward each Object the
/// granule covers, in that Object's entry of the view's row; the result is
/// the last such Object's interval.
/// # Safety
/// The model supplied the actual state declaration and selected-bank binding;
/// same retained channel/PDB and active clear/drain as `observe`.
pub unsafe fn observe_state<const O: usize, const R: usize>(
    memory: &crate::memory::ObjectMemory<O, R>,
    usage: &mut Option<StateRow>,
    view: &StateView<'_>,
    event: crate::gpu::access::Event,
    (start, end): (u64, u64),
) -> Result<Option<StateRow>> {
    let granule = end - start;
    let (first, bytes) = (view.range.address(), view.range.bytes());
    if start < first || start - first >= bytes || granule > bytes - (start - first) {
        return Ok(None);
    }
    // Each Object the granule covers and the view's part in it, all checked
    // before any row changes.
    let mut parts = [None; VIEW_OBJECTS];
    let mut covered = 0u64;
    let run = view.range.mappings();
    for (index, mapping) in run.enumerate() {
        let at = mapping.virtual_address();
        let stop = at + mapping.bytes();
        if end <= at || stop <= start {
            continue;
        }
        let part = parts.get_mut(index).ok_or(Error::Invalid)?;
        let object = memory.get(mapping.owner().object())?;
        let (from, to) = (first.max(at), (first + bytes).min(stop));
        let offset = mapping.object_offset() + (from - at);
        covered += end.min(stop) - start.max(at);
        *part = Some(StateRow {
            object_namespace: object.id.namespace,
            object_slot: object.id.slot,
            version: object.version,
            offset,
            bytes: to - from,
            bank: view.bank,
            role: view.role,
            layer: view.layer,
            counts: Counts::default(),
        });
    }
    if covered != granule {
        return Err(Error::Invalid);
    }
    let mut last = None;
    for (index, part) in parts.into_iter().enumerate() {
        let Some(mut next) = part else {
            continue;
        };
        let previous = match view.counter {
            Some(counter) => counter.0[index].get(),
            None => *usage,
        };
        if let Some(old) = previous {
            let mut identity = old;
            identity.counts = Counts::default();
            if identity == next {
                next.counts = old.counts;
            }
        }
        next.counts.notifications = next.counts.notifications.saturating_add(1);
        next.counts.accesses = next.counts.accesses.saturating_add(u64::from(event.count));
        next.counts.subregions |= event.subregions;
        *usage = Some(next);
        if let Some(counter) = view.counter {
            counter.0[index].set(Some(next));
        }
        last = Some(next);
    }
    Ok(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(slot: u32, notifications: u64) -> StateRow {
        StateRow {
            object_namespace: 1,
            object_slot: slot,
            version: 3,
            offset: 0,
            bytes: 4096,
            bank: 0,
            role: 0,
            layer: 0,
            counts: Counts {
                notifications,
                accesses: 0,
                subregions: 0,
            },
        }
    }

    #[test]
    fn a_counter_row_lists_only_the_objects_that_were_observed_in_order() {
        let counter = StateCounter::new();
        assert_eq!(counter.rows().count(), 0);
        counter.0[2].set(Some(usage(7, 1)));
        counter.0[0].set(Some(usage(5, 2)));
        assert!(counter.rows().map(|row| row.object_slot).eq([5, 7]));
    }

    #[test]
    fn counters_expose_rows_by_index_and_flatten_every_observation() {
        let rows = [StateCounter::new(), StateCounter::new()];
        let counters = &rows[..];
        assert_eq!((counters.len(), counters.is_empty()), (2, false));
        assert!(counters[..0].is_empty());
        assert!(counters.get(2).is_none());
        assert_eq!(counters.iter().flat_map(StateCounter::rows).count(), 0);
        rows[0].0[0].set(Some(usage(1, 4)));
        rows[1].0[0].set(Some(usage(2, 5)));
        rows[1].0[1].set(Some(usage(3, 6)));
        assert!(counters.get(1).is_some());
        assert!(counters
            .iter().flat_map(StateCounter::rows)
            .map(|u| u.counts.notifications)
            .eq([4, 5, 6]));
    }

    use crate::gpu::{access::{Event, sampled}, fault::Binding, page_tables::{Hardware, Mapping, PageTables, Quiescent}};
    use crate::memory::{Location, ObjectMemory, Range, Tier};
    use std::collections::BTreeMap;

    const VA: u64 = 0x4000_0000_00;
    const PAGE: u64 = 4096;

    #[derive(Default)]
    struct Device(BTreeMap<u64, u64>);
    impl Hardware for Device {
        type Fence = u64;
        fn read(&mut self, at: Location) -> Result<u64> {
            Ok(*self.0.get(&at.address).unwrap_or(&0))
        }
        fn write(&mut self, at: Location, value: u64) -> Result<()> {
            self.0.insert(at.address, value);
            Ok(())
        }
        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
        fn invalidate(&mut self, _: Location) -> Result<u64> {
            Ok(1)
        }
        fn replay(&mut self, _: Location) -> Result<u64> {
            Ok(1)
        }
        fn completed(&mut self, _: &u64) -> Result<bool> {
            Ok(true)
        }
    }

    fn mapped(kind: Kind) -> (ObjectMemory<32, 64>, Mapping) {
        let mut memory = ObjectMemory::<32, 64>::new(5);
        memory
            .add_range(Tier::Vram, Range { address: 0x100000, bytes: 0x100000 })
            .unwrap();
        let mut tables = PageTables::<16>::new(
            Location { tier: Tier::Vram, address: 0x80000 },
            Range { address: 0x400_0000, bytes: 0x80_0000 },
        );
        let mut device = Device::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let id = memory.allocate(kind, Tier::Vram, 4 * PAGE, PAGE).unwrap();
        let mapping = tables
            .map(&mut memory, &mut device, id, VA, &quiet)
            .ok()
            .unwrap()
            .finish(&mut tables, &mut device)
            .ok()
            .unwrap();
        (memory, mapping)
    }

    fn binding() -> Binding {
        Binding { version: 1, channel: 2, instance: 0x77, bytes: 0, aperture: 3, roots: 1, owned: 0, reserved: 0 }
    }

    fn event(address: u64, count: u16, subregions: u32) -> Event {
        Event {
            address,
            instance: 0x77,
            subregions,
            tag: 0,
            engine: 0,
            count,
            bank: 0,
            aperture: 0,
            instance_aperture: 3,
            peer: 0,
            physical: false,
        }
    }

    #[test]
    fn kv_observations_sum_notifications_accesses_and_subregions() {
        let (mut memory, mapping) = mapped(Kind::KvBlock);
        let id = mapping.object();
        let first = unsafe { observe(&mut memory, [&mapping], event(VA + 5, 3, 0b01), (VA, VA + PAGE)) }
            .unwrap()
            .unwrap();
        assert_eq!(first.object, id);
        assert_eq!(first.counts, Counts { notifications: 1, accesses: 3, subregions: 1 });
        let second = unsafe { observe(&mut memory, [&mapping], event(VA + PAGE, 4, 0b10), (VA + PAGE, VA + 2 * PAGE)) }
            .unwrap()
            .unwrap();
        assert_eq!(second.version, first.version);
        assert_eq!(second.counts, Counts { notifications: 2, accesses: 7, subregions: 3 });
    }

    #[test]
    fn samples_that_are_not_this_bindings_virtual_kv_notifications_change_nothing() {
        let (mut memory, mapping) = mapped(Kind::KvBlock);
        let physical = Event { physical: true, ..event(VA, 1, 1) };
        let other_instance = Event { instance: 0x78, ..event(VA, 1, 1) };
        let other_aperture = Event { instance_aperture: 0, ..event(VA, 1, 1) };
        for sample in [physical, other_instance, other_aperture] {
            assert_eq!(sampled(sample, &binding(), PAGE), None);
        }
        let unbound = Binding { roots: 0, ..binding() };
        assert_eq!(sampled(event(VA, 1, 1), &unbound, PAGE), None);
        let first = unsafe { observe(&mut memory, [&mapping], event(VA, 1, 1), (VA, VA + PAGE)) }
            .unwrap()
            .unwrap();
        assert_eq!(first.counts.notifications, 1);
    }

    #[test]
    fn an_object_that_is_not_kv_is_not_counted() {
        let (mut memory, mapping) = mapped(Kind::Tensor);
        assert_eq!(unsafe { observe(&mut memory, [&mapping], event(VA - PAGE, 1, 1), (VA - PAGE, VA)) }, Ok(None));
        assert_eq!(unsafe { observe(&mut memory, [&mapping], event(VA, 1, 1), (VA, VA + PAGE)) }, Ok(None));
    }

    #[test]
    fn a_state_view_counts_only_a_whole_granule_inside_it_and_keeps_its_row() {
        use crate::memory::state::transfer::MappedRange;
        let (memory, mapping) = mapped(Kind::Tensor);
        let range = MappedRange::new(&mapping, PAGE, 2 * PAGE);
        let counter = StateCounter::new();
        let view = StateView { range, bank: 1, role: 2, layer: 3, counter: Some(&counter) };
        let mut usage = None;
        let mut sample = |address, count, subregions| unsafe {
            observe_state(&memory, &mut usage, &view, event(address, count, subregions), sampled(event(address, count, subregions), &binding(), PAGE).unwrap())
        };
        assert_eq!(sample(VA, 1, 1), Ok(None)); // before the view
        assert_eq!(sample(VA + 3 * PAGE, 1, 1), Ok(None)); // after the view
        let first = sample(VA + PAGE + 9, 2, 0b01).unwrap().unwrap();
        assert_eq!((first.offset, first.bytes), (PAGE, 2 * PAGE));
        assert_eq!((first.bank, first.role, first.layer), (1, 2, 3));
        assert_eq!(first.counts, Counts { notifications: 1, accesses: 2, subregions: 1 });
        let second = sample(VA + 2 * PAGE, 5, 0b10).unwrap().unwrap();
        assert_eq!(second.counts, Counts { notifications: 2, accesses: 7, subregions: 3 });
        assert!(counter.rows().eq([second]));
    }

    #[test]
    fn a_state_view_without_a_row_uses_the_single_observation_row() {
        use crate::memory::state::transfer::MappedRange;
        let (memory, mapping) = mapped(Kind::Tensor);
        let view = StateView {
            range: MappedRange::new(&mapping, 0, 4 * PAGE),
            bank: 0,
            role: 0,
            layer: 0,
            counter: None,
        };
        let mut usage = None;
        for count in [1, 2] {
            unsafe { observe_state(&memory, &mut usage, &view, event(VA, count, 0), (VA, VA + PAGE)) }
                .unwrap();
        }
        assert_eq!(usage.unwrap().counts, Counts { notifications: 2, accesses: 3, subregions: 0 });
    }

    #[test]
    fn a_granule_larger_than_the_view_is_not_attributed() {
        use crate::memory::state::transfer::MappedRange;
        let (memory, mapping) = mapped(Kind::Tensor);
        let view = StateView {
            range: MappedRange::new(&mapping, 0, PAGE),
            bank: 0,
            role: 0,
            layer: 0,
            counter: None,
        };
        let mut usage = None;
        let got = unsafe { observe_state(&memory, &mut usage, &view, event(VA, 1, 1), (VA, VA + 2 * PAGE)) };
        assert_eq!(got, Ok(None));
        assert!(usage.is_none());
    }
}
