// SPDX-License-Identifier: MIT
//! The actual post-bootstrap private GPU domain. Reuse original Memory,
//! AddressReservations, PageTables and MMU owners; no model facts, device code,
//! shadow allocator, copied PTEs or initialized-model grant is defined here.
use super::Restore;
use crate::{
    disk::BlockQueue,
    gpu::{
        bootstrap::{
            domain::Domain,
            execution::{Booted, Owner},
            ports::{self, ArenaRam, Shared},
        },
        page_tables::{mmu::Mmu, Mapping, PageTables, PendingMap, Quiescent},
    },
    memory::{
        self, AddressLease, AddressReservations, CoherentRam, Kind, Location, MemoryRegion,
        ObjectId, Range, Tier,
    },
    platform::objects,
};
use core::mem::{align_of, size_of};
type ActualMmu<'a> = Mmu<'a, ArenaRam<'a>, Shared<'a>>;
/// One VA range for `objects` in order, each starting where the one before
/// it ends: a KV built from several extents reads as one contiguous range.
/// Each Object keeps the large-leaf topology check at its own offset;
/// a refusal returns every lease it took.
pub(crate) fn reserve_run<
    const A: usize,
    const T: usize,
    const O: usize,
    const R: usize,
    H: crate::gpu::page_tables::Hardware,
>(
    addresses: &mut AddressReservations<A>,
    tables: &mut PageTables<T>,
    memory: &mut crate::memory::ObjectMemory<O, R>,
    hw: &mut H,
    objects: &[crate::memory::Object],
    alignment: u64,
    out: &mut [Option<AddressLease>],
) -> memory::Result<()> {
    const LARGE: u64 = 2 << 20;
    let total = objects.iter().map(|object| object.bytes).sum::<u64>();
    let mut minimum = 0;
    let base = loop {
        let lease = addresses.reserve_from(total, alignment, minimum)?;
        let mut conflict = Ok(None);
        let mut at = lease.range.address;
        for object in objects {
            if alignment >= LARGE
                && object.bytes >= LARGE
                && object.location.address & (LARGE - 1) == 0
            {
                conflict = tables.large_slot_conflict(memory, hw, at, object.bytes & !(LARGE - 1));
                if !matches!(conflict, Ok(None)) {
                    break;
                }
            }
            at += object.bytes;
        }
        // An unposted VA candidate only: return its SAME ticket either way.
        addresses.release(lease.ticket)?;
        match conflict {
            Ok(None) => break lease.range.address,
            other => {
                minimum = other?
                    .unwrap()
                    .checked_add(LARGE)
                    .ok_or(memory::Error::NoSpace)?
            }
        }
    };
    let mut at = base;
    for (k, object) in objects.iter().enumerate() {
        match addresses.reserve_at(
            Range {
                address: at,
                bytes: object.bytes,
            },
            alignment,
        ) {
            Ok(lease) => out[k] = Some(lease),
            Err(error) => {
                for lease in out[..k].iter_mut().filter_map(Option::take) {
                    let _ = addresses.release(lease.ticket);
                }
                return Err(error);
            }
        }
        at += object.bytes;
    }
    Ok(())
}
// These are the SAME actual physical-object/range budgets as platform Memory,
// never a model, batch, prompt or compiled-kernel count.
struct State<'a> {
    mmu: Option<ActualMmu<'a>>,
    /// The fault ring and access counter buffer this domain's MMU serves.
    events: Option<super::events::Events>,
    tables: Option<PageTables<{ objects::RANGES }>>,
    addresses: Option<AddressReservations<{ objects::RANGES }>>,
    domain: Domain,
    owner: Owner,
    bar_tables: Option<PageTables<{ objects::RANGES }>>,
    bar_pending: Option<crate::gpu::page_tables::bar::PendingWindow<u64>>,
    bar_window: Option<&'static crate::gpu::page_tables::bar::Window>,
    peer: Option<(crate::disk::PeerDma<'static>, u64, *mut Booted<'static, ports::Mapped<'static>>)>,
    bar_cpu: Option<crate::platform::mmio::Mapping>,
    channels:
        [Option<crate::gpu::bootstrap::identity::Allocation>; crate::gpu::runlist::Runlists::MAX],
    bindings: [Option<crate::gpu::fault::Binding>; crate::gpu::runlist::Runlists::MAX],
    counter: CounterState,
    compute_saved: crate::gpu::page_tables::Vacancies,
    bar_saved: crate::gpu::page_tables::Vacancies,
    retiring: u8,
    retire_fence: Option<u64>,
}
/// Sampling follows the counter clear: the owner's mapping change sets `Off`,
/// which also voids a clear still in flight, so only an unchanged clear arms.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CounterState {
    Off,
    Clearing,
    Armed,
}
/// What happens to the counter: the owner changes a mapping, posts the clear
/// Step, or that Step completes.
#[derive(Clone, Copy)]
enum CounterEvent {
    Remap,
    Clear,
    Cleared,
}
impl CounterState {
    fn on(self, event: CounterEvent) -> Self {
        match (event, self) {
            (CounterEvent::Remap, _) => Self::Off,
            (CounterEvent::Clear, _) => Self::Clearing,
            (CounterEvent::Cleared, Self::Clearing) => Self::Armed,
            (CounterEvent::Cleared, state) => state,
        }
    }
}
/// Charged retained GPU address-space owner issued only from actual Booted.
/// No automatic destructor unpins tables, frees objects or reclaims a VA.
#[must_use = "Retain the original GPU domain and MMU owner through every mapped user"]
pub struct Space<'a> {
    metadata: MemoryRegion<CoherentRam>,
    state: *mut State<'a>,
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::simulated::Mmu;
    #[test]
    fn ram_graph_bank_tails_keep_large_leaves_beside_a_live_instance() {
        use crate::image::activation::residency::Part;
        let mut memory = memory::ObjectMemory::<128, 256>::new(97);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 << 20,
                    bytes: 4 << 30,
                },
            )
            .unwrap();
        let arena = memory
            .allocate(Kind::Tensor, Tier::Ram, 2 << 30, 2 << 20)
            .unwrap();
        let managed = Range {
            address: 1 << 30,
            bytes: 4 << 30,
        };
        let mut addresses = AddressReservations::<128>::new(managed).unwrap();
        let mut tables = PageTables::<128>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        );
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let neighbor = memory
            .allocate(Kind::Program, Tier::Ram, 4096, 4096)
            .unwrap();
        let neighbor_va = addresses.reserve(4096, 4096).unwrap();
        let neighbor_map = tables
            .map(
                &mut memory,
                &mut hw,
                neighbor,
                neighbor_va.range.address,
                &quiet,
            )
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        let charged = memory.stats(Tier::Ram).free_bytes;
        // Actual native bank lengths, including tails smaller than 2 MiB.
        // Each is a view into the original aligned class arena, not a copy.
        for (i, bytes) in [75_726_848, 142_041_088, 350_863_360, 521_474_048]
            .into_iter()
            .enumerate()
        {
            let part = Part {
                object: arena,
                offset: (i as u64 * 512 + 2) << 20,
                bytes,
                va: 0,
            };
            let mut object = memory.get(arena).unwrap();
            object.location.address += part.offset;
            object.bytes = part.bytes;
            let lease = {
                let mut leases = [None];
                reserve_run(&mut addresses, &mut tables, &mut memory, &mut hw, &[object], part.alignment(), &mut leases)
                    .map(|()| leases[0].take().unwrap())
            }
            .unwrap();
            let mapped = unsafe { tables
                .map_part(
                    &mut memory,
                    &mut hw,
                    arena,
                    part.offset,
                    part.bytes,
                    lease.range.address) }
                .unwrap()
                .finish(&mut tables, &mut hw)
                .ok()
                .unwrap();
            assert_eq!(hw.translation(tables.root(), mapped.virtual_address()).map(|(_, page)| page), Some(2 << 20));
            assert_eq!(mapped.bytes(), bytes, "the payload tail is not rounded");
        }
        assert!(memory.objects().count() < 24);
        assert!(charged - memory.stats(Tier::Ram).free_bytes < 24 * 4096);
        assert_eq!(neighbor_map.virtual_address(), neighbor_va.range.address);
        assert_eq!(memory.free(neighbor), Err(memory::Error::Busy));
        assert_eq!(memory.free(arena), Err(memory::Error::Busy));
    }
    #[test]
    fn a_kv_in_pieces_maps_as_one_contiguous_range() {
        use crate::memory::state::transfer::MappedRange;
        let mut memory = memory::ObjectMemory::<64, 64>::new(96);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: 2 << 20,
                        bytes: 64 << 20,
                    },
                )
                .unwrap();
        }
        // 48 MiB of VRAM free as three 16 MiB holes: a 40 MiB KV in three
        // extents that are not physically adjacent.
        let mut held = [None; 6];
        for (slot, mib) in held.iter_mut().zip([16u64, 2, 16, 2, 16, 12]) {
            *slot = Some(
                memory
                    .allocate(Kind::Tensor, Tier::Vram, mib << 20, 2 << 20)
                    .unwrap(),
            );
        }
        for hole in [0, 2, 4] {
            memory.free(held[hole].unwrap()).unwrap();
        }
        let extents = [16u64, 16, 8].map(|mib| {
            let id = memory
                .allocate(Kind::KvBlock, Tier::Vram, mib << 20, 2 << 20)
                .unwrap();
            memory.get(id).unwrap()
        });
        assert_ne!(
            extents[0].location.address + extents[0].bytes,
            extents[1].location.address
        );
        let managed = Range {
            address: 1 << 30,
            bytes: 1 << 30,
        };
        let mut addresses = AddressReservations::<64>::new(managed).unwrap();
        let mut tables = PageTables::<64>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        );
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let mut leases = [None; 16];
        reserve_run(
            &mut addresses,
            &mut tables,
            &mut memory,
            &mut hw,
            &extents,
            2 << 20,
            &mut leases,
        )
        .unwrap();
        assert!(leases[3].is_none());
        let base = leases[0].unwrap().range.address;
        let mut at = base;
        let mut maps = std::vec::Vec::new();
        for (extent, lease) in extents.iter().zip(leases) {
            let lease = lease.unwrap();
            assert_eq!(
                (lease.range.address, lease.range.bytes),
                (at, extent.bytes),
                "each extent maps where the one before it ends"
            );
            at += extent.bytes;
            maps.push(
                tables
                    .map(&mut memory, &mut hw, extent.id, lease.range.address, &quiet)
                    .unwrap()
                    .finish(&mut tables, &mut hw)
                    .ok()
                    .unwrap(),
            );
        }
        let more: std::vec::Vec<&Mapping> = maps[1..].iter().collect();
        let kv = MappedRange::over(&maps[0], &more, 0, 40 << 20);
        assert_eq!((kv.address(), kv.bytes()), (base, 40 << 20));
        // A run the managed range cannot hold leaves no lease behind.
        let before = addresses.stats();
        let mut big = extents[0];
        big.bytes = 1 << 30;
        let mut refused = [None; 16];
        assert!(reserve_run(
            &mut addresses,
            &mut tables,
            &mut memory,
            &mut hw,
            &[big],
            2 << 20,
            &mut refused,
        )
        .is_err());
        assert!(refused.iter().all(Option::is_none));
        assert_eq!(addresses.stats(), before);
    }
    #[test]
    fn pressure_reuse_keeps_small_tables_and_live_neighbors_without_exhausting_object_metadata() {
        pressure_reuse(2 << 30, 4 << 30);
        pressure_reuse(16 << 30, 32 << 30);
    }
    #[test]
    fn aligned_ram_snapshot_keeps_large_body_small_tail_and_exact_charge() {
        let mut memory = memory::ObjectMemory::<64, 128>::new(97);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 << 20,
                    bytes: 256 << 20,
                },
            )
            .unwrap();
        let bytes = (75 << 21) + 4096;
        let id = memory
            .allocate(Kind::Program, Tier::Ram, bytes, 2 << 20)
            .unwrap();
        let before = memory.stats(Tier::Ram).free_bytes;
        let managed = Range {
            address: 1 << 30,
            bytes: 1 << 30,
        };
        let mut addresses = AddressReservations::<64>::new(managed).unwrap();
        let mut tables = PageTables::<64>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        );
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let object = memory.get(id).unwrap();
        let lease = {
            let mut leases = [None];
            reserve_run(&mut addresses, &mut tables, &mut memory, &mut hw, &[object], 2 << 20, &mut leases)
                .map(|()| leases[0].take().unwrap())
        }
        .unwrap();
        let mapping = tables
            .map(&mut memory, &mut hw, id, lease.range.address, &quiet)
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        assert_eq!(hw.translation(tables.root(), mapping.virtual_address()).map(|(_, page)| page), Some(2 << 20));
        assert_eq!(
            mapping.bytes(),
            bytes,
            "no2MiB payload rounding or budget increase"
        );
        assert!(
            memory.objects().count() < 12,
            "RAM payload does not need75 small-page tables"
        );
        assert_eq!(memory.free(id), Err(memory::Error::Busy));
        tables
            .unmap(&mut memory, &mut hw, mapping, &quiet)
            .ok()
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap()
            .release(&mut memory);
        addresses.release(lease.ticket).unwrap();
        memory.free(id).unwrap();
        assert!(
            memory.stats(Tier::Ram).free_bytes >= before,
            "original payload is returned after its fence"
        );
    }
    fn pressure_reuse(payload: u64, capacity: u64) {
        let mut memory = memory::ObjectMemory::<64, 128>::new(91);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x200000,
                    bytes: 4 << 20,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 0x200000,
                    bytes: capacity,
                },
            )
            .unwrap();
        let managed = Range {
            address: 1 << 30,
            bytes: capacity,
        };
        let mut addresses = AddressReservations::<64>::new(managed).unwrap();
        let mut tables = PageTables::<64>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        );
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        // A neighboring Ready Instance is still mapped. Pressure may reclaim
        // the second small mapping, but neither replace its retained directory
        // nor reuse the live neighbor's original VA lease.
        let live = memory
            .allocate(Kind::Program, Tier::Vram, 4096, 4096)
            .unwrap();
        let live_va = addresses.reserve(4096, 4096).unwrap();
        let live_map = tables
            .map(&mut memory, &mut hw, live, live_va.range.address, &quiet)
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        let small = memory
            .allocate(Kind::Program, Tier::Vram, 4096, 4096)
            .unwrap();
        let old_va = addresses.reserve(4096, 2 << 20).unwrap();
        let small_map = tables
            .map(&mut memory, &mut hw, small, old_va.range.address, &quiet)
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        tables
            .unmap(&mut memory, &mut hw, small_map, &quiet)
            .ok()
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap()
            .release(&mut memory);
        memory.free(small).unwrap();
        addresses.release(old_va.ticket).unwrap();
        let big = memory
            .allocate(Kind::Tensor, Tier::Vram, payload, 2 << 20)
            .unwrap();
        let object = memory.get(big).unwrap();
        let naive = addresses.reserve(object.bytes, 2 << 20).unwrap();
        assert_eq!(naive.range.address, old_va.range.address);
        let tables_before = memory
            .objects()
            .filter(|o| o.location.tier == Tier::Ram)
            .count();
        assert_eq!(
            tables
                .map(&mut memory, &mut hw, big, naive.range.address, &quiet)
                .err(),
            Some(memory::Error::Capacity),
            "a retired small directory must not force a cold target into small pages"
        );
        assert_eq!(
            memory
                .objects()
                .filter(|o| o.location.tier == Tier::Ram)
                .count(),
            tables_before,
            "unpublished table admission rolled back every temporary reservation"
        );
        addresses.release(naive.ticket).unwrap();
        let chosen = {
            let mut leases = [None];
            reserve_run(&mut addresses, &mut tables, &mut memory, &mut hw, &[object], 2 << 20, &mut leases)
                .map(|()| leases[0].take().unwrap())
        }
        .unwrap();
        assert!(chosen.range.address > old_va.range.address);
        let live_words = hw.words.clone();
        assert_eq!(addresses.release(old_va.ticket), Err(memory::Error::Missing));
        let mapping = tables
            .map(&mut memory, &mut hw, big, chosen.range.address, &quiet)
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        assert_eq!(hw.translation(tables.root(), mapping.virtual_address()).map(|(_, page)| page), Some(2 << 20));
        assert!(
            memory
                .objects()
                .filter(|o| o.location.tier == Tier::Ram)
                .count()
                <= tables_before + 2 * (payload >> 30) as usize,
            "large payloads add their normal upper directories, never one small table per2MiB"
        );
        assert_eq!(memory.free(big), Err(memory::Error::Busy));
        for (slot, value) in live_words.iter().filter(|(_, value)| **value != 0) {
            assert_eq!(
                hw.words.get(slot),
                Some(value),
                "a live neighboring PTE changed"
            );
        }
        tables
            .unmap(&mut memory, &mut hw, mapping, &quiet)
            .ok()
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap()
            .release(&mut memory);
        addresses.release(chosen.ticket).unwrap();
        memory.free(big).unwrap();
        tables
            .unmap(&mut memory, &mut hw, live_map, &quiet)
            .ok()
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap()
            .release(&mut memory);
        addresses.release(live_va.ticket).unwrap();
        memory.free(live).unwrap();
        assert!(addresses.is_empty());
        assert_eq!(memory.stats(Tier::Vram).free_bytes, capacity);
    }
    #[test]
    fn mapping_topology_read_failure_returns_unposted_va_lease() {
        let mut memory = memory::ObjectMemory::<8, 8>::new(92);
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 2 << 20,
                    bytes: 4 << 20,
                },
            )
            .unwrap();
        let id = memory
            .allocate(Kind::KvBlock, Tier::Vram, 2 << 20, 2 << 20)
            .unwrap();
        let object = memory.get(id).unwrap();
        let managed = Range {
            address: 1 << 30,
            bytes: 1 << 30,
        };
        let mut addresses = AddressReservations::<8>::new(managed).unwrap();
        let mut tables = PageTables::<8>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            managed,
            Tier::Ram,
        );
        let mut hw = Mmu {
            refuse_read: true,
            ..Mmu::default()
        };
        assert_eq!(
            {
                    let mut leases = [None];
                    reserve_run(&mut addresses, &mut tables, &mut memory, &mut hw, &[object], 2 << 20, &mut leases)
                        .map(|()| leases[0].take().unwrap())
                }
            .err(),
            Some(memory::Error::Uncertain)
        );
        assert!(addresses.is_empty());
        assert!(hw.words.is_empty());
        let lease = addresses.reserve(object.bytes, 2 << 20).unwrap();
        assert_eq!(lease.range.address, managed.address);
        addresses.release(lease.ticket).unwrap();
        memory.free(id).unwrap();
    }
}
impl Space<'static> {
    /// Prepare the exact live private domain and original physical grant.
    /// Read inherited mappings before issuing any VA lease, exclude protected
    /// and live intervals in the original address broker, then admit VRAM in
    /// the SAME global Memory table. No model memory is initialized here.
    /// # Safety
    /// Serialized boot/activation owner, before model work starts, with all
    /// original Restore/System resources retained and the actual original
    /// private-VAS/root/VRAM grant still owned. No other VA/PTE allocator or
    /// GPU writer operates on this domain. Failure keeps partial MMU ownership.
    pub unsafe fn new(
        restore: &mut Restore<'static, crate::disk::nvme_device::Disk>,
    ) -> core::result::Result<Self, (memory::Error, Option<Self>)> {
        let Some(booted) = restore.booted() else {
            return Err((memory::Error::Busy, None));
        };
        let domain = booted.domain();
        let owner = booted.owner();
        let metadata =
            MemoryRegion::allocate(crate::memory::Kind::Program, size_of::<State>() as u64, align_of::<State>() as u64)
                .map_err(|e| (e, None))?;
        let state = metadata.pointer().cast::<State>();
        state.write(State {
            mmu: None,
            events: None,
            tables: None,
            addresses: None,
            domain,
            owner,
            bar_tables: None,
            bar_pending: None,
            bar_window: None,
            peer: None,
            bar_cpu: None,
            channels: core::array::from_fn(|at| booted.channel_allocation(at)),
            bindings: [None; crate::gpu::runlist::Runlists::MAX],
            counter: CounterState::Off,
            compute_saved: Default::default(),
            bar_saved: Default::default(),
            retiring: 0,
            retire_fence: None,
        });
        let mut space = Self { metadata, state };
        let result = space.prepare(restore);
        match result {
            Ok(()) => {
                let disk = &restore.initialized.owner.parts.disk.queue.queue;
                let claim = restore.claim.as_ref().unwrap();
                let bar = claim.resource(1).unwrap();
                let target = (claim.facts().bdf(), claim.facts().identity());
                // Firmware hands over an installed, retained requester domain.
                // Only emulated PCI DMA without a guest IOMMU needs no handoff.
                let route = if let Some(table) = crate::platform::acpi::find(*b"NVDM") {
                    crate::platform::acpi::nvme_bar(&table[36..], disk.requester, target, bar)
                } else if disk.requester.1 == 0x0010_1b36
                    && crate::platform::acpi::find(*b"DMAR").is_none()
                    && crate::platform::acpi::find(*b"IVRS").is_none()
                {
                    Some(bar.address)
                } else { None };
                if let Some(bus) = route {
                    (*state).peer = Some((disk.address.clone(), bus,
                        &mut **restore.booted.as_mut().unwrap()));
                } else {
                    crate::log::note(b"ROLE_NVME_PEER_UNAVAILABLE requester_domain", &[]);
                }
                Ok(space)
            },
            Err(e) => Err((e, Some(space))),
        }
    }
}
impl<'a> Space<'a> {
    unsafe fn prepare<S: BlockQueue>(
        &mut self,
        restore: &mut Restore<'a, S>,
    ) -> memory::Result<()> {
        let s = &mut *self.state;
        if !restore.ready() {
            return Err(memory::Error::Busy);
        }
        s.mmu = Some(restore.booted.as_mut().unwrap().take_mmu().map_err(|_| memory::Error::Busy)?);
        let root = s.domain.root();
        let root = Location {
            tier: if root.1 == 0 { Tier::Ram } else { Tier::Vram },
            address: root.0,
        };
        // All inherited compute contexts are idle after bootstrap. Both priority
        // channels need replay before a Step can touch its unbacked KV tail.
        for ((channel, binding), context) in s.channels.iter().zip(s.bindings.iter_mut())
            .zip(restore.booted().unwrap().contexts()) {
            if context.role() == crate::gpu::channel::Engine::Compute {
                *binding = match channel {
                    Some(channel) => channel.enable_replay(s.mmu.as_mut().unwrap(), root)?,
                    None => None,
                };
            }
        }
        s.tables = Some(PageTables::new(root, s.domain.extent()));
        let mut addresses = AddressReservations::new(s.domain.extent())?;
        addresses.exclude(s.domain.protected())?;
        // The actual root is walked through the SAME MMU/PRAMIN port. A
        // metadata expectation never clears PTEs or grants inherited VA reuse.
        s.tables.as_ref().unwrap().inherited_ranges(
            s.mmu.as_mut().unwrap(),
            &[s.domain.protected()],
            |range| addresses.exclude(range),
        )?;
        s.compute_saved = s.tables.as_ref().unwrap().save_vacancies(
            s.mmu.as_mut().unwrap(), &[s.domain.protected()],
        )?;
        s.addresses = Some(addresses);
        objects::with_memory(|memory| memory.add_range(Tier::Vram, s.owner.vram()))?;
        // The separate BAR1 instance/PDB is observed through the same retained
        // BAR0/MMU owner. Never substitute the private compute root.
        use crate::platform::mmio;
        let hw = s.mmu.as_mut().unwrap();
        let root = crate::gpu::page_tables::bar::root(hw, 0xb80f60)?;
        let aperture = restore.claim.unwrap().resource(1).ok_or(memory::Error::Missing)?;
        s.bar_cpu = Some(mmio::map_resource(aperture.address, aperture.bytes, mmio::Cache::WriteCombining)?);
        s.bar_tables = Some(PageTables::new(root, Range { address: 0, bytes: aperture.bytes }));
        s.bar_saved = s.bar_tables.as_ref().unwrap().save_vacancies(hw, &[])?;
        s.bar_pending = Some(s.bar_tables.as_ref().unwrap().prepare_bar(hw, Tier::Vram, s.owner.vram())?);
        Ok(())
    }
    /// Discard runtime translations while this owner still holds *all*
    /// original pins. Never touch inherited leaves or release a page before
    /// its root's invalidation has actually completed.
    pub(super) unsafe fn retire(&mut self) -> memory::Result<bool> {
        use crate::gpu::page_tables::Hardware;
        let s = &mut *self.state;
        let hw = s.mmu.as_mut().ok_or(memory::Error::Missing)?;
        if s.bar_pending.is_some() { return Err(memory::Error::Uncertain); }
        if s.retiring == 0 {
            if !hw.idle() { return Ok(false); }
            if let Some(events) = s.events.as_mut() {
                if !events.stop(hw)? { return Ok(false); }
            }
            s.retiring = 1;
        }
        if let Some(fence) = s.retire_fence {
            if !hw.completed(&fence)? { return Ok(false); }
            s.retire_fence = None;
            s.retiring += 1;
        }
        let (saved, root) = match s.retiring {
            1 => (&s.compute_saved, s.tables.as_ref().unwrap().root()),
            2 => (&s.bar_saved, s.bar_tables.as_ref().unwrap().root()),
            3 if s.events.is_some() => {
                let events = s.events.as_ref().unwrap();
                (&events.saved, events.root())
            }
            _ => return Ok(true),
        };
        saved.detach(hw)?;
        s.retire_fence = Some(hw.invalidate(root)?);
        Ok(false)
    }
    /// Whether retire can prove that both event rings stopped.
    pub(crate) unsafe fn can_retire(&self) -> bool {
        (*self.state).events.as_ref().is_none_or(super::events::Events::can_stop)
    }
    /// The owner has stopped mapping work and holds every Space alias.
    pub(crate) unsafe fn handoff_idle(&mut self) -> bool {
        let state = &mut *self.state;
        state.bar_pending.is_none() && state.mmu.as_mut().is_some_and(|mmu| mmu.idle())
    }
    /// Progress the owner-only BAR1 layout beside the existing activation work.
    /// No CPU address escapes before every new leaf has fenced and read back.
    pub(crate) unsafe fn bar_ready(&mut self) -> memory::Result<bool> {
        let s = unsafe { &mut *self.state };
        let Some(pending) = s.bar_pending.take() else { return Ok(true) };
        match objects::with_memory(|memory| pending.finish(
            memory, s.bar_tables.as_mut().unwrap(), s.mmu.as_mut().unwrap(),
        )) {
            Ok(window) => {
                crate::log::note(b"ROLE_BAR1_READY owner_bytes=", &[(b"", window.vram_bytes())]);
                // Window and BAR tables remain with the permanent GPU owner.
                let window = alloc::boxed::Box::leak(alloc::boxed::Box::new(window));
                if let Some((binding, bus, visible)) = s.peer.take() {
                    binding.bind(window, bus, visible);
                    crate::log::note(b"ROLE_NVME_PEER_BOUND bar_bus=", &[(b"", bus)]);
                }
                s.bar_window = Some(window);
                Ok(true)
            }
            Err((error, pending)) => {
                s.bar_pending = Some(pending);
                if error == memory::Error::Busy { Ok(false) } else { Err(error) }
            }
        }
    }
    /// # Safety
    /// Fresh private code Object, retained by its Mapping, with no GPU reader
    /// until these posted CPU writes have drained. Only the activation owner writes.
    pub(crate) unsafe fn write_code(&mut self, mapping: &Mapping, bytes: &[u8]) {
        let s = &mut *self.state;
        let object = objects::with_memory(|memory| memory.get(mapping.object())).unwrap();
        s.bar_window.as_ref().unwrap().write(s.bar_cpu.as_ref().unwrap().pointer(),
            object.location.address + mapping.object_offset(), bytes);
    }
    /// Service the GPU's own notification rings for this pass, starting
    /// them on the first call (`events::Events`). A sample is delivered only while the counter is armed (its clear completed with no mapping change since),
    /// observed configuration and an actual rooted channel identity. A fault
    /// goes to `faulted` with the binding of the channel instance it names;
    /// one no binding names is only reported.
    /// # Safety
    /// The serialized owner pass; nothing else holds this domain's MMU. The callbacks read retained
    /// mappings only and cannot change this Space's mappings/config/counter state.
    pub unsafe fn service_events(
        &mut self,
        mut observed: impl FnMut(
            crate::gpu::access::Event,
            crate::gpu::fault::Binding,
            (u64, u64),
        ),
        mut faulted: impl FnMut(crate::gpu::fault::Fault, crate::gpu::fault::Binding),
    ) -> memory::Result<super::events::Counts> {
        let s = &mut *self.state;
        let port = s.mmu.as_mut().ok_or(memory::Error::Uncertain)?;
        if s.events.is_none() {
            s.events = Some(super::events::Events::start(&mut *port)?);
        }
        let armed = s.counter == CounterState::Armed;
        let bindings = s.bindings;
        s.events.as_mut().unwrap().service(
            &mut *port,
            |event, configuration| {
                let (true, Some(configuration)) = (armed, configuration) else {
                    return;
                };
                let granule = configuration.mimc_granule_bytes();
                if let Some((binding, range)) = bindings.iter().flatten().find_map(|binding| {
                    crate::gpu::access::sampled(event, binding, granule).map(|range| (binding, range))
                }) {
                    observed(event, *binding, range);
                }
            },
            |fault| {
                if let Some(binding) = bindings.iter().flatten().find(|binding| {
                    binding.instance == fault.instance
                        && binding.aperture == fault.instance_aperture
                }) {
                    faulted(fault, *binding);
                }
            },
        )
    }
    /// Serve one drained fault in the KV tail its Instance declared
    /// (`demand::Tail::fault`) through this Space's page tables and MMU, in
    /// the one object memory, with the channel binding the fault names and
    /// this domain's root.
    /// # Safety
    /// The serialized owner pass; `tail` is the faulting Instance's own
    /// declaration over its KV `pool`.
    pub unsafe fn place_fault<const W: usize, const P: usize>(
        &mut self,
        tail: &mut crate::gpu::page_tables::demand::Tail<W>,
        pool: &crate::memory::state::kv::KvPool<P>,
        fault: crate::gpu::fault::Fault,
    ) -> memory::Result<crate::gpu::page_tables::demand::Served> {
        let context = self.fault_binding(fault)?;
        let s = &mut *self.state;
        objects::with_memory(|memory| {
            tail.fault(
                pool,
                s.tables.as_mut().unwrap(),
                memory,
                s.mmu.as_mut().unwrap(),
                context,
                fault,
            )
        })
    }
    unsafe fn fault_binding(&self, fault: crate::gpu::fault::Fault)
        -> memory::Result<&'static crate::gpu::fault::Binding> {
        let s = &mut *self.state;
        // The Space's own binding, in its metadata for the domain's life,
        // retained by this Space through fault replay and original work completion.
        let binding: &'static crate::gpu::fault::Binding = &*(s
            .bindings
            .iter()
            .flatten()
            .find(|binding| {
                binding.instance == fault.instance && binding.aperture == fault.instance_aperture
            })
            .ok_or(memory::Error::Invalid)?
            as *const _);
        Ok(binding)
    }
    /// # Safety
    /// The input's GPU read follows its producer semaphore in this Space.
    pub unsafe fn place_input(&mut self, input: &mut crate::gpu::page_tables::demand::Input,
        fault: crate::gpu::fault::Fault) -> memory::Result<crate::gpu::page_tables::demand::Served> {
        let context = self.fault_binding(fault)?;
        let s = &mut *self.state;
        objects::with_memory(|memory| input.fault(s.tables.as_mut().unwrap(), memory,
            s.mmu.as_mut().unwrap(), context, fault))
    }
    /// # Safety
    /// Same serialized owner as `place_input`.
    pub unsafe fn replay_input(&mut self, input: &mut crate::gpu::page_tables::demand::Input) -> memory::Result<usize> {
        let s = &mut *self.state;
        input.poll(s.tables.as_mut().unwrap(), s.mmu.as_mut().unwrap())
    }
    /// # Safety
    /// All input readers and producers drained before their alias retires.
    pub unsafe fn release_input(&mut self, input: &mut crate::gpu::page_tables::demand::Input) -> memory::Result<bool> {
        let s = &mut *self.state;
        objects::with_memory(|memory| input.release(s.tables.as_mut().unwrap(), memory, s.mmu.as_mut().unwrap()))
    }
    /// Advance the replay of a declared tail's placed extents one step
    /// (`demand::Tail::poll`): how many extents a finished replay served.
    /// # Safety
    /// The serialized owner pass.
    pub unsafe fn replay_faults<const W: usize>(
        &mut self,
        tail: &mut crate::gpu::page_tables::demand::Tail<W>,
    ) -> memory::Result<usize> {
        let s = &mut *self.state;
        tail.poll(s.tables.as_mut().unwrap(), s.mmu.as_mut().unwrap())
    }
    /// Map a declared tail's heads from its KV `pool`'s extents through this
    /// Space's page tables and MMU (`demand::Tail::map_heads`): `Ok(true)`
    /// once every head's Mapping is fenced.
    /// # Safety
    /// The serialized owner pass; the tail's VA is its activation's own KV
    /// reservation in this Space, unused until this returns true.
    pub unsafe fn map_tail_heads<const W: usize, const P: usize>(
        &mut self,
        tail: &mut crate::gpu::page_tables::demand::Tail<W>,
        pool: &crate::memory::state::kv::KvPool<P>,
    ) -> memory::Result<bool> {
        let s = &mut *self.state;
        s.counter = s.counter.on(CounterEvent::Remap);
        objects::with_memory(|memory| {
            tail.map_heads(
                pool,
                s.tables.as_mut().unwrap(),
                memory,
                s.mmu.as_mut().unwrap(),
            )
        })
    }
    /// Back the drained runtime's Snapshot destinations before COPY.
    /// # Safety
    /// Same serialized owner; all state readers and writers have drained.
    pub unsafe fn back_tail<const W: usize, const P: usize>(
        &mut self, tail: &mut crate::gpu::page_tables::demand::Tail<W>,
        pool: &crate::memory::state::kv::KvPool<P>, address: u64, bytes: u64,
    ) -> memory::Result<bool> {
        let s = &mut *self.state;
        objects::with_memory(|memory| tail.back(pool, s.tables.as_mut().unwrap(), memory,
            s.mmu.as_mut().unwrap(), address, bytes))
    }
    /// Unmap tail ranges not retained by `keep`, freeing placed extents only
    /// after their MMU fence (`demand::Tail::release`); true once cleanup ends.
    /// # Safety
    /// All users of removed ranges and views of the tail's mapping run drained;
    /// exclude new users until cleanup finishes. Retained request spans may live.
    pub unsafe fn release_tail<const W: usize>(
        &mut self,
        tail: &mut crate::gpu::page_tables::demand::Tail<W>,
        keep: impl Fn(u64, u64) -> bool,
    ) -> memory::Result<bool> {
        let s = &mut *self.state;
        if !tail.is_empty() {
            s.counter = s.counter.on(CounterEvent::Remap);
        }
        objects::with_memory(|memory| {
            tail.release(s.tables.as_mut().unwrap(), memory, s.mmu.as_mut().unwrap(), keep)
        })
    }
    pub fn counter_armed(&self) -> bool {
        unsafe { &*self.state }.counter == CounterState::Armed
    }
    /// Move-owned alias and replacement writes on the domain's original MMU.
    /// # Safety
    /// All users of the source block have drained; retain its Mapping, Move
    /// and alias reservation until data, replacement and alias unmap fence.
    pub(crate) unsafe fn update_move(
        &mut self, plan: &memory::Move, mapping: &Mapping, alias: Option<&Reservation>, phase: u8,
    ) -> memory::Result<crate::gpu::page_tables::PendingUpdate<u64>> {
        let s = &mut *self.state;
        s.counter = s.counter.on(CounterEvent::Remap);
        objects::with_memory(|memory| {
            s.tables.as_mut().unwrap().update_move(memory, s.mmu.as_mut().unwrap(),
                plan, mapping, alias.map(Reservation::range), phase)
        })
    }
    pub(crate) fn poll_update(
        &mut self, update: &mut crate::gpu::page_tables::PendingUpdate<u64>,
    ) -> memory::Result<bool> {
        update.poll(unsafe { (*self.state).mmu.as_mut().unwrap() })
    }
    /// # Safety
    /// The serialized owner pass posting the counter clear Step.
    pub(crate) unsafe fn begin_counter_clear(&mut self) {
        (*self.state).counter = (*self.state).counter.on(CounterEvent::Clear);
    }
    /// One tick of the original counter notification producer's DMA drainage.
    pub(crate) unsafe fn pause_counter_notifications(&mut self) -> memory::Result<bool> {
        let state = &mut *self.state;
        let port = state.mmu.as_mut().unwrap();
        if state.events.is_none() {
            state.events = Some(super::events::Events::start(&mut *port)?);
        }
        state.events.as_mut().unwrap().pause(&mut *port)
    }
    /// # Safety
    /// The exact original clear Step completed after pause returned true.
    pub(crate) unsafe fn arm_counter_notifications(&mut self) -> memory::Result<bool> {
        let state = &mut *self.state;
        if state.counter != CounterState::Clearing {
            return Ok(false);
        }
        let port = state.mmu.as_mut().unwrap();
        state.events.as_mut().unwrap().restart(&mut *port)?;
        state.counter = state.counter.on(CounterEvent::Cleared);
        Ok(true)
    }

    /// The actual acknowledged private root/identity, not a model-ready flag.
    pub fn domain(&self) -> Domain {
        unsafe { &*self.state }.domain
    }
    pub fn channel_allocation(
        &self,
        channel: u32,
    ) -> Option<crate::gpu::bootstrap::identity::Allocation> {
        unsafe { &*self.state }
            .channels
            .iter()
            .flatten()
            .find(|allocation| allocation.channel() == channel)
            .copied()
    }
    /// Read this acknowledged channel's original INST/PDB through the same
    /// retained MMU port. Copy transfers need matching root/aperture, without
    /// making the replayable-fault claim `channel_binding` additionally needs.
    pub fn channel_shares_root(&mut self, channel: u32) -> memory::Result<bool> {
        let allocation = self.channel_allocation(channel);
        let Some(allocation) = allocation else {
            return Ok(false);
        };
        let state = unsafe { &mut *self.state };
        let (address, aperture) = state.domain.root();
        allocation.shares_root(
            state.mmu.as_mut().ok_or(memory::Error::Uncertain)?,
            Location {
                address,
                tier: if aperture == 0 { Tier::Ram } else { Tier::Vram },
            },
        )
    }
    /// Reserve in the original VA broker; no physical memory or PTE changes.
    pub fn reserve(&mut self, bytes: u64, alignment: u64) -> memory::Result<Reservation> {
        let lease = unsafe {
            (*self.state)
                .addresses
                .as_mut()
                .unwrap()
                .reserve(bytes, alignment)
        }?;
        Ok(Reservation { lease })
    }
    /// Reserve for this actual Object, using its physical alignment and the
    /// existing PTE topology. Logical driver windows still use `reserve`.
    /// No mapping/fence is granted and no retained directory is overwritten.
    pub fn reserve_object(&mut self, id: ObjectId, alignment: u64) -> memory::Result<Reservation> {
        self.reserve_object_view(id, alignment, None)
    }
    /// Reserve one VA range for these Objects in order, each where the one
    /// before it ends (`reserve_run`), as one Reservation each: a KV built
    /// from several extents maps as one contiguous range.
    pub fn reserve_run(
        &mut self,
        ids: &[ObjectId],
        alignment: u64,
        out: &mut [Option<Reservation>],
    ) -> memory::Result<()> {
        let mut leases = alloc::vec::Vec::new();
        leases.try_reserve_exact(ids.len()).map_err(|_| memory::Error::Capacity)?;
        leases.resize_with(ids.len(), || None);
        let mut found = alloc::vec::Vec::new();
        found.try_reserve_exact(ids.len()).map_err(|_| memory::Error::Capacity)?;
        let s = unsafe { &mut *self.state };
        unsafe {
            objects::with_memory(|memory| {
                for &id in ids { found.push(memory.get(id)?); }
                reserve_run(s.addresses.as_mut().unwrap(), s.tables.as_mut().unwrap(), memory,
                    s.mmu.as_mut().unwrap(), &found, alignment, &mut leases)
            })
        }?;
        for (slot, lease) in out.iter_mut().zip(leases).take(ids.len()) {
            *slot = lease.map(|lease| Reservation { lease });
        }
        Ok(())
    }
    /// As `reserve_object`, for the subrange `(offset, bytes)` of the Object
    /// when `view` names one.
    pub fn reserve_object_view(
        &mut self,
        id: ObjectId,
        alignment: u64,
        view: Option<(u64, u64)>,
    ) -> memory::Result<Reservation> {
        let s = unsafe { &mut *self.state };
        let lease = unsafe {
            objects::with_memory(|memory| {
                let mut object = memory.get(id)?;
                if let Some((offset, bytes)) = view {
                    object.location.address += offset;
                    object.bytes = bytes;
                }
                {
                    let mut leases = [None];
                    reserve_run(s.addresses.as_mut().unwrap(), s.tables.as_mut().unwrap(), memory, s.mmu.as_mut().unwrap(), &[object], alignment, &mut leases)
                        .map(|()| leases[0].take().unwrap())
                }
            })
        }?;
        Ok(Reservation { lease })
    }
    /// Reserve the exact VA range the Image names, in the same broker.
    ///
    /// A graph Image's alias table is the layout its own modules were built
    /// for, so a bank's mapping must land on that address, not on whichever
    /// range the broker would hand out. The broker refuses an overlapping or
    /// unaligned request, which is the same admission a fresh reserve gets.
    pub fn reserve_at(
        &mut self,
        range: memory::Range,
        alignment: u64,
    ) -> memory::Result<Reservation> {
        let lease = unsafe {
            (*self.state)
                .addresses
                .as_mut()
                .unwrap()
                .reserve_at(range, alignment)
        }?;
        Ok(Reservation { lease })
    }
    /// Allocate physical backing in the SAME Memory table, with page-rounded
    /// size. No data, mapping, upload or model readiness follows allocation.
    pub fn allocate(
        &mut self,
        kind: Kind,
        tier: Tier,
        bytes: u64,
        alignment: u64,
    ) -> memory::Result<ObjectId> {
        let bytes = bytes.next_multiple_of(4096);
        unsafe {
            objects::with_memory(|m| {
                let result = m.allocate(kind, tier, bytes, alignment);
                if let Err(error) = result {
                    let stats = m.stats(tier);
                    crate::log::note(
                        b"ROLE_OBJECT_ALLOCATION_REFUSED tier=",
                        &[
                            (b"", tier as u64),
                            (b" kind=", kind as u64),
                            (b" bytes=", bytes),
                            (b" alignment=", alignment),
                            (b" total=", stats.total_bytes),
                            (b" free=", stats.free_bytes),
                            (b" largest_aligned=", m.largest_free_aligned(tier, alignment).unwrap_or(0)),
                            (b" live_objects=", m.objects().count() as u64),
                            (b" code=", error as u64),
                        ],
                    );
                }
                result
            })
        }
    }
    /// Map the reservation's bytes from the Object at `offset`, posting PTE
    /// writes/invalidation. The
    /// pending value retains the same physical Object pin and VA ownership.
    /// # Safety
    /// No accepted work may use this affected VA until its MMU fence. A fresh
    /// exclusive reservation has no users and excludes inherited/live ranges.
    /// Reused affected ranges require their prior real work fence; another
    /// Image's old bootstrap fence is not a proof for them. Unrelated mappings
    /// remain retained and unchanged. Allocation/nonempty pointers alone are
    /// never a proof that an already used range has drained.
    pub unsafe fn map(
        &mut self,
        id: ObjectId,
        offset: u64,
        reservation: Reservation,
    ) -> core::result::Result<Pending, (memory::Error, Reservation)> {
        let object = match objects::with_memory(|m| m.get(id)) {
            Ok(o) => o,
            Err(e) => return Err((e, reservation)),
        };
        let s = &mut *self.state;
        if matches!(object.kind, Kind::KvBlock | Kind::Tensor) {
            s.counter = s.counter.on(CounterEvent::Remap);
        }
        match objects::with_memory(|m| {
            s.tables.as_mut().unwrap().map_part(
                m,
                s.mmu.as_mut().unwrap(),
                id,
                offset,
                reservation.lease.range.bytes,
                reservation.lease.range.address)
        }) {
            Ok(mapping) => Ok(Pending {
                mapping,
                reservation,
            }),
            Err(e) => Err((e, reservation)),
        }
    }
}
/// One original VA ticket retained through mapping and retirement.
/// Its private fields cannot be forged by an unrelated safe caller.
#[must_use = "Retain original VA ownership through mapping/recovery"]
pub struct Reservation {
    lease: AddressLease,
}
impl Reservation {
    /// Reserved actual VA interval, not physical RAM or a Mapping grant.
    pub fn range(&self) -> Range {
        self.lease.range
    }
}
/// Original pending MMU fence and its original VA owner.
#[must_use = "A pending MMU update grants no device-visible Mapping"]
pub struct Pending {
    pub(super) mapping: PendingMap<u64>,
    reservation: Reservation,
}
impl Pending {
    /// Finish only this exact Space/root's original MMU ticket. Busy/unknown
    /// returns the same pending resources and never releases their pins.
    pub fn finish(
        self,
        space: &mut Space<'_>,
    ) -> core::result::Result<Mapped, (memory::Error, Self)> {
        let s = unsafe { &mut *space.state };
        match self
            .mapping
            .finish(s.tables.as_mut().unwrap(), s.mmu.as_mut().unwrap())
        {
            Ok(mapping) => Ok(Mapped {
                mapping,
                reservation: self.reservation,
            }),
            Err((e, mapping)) => Err((
                e,
                Self {
                    mapping,
                    reservation: self.reservation,
                },
            )),
        }
    }
}
/// A fenced original Mapping and original VA ticket, without initialized data.
#[must_use = "Keep Mapping and VA owners through all device readers or reset"]
pub struct Mapped {
    mapping: Mapping,
    reservation: Reservation,
}
impl Mapped {
    /// The SAME original PTE Mapping used by model bindings/CE/Programs.
    pub fn mapping(&self) -> &Mapping {
        &self.mapping
    }
    /// Original reserved range, including only its real retained backing.
    pub fn range(&self) -> Range {
        self.reservation.lease.range
    }
}

impl Mapped {
    /// Clear this mapping's PTEs and post one MMU invalidate. The physical
    /// pin and the VA stay held until `Unmapping::poll` sees the fence.
    /// # Safety
    /// Every compiler, CPU view and accepted user has drained and will not
    /// run again. Keep physical backing through retirement or recovery.
    pub unsafe fn unmap(
        self,
        space: &mut Space<'_>,
    ) -> core::result::Result<Unmapping, (memory::Error, Self)> {
        let state = &mut *space.state;
        let quiet = Quiescent::after_work_fence();
        let reservation = self.reservation;
        objects::with_memory(|memory| {
            if memory
                .get(self.mapping.object())
                .is_ok_and(|object| matches!(object.kind, Kind::KvBlock | Kind::Tensor))
            {
                state.counter = state.counter.on(CounterEvent::Remap);
            }
            match state.tables.as_mut().unwrap().unmap(
                memory,
                state.mmu.as_mut().unwrap(),
                self.mapping,
                &quiet,
            ) {
                Ok(pending) => Ok(Unmapping {
                    pending: Some(pending),
                    reservation: Some(reservation),
                }),
                Err((error, mapping)) => Err((
                    error,
                    Mapped {
                        mapping,
                        reservation,
                    },
                )),
            }
        })
    }
}
/// A mapping whose PTEs are cleared, held with its VA until the MMU fence.
#[must_use = "Keep the pin and VA until the MMU fence completes"]
pub struct Unmapping {
    pub(super) pending: Option<PendingMap<u64>>,
    reservation: Option<Reservation>,
}
impl Unmapping {
    /// `Ok(true)` once the MMU fence completed, the pin dropped and the VA
    /// went back to its address owner. An error keeps what is still held.
    pub fn poll(&mut self, space: &mut Space<'_>) -> memory::Result<bool> {
        if let Some(pending) = self.pending.take() {
            let state = unsafe { &mut *space.state };
            let result =
                pending.finish(state.tables.as_mut().unwrap(), state.mmu.as_mut().unwrap());
            match result {
                Ok(mapping) => unsafe { objects::with_memory(|memory| mapping.release(memory)) },
                Err((error, pending)) => {
                    self.pending = Some(pending);
                    return match error {
                        memory::Error::Busy => Ok(false),
                        error => Err(error),
                    };
                }
            }
        }
        if let Some(reservation) = self.reservation.take() {
            if let Err((error, reservation)) = space.release(reservation) {
                self.reservation = Some(reservation);
                return Err(error);
            }
        }
        Ok(true)
    }
}
impl Space<'_> {
    /// One MMU invalidate of all VA for this Space's root, posted after a
    /// batch's PTE writes; `None` while the MMU still runs an earlier one.
    pub fn invalidate(&mut self) -> memory::Result<Option<u64>> {
        let s = unsafe { &mut *self.state };
        let root = s.tables.as_ref().unwrap().root();
        let mmu = s.mmu.as_mut().unwrap();
        match crate::gpu::page_tables::Hardware::invalidate(mmu, root) {
            Ok(fence) => Ok(Some(fence)),
            Err(memory::Error::Busy) => Ok(None),
            Err(error) => Err(error),
        }
    }
    /// Return an unmapped original VA capability to the same address owner.
    pub fn release(
        &mut self,
        reservation: Reservation,
    ) -> core::result::Result<(), (memory::Error, Reservation)> {
        let result = unsafe {
            (*self.state).addresses.as_mut().unwrap().release(reservation.lease.ticket)
        };
        result.map_err(|e| (e, reservation))
    }
}

#[cfg(test)]
mod counter_tests {
    use super::{CounterEvent::*, CounterState::*};
    #[test]
    fn a_clear_arms_the_counter_only_when_no_mapping_changed_since_it_began() {
        assert_eq!(Off.on(Clear), Clearing);
        assert_eq!(Clearing.on(Cleared), Armed);
        // A mapping change while the clear is in flight voids it: the
        // completion that follows leaves the counter off.
        assert_eq!(Clearing.on(Remap), Off);
        assert_eq!(Clearing.on(Remap).on(Cleared), Off);
        // A mapping change disarms; a completion nothing is waiting for
        // changes nothing.
        assert_eq!(Armed.on(Remap), Off);
        assert_eq!(Armed.on(Cleared), Armed);
        assert_eq!(Off.on(Cleared), Off);
        // The next clear after the change arms again.
        assert_eq!(Clearing.on(Remap).on(Clear).on(Cleared), Armed);
    }
}
