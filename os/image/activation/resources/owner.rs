// SPDX-License-Identifier: MIT
//! Original uploaded entries and private shader-local backing, prepared on
//! the SAME address broker, MMU, Channel, CAB5 and whole initialization Step.
use crate::memory::{CoherentRam, MemoryRegion};
use crate::image::activation::region;
use super::{
    body::Body,
    code::Code,
    plan::{PrepareRequirements, Requirements, PREPARE_BACKINGS},
    prepare,
    retirement::Allocation,
};
use crate::memory::state::transfer::MappedRange;
use crate::{
    engine::{Device, Node, Op, SlotBatch, Status, Step},
    gpu::device::{
        channels::Taken,
        slots::SlotStep,
        space::{Reservation, Space},
    },
    gpu::{
        program::CopyOperands,
        entry::DriverWindows,
        execution::GpuDevice,
        launch::LocalStorage,
        page_tables::Mapping,
    },
    image::modules::{upload::Uploaded, Entry, Registry},
    memory::{
        self,
        state::kv::{KvBacking, KvPool, KV_EXTENTS},
        Ask, Kind, Tier,
    },
    model::{activation::Model, experts::POOL_BACKINGS},
    platform::objects,
    Error, Result,
};
use core::{
    cell::UnsafeCell,
    mem::{align_of, size_of},
    ptr,
};
// Format roles: templates, local, zero, commands, KV, owned prompt arena,
// native causal metadata source and metadata destination.
use crate::model::activation::RESOURCE_MAPS as MAPS;
type Pool = KvPool<{ objects::RANGES }>;
pub(crate) use crate::memory::state::layout::KvLayout;
use crate::memory::state::layout::TAIL_WORDS;
use crate::memory::state::layout::ZERO_BYTES;
mod retained;
use retained::Phase as StatePhase;
/// The slot of the KV's extent `k` in VA order: slot 4 holds the first, the
/// slots after the park backup's (`MAPS`) the rest. The KV's extents map as
/// one VA range from slot 4's address (`Space::reserve_run`).
const fn kv_slot(k: usize) -> usize {
    if k == 0 {
        4
    } else {
        MAPS + k
    }
}
/// Whether `slot` holds one of the KV's extents.
const fn is_kv_slot(slot: usize) -> bool {
    slot == 4 || (slot > MAPS && slot < MAPS + KV_EXTENTS)
}
const LOCAL_EXTENTS: usize = crate::model::activation::LOCAL_EXTENTS;
const fn local_slot(k: usize) -> usize {
    if k == 0 {
        1
    } else {
        MAPS + KV_EXTENTS + k - 1
    }
}
/// Allocation slots: the format roles, the park backup and the KV's
/// extents after its first.
const SLOTS: usize = MAPS + KV_EXTENTS + LOCAL_EXTENTS - 1;
/// The same packed metadata layout for the room query and the allocation.
struct Metadata {
    offsets: [usize; 5],
    ask: Ask,
    copies: usize,
}
impl Metadata {
    fn new(retained: usize, entries: usize,
           copies: usize) -> Result<Self> {
        let regions = [
            (SLOTS + PREPARE_BACKINGS, size_of::<Allocation>(), align_of::<Allocation>()),
            (retained, size_of::<&Mapping>(), align_of::<&Mapping>()),
            (entries, size_of::<Entry>(), align_of::<Entry>()),
            (copies, size_of::<CopyOperands>(), align_of::<CopyOperands>()),
            (1, size_of::<Option<Pool>>(), align_of::<Option<Pool>>()),
        ];
        let mut offsets = [0; 5];
        let mut end = 0;
        let mut alignment = 1;
        for (offset, (count, size, align)) in offsets.iter_mut().zip(regions) {
            (*offset, end) = region(end, count, size, align)?;
            alignment = alignment.max(align);
        }
        Ok(Self { offsets, ask: Ask::from((end as u64, alignment as u64)), copies })
    }
}

/// VRAM held by the distinct Objects behind `ids`, each counted once.
pub(crate) fn held_vram<const O: usize, const R: usize>(
    memory: &memory::ObjectMemory<O, R>,
    ids: impl Iterator<Item = memory::ObjectId>,
) -> u64 {
    let mut seen = [false; O];
    ids.filter_map(|id| memory.get(id).ok())
        .filter(|object| object.location.tier == Tier::Vram
            && !core::mem::replace(&mut seen[object.id.slot as usize], true))
        .fold(0u64, |sum, object| sum.saturating_add(object.bytes))
}

/// Whether `kv` exceeds what a VRAM share leaves once `others` are placed
/// (`memory::tier::share_room`: a 0 share sets no cap).
fn kv_over_room(kv: u64, others: [u64; 3], share: u64) -> bool {
    let others = others
        .iter()
        .fold(0u64, |sum, &bytes| sum.saturating_add(bytes));
    kv > crate::memory::tier::share_room(share, others)
}

/// Only a cold Resources construction may choose a different capacity: a
/// retained state or an already reserved growth extent keeps its own layout.
fn pending_cold_state(
    previous: u32,
    pending: u64,
    query: impl FnOnce(u32) -> crate::Result<crate::model::StateLayout>,
) -> crate::Result<Option<crate::model::StateLayout>> {
    let wanted = pending.min(u64::from(u32::MAX)) as u32;
    if wanted <= previous {
        return Ok(None);
    }
    match query(wanted) {
        Ok(layout) if layout.kv_tokens > previous => Ok(Some(layout)),
        Ok(_) | Err(crate::Error::Capacity) => Ok(None),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod pending_state_tests {
    use super::pending_cold_state;
    use crate::{model::StateLayout, Error};

    #[test]
    fn cold_capacity_uses_buffered_demand_before_allocating_the_first_pool() {
        let selected = pending_cold_state(8192, 34793, |tokens| {
            assert_eq!(tokens, 34793);
            Ok(StateLayout {
                kv_tokens: tokens,
                kv_stride: 4096,
                kv_prefix: 0,
                kv_bytes: 2 << 20,
                input_bytes: 4096,
                metadata_bytes: 4096,
                metadata_source_bytes: 4096,
                page_tokens: 1,
            })
        })
        .unwrap()
        .unwrap();
        assert_eq!(selected.kv_tokens, 34793);
        assert_eq!(selected.kv_bytes, 2 << 20);
        for pending in [0, 8191, 8192] {
            assert!(
                pending_cold_state(8192, pending, |_| panic!("no new layout needed"))
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn cold_query_preserves_fixed_models_and_reports_actual_layout_errors() {
        assert!(pending_cold_state(8192, 34793, |_| Err(Error::Capacity))
            .unwrap()
            .is_none());
        assert!(matches!(
            pending_cold_state(8192, 34793, |_| Err(Error::Invalid)),
            Err(Error::Invalid)
        ));
        assert!(pending_cold_state(8192, u64::MAX, |tokens| {
            assert_eq!(tokens, u32::MAX);
            Err(Error::Capacity)
        })
        .unwrap()
        .is_none());
    }
}


#[cfg(test)]
mod pressure_tests {
    use super::*;

    #[test]
    fn state_growth_takes_ram_pieces_when_no_extent_of_either_tier_holds_it() {
        // R14c and R14d: a 9.13 GB KV, 3.29 GB of VRAM free and 25.75 GB of
        // RAM free whose largest extent was 6.80 GB. Scaled: a 20 MiB KV,
        // 4 MiB of VRAM and RAM free as 12 and 10 MiB holes. A KV is one
        // tier, so RAM pieces hold all of it.
        let mut memory = memory::ObjectMemory::<16, 32>::new(99);
        for (tier, bytes) in [(Tier::Vram, 4 << 20), (Tier::Ram, 32 << 20)] {
            memory
                .add_range(
                    tier,
                    memory::Range {
                        address: ZERO_BYTES,
                        bytes,
                    },
                )
                .unwrap();
        }
        let a = memory
            .allocate(Kind::Tensor, Tier::Ram, 12 << 20, ZERO_BYTES)
            .unwrap();
        let _neighbour = memory
            .allocate(Kind::Tensor, Tier::Ram, 10 << 20, ZERO_BYTES)
            .unwrap();
        let b = memory
            .allocate(Kind::Tensor, Tier::Ram, 10 << 20, ZERO_BYTES)
            .unwrap();
        memory.free(a).unwrap();
        memory.free(b).unwrap();
        let kv = KvBacking::reserve_from(&mut memory, Tier::Vram, 20 << 20, ZERO_BYTES, 16384, 1).unwrap();
        assert_eq!(kv.tier(), Tier::Ram);
        assert_eq!(
            kv.extents()
                .iter()
                .map(|extent| (extent.location.tier, extent.bytes))
                .collect::<alloc::vec::Vec<_>>(),
            [(Tier::Ram, 12 << 20), (Tier::Ram, 8 << 20)]
        );
        assert_eq!(kv.bytes(), 20 << 20);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 4 << 20);
        // The pool over both pieces serves the whole token range.
        let mut pool = Pool::from_backing(kv).ok().unwrap();
        let reservation = pool
            .reserve(
                &mut memory,
                crate::Handle {
                    slot: 0,
                },
                crate::memory::state::KvDemand { tokens: 16383 + 1 },
            )
            .unwrap();
        assert_eq!(reservation.capacity(), 16384);
        pool.release(&mut memory, reservation);
        pool.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 22 << 20);
    }
    #[test]
    fn resources_ram_buffers_are_admitted_before_preparation() {
        // RQ1 rate-2-fixed on d72c92482: the device check passed while RAM
        // held 26.9 MB with a 5.4 MB largest extent, and the 2 MiB-aligned
        // input arena (0x819400 bytes, 10 MiB backed) failed preparation.
        let ram = [
            Ask::from((64 << 10, 64)),
            Ask::from((40 << 10, 4096)),
            Ask::from((ZERO_BYTES, ZERO_BYTES)),
            Ask::from((8 << 10, 4096)),
            Ask::from((10 << 20, ZERO_BYTES)),
            Ask::from((0, ZERO_BYTES)),
            Ask::from((4096, 4096)),
        ];
        // Each of Resources' RAM buffers is one aligned extent of its own record.
        fn ram_needs_room_in(ram: &[Ask], memory: &memory::ObjectMemory<16, 32>) -> Result<bool> {
            memory
                .room_query(
                    [Tier::Ram], None, 0,
                    ram.iter().copied().filter(|ask| ask.bytes != 0).map(|ask| Ok((Tier::Ram, ask))),
                )
                .map(|tier| tier.is_some()).map_err(|_| Error::Capacity)
        }
        let mut memory = memory::ObjectMemory::<16, 32>::new(98);
        memory
            .add_range(
                Tier::Ram,
                memory::Range {
                    address: ZERO_BYTES,
                    bytes: 8 << 20,
                },
            )
            .unwrap();
        let before = memory.stats(Tier::Ram);
        assert!(
            ram_needs_room_in(&ram, &memory).unwrap(),
            "a 10 MiB input arena in 8 MiB of RAM"
        );
        assert_eq!(memory.stats(Tier::Ram), before, "a query takes nothing");
        memory
            .add_range(
                Tier::Ram,
                memory::Range {
                    address: 1 << 30,
                    bytes: 32 << 20,
                },
            )
            .unwrap();
        assert!(!ram_needs_room_in(&ram, &memory).unwrap());
        // An arena the model does not declare asks nothing.
        assert!(!ram_needs_room_in(&[Ask::from((0, ZERO_BYTES))], &memory).unwrap());
    }
    fn two_tiers(vram: u64, ram: u64) -> memory::ObjectMemory<16, 32> {
        let mut memory = memory::ObjectMemory::<16, 32>::new(99);
        for (tier, bytes) in [(Tier::Vram, vram), (Tier::Ram, ram)] {
            memory
                .add_range(
                    tier,
                    memory::Range {
                        address: ZERO_BYTES,
                        bytes,
                    },
                )
                .unwrap();
        }
        memory
    }
    #[test]
    fn kv_beyond_the_share_starts_in_ram_while_vram_is_free() {
        let mut memory = two_tiers(64 << 20, 64 << 20);
        let weights = memory
            .allocate(Kind::Tensor, Tier::Vram, 16 << 20, ZERO_BYTES)
            .unwrap();
        let rotary = memory
            .allocate(Kind::Tensor, Tier::Ram, 4 << 20, ZERO_BYTES)
            .unwrap();
        // One Object behind two mappings counts once; RAM counts nothing.
        assert_eq!(held_vram(&memory, [weights, rotary, weights].into_iter()), 16 << 20);
        // A 24 MiB share less 16 MiB held and 2 + 2 MiB still needed: 4 MiB.
        let others = [16 << 20, 2 << 20, 2 << 20];
        assert!(kv_over_room(8 << 20, others, 24 << 20));
        assert!(!kv_over_room(4 << 20, others, 24 << 20));
        assert!(!kv_over_room(1 << 40, others, 0), "no share, no cap");
        let kv = KvBacking::reserve_from(&mut memory, Tier::Ram, 8 << 20, ZERO_BYTES, 8192, 1).unwrap();
        assert_eq!(kv.tier(), Tier::Ram);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 48 << 20);
    }
    #[test]
    fn a_growth_reserved_in_ram_moves_to_the_vram_its_park_gave_back() {
        let mut memory = two_tiers(16 << 20, 64 << 20);
        let old_kv = memory
            .allocate(Kind::Tensor, Tier::Vram, 16 << 20, ZERO_BYTES)
            .unwrap();
        let held = KvBacking::reserve_from(&mut memory, Tier::Vram, 12 << 20, ZERO_BYTES, 16384, 1).unwrap();
        assert!(held
            .extents()
            .iter()
            .all(|extent| extent.location.tier == Tier::Ram));
        // While the old KV still holds VRAM, nothing moves.
        assert!(Resources::more_in_vram(&mut memory, 12 << 20, 16384, 1, &held).is_none());
        // The park gives the old KV's VRAM back.
        memory.free(old_kv).unwrap();
        let fresh = Resources::more_in_vram(&mut memory, 12 << 20, 16384, 1, &held).unwrap();
        assert!(fresh
            .extents()
            .iter()
            .all(|extent| extent.location.tier == Tier::Vram));
        assert_eq!(fresh.bytes(), held.bytes());
        held.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Ram).free_bytes, 64 << 20);
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 4 << 20);
        // A KV already wholly in VRAM stays as it is.
        assert!(Resources::more_in_vram(&mut memory, 12 << 20, 16384, 1, &fresh).is_none());
        fresh.retire(&mut memory).ok().unwrap();
        // VRAM that holds only part of it moves nothing.
        let held = KvBacking::reserve_from(&mut memory, Tier::Ram, 12 << 20, ZERO_BYTES, 16384, 1).unwrap();
        let part = memory
            .allocate(Kind::Tensor, Tier::Vram, 8 << 20, ZERO_BYTES)
            .unwrap();
        assert!(Resources::more_in_vram(&mut memory, 12 << 20, 16384, 1, &held).is_none());
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 8 << 20);
        memory.free(part).unwrap();
        held.retire(&mut memory).ok().unwrap();
    }
    #[test]
    fn a_cold_kv_takes_the_pieces_its_reservation_finds_in_vram() {
        // 24 MiB of VRAM free as three 8 MiB holes between live neighbours;
        // the KV needs 20 MiB.
        let mut memory = two_tiers(64 << 20, 4 << 20);
        let mut held = [None; 6];
        for (slot, bytes) in held.iter_mut().zip([8u64, 2, 8, 2, 8, 36]) {
            *slot = Some(
                memory
                    .allocate(Kind::Tensor, Tier::Vram, bytes << 20, ZERO_BYTES)
                    .unwrap(),
            );
        }
        for hole in [0, 2, 4] {
            memory.free(held[hole].unwrap()).unwrap();
        }
        let before = memory.stats(Tier::Vram);
        assert_eq!((before.free_bytes, before.largest_free), (24 << 20, 8 << 20));
        let kv = KvBacking::reserve_from(&mut memory, Tier::Vram, 20 << 20, ZERO_BYTES, 8192, 1).unwrap();
        assert_eq!(kv.tier(), Tier::Vram);
        assert_eq!(
            kv.extents()
                .iter()
                .map(|extent| extent.bytes)
                .collect::<alloc::vec::Vec<_>>(),
            [8 << 20, 8 << 20, 4 << 20]
        );
        kv.retire(&mut memory).ok().unwrap();
        assert_eq!(memory.stats(Tier::Vram), before);
    }
    #[test]
    fn a_pre_reserved_growth_asks_nothing_more_for_its_kv() {
        let state = crate::model::StateLayout {
            kv_tokens: 8192,
            kv_stride: 1,
            kv_prefix: 0,
            kv_bytes: 0x48200000,
            input_bytes: 0,
            metadata_bytes: 0x1f0e0,
            metadata_source_bytes: 0x1f0e0,
            page_tokens: 1,
        };
        let local = 0xd0000000;
        let fresh = Resources::device_bytes(state.into(), local, false).unwrap();
        let growth = Resources::device_bytes(state.into(), local, true).unwrap();
        assert!(fresh[0].bytes > 0);
        assert_eq!(growth[0].bytes, 0);
        assert_eq!(growth[1].bytes, fresh[1].bytes);
        assert_eq!(growth[2].bytes, fresh[2].bytes);
    }


}

#[cfg(test)]
mod kv_layout_tests {
    use super::*;
    use crate::model::StateLayout;
    const MIB: u64 = 1 << 20;
    /// One layer's K and V planes of 256-byte rows with slot zero, as a
    /// Qwen3 KV lays them out (`StateLayout::for_tokens`).
    fn planes(tokens: u32) -> StateLayout {
        let stride = (u64::from(tokens) + 1) * 256;
        StateLayout {
            kv_tokens: tokens,
            kv_stride: stride,
            kv_prefix: 0,
            kv_bytes: stride * 2,
            input_bytes: 4096,
            metadata_bytes: 4096,
            metadata_source_bytes: 4096,
            page_tokens: 1,
        }
    }
    #[test]
    fn a_fully_backed_kv_reserves_and_lays_out_what_it_backs() {
        let state = planes(8191);
        let kv = KvLayout::from(state);
        assert_eq!(state.kv_bytes, 4 * MIB);
        assert_eq!(kv.backing().unwrap(), 4 * MIB);
        assert_eq!((kv.backed_tokens(), kv.zero_copies().unwrap()), (8191, 2));
        let [asked, ..] = Resources::device_bytes(kv, ZERO_BYTES, false).unwrap();
        assert_eq!((asked.bytes, asked.alignment), (4 * MIB, ZERO_BYTES));
        // A layout of 3 MiB and a page still reserves whole 2 MiB extents.
        let odd = StateLayout {
            kv_bytes: 3 * MIB + 4096,
            ..state
        };
        assert_eq!(KvLayout::from(odd).backing().unwrap(), 4 * MIB);
    }
    #[test]
    fn a_kv_of_whole_planes_lays_out_the_envelope_and_backs_only_its_heads() {
        // 63 startup tokens (16 KiB a plane) inside an envelope of 4,095
        // (1 MiB a plane, so plane 1 starts at 1 MiB).
        let (startup, envelope) = (planes(63), planes(4095));
        let kv = KvLayout::within(startup, envelope);
        assert_eq!(
            (kv.state.kv_tokens, kv.state.kv_stride),
            (4095, envelope.kv_stride)
        );
        let tail = kv.tail().unwrap();
        assert_eq!(
            (tail.head(0), tail.head(1)),
            ((0, 0x4000), (MIB, MIB + 0x4000))
        );
        // The heads take 32 KiB: one 2 MiB extent; the VA is the envelope's.
        assert_eq!(
            (kv.backing().unwrap(), kv.va_bytes().unwrap()),
            (2 * MIB, 2 * MIB)
        );
        assert_eq!((kv.backed_tokens(), kv.zero_copies().unwrap()), (63, 2));
        let [asked, ..] = Resources::device_bytes(kv, ZERO_BYTES, false).unwrap();
        assert_eq!(asked.bytes, 2 * MIB);
        // Backing the envelope's tokens leaves no tail.
        let whole = KvLayout::within(envelope, envelope);
        assert!(whole.tail().is_none());
        assert_eq!(whole.backed_tokens(), 4095);
        let prefixed = |layout: StateLayout| StateLayout {
            kv_prefix: 6 * MIB,
            kv_bytes: layout.kv_bytes + 6 * MIB,
            ..layout
        };
        let kv = KvLayout::within(prefixed(startup), prefixed(envelope));
        let tail = kv.tail().unwrap();
        assert_eq!(tail.head(0), (0, 6 * MIB + 0x4000));
        assert_eq!(tail.head(1), (7 * MIB, 7 * MIB + 0x4000));
        assert_eq!((kv.backing().unwrap(), kv.state.kv_tokens), (8 * MIB, 4095));
        let bytes = |tokens: u32| StateLayout {
            kv_tokens: tokens,
            kv_stride: 1,
            kv_prefix: 0,
            kv_bytes: u64::from(tokens),
            ..startup
        };
        assert!(KvLayout::within(bytes(4096), bytes(65536))
            .tail()
            .is_none());
    }
    /// Fixed state and sparse planes through activation, replay and park/wake.
    #[test]
    fn a_head_only_kv_places_its_tail_on_faults_and_parks_and_retires_with_it() {
        extern crate std;
        use crate::gpu::fault::{Binding, Fault};
        use crate::gpu::page_tables::demand::{Served, Tail};
        use crate::gpu::page_tables::PageTables;
        use crate::gpu::simulated::Mmu;
        use crate::memory::{Location, ObjectMemory, Range};
        use std::vec::Vec;
        static BINDING: Binding = Binding {
            version: 1,
            channel: 9,
            instance: 0x400000,
            bytes: 4096,
            aperture: 0,
            roots: 1,
            owned: 1,
            reserved: 0,
        };
        const ROOT: Location = Location {
            tier: Tier::Vram,
            address: 0x80000,
        };
        const VA: u64 = 0x40000000;
        for tier in [Tier::Vram, Tier::Ram] {
            let mut memory = ObjectMemory::<32, 64>::new(97);
            for tier in [Tier::Vram, Tier::Ram] {
                memory.add_range(tier, Range { address: 2 * MIB, bytes: 16 * MIB }).unwrap();
            }
            let mut tables = PageTables::<16>::new(ROOT, Range { address: VA, bytes: 64 * MIB });
            let mut mmu = Mmu::default();
            let prefixed = |l: StateLayout| StateLayout {
                kv_prefix: 0x100, kv_bytes: l.kv_bytes + 4096, ..l
            };
            let kv = KvLayout::within(prefixed(planes(63)), prefixed(planes(65535)));
            let declare = |extents: usize| {
                let range = kv.tail().unwrap().at(VA);
                let slots = |count: u64| (0..count).map(|_| None).collect::<Vec<Option<Mapping>>>();
                let mapped = slots(range.extents()).leak();
                let heads = slots(range.head_pieces(extents)).leak();
                let run = (0..mapped.len() + heads.len())
                    .map(|_| None)
                    .collect::<Vec<Option<&'static Mapping>>>()
                    .leak();
                Tail::<TAIL_WORDS>::new(range, mapped, heads, run).unwrap()
            };
            let fault = |address: u64| Fault {
                address,
                instance: BINDING.instance,
                instance_aperture: BINDING.aperture,
                info: 0xc0000082,
                ..Fault::default()
            };
            let reserve = |memory: &mut ObjectMemory<32, 64>| {
                let backing = KvBacking::reserve_from(
                    memory,
                    tier,
                    kv.backing().unwrap(),
                    ZERO_BYTES,
                    kv.state.kv_tokens,
                    kv.state.page_tokens,
                )
                .unwrap();
                Pool::from_backing(backing).ok().unwrap()
            };
            let mut pool = reserve(&mut memory);
            assert_eq!((pool.bytes(), kv.zero_copies().unwrap()), (2 * MIB, 2));
            let mut tail = declare(pool.extents().len());
            let map = |tail: &mut Tail<TAIL_WORDS>,
                       pool: &Pool,
                       tables: &mut PageTables<16>,
                       memory: &mut ObjectMemory<32, 64>,
                       mmu: &mut Mmu| {
                for _ in 0..8 {
                    if unsafe { tail.map_heads(pool, tables, memory, mmu) }.unwrap() {
                        return;
                    }
                }
                panic!("heads still mapping");
            };
            let release = |tail: &mut Tail<TAIL_WORDS>,
                           tables: &mut PageTables<16>,
                           memory: &mut ObjectMemory<32, 64>,
                           mmu: &mut Mmu| {
                for _ in 0..16 {
                    if unsafe { tail.release(tables, memory, mmu, |_, _| false) }.unwrap() {
                        return;
                    }
                }
                panic!("tail still releasing");
            };
            map(&mut tail, &pool, &mut tables, &mut memory, &mut mmu);
            assert!(mmu.translate(ROOT, VA).is_some());
            // Both tiers are full; reclaim and retry the same original fault.
            memory.act_for(5);
            let pressure: Vec<_> = [Tier::Ram, Tier::Vram].into_iter().map(|t| {
                let free = memory.largest_free_aligned(t, ZERO_BYTES).unwrap();
                memory.allocate(Kind::Tensor, t, free, ZERO_BYTES).unwrap()
            }).collect();
            let before = memory.occupancy();
            assert_eq!(unsafe { tail.fault(&pool, &mut tables, &mut memory, &mut mmu,
                &BINDING, fault(VA + 24 * MIB)) }, Err(memory::Error::NoSpace));
            assert_eq!(memory.occupancy(), before);
            assert_eq!(mmu.translate(ROOT, VA + 24 * MIB), None);
            memory.free(pressure[tier as usize]).unwrap();
            let served = unsafe { tail.fault(&pool, &mut tables, &mut memory, &mut mmu,
                &BINDING, fault(VA + 24 * MIB)) };
            assert_eq!(served, Ok(Served::Mapped));
            let replayed: usize = (0..4)
                .map(|_| tail.poll(&mut tables, &mut mmu).unwrap())
                .sum();
            assert_eq!(replayed, 1);
            let placed = tail.placed().next().unwrap();
            let block = memory.get(placed.object()).unwrap();
            assert_eq!(
                (placed.virtual_address(), placed.bytes(), block.location.tier),
                (VA + 24 * MIB, 2 * MIB, tier)
            );
            assert_eq!(memory.owner(block.id), Ok(5));
            let handle = |slot| crate::resources::Handle { slot };
            let older = pool.reserve(&mut memory, handle(0), memory::state::kv::KvDemand { tokens: 32766 }).unwrap();
            let request = pool.reserve(&mut memory, handle(1), memory::state::kv::KvDemand { tokens: 8192 }).unwrap();
            let prefix = request.prefix(1, &[7]);
            pool.release(&mut memory, request);
            let trim = |tail: &mut Tail<TAIL_WORDS>, pool: &mut Pool, tables: &mut PageTables<16>,
                        memory: &mut ObjectMemory<32, 64>, mmu: &mut Mmu| {
                pool.reclaim(memory);
                let range = tail.range;
                assert!(unsafe { tail.release(tables, memory, mmu, |va, bytes| range.retained(pool, va, bytes)) }.unwrap());
            };
            trim(&mut tail, &mut pool, &mut tables, &mut memory, &mut mmu);
            assert!(memory.get(block.id).is_ok(), "cached prefix retains the original request span");
            let borrowed = pool.reserve(&mut memory, handle(2), memory::state::kv::KvDemand { tokens: 1 }).unwrap();
            unsafe { borrowed.borrow_prefix(prefix.clone()); }
            drop(prefix);
            trim(&mut tail, &mut pool, &mut tables, &mut memory, &mut mmu);
            assert!(memory.get(block.id).is_ok(), "a borrower retains the same physical rows");
            pool.release(&mut memory, borrowed);
            trim(&mut tail, &mut pool, &mut tables, &mut memory, &mut mmu);
            assert!(memory.get(block.id).is_err(), "finished rows free while an older request remains");
            assert_eq!(mmu.translate(ROOT, VA + 24 * MIB), None);
            assert_eq!(tail.mappings().len(), 2);
            let request = pool.reserve(&mut memory, handle(1), memory::state::kv::KvDemand { tokens: 8192 }).unwrap();
            assert_eq!(unsafe { tail.fault(&pool, &mut tables, &mut memory, &mut mmu, &BINDING, fault(VA + 24 * MIB)) }, Ok(Served::Mapped));
            assert_eq!((0..4).map(|_| tail.poll(&mut tables, &mut mmu).unwrap()).sum::<usize>(), 1);
            pool.release(&mut memory, request);
            pool.release(&mut memory, older);
            // Park: the placed extent and the heads are released through the
            // ledger, then the pool's extents go; the restore reserves the same
            // split, declares the tail again and maps fresh heads.
            let split: Vec<u64> = pool.extents().iter().map(|e| e.bytes).collect();
            release(&mut tail, &mut tables, &mut memory, &mut mmu);
            assert!(memory.get(block.id).is_err());
            assert!(pool.retire(&mut memory).is_ok());
            assert!(memory.objects().all(|o| o.kind != Kind::KvBlock));
            let backing = KvBacking::reserve_split(
                &mut memory,
                &[tier; crate::memory::state::kv::KV_EXTENTS][..split.len()],
                &split,
                ZERO_BYTES,
                kv.state.kv_tokens,
                kv.state.page_tokens,
            )
            .unwrap();
            pool = Pool::from_backing(backing).ok().unwrap();
            tail = declare(pool.extents().len());
            map(&mut tail, &pool, &mut tables, &mut memory, &mut mmu);
            assert_eq!(tail.mappings().len(), 2);
            assert_eq!(mmu.translate(ROOT, VA + 24 * MIB), None);
            let served = unsafe { tail.fault(&pool, &mut tables, &mut memory, &mut mmu,
                &BINDING, fault(VA + 0x10000)) };
            assert_eq!(served, Ok(Served::Mapped));
            let replayed: usize = (0..4)
                .map(|_| tail.poll(&mut tables, &mut mmu).unwrap())
                .sum();
            assert_eq!(replayed, 1);
            // Retire: nothing is refused; every KV block goes back.
            release(&mut tail, &mut tables, &mut memory, &mut mmu);
            assert!(tail.is_empty());
            assert!(pool.retire(&mut memory).is_ok());
            assert!(memory.objects().all(|o| o.kind != Kind::KvBlock));
            memory.free(pressure[1 - tier as usize]).unwrap();
        }
    }
}

/// Only an unposted map can run out of Object records without a device
/// reference escaping: PageTables rolls its prepared directory transaction
/// back. Keep its original object/VA and ask the existing RAM reclaim path
/// for records before retrying. A refused finish or uncertain write stays an
/// error, never a new fence or a completed mapping.
pub(crate) fn mapping_progress(
    waiting: &mut Option<Tier>,
    result: Result<bool>,
) -> Result<bool> {
    *waiting = None;
    match result {
        Err(Error::Capacity) => {
            *waiting = Some(Tier::Ram);
            Ok(false)
        }
        other => other,
    }
}

/// Original Memory backing held while old Requests and mappings drain.
/// There is no initialized second pool, and Drop grants no release or fence.
#[must_use = "Keep the charged next-state backing through activation or recovery"]
pub(crate) struct ReservedState {
    layout: KvLayout,
    backing: Option<KvBacking>,
    /// The held KV extents this growth adopts when the park retires the
    /// pool (`Resources::reserve_extension`); 0 once adopted, or when the
    /// backing holds the whole state.
    kept: usize,
    /// It extends the held KV in place (`Resources::reserve_extension`), so
    /// its grown state was reserved beside the weights the Instance holds.
    in_place: bool,
}
impl ReservedState {
    /// Whether it still waits for the held KV's extents (`adopt`).
    pub(crate) fn extends(&self) -> bool {
        self.kept != 0
    }
    /// Whether it extends the held KV in place, before and after `adopt`.
    pub(crate) fn in_place(&self) -> bool {
        self.in_place
    }
    /// Put the held KV's extents, kept by its retirement
    /// (`Resources::keep_kv`), before the added bytes. On an error the
    /// held extents stay the caller's.
    pub(crate) fn adopt(&mut self, held: &[memory::ObjectId]) -> Result<()> {
        let backing = self.backing.take().ok_or(Error::State)?;
        let (tokens, granule) = (self.layout.state.kv_tokens, self.layout.state.page_tokens);
        match unsafe {
            objects::with_memory(|m| backing.adopt(m, held, tokens, granule))
        } {
            Ok(backing) => {
                self.backing = Some(backing);
                self.kept = 0;
                Ok(())
            }
            Err((_, backing)) => {
                self.backing = Some(backing);
                Err(Error::Invalid)
            }
        }
    }
    /// The tokens it backs, which the owner keeps for its next wake.
    pub(crate) fn tokens(&self) -> u32 {
        self.layout.backed_tokens()
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.backing.as_ref().map_or(0, KvBacking::bytes)
    }
}
/// What a live growth found (`Resources::reserve_growth`).
pub(crate) enum Growth {
    /// Backing for the grown state, held until the Instance's wake.
    Reserved(ReservedState),
    /// No backing for `bytes` of KV, `tokens` tokens: the smallest size it
    /// tried that the model lays out (`growth_targets`).
    Lacking { tokens: u32, bytes: u64 },
    /// The pool holds the demand, or the model lays out none of the sizes.
    Unneeded,
}

/// Charged immutable templates/registry and actual initialized local mapping.
/// Windows are leased VA apertures, not fabricated physical Mapping objects.
#[must_use = "Retain original model resources through every reader or actual reset"]
pub(crate) struct Resources<'c> {
    metadata: Option<MemoryRegion<CoherentRam>>,
    templates: Option<MemoryRegion<CoherentRam>>,
    zero: Option<MemoryRegion<CoherentRam>>,
    pub(crate) command: Option<MemoryRegion<CoherentRam>>,
    input_arena: Option<MemoryRegion<CoherentRam>>,
    native_arena: Option<MemoryRegion<CoherentRam>>,
    pool: *mut Option<Pool>,
    reserved: Option<ReservedState>,
    pub(crate) kv_bytes: u64,
    kv_tier: Tier,
    /// The KV's extent sizes in VA order (`kv_slot`), as reserved: a park's
    /// backup and a restore's room check and allocation follow them.
    kv_extents: [u64; KV_EXTENTS],
    /// Each extent's tier: a KV may span VRAM and RAM
    /// (`KvBacking::reserve_from`), its head first.
    kv_tiers: [Tier; KV_EXTENTS],
    kv_count: usize,
    /// How the KV is laid out and backed (`KvLayout`): with a tail, its
    /// VA, stride and tokens are the envelope's and its backing the heads.
    pub(crate) kv_layout: KvLayout,
    /// The KV tail this activation declared, in `tail_buffer` beside one
    /// Mapping slot for each extent it can place and each head piece.
    pub(crate) tail: Option<&'static mut crate::gpu::page_tables::demand::Tail<TAIL_WORDS>>,
    tail_buffer: Option<MemoryRegion<CoherentRam>>,
    windows: [Option<Reservation>; 2],
    slots: *mut Allocation,
    refs: *mut &'static Mapping,
    entries: *mut Entry<'static>,
    copies: *mut CopyOperands,
    pub(crate) model: &'static dyn Model<'static>,
    uploaded: &'static Uploaded<'static, 'static>,
    upstream: &'static [&'static Mapping],
    tensors: &'static [&'static Mapping],
    entry_count: usize,
    local_thread: u32,
    pub(crate) local_bytes: u64,
    local_extents: [u64; LOCAL_EXTENTS],
    local_count: usize,
    copy_capacity: usize,
    backup: Option<MemoryRegion<CoherentRam>>,
    state_phase: StatePhase,
    pub(crate) id: u64,
    requirements: Requirements,
    expert_grant: [Option<MemoryRegion<CoherentRam>>; POOL_BACKINGS],
    expert_step: (u64, u64),
    /// Fixed compiler preparation storage when the model declares it.
    pub(crate) prepare_backings: Option<prepare::PrepareBackings>,
    pub(crate) instance: u64,
    queue: u32,
    rm_handle: u32,
    compute: Option<crate::gpu::bootstrap::topology::Compute>,
    mapped: bool,
    taken: Option<Taken<'c>>,
    device: Option<GpuDevice<'static, 'c>>,
    /// The channel's device while a park or restore runs its Moves.
    mover: Option<crate::gpu::device::mover::Mover<'static, 'c>>,
    /// The park Step's Map or Unmap Op while the MMU device holds it.
    parking: crate::gpu::device::slots::Inflight,
    /// The listed initialization or state Move, retained until the Step drains.
    movement: crate::memory::Move,
    step: Option<Step<'static>>,
    /// The activation Step a joined native Resources took from the body
    /// once it fenced: the Instance's binding names it.
    activation: Option<u64>,
    /// Whether the initial copy is a node of the body's activation Step.
    appended: bool,
    pub(crate) map_waiting: Option<Tier>,
    map: SlotStep,
    done: bool,
}
impl<'c> Resources<'c> {
    pub(crate) fn admission_quiet(&self) -> bool {
        self.map_waiting.is_none()
            || (!self.appended && self.step.is_none() && self.mover.is_none())
    }

    /// One shader-local geometry for cache preview, tier selection and allocation.
    pub(crate) fn local_layout(compiled: u32) -> Result<(u32, u64)> {
        let local_thread = compiled.max(16);
        let (_, local_bytes) =
            LocalStorage::requirements(local_thread, 512).map_err(|_| Error::Invalid)?;
        Ok((local_thread, local_bytes))
    }
    /// The state's VRAM demand in allocation order: the KV's backing, which
    /// an unreserved activation reserves in one extent or in pieces
    /// (`Ask::kv`, `KvBacking::reserve`), then local storage and metadata.
    fn device_bytes(kv: KvLayout, local_bytes: u64, reserved: bool) -> Result<[Ask; 3]> {
        let backing = kv.backing()?;
        Ok([
            Ask::kv(if reserved { 0 } else { backing }, ZERO_BYTES),
            Ask::kv(local_bytes, ZERO_BYTES),
            Ask::from((kv.state.metadata_bytes.checked_next_multiple_of(4096).ok_or(Error::Capacity)?, 4096)),
        ])
    }
    /// Read-only cold-activation demand before optional resident placement.
    /// Construction uses these same state/local and packed C7 backing layouts.
    pub(crate) fn device_requests(
        model: &dyn crate::model::Model<'_>,
        compiled: crate::image::modules::upload::Layout,
        tokens: u32,
    ) -> Result<[Ask; 4]> {
        let (_, local) = Self::local_layout(compiled.local_bytes)?;
        let kv = KvLayout::of(model, tokens)?;
        let [state, local, metadata] = Self::device_bytes(kv, local, false)?;
        let mut preparation = Ask::from((0, 4096));
        if let Some(shape) = model.eager_preparation_shape() {
            if let Some(layout) = model.preparation_layout(shape, kv.state, compiled.largest_constant)? {
                preparation = PrepareRequirements::from_layout(layout)?.backings[1]
                    .map_or(preparation, |backing| backing.ask);
            }
        }
        Ok([state, local, metadata, preparation])
    }

    /// Rebuild the same Image at its retained capacity. A pre-reserved backing
    /// stays with the caller until admission consumes the exact geometry used
    /// below. A room wait returns None without constructing a partial owner.
    /// # Safety
    /// Same serialized activation and stable charged-frame contract as new.
    pub(crate) unsafe fn new_for_tokens(
        code: &mut Code<'c>,
        space: &mut Space<'_>,
        tokens: u32,
        pending: u64,
        reserved: &mut Option<ReservedState>,
        admit: impl FnOnce(&Requirements) -> bool,
    ) -> core::result::Result<Option<Self>, (Error, Option<Self>)> {
        let id = code.next_step_id().map_err(|error| (error, None))?;
        let model = code.model().map_err(|e| (e, None))?;
        let uploaded = code.uploaded().map_err(|e| (e, None))?;
        let upstream = uploaded.code;
        let (local_thread, local_bytes) = Self::local_layout(code.layout.local_bytes)
            .map_err(|e| (e, None))?;
        let share = crate::engine::owner::registry::vram_share(code.instance).unwrap_or(0);
        let held = objects::with_memory(|memory| held_vram(memory,
            upstream.iter().chain(code.operands).map(|mapping| mapping.object())));
        let first = |state: KvLayout| -> Result<Tier> {
            let [kv, local, metadata] = Self::device_bytes(state, local_bytes, false)?;
            let free = objects::with_memory(|m| m.stats(Tier::Vram).free_bytes);
            Ok(if kv_over_room(kv.bytes, [held, local.bytes, metadata.bytes], share)
                || kv.bytes.saturating_add(local.bytes).saturating_add(metadata.bytes) > free {
                Tier::Ram
            } else { Tier::Vram })
        };
        if reserved.is_none() {
            if let Some(state) = pending_cold_state(tokens, pending, |tokens| KvLayout::backed(model, tokens))
                .map_err(|e| (e, None))? {
                let layout = KvLayout::over(model, state).map_err(|e| (e, None))?;
                *reserved = Self::reserve_state_layout_in(layout, first(layout).map_err(|e| (e, None))?)
                    .map_err(|e| (e, None))?;
            }
        }
        let kv = reserved.as_ref().map_or_else(
            || KvLayout::of(model, tokens), |held| Ok(held.layout),
        ).map_err(|e| (e, None))?;
        let kv_bytes = kv.backing().map_err(|e| (e, None))?;
        // A growth reserved while VRAM was full went to RAM; its park gave
        // that VRAM back. The wake places it again from VRAM first when the
        // Instance's VRAM share holds it (the same tier choice as a cold
        // activation), and gives the RAM reservation back.
        if let Some(held) = reserved.as_mut() {
            let (bytes, tokens, granule) = (
                held.layout.backing().unwrap_or(0),
                held.layout.state.kv_tokens,
                held.layout.state.page_tokens,
            );
            let fresh = match (
                held.backing.as_ref(),
                first(held.layout),
            ) {
                (Some(backing), Ok(Tier::Vram)) if bytes != 0 => {
                    objects::with_memory(|m| Self::more_in_vram(m, bytes, tokens, granule, backing))
                }
                _ => None,
            };
            if let Some(fresh) = fresh {
                if let Some(old) = held.backing.replace(fresh) {
                    if let Err((_, old)) = objects::with_memory(|m| old.retire(m)) {
                        // The RAM one cannot be given back: keep it, and
                        // give back the new one instead.
                        if let Some(fresh) = held.backing.replace(old) {
                            let _ = objects::with_memory(|m| fresh.retire(m));
                        }
                    }
                }
            }
        }
        let kv_tier = reserved.as_ref().and_then(|held| held.backing.as_ref())
            .map(KvBacking::tier).map_or_else(
                || if code.native.is_some() { first(kv) } else { Ok(Tier::Vram) }, Ok,
            ).map_err(|e| (e, None))?;
        // Calculate once: admission saves these same ordered asks on a
        // wait; construction keeps their metadata offsets and backing sizes.
        let (requirements, metadata) = (|| -> Result<_> {
            let layout = code.layout;
            // Layout already inspected these exact immutable modules. A suspended
            // room check must not reparse this and all preceding CUBINs per entry.
            let templates_bytes = layout.template_bytes;
            let state = kv.state;
            let copy_capacity = local_bytes
                .div_ceil(ZERO_BYTES)
                .checked_add(kv.zero_copies()?)
                .and_then(|n| n.checked_add(state.metadata_bytes.div_ceil(ZERO_BYTES)))
                .and_then(|n| usize::try_from(n).ok())
                .ok_or(Error::Capacity)?;
            let retained = upstream.len() + code.operands.len() + SLOTS
                + kv.tail().map_or(0, |tail| tail.head_pieces(KV_EXTENTS) as usize);
            let metadata = Metadata::new(retained, layout.entries,
                copy_capacity)?;
            let words = crate::gpu::dma::batch_words(copy_capacity).map_err(|_| Error::Capacity)?;
            let commands = (words.checked_mul(4).and_then(|n| n.checked_add(4))
                .ok_or(Error::Capacity)? as u64).checked_next_multiple_of(4096).ok_or(Error::Capacity)?;
            let ram = [
                metadata.ask,
                Ask::from(((templates_bytes as u64).checked_next_multiple_of(4096).ok_or(Error::Capacity)?, 4096)),
                Ask::from((ZERO_BYTES, ZERO_BYTES)),
                Ask::from((commands, 4096)),
                Ask::from((crate::image::activation::large(state.input_bytes as u64)?, ZERO_BYTES)),
                Ask::from((crate::image::activation::large(state.metadata_source_bytes)?, ZERO_BYTES)),
            ];
            let held = reserved.as_ref()
                .map(|held| held.backing.as_ref().ok_or(Error::State)).transpose()?;
            let mut asks = Requirements::new(ram, Self::device_bytes(kv, local_bytes, true)?);
            asks.state = Some(kv.requirements(kv_tier, held)?);
            if let Some(shape) = model.eager_preparation_shape() {
                if let Some(preparation) = model.preparation_layout(shape, state, layout.largest_constant)? {
                    asks.prepare = Some(PrepareRequirements::from_layout(preparation)?);
                }
            }
            let ram = asks.room_asks().filter(|(tier, _)| *tier == Tier::Ram)
                .map(|(_, ask)| ask.bytes).sum::<u64>();
            let room = objects::with_memory(|m|
                m.cache_room(code.instance, crate::tuning::POOL_RESERVE.get() as u64, 0)).saturating_sub(ram);
            let room = if model.ram_tier().is_some_and(|tier| tier.ready()) { 0 } else { room };
            if let Some(experts) = model.expert_requirements(room)? {
                asks.expert = Some(experts);
            }
            Ok((asks, metadata))
        })().map_err(|error| (error, None))?;
        if !admit(&requirements) {
            return Ok(None);
        }
        // A joined native Code left the channel's copy engine in the body's
        // activation Step: the initial copy follows Code's node there.
        let (queue, rm_handle, compute) = (code.queue, code.rm_handle, code.compute);
        let mut this = Self {
            metadata: None,
            templates: None,
            zero: None,
            command: None,
            input_arena: None,
            native_arena: None,
            pool: ptr::null_mut(),
            reserved: reserved.take(),
            kv_bytes,
            kv_tier,
            kv_extents: [0; KV_EXTENTS],
            kv_tiers: [Tier::Vram; KV_EXTENTS],
            kv_count: 0,
            kv_layout: kv,
            tail: None,
            tail_buffer: None,
            windows: [None, None],
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            entries: ptr::null_mut(),
            copies: ptr::null_mut(),
            model,
            uploaded,
            upstream,
            tensors: code.operands,
            entry_count: 0,
            local_thread,
            local_bytes,
            local_extents: [0; LOCAL_EXTENTS],
            local_count: 0,
            copy_capacity: metadata.copies,
            backup: None,
            state_phase: StatePhase::Active,
            id,
            requirements,
            expert_grant: [const { None }; POOL_BACKINGS],
            expert_step: (0, 0),
            prepare_backings: None,
            instance: code.instance,
            queue,
            rm_handle,
            compute,
            mapped: false,
            taken: None,
            device: None,
            parking: None,
            mover: None,
            movement: crate::memory::Move::EMPTY,
            step: None,
            activation: None,
            appended: false,
            map_waiting: None,
            map: SlotStep::default(),
            done: false,
        };
        match (|| -> Result<()> {
            let [slots, refs, entries, copies, pool] = metadata.offsets;
            let asks = this.requirements.ram;
            this.metadata = Some(MemoryRegion::allocate(crate::memory::Kind::Program, asks[0].bytes, asks[0].alignment)
                .map_err(|_| Error::Capacity)?);
            let base = this.metadata.as_ref().unwrap().pointer();
            this.slots = base.add(slots).cast();
            this.refs = base.add(refs).cast();
            this.entries = base.add(entries).cast();
            this.copies = base.add(copies).cast();
            this.pool = base.add(pool).cast();
            this.pool.write(None);
            for i in 0..SLOTS + PREPARE_BACKINGS {
                this.slots.add(i).write(Allocation::default());
            }
            for i in 0..this.copy_capacity {
                this.copies.add(i).write(CopyOperands {
                    source: 0,
                    destination: 0,
                    bytes: 0,
                });
            }
            // Preserve captured apertures; other models lease two disjoint 4GiB windows.
            let ranges = this.model.driver_windows().map(|windows| Ok::<_, Error>([
                (windows.local, windows.local.checked_add(1 << 32).ok_or(Error::Invalid)?.min(
                    if windows.shared > windows.local { windows.shared } else { u64::MAX },
                ) - windows.local),
                (windows.shared, 1 << 32),
            ])).transpose()?;
            for (index, window) in this.windows.iter_mut().enumerate() {
                *window = Some(match ranges {
                    Some(ranges) => {
                        let (address, bytes) = ranges[index];
                        space.reserve_at(crate::memory::Range { address, bytes }, 4096)
                    }
                    None => space.reserve(1 << 32, 1 << 32),
                }.map_err(|_| Error::Capacity)?);
            }
            for (slot, ask) in [
                &mut this.templates, &mut this.zero, &mut this.command,
                &mut this.input_arena, &mut this.native_arena,
            ].into_iter().zip(&asks[1..]) {
                if ask.bytes != 0 {
                    *slot = Some(MemoryRegion::allocate(crate::memory::Kind::Program, ask.bytes, ask.alignment)
                        .map_err(|_| Error::Capacity)?);
                }
            }
            ptr::write_bytes(this.zero.as_ref().unwrap().pointer(), 0, ZERO_BYTES as usize);
            if let Some(arena) = this.input_arena.as_ref() {
                ptr::write_bytes(arena.pointer(), 0, this.kv_layout.state.input_bytes);
            }
            if let Some(arena) = this.native_arena.as_ref() {
                ptr::write_bytes(arena.pointer(), 0, this.kv_layout.state.metadata_source_bytes as usize);
            }
            let pool = if let Some(held) = this.reserved.as_mut() {
                let backing = held.backing.take().ok_or(Error::State)?;
                match Pool::from_backing(backing) {
                    Ok(pool) => pool,
                    Err((_, backing)) => {
                        held.backing = Some(backing);
                        return Err(Error::Capacity);
                    }
                }
            } else {
                objects::with_memory(|m| {
                    let backing = KvBacking::reserve(
                        m,
                        this.kv_tier,
                        this.kv_bytes,
                        ZERO_BYTES,
                        this.kv_layout.state.kv_tokens,
                        this.kv_layout.state.page_tokens,
                    )?;
                    Pool::from_backing(backing).map_err(|(error, backing)| {
                        let _ = backing.retire(m);
                        error
                    })
                })
                .map_err(|_| Error::Capacity)?
            };
            this.pool.write(Some(pool));
            for i in 0..MAPS {
                if this.absent(i) {
                    continue;
                }
                if i == 4 {
                    this.reserve_kv(space)?;
                    this.declare_tail()?;
                    continue;
                }
                if i == 1 {
                    this.reserve_local(space)?;
                    continue;
                }
                let (id, align) = if i == 7 {
                    let ask = this.requirements.device[2];
                    let id = space.allocate(Kind::Tensor, Tier::Vram, ask.bytes, ask.alignment)
                        .map_err(|_| Error::Capacity)?;
                    (id, ask.alignment)
                } else {
                    let ram = match i {
                        0 => this.templates.as_ref().unwrap(),
                        2 => this.zero.as_ref().unwrap(),
                        5 => this.input_arena.as_ref().unwrap(),
                        6 => this.native_arena.as_ref().unwrap(),
                        _ => this.command.as_ref().unwrap(),
                    };
                    (
                        ram.object(),
                        if matches!(i, 2 | 5 | 6) {
                            ZERO_BYTES
                        } else {
                            4096
                        },
                    )
                };
                let slot = &mut *this.slots.add(i);
                slot.id = Some(id);
                slot.reservation = Some(space.reserve_object(id, align).map_err(|_| Error::Capacity)?);
            }
            if let Some(requirements) = this.requirements.prepare {
                match prepare::PrepareBackings::allocate(requirements, space, &mut *this.slots.add(SLOTS).cast()) {
                    Ok(owner) => this.prepare_backings = Some(owner),
                    Err((error, owner)) => {
                        this.prepare_backings = Some(owner);
                        return Err(error);
                    }
                }
            }
            this.reserve_experts()?;
            Ok(())
        })() {
            Ok(()) => Ok(Some(this)),
            Err(e) => Err((e, Some(this))),
        }
    }

    unsafe fn reserve_experts(&mut self) -> Result<()> {
        if let Some(grant) = self.requirements.expert.as_mut() {
            for (slot, backing) in self.expert_grant.iter_mut().zip(&mut grant.backings[..grant.len]) {
                if backing.object.is_none() {
                    let held = MemoryRegion::allocate(crate::memory::Kind::Expert, backing.bytes, backing.alignment)
                        .map_err(|_| Error::Capacity)?;
                    backing.object = Some(held.object());
                    *slot = Some(held);
                }
            }
        }
        Ok(())
    }
    pub(crate) fn adopt_weights(&mut self, reader: crate::WeightReader,
        table: crate::engine::policy::abi::Placement) -> Option<crate::WeightReader> {
        match self.requirements.expert.as_ref() {
            Some(grant) => self.model.adopt_weights(reader, table, grant, &mut self.expert_grant),
            None => Some(reader),
        }
    }
    pub(crate) unsafe fn expert_room(&self) -> u64 {
        let held = self.model.ram_tier().map_or(0, |tier|
            (0..POOL_BACKINGS).filter_map(|i| tier.chunk(i)).map(|(_, bytes)| bytes).sum());
        objects::with_memory(|m| m.cache_room(self.instance, crate::tuning::POOL_RESERVE.get() as u64, held))
    }
    /// Whether a peer's duplicate staging would enable cache slots which
    /// physical free RAM cannot yet supply. Ordinary sizing stays physical.
    pub(crate) unsafe fn expert_needs_reclaim(&self, reclaimable: u64) -> Result<bool> {
        if reclaimable == 0 { return Ok(false); }
        let Some(tier) = self.model.ram_tier().filter(|tier| tier.ready()) else { return Ok(false) };
        let held = (0..POOL_BACKINGS).filter_map(|i| tier.chunk(i)).map(|(_, bytes)| bytes).sum();
        let room = objects::with_memory(|m|
            m.cache_room_after_reclaim(self.instance, crate::tuning::POOL_RESERVE.get() as u64, held, reclaimable));
        let Some(grant) = self.model.expert_requirements(room)? else { return Ok(false) };
        let physical = self.model.expert_requirements(self.expert_room())?.map_or(tier.slots(), |g| g.slots);
        Ok(grant.slots > tier.slots().max(physical))
    }
    /// Optional growth uses the same C7 grant owner as activation, at a Step
    /// boundary, once per completed Step or RAM change. C6 attaches the original pins.
    pub(crate) unsafe fn grow_experts(&mut self, step: u64) -> Result<bool> {
        let stamp = (step, objects::with_memory(|m| m.stats(Tier::Ram).free_bytes));
        if stamp == self.expert_step { return Ok(false) }
        self.expert_step = stamp;
        let Some(tier) = self.model.ram_tier().filter(|tier| tier.ready()) else { return Ok(false) };
        let room = self.expert_room();
        let Some(grant) = self.model.expert_requirements(room)? else { return Ok(false) };
        if grant.slots <= tier.slots() { return Ok(false) }
        let previous = self.requirements.expert.replace(grant);
        let grew = self.reserve_experts().is_ok();
        if grew { tier.grow(&grant, &mut self.expert_grant); }
        else { self.requirements.expert = previous; }
        for slot in &mut self.expert_grant { MemoryRegion::retire_slot(slot).map_err(|_| Error::Engine)?; }
        Ok(grew)
    }
    fn own(&self) -> usize {
        self.upstream.len() + self.tensors.len()
    }
    /// One shader-local VA run over Program Objects. The extent allocation
    /// and room query use the same split rule, before any mapping is posted.
    unsafe fn reserve_local(&mut self, space: &mut Space<'_>) -> Result<()> {
        let (ids, count) = objects::with_memory(|memory| {
            crate::memory::state::kv::reserve_extents(
                memory,
                Tier::Vram,
                Kind::Program,
                self.requirements.device[1].bytes,
                self.requirements.device[1].alignment,
            )
        })
        .map_err(|_| Error::Capacity)?;
        let first = ids[0].ok_or(Error::State)?;
        let mut found = [first; LOCAL_EXTENTS];
        self.local_count = count;
        for (k, id) in ids.into_iter().take(count).enumerate() {
            let id = id.ok_or(Error::State)?;
            found[k] = id;
            self.local_extents[k] = objects::with_memory(|m| m.get(id))
                .map_err(|_| Error::Invalid)?
                .bytes;
            (*self.slots.add(local_slot(k))).adopt(id);
        }
        let mut reservations = core::array::from_fn::<_, LOCAL_EXTENTS, _>(|_| None);
        space
            .reserve_run(&found[..count], ZERO_BYTES, &mut reservations)
            .map_err(|_| Error::Capacity)?;
        for (k, reservation) in reservations.into_iter().take(count).enumerate() {
            (*self.slots.add(local_slot(k))).reservation = reservation;
        }
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        crate::log::note(
            b"ROLE_NATIVE_LOCAL placed instance=",
            &[
                (b"", self.instance),
                (b" bytes=", self.local_bytes),
                (b" extents=", count as u64),
            ],
        );
        Ok(())
    }
    fn local_listed(&self) -> usize {
        self.local_count.saturating_sub(1)
    }
    /// Reserve the KV's one VA range and hand each extent its Reservation at
    /// its offset (`Space::reserve_run`) in its slot (`kv_slot`). The slots
    /// name the extents first, so a refusal still retires them. A KV with a
    /// tail reserves its whole laid-out VA as slot 4's one Reservation: its
    /// heads map inside it (`map_kv_heads`) and its tail is placed there on faults.
    unsafe fn reserve_kv(&mut self, space: &mut Space<'_>) -> Result<()> {
        let pool = (&*self.pool).as_ref().ok_or(Error::State)?;
        let extents = pool.extents();
        let mut ids = [extents[0].id; KV_EXTENTS];
        for (k, extent) in extents.iter().enumerate() {
            ids[k] = extent.id;
            self.kv_extents[k] = extent.bytes;
            self.kv_tiers[k] = extent.location.tier;
            (*self.slots.add(kv_slot(k))).adopt(extent.id);
        }
        self.kv_count = extents.len();
        if self.kv_layout.tail().is_some() {
            let bytes = self.kv_layout.va_bytes()?;
            let reservation = space.reserve(bytes, ZERO_BYTES).map_err(|_| Error::Capacity)?;
            (*self.slots.add(4)).reservation = Some(reservation);
            return Ok(());
        }
        let mut reservations = [const { None }; KV_EXTENTS];
        space
            .reserve_run(&ids[..self.kv_count], ZERO_BYTES, &mut reservations)
            .map_err(|_| Error::Capacity)?;
        for (k, reservation) in reservations.into_iter().take(self.kv_count).enumerate() {
            (*self.slots.add(kv_slot(k))).reservation = reservation;
        }
        Ok(())
    }
    /// Declare the KV tail its layout has (`KvLayout`) at the KV's VA: the
    /// pool backs each plane's head and a fault places the rest. A declared
    /// tail lives in its own RAM with one Mapping slot for each extent it
    /// can place and each piece of the heads, and the run of them.
    unsafe fn declare_tail(&mut self) -> Result<()> {
        use crate::gpu::page_tables::demand::Tail;
        let Some(laid) = self.kv_layout.tail() else {
            return Ok(());
        };
        (&mut *self.pool).as_mut().unwrap().high_water = u64::from(self.kv_layout.backed_tokens());
        let va = (*self.slots.add(4))
            .reservation
            .as_ref()
            .ok_or(Error::State)?
            .range()
            .address;
        let range = laid.at(va);
        let extents = usize::try_from(range.extents()).map_err(|_| Error::Capacity)?;
        let heads =
            usize::try_from(range.head_pieces(self.kv_count)).map_err(|_| Error::Capacity)?;
        let (tail, end) = region(
            0,
            1,
            size_of::<Tail<TAIL_WORDS>>(),
            align_of::<Tail<TAIL_WORDS>>(),
        )?;
        let (mapped, end) = region(
            end,
            extents + heads,
            size_of::<Option<Mapping>>(),
            align_of::<Option<Mapping>>(),
        )?;
        let (run, end) = region(
            end,
            extents + heads,
            size_of::<Option<&Mapping>>(),
            align_of::<Option<&Mapping>>(),
        )?;
        let alignment = align_of::<Tail<TAIL_WORDS>>()
            .max(align_of::<Option<Mapping>>())
            .max(align_of::<Option<&Mapping>>());
        let buffer =
            MemoryRegion::allocate(crate::memory::Kind::Program, end as u64, alignment as u64).map_err(|_| Error::Capacity)?;
        let slots = buffer.pointer().add(mapped).cast::<Option<Mapping>>();
        for i in 0..extents + heads {
            slots.add(i).write(None);
        }
        let listed = buffer.pointer().add(run).cast::<Option<&'static Mapping>>();
        for i in 0..extents + heads {
            listed.add(i).write(None);
        }
        let value = Tail::new(
            range,
            core::slice::from_raw_parts_mut(slots, extents),
            core::slice::from_raw_parts_mut(slots.add(extents), heads),
            core::slice::from_raw_parts_mut(listed, extents + heads),
        ).map_err(|_| Error::Capacity)?;
        let at = buffer.pointer().add(tail).cast();
        ptr::write(at, value);
        self.tail = Some(&mut *at);
        self.tail_buffer = Some(buffer);
        Ok(())
    }
    /// Place one drained fault of this activation's channel in the KV tail
    /// it declared (`Space::place_fault`); Outside while it declared none.
    /// # Safety
    /// The serialized owner pass, with this activation's Space.
    pub(crate) unsafe fn serve_fault(
        &mut self,
        space: &mut Space<'_>,
        fault: crate::gpu::fault::Fault,
    ) -> memory::Result<crate::gpu::page_tables::demand::Served> {
        let Some(tail) = self.tail.as_deref_mut() else {
            return Ok(crate::gpu::page_tables::demand::Served::Outside);
        };
        space.place_fault(tail, (&*self.pool).as_ref().unwrap(), fault)
    }
    /// Return finished requests' sparse blocks at a Step boundary, retaining
    /// live requests and prefixes. Hold admission through the real unmap fence.
    pub(crate) unsafe fn reclaim_unused(&mut self, space: &mut Space<'_>, instance: &mut crate::engine::objects::Instance<'_>) -> Result<bool> {
        if !self.done { return Ok(false); }
        let Some(tail) = self.tail.as_deref_mut() else { return Ok(false); };
        // A parked Image retired its KV pool; there is nothing to reclaim.
        let Some(pool) = (&mut *self.pool).as_mut() else { return Ok(false); };
        let range = tail.range;
        let starting = !tail.reclaiming;
        if starting {
            if instance.state() != crate::InstanceState::Ready
                || instance.kv_placement || instance.engine.training_active() { return Ok(false); }
            objects::with_memory(|memory| pool.reclaim(memory));
            if tail.placed().all(|m| range.retained(pool, m.virtual_address(), m.bytes())) { return Ok(false); }
            tail.reclaiming = true;
            instance.kv_placement = true;
            instance.policy_inputs.blocks.clear();
        }
        if instance.step_in_flight() || !instance.engine.prefix.is_idle()
            || instance.engine.native.as_ref().is_some_and(|native| !native.is_idle()) { return Ok(starting); }
        let done = space.release_tail(tail, |va, bytes| range.retained(pool, va, bytes))?;
        tail.reclaiming = !done;
        instance.kv_placement = !done;
        Ok(true)
    }

    /// The Store's drained restore backs its actual destination regions
    /// before posting COPY; ordinary appends continue to place on GPU faults.
    pub(crate) unsafe fn back_restore(&mut self, space: &mut Space<'_>, regions: &[memory::Region]) -> Result<bool> {
        let Some(tail) = self.tail.as_deref_mut() else { return Ok(true); };
        let pool = self.pool.as_ref().and_then(Option::as_ref).ok_or(Error::State)?;
        for r in regions {
            for address in [r.address, r.mirror].into_iter().filter(|&address| address != 0) {
                if !space.back_tail(tail, pool, address, r.bytes)? { return Ok(false); }
            }
        }
        Ok(true)
    }
    /// How many of the KV's Mappings `fill_refs` lists after the format
    /// roles: its extents' after the first, or with a declared tail its
    /// heads' after the first.
    fn kv_listed(&self) -> usize {
        self.tail.as_deref().map_or(self.kv_count, |tail| tail.head_count()).saturating_sub(1)
    }
    /// The KV's one range over its Mappings, from its first: its extents' in
    /// VA order, or with a declared tail the KV's whole laid-out VA over the
    /// heads' and each placed extent's Mapping (`MappedRange::over`).
    pub(crate) unsafe fn kv_mapped(&self) -> Result<MappedRange<'static>> {
        if let Some(tail) = self.tail.as_deref() {
            let (first, more) = tail.mappings().split_first().ok_or(Error::State)?;
            return Ok(MappedRange::over(*first, more, 0, self.kv_layout.va_bytes()?));
        }
        Ok(MappedRange::over(self.mapping(4)?, core::slice::from_raw_parts(self.refs.add(self.own() + MAPS), self.kv_listed()), 0, self.kv_bytes))
    }
    /// A slot the model declared no bytes for: the input arena (5), the
    /// native arena (6) and the native metadata destination (7).
    fn absent(&self, i: usize) -> bool {
        (i == 5 && self.kv_layout.state.input_bytes == 0)
            || (i == 6 && self.kv_layout.state.metadata_source_bytes == 0)
            || (i == 7 && self.kv_layout.state.metadata_bytes == 0)
    }
    pub(crate) unsafe fn mapping(&self, i: usize) -> Result<&'static Mapping> {
        (*self.slots.add(i))
            .mapped
            .as_ref()
            .map(|m| m.mapping())
            .ok_or(Error::State)
    }
    /// The exact leased special windows; not physical pointers or topology facts.
    pub fn windows(&self) -> Result<DriverWindows> {
        Ok(DriverWindows {
            local: self.windows[0]
                .as_ref()
                .ok_or(Error::State)?
                .range()
                .address,
            shared: self.windows[1]
                .as_ref()
                .ok_or(Error::State)?
                .range()
                .address,
        })
    }
    /// Original LocalStorage contract over its retained actual backing Mapping.
    pub fn local(&self) -> Result<LocalStorage> {
        unsafe {
            let more = core::slice::from_raw_parts(
                self.refs.add(self.own() + MAPS + self.kv_listed()), self.local_listed(),
            );
            let m = MappedRange::over(self.mapping(1)?, more, 0, self.local_bytes);
            Ok(LocalStorage {
                address: m.address(),
                bytes: m.bytes(),
                bytes_per_thread: self.local_thread,
                tpc_slots: 512,
            })
        }
    }
    /// One map/fence or original initialization Step action per owner pass.
    pub fn poll(
        &mut self,
        body: &mut Body,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        if self.done {
            return Ok(true);
        }
        unsafe {
            if self.state_phase == StatePhase::Restoring {
                // The map and the listed Move come first, once.
                if !self.appended {
                    let plan = self.state_layout()?;
                    let batch = SlotBatch::of(self.slots, plan.spans[..plan.count].iter().map(|span| span.slot));
                    if !self.map.map(batch, space).map_err(|_| Error::Engine)? {
                        return Ok(false);
                    }
                    // A declared tail's heads map over the KV's extents.
                    if self.tail.is_some() {
                        if !space.map_tail_heads(self.tail.as_deref_mut().unwrap(), (&*self.pool).as_ref().unwrap())? {
                            return Ok(false);
                        }
                    }
                    self.state_move(crate::memory::state::transfer::Direction::Restore)?;
                }
            } else {
                if let Some(owner) = self.prepare_backings.as_mut() {
                    if !owner.poll(space)? {
                        return Ok(false);
                    }
                }
                if !self.mapped {
                    // Ordinary resource slots share one MMU batch, including
                    // split local/KV extents. A declared KV tail owns its own
                    // head mappings, so its backing slots stay out of this Op.
                    let tail = self.tail.is_some();
                    let batch = SlotBatch::of(self.slots,
                        (0..SLOTS).filter(|&slot| !tail || !is_kv_slot(slot)));
                    self.mapped = mapping_progress(&mut self.map_waiting, self.map.map(batch, space))?;
                    if !self.mapped { return Ok(false); }
                }
                if self.tail.is_some() {
                    let step = space.map_tail_heads(self.tail.as_deref_mut().unwrap(), (&*self.pool).as_ref().unwrap()).map_err(Into::into);
                    if !mapping_progress(&mut self.map_waiting, step)? { return Ok(false); }
                }
                if !self.appended { self.prepare_step()?; }
            }
            if !self.appended {
                // Both initialization and restore use Resources' COPY staging.
                let pool = body.gpu.as_ref().and_then(|mover| mover.pool);
                let device = body.gpu.take().ok_or(Error::State)?.into_device().map_err(|mover| {
                    body.gpu = Some(mover);
                    Error::State
                })?;
                body.gpu = Some(crate::gpu::device::mover::Mover::over_command(
                    self.command.as_ref().unwrap(), device, self.mapping(3)?,
                ));
                body.gpu.as_mut().unwrap().pool = pool;
                body.append_gpu(&*ptr::addr_of!(self.movement))?;
                body.seal_gpu()?;
                self.appended = true;
            }
            body.step_pass()?;
            let Some((device, step)) = body.take_gpu_step()? else { return Ok(false) };
            self.device = Some(device);
            self.activation = Some(step.step.id());
            self.attach_model_views()?;
            self.state_phase = StatePhase::Active;
            self.done = true;
            Ok(true)
        }
    }

    unsafe fn attach_model_views(&mut self) -> Result<()> {
        // Only this actual whole initialization Step may expose the original
        // KV source and initialize fresh logical Versions on later reserve.
        let memory = objects::with_memory(|m| m as *mut _);
        let pool = (&mut *self.pool).as_mut().ok_or(Error::State)?;
        if let Some(arena) = self.input_arena.as_ref() {
            self.model.initialize_inputs(
                MappedRange::new(self.mapping(5)?, 0, self.kv_layout.state.input_bytes as u64),
                core::slice::from_raw_parts_mut(
                    arena.pointer().cast::<u64>(),
                    self.kv_layout.state.input_bytes.div_ceil(8),
                ),
                pool, memory,
            )?;
        } else {
            self.model.initialize_inputs(self.kv_mapped()?, &mut [], pool, memory)?;
        }
        if self.kv_layout.state.metadata_bytes != 0 {
            let source = self.native_arena.as_ref().map(|native| {
                Ok::<_, Error>((
                    MappedRange::new(self.mapping(6)?, 0, self.kv_layout.state.metadata_source_bytes),
                    core::slice::from_raw_parts(
                        native.pointer().cast::<UnsafeCell<u8>>(),
                        self.kv_layout.state.metadata_source_bytes as usize,
                    ),
                ))
            }).transpose()?.or_else(|| Some((
                MappedRange::new(self.mapping(2).unwrap(), 0, 4096),
                core::slice::from_raw_parts(self.zero.as_ref().unwrap().pointer().cast(), 4096),
            )));
            self.model.initialize_metadata(
                source,
                MappedRange::new(self.mapping(7)?, 0, self.kv_layout.state.metadata_bytes),
                self.kv_mapped()?,
            )?;
        }
        Ok(())
    }
    unsafe fn fill_refs(&mut self) -> Result<()> {
        for (i, m) in self.upstream.iter().enumerate() {
            self.refs.add(i).write(*m);
        }
        let own = self.own();
        for (i, m) in self.tensors.iter().enumerate() {
            self.refs.add(self.upstream.len() + i).write(*m);
        }
        for i in 0..MAPS {
            // Positions are fixed (`maps[own]` is the templates); an absent
            // slot repeats the templates mapping, which is retained anyway.
            let m = if self.absent(i) {
                self.mapping(0)?
            } else if i == 4 {
                match self.tail.as_deref() {
                    Some(tail) => tail.mappings().first().copied().ok_or(Error::State)?,
                    None => self.mapping(4)?,
                }
            } else {
                self.mapping(i)?
            };
            self.refs.add(own + i).write(m);
        }
        // Every local extent remains in the same binding/Submissions, after
        // the KV's extra mappings. Format role positions stay unchanged.
        for k in 1..self.local_count {
            self.refs
                .add(own + MAPS + self.kv_listed() + k - 1)
                .write(self.mapping(local_slot(k))?);
        }
        // A declared tail's heads after its first follow (`kv_more`).
        if let Some(tail) = self.tail.as_deref() {
            let heads = tail.mappings().iter().skip(1).take(self.kv_listed());
            for (k, m) in heads.enumerate() {
                self.refs.add(own + MAPS + k).write(*m);
            }
            return Ok(());
        }
        // The KV's extents after its first follow, in VA order (`kv_more`).
        for k in 1..self.kv_count {
            self.refs
                .add(own + MAPS + k - 1)
                .write(self.mapping(kv_slot(k))?);
        }
        Ok(())
    }
    unsafe fn prepare_step(&mut self) -> Result<()> {
        self.fill_refs()?;
        let own = self.own();
        let maps: &'static [&'static Mapping] = core::slice::from_raw_parts(
            self.refs,
            own + MAPS + self.kv_listed() + self.local_listed(),
        );
        let windows = self.windows()?;
        let templates = self.templates.as_ref().unwrap();
        let mut offset = 0;
        // Uploaded retains callable modules; only dispatchable entries need templates.
        for (info, &mapping) in self.uploaded.modules.iter().zip(self.uploaded.code) {
            if !info.source.function_only {
                let (start, end) = region(offset, 1, info.template_bytes, 256)?;
                offset = end;
                let cpu = core::slice::from_raw_parts_mut(
                    templates.pointer().add(start),
                    info.template_bytes,
                );
                let entry = Entry::after_module_upload(
                    info, mapping, cpu, maps[own].virtual_address() + start as u64, &windows,
                ).map_err(|_| Error::Invalid)?;
                self.entries.add(self.entry_count).write(entry);
                self.entry_count += 1;
            }
        }
        let mut next = 0;
        let copies = self.copies;
        let mut zero = |destination: u64, bytes: u64| {
            for copy in crate::gpu::program::zero_copies(
                maps[own + 2].virtual_address(), destination, bytes, ZERO_BYTES,
            ) {
                copies.add(next).write(copy);
                next += 1;
            }
        };
        zero(maps[own + 1].virtual_address(), self.local_bytes);
        // A declared tail's KV is backed at each plane's head only.
        match self.tail.as_deref().map(|tail| &tail.range) {
            Some(tail) => {
                for plane in 0..tail.planes() {
                    let (start, end) = tail.head(plane);
                    zero(start, end - start);
                }
            }
            None => zero(maps[own + 4].virtual_address(), self.kv_bytes),
        }
        self.movement = crate::memory::Move::EMPTY.listed(self.copies as u64, next as u32);
        Ok(())
    }
    /// Actual retained registry only after all templates and local data fences.
    pub fn registry(&self) -> Registry<'static> {
        unsafe {
            Registry {
                entries: core::slice::from_raw_parts(self.entries, self.entry_count),
            }
        }
    }
    /// Original immutable Mapping references for final Binding validation:
    /// the format roles, then the KV's extents after its first.
    pub fn mappings(&self) -> &'static [&'static Mapping] {
        unsafe {
            core::slice::from_raw_parts(
                self.refs,
                self.own() + MAPS + self.kv_listed() + self.local_listed(),
            )
        }
    }
    pub(crate) fn access_channel(&self, binding: &crate::gpu::fault::Binding) -> bool {
        self.done && binding.channel == self.rm_handle as u64
    }
    /// Stage tail facts for the loaded policy; consume only its destinations.
    /// Pinned heads stay mandatory. A drained move refreshes the same table.
    /// # Safety
    /// Serialized with the same activation, ObjectMemory and mapping owners.
    pub(crate) unsafe fn block_placement(&self, share: u64, now: u64, instance: &mut crate::engine::objects::Instance<'_>) -> Option<(&'static Mapping, Tier)> {
        use crate::engine::policy::abi::Block;
        let tail = self.tail.as_deref()?;
        if tail.reclaiming { return None; }
        let mappings = &tail.mappings()[tail.head_count()..];
        let select = |rows: &[Block]| {
            rows.iter().filter(|r| r.target != r.tier).min_by_key(|r| (r.target, if r.target == 0 { r.heat } else { u64::MAX - r.heat }, r.index))
                .and_then(|r| mappings.get(r.index as usize).map(|m| (*m, if r.target == 1 { Tier::Vram } else { Tier::Ram })))
        };
        let inputs = &mut instance.policy_inputs;
        let selected = select(&inputs.blocks);
        inputs.blocks.clear();
        inputs.block_room = objects::with_memory(|memory| {
            let mut placed_vram = 0;
            for (index, mapping) in mappings.iter().enumerate() {
                let object = memory.get(mapping.object()).unwrap();
                if object.location.tier == Tier::Vram { placed_vram += object.bytes }
                inputs.blocks.push(Block { index: index as u32, object_namespace: object.id.namespace,
                    object_slot: object.id.slot, version: object.version, bytes: object.bytes,
                    heat: memory.block_heat(object.id, now), tier: object.location.tier as u32, target: object.location.tier as u32 });
            }
            // Room is the share past mandatory VRAM or, if larger, the VRAM the
            // blocks hold plus the free VRAM: no block leaves for RAM while
            // VRAM is free. A fault fills free VRAM and RAM once it runs out.
            let mandatory = memory.owned(self.instance, Tier::Vram).1.saturating_sub(placed_vram);
            if share == 0 { u64::MAX } else { share.saturating_sub(mandatory).max(placed_vram + memory.stats(Tier::Vram).free_bytes) }
        });
        // While compute drains, only stage next-round inputs. Its normal
        // completion hook writes targets; no policy runs inside a Step.
        if instance.step_in_flight() { return selected }
        instance.policy_round();
        select(&instance.policy_inputs.blocks)
    }
    /// Original retained KV mapping and pin, supplied only by an active domain
    /// mapping; the owner invalidates it on a mapping change. Observations accumulate here while a Step is in flight;
    /// the Instance publishes a read-only policy row at its existing hook.
    /// # Safety
    /// The same Space/channel and current clear/drain supplied this event.
    pub(crate) unsafe fn observe_access(
        &mut self,
        event: crate::gpu::access::Event,
        range: (u64, u64),
    ) -> Result<Option<crate::memory::access::Usage>> {
        let mappings = self.kv_mapped()?.mappings();
        // NVIDIA's UVM GPU notification path clears these entries as MIMC;
        // use that observed CONFIG field, not a fixed 64 KiB/2 MiB assumption.
        objects::with_memory(|memory| {
            crate::memory::access::observe(
                memory,
                mappings,
                event,
                range,
            )
        })
        .map_err(|_| Error::Invalid)
    }
    /// Select and charge growth from actual pending demand and free Memory.
    /// NoSpace leaves the initialized pool untouched and names what it
    /// lacks, which the owner asks the one reclaim path for
    /// (`Retained::grow_room`).
    /// This capability is not a mapped/initialized state or Ready Instance.
    /// KV its Instance's VRAM share cannot hold beside what the activation
    /// keeps starts in RAM (`growth_over_share`).
    pub(crate) fn reserve_growth(
        &self,
        reserved_tokens: u64,
        pending: u64,
        largest: u64,
    ) -> Result<Growth> {
        if !self.done || pending == 0 {
            return Ok(Growth::Unneeded);
        }
        let wanted = reserved_tokens
            .checked_add(pending)
            .ok_or(Error::Capacity)?;
        // The waiting demand is a sum over requests that may each fit while
        // the sum fits no layout: a growth asks at most for the largest one
        // (agentx-27b-modelos: 1,004,316 tokens against 262,144, 47 lines of
        // layout_wait with the pool already at 262,144).
        let ceiling = self.state_ceiling();
        let mut lacking = Growth::Unneeded;
        for target in Self::growth_targets(wanted, self.kv_layout.state.kv_tokens, ceiling)
            .into_iter()
            .flatten()
        {
            let layout = match self.model.state_layout_for_tokens(target) {
                Ok(layout) if layout.kv_tokens > self.kv_layout.state.kv_tokens => layout,
                Ok(_) | Err(Error::Capacity) => continue,
                Err(error) => return Err(error),
            };
            let layout = KvLayout::over(self.model, layout)?;
            // The Instance's VRAM share (design.md 6, quote 186; 0 names none).
            // Serialized with the registry owner, as this owner pass is.
            let share =
                unsafe { crate::engine::owner::registry::vram_share(self.instance) }.unwrap_or(0);
            let first = if share != 0 && kv_over_room(
                Self::device_bytes(layout, self.local_bytes, false)?[0].bytes,
                [self.fixed_vram_bytes(), 0, 0], share,
            ) {
                Tier::Ram
            } else {
                Tier::Vram
            };
            // Concurrency past the share waits for owned Requests to give
            // their KV back; only a request the pool cannot hold grows into
            // RAM (`growth_may_use_ram`).
            if first == Tier::Ram && !Self::growth_may_use_ram(largest, self.kv_layout.state.kv_tokens) {
                continue;
            }
            match Self::reserve_state_layout_in(
                layout,
                first,
            )? {
                Some(reserved) => return Ok(Growth::Reserved(reserved)),
                None => {
                    if let Some(extended) = self.reserve_extension(layout, first)? {
                        return Ok(Growth::Reserved(extended));
                    }
                    lacking = Growth::Lacking {
                        tokens: layout.state.kv_tokens,
                        bytes: layout.backing()?,
                    }
                }
            }
        }
        Ok(lacking)
    }
    /// A growth to `layout` that no tier holds whole beside the KV it
    /// replaces keeps that KV's extents and adds only the bytes past them,
    /// in their tier. The 27B's state is a fixed GDN prefix before its K/V
    /// planes, and a growth reserved all of it again: RQ1-large count-2 on
    /// 3516b06f9 refused 48,150 tokens, 8.95 GB, with 1.32 GB of VRAM and
    /// 1.97 GB of RAM free beside its held 8.28 GB, where 0.66 GB more held
    /// it (bench-rq1-large-count-2-modelos-sample20-1795865769321435887); the
    /// AgentX and RQ5 27B samples waited for 8.95 GB with 2.6 GB and 4.4 GB
    /// free. A growth applies drained and its wake zeroes the state, so the
    /// kept extents carry nothing over (`Resources::keep_kv`). A KV in VRAM
    /// past its Instance's share (`first` is RAM) or over two tiers, or a
    /// growth to a layout with a tail, does not extend. A KV that has a tail
    /// already spans its envelope's tokens, so it never grows.
    fn reserve_extension(&self, layout: KvLayout, first: Tier) -> Result<Option<ReservedState>> {
        if layout.tail().is_some() {
            return Ok(None);
        }
        let count = self.kv_count;
        if count == 0 || count >= KV_EXTENTS {
            return Ok(None);
        }
        let tier = self.kv_tiers[0];
        let extents = &self.kv_extents[..count];
        if self.kv_tiers[..count].iter().any(|&t| t != tier)
            || extents
                .iter()
                .any(|&bytes| bytes == 0 || bytes % ZERO_BYTES != 0)
            || (tier == Tier::Vram && first == Tier::Ram)
        {
            return Ok(None);
        }
        let held: u64 = extents.iter().sum();
        let bytes = layout.backing()?;
        if bytes <= held {
            return Ok(None);
        }
        match unsafe {
            objects::with_memory(|m| {
                KvBacking::reserve_extension(m, tier, bytes - held, ZERO_BYTES, count)
            })
        } {
            Ok(extra) => {
                crate::log::note(
                    b"ROLE_STATE_GROWTH extends instance=",
                    &[
                        (b"", self.instance),
                        (b" tokens=", u64::from(layout.state.kv_tokens)),
                        (b" held=", held),
                        (b" added=", extra.bytes()),
                        (b" tier=", tier as u64),
                    ],
                );
                Ok(Some(ReservedState {
                    layout,
                    backing: Some(extra),
                    kept: count,
                    in_place: true,
                }))
            }
            Err(memory::Error::NoSpace | memory::Error::Capacity | memory::Error::Invalid) => {
                Ok(None)
            }
            Err(_) => Err(Error::Engine),
        }
    }
    /// Whether a growth past the Instance's VRAM share, which starts in RAM,
    /// may be reserved: only when the largest single request waiting for it
    /// (`largest`) cannot run in the pool it holds (`capacity` tokens). Every
    /// decode Step reads the whole KV, and from RAM it reads it over PCIe:
    /// RQ1 count-6 on a45bbdd0d grew a 0.6B pool from 8,192 to 53,734 tokens
    /// for its backlog, past its 2.5 GB share into RAM, and its median time
    /// per output token rose to 368 ms against 15.7 ms for its fixed-share
    /// twin, whose pools stayed at 8,192 tokens. Concurrency past the share
    /// waits for owned Requests to give their KV back, as there.
    pub(crate) fn growth_may_use_ram(largest: u64, capacity: u32) -> bool {
        largest > u64::from(capacity)
    }
    /// The state sizes a growth tries, in order: twice the current pool (it
    /// amortizes repeated growth), then the demand itself when that is
    /// smaller. With the doubled size alone, an AgentX turn on the 27B asked
    /// for 262,144 tokens (17 GB) and waited for good while its own demand
    /// had backing (bench-agentx-27b-modelos-1795651445017431891). Both
    /// stop at `ceiling`, the largest layout (`state_ceiling`); with the
    /// pool already there, none.
    pub(crate) fn growth_targets(wanted: u64, current: u32, ceiling: u32) -> [Option<u32>; 2] {
        let exact = wanted.min(u64::from(ceiling)) as u32;
        if exact <= current {
            return [None, None];
        }
        let doubled = wanted
            .max(u64::from(current).saturating_mul(2))
            .min(u64::from(ceiling)) as u32;
        if doubled > exact {
            [Some(doubled), Some(exact)]
        } else {
            [Some(exact), None]
        }
    }
    /// The most KV tokens the model lays out for this Image, and never less
    /// than the pool it holds: no growth
    /// asks past it, and a request whose own prompt and output take more
    /// can never run (`Instance::admit` refuses it). A model whose state is
    /// fixed lays out only its pool.
    pub(crate) fn state_ceiling(&self) -> u32 {
        match self.model.state_layout_for_tokens(u32::MAX) {
            Ok(layout) => layout.kv_tokens.max(self.kv_layout.state.kv_tokens),
            Err(_) => self.kv_layout.state.kv_tokens,
        }
    }
    /// Charge the existing replacement-state capability from a layout the
    /// original model queried. A cold wake has no old pool to retain or copy.
    /// This reserves backing only; initialization and MMU fences stay with
    /// the same Resources construction below. The reservation starts at
    /// `first`: a native activation starts at RAM when its Instance's VRAM
    /// share cannot hold the KV beside what the activation already holds
    /// (the same share calculation as `growth_over_share` for a live growth).
    pub(crate) fn reserve_state_layout_in(
        layout: KvLayout,
        first: Tier,
    ) -> Result<Option<ReservedState>> {
        let bytes = layout.backing()?;
        let (tokens, granule) = (layout.state.kv_tokens, layout.state.page_tokens);
        // Allocation is the budget decision, before changing lifecycle state.
        match unsafe {
            objects::with_memory(|m| KvBacking::reserve_from(m, first, bytes, ZERO_BYTES, tokens, granule))
        } {
            Ok(backing) => Ok(Some(ReservedState {
                layout,
                backing: Some(backing),
                kept: 0,
                in_place: false,
            })),
            Err(memory::Error::NoSpace | memory::Error::Capacity) => Ok(None),
            Err(error) => {
                let _ = error;
                Err(Error::Engine)
            }
        }
    }
    /// The held growth reserved again in VRAM, by the rule a growth itself
    /// follows (`KvBacking::reserve`), when VRAM holds all of it; `None` keeps the
    /// held one (a KV is one tier, `KvBacking::reserve_from`). A growth is reserved while the KV it
    /// replaces still holds its VRAM, so with VRAM full it lands in RAM, and
    /// the park that applies it gives that VRAM back. agentx-27b-modelos on
    /// da73fecb9 kept the 27B's 262,144-token KV in 17 GB of RAM beside about
    /// 30 GB of free VRAM after that park, and every MTP round read it over
    /// PCIe (7,887 rounds in 5.8 hours).
    pub(crate) fn more_in_vram<const O: usize, const R: usize>(
        memory: &mut memory::ObjectMemory<O, R>,
        bytes: u64,
        tokens: u32,
        granule: u32,
        held: &KvBacking,
    ) -> Option<KvBacking> {
        if held.extents().iter().all(|extent| extent.location.tier == Tier::Vram) {
            return None;
        }
        KvBacking::reserve(memory, Tier::Vram, bytes, ZERO_BYTES, tokens, granule).ok()
    }
    /// Immutable resident backing besides KV, each original Object once.
    /// Use the same owner set for the share floor and growth admission: code,
    /// tensor targets, every shader-local extent and native metadata count;
    /// RAM buffers and the KV being replaced do not.
    pub(crate) fn fixed_vram_bytes(&self) -> u64 {
        unsafe {
            objects::with_memory(|memory| {
                held_vram(
                    memory,
                    self.upstream
                        .iter()
                        .chain(self.tensors)
                        .map(|mapping| mapping.object())
                        .chain(self.prepare_backings.iter().flat_map(|_|
                            (SLOTS..SLOTS + PREPARE_BACKINGS).filter_map(|index| (*self.slots.add(index)).id)))
                        .chain((0..SLOTS).filter(|&slot| !is_kv_slot(slot))
                            .filter_map(|index| (*self.slots.add(index)).id)),
                )
            })
        }
    }
    /// The KV this activation holds in VRAM, for the VRAM budget's held
    /// bytes (`policy::budget::Measured::vram_bytes`): its charged KV while
    /// reserved in VRAM and not parked, plus independently placed tail blocks
    /// in their current tiers, including promotions beside RAM-backed heads.
    pub fn kv_vram_bytes(&self) -> u64 {
        if self.parked_state() {
            return 0;
        }
        // A KV that spans tiers holds only its VRAM extents here; before
        // its extents are recorded the whole KV is the reservation's tier.
        let held = if self.kv_count == 0 {
            if self.kv_tier == Tier::Vram { self.kv_bytes } else { 0 }
        } else {
            (0..self.kv_count)
                .filter(|&k| self.kv_tiers[k] == Tier::Vram)
                .map(|k| self.kv_extents[k])
                .sum()
        };
        let placed = self.tail.as_deref().map_or(0, |tail| unsafe {
            objects::with_memory(|memory| tail.placed()
                .filter_map(|mapping| memory.get(mapping.object()).ok())
                .filter(|object| object.location.tier == Tier::Vram)
                .map(|object| object.bytes).sum())
        });
        held.saturating_add(placed)
    }
    /// The activation's proof, which the Instance's binding names: this
    /// owner's own initialization or restore Step, or the activation Step a
    /// joined native Resources took from the body once it fenced. Never a
    /// reconstructed or empty Ready flag.
    pub fn completed_step(&self) -> Result<u64> {
        if let Some(step) = self.step.as_ref() {
            return Ok(step.id());
        }
        self.activation.ok_or(Error::State)
    }
    /// Live static-GR geometry retained with this exact inherited Channel.
    pub fn compute_units(&self) -> Result<u32> {
        self.compute.map(|c| c.units()).ok_or(Error::State)
    }
    /// Only actual complete work permits handing the same channel forward.
    pub fn take_channel(&mut self) -> Result<Taken<'c>> {
        let device = self.device.take().ok_or(Error::State)?;
        match device.into_channel() {
            Ok(channel) => Ok(self.original_channel(channel)),
            Err(d) => {
                self.device = Some(d);
                Err(Error::State)
            }
        }
    }
    pub(crate) fn original_channel(&self, channel: crate::Channel<'c>) -> Taken<'c> {
        Taken {
            id: self.queue,
            rm_handle: self.rm_handle,
            compute: self.compute,
            channel,
        }
    }
    /// A growth that extends this KV (`reserve_extension`) keeps its
    /// extents: retirement unmaps them and retires their VA, and leaves
    /// them charged for the growth (`take_kept_kv`, `ReservedState::adopt`).
    /// # Safety
    /// This original frame's slots are live.
    pub(crate) unsafe fn keep_kv(&mut self) {
        for k in 0..self.kv_count {
            (*self.slots.add(kv_slot(k))).keep_backing();
        }
    }
    /// The KV extents retirement kept (`keep_kv`), in VA order.
    /// # Safety
    /// This original frame's slots are live.
    pub(crate) unsafe fn take_kept_kv(&mut self) -> [Option<memory::ObjectId>; KV_EXTENTS] {
        core::array::from_fn(|k| (*self.slots.add(kv_slot(k))).kept.take())
    }
    /// Retire original allocation/mapping owners after the model detached.
    /// # Safety
    /// All old compiler/CPU views and accepted work have drained; retain this
    /// original frame and every refused owner through uncertainty or reset.
    pub(crate) unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        // Detach invalidated borrowed prefixes; return their now-idle span pins before unmapping.
        if let Some(pool) = (&mut *self.pool).as_mut() {
            objects::with_memory(|memory| pool.reclaim(memory));
        }
        self.done = false;
        // A declared tail unmaps its placed extents and frees them, then
        // unmaps the heads, before the pool's extents and its VA retire.
        if let Some(tail) = self.tail.as_deref_mut() {
            if !space.release_tail(tail, |_, _| false).map_err(|_| Error::Engine)? { return Ok(false); }
        }
        // Every slot, with the KV's and local extents after their first.
        if !self.map.unmap(SlotBatch::new(self.slots, 0, SLOTS), space)? {
            return Ok(false);
        }
        self.mapped = false;
        if let Some(owner) = self.prepare_backings.as_mut() {
            if !owner.retire(space)? {
                return Ok(false);
            }
            self.prepare_backings = None;
        }
        self.step = None;
        self.activation = None;
        self.pool.write(None);
        for window in &mut self.windows {
            if let Some(r) = window.take() {
                if let Err((_e, r)) = space.release(r) {
                    *window = Some(r);
                    return Err(Error::Engine);
                }
            }
        }
        for slot in &mut self.expert_grant { MemoryRegion::retire_slot(slot).map_err(|_| Error::Engine)?; }
        self.tail = None;
        for owner in [
            &mut self.templates, &mut self.zero, &mut self.command,
            &mut self.input_arena, &mut self.native_arena, &mut self.backup,
            &mut self.metadata, &mut self.tail_buffer,
        ] {
            MemoryRegion::retire_slot(owner).map_err(|_| Error::Engine)?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod growth_target_tests {
    use super::Resources;

    #[test]
    fn only_a_request_the_pool_cannot_hold_grows_past_the_share_into_ram() {
        assert!(!Resources::growth_may_use_ram(1315, 8192));
        assert!(!Resources::growth_may_use_ram(8192, 8192));
        assert!(Resources::growth_may_use_ram(8193, 8192));
        assert!(!Resources::growth_may_use_ram(0, 8192), "nothing waits");
    }

    #[test]
    fn a_growth_tries_twice_the_pool_then_the_demand_itself() {
        assert_eq!(
            Resources::growth_targets(140_000, 131_072, u32::MAX),
            [Some(262_144), Some(140_000)]
        );
        // A demand past twice the pool is tried once, as itself.
        assert_eq!(
            Resources::growth_targets(300_000, 131_072, u32::MAX),
            [Some(300_000), None]
        );
        assert_eq!(
            Resources::growth_targets(3, 2, u32::MAX),
            [Some(4), Some(3)]
        );
        // Clamped to the u32 range the layouts take.
        assert_eq!(
            Resources::growth_targets(u64::MAX, 1, u32::MAX),
            [Some(u32::MAX), None]
        );
    }

    #[test]
    fn a_growth_stops_at_the_largest_layout_and_asks_nothing_past_it() {
        assert_eq!(
            Resources::growth_targets(1_004_316, 8_192, 262_144),
            [Some(262_144), None]
        );
        assert_eq!(
            Resources::growth_targets(1_004_316, 262_144, 262_144),
            [None, None]
        );
        assert_eq!(
            Resources::growth_targets(140_000, 131_072, 200_000),
            [Some(200_000), Some(140_000)]
        );
        assert_eq!(Resources::growth_targets(9, 16, 262_144), [None, None]);
    }
}

#[cfg(test)]
mod mapping_pressure_tests {
    use super::*;

    use crate::gpu::page_tables::{PageTables, Quiescent};
    use crate::gpu::simulated::Mmu;
    use crate::memory::{AddressReservations, Location, ObjectMemory, Range};

    #[test]
    fn a_reserved_growth_keeps_its_kv_and_va_after_map_capacity_then_fences_after_reclaim() {
        let mut memory = ObjectMemory::<16, 32>::new(973);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: ZERO_BYTES,
                    bytes: 4 << 30,
                },
            )
            .unwrap();
        // The four-model failure's actual reserved 16,384-token KV size.
        let kv =
            KvBacking::reserve(&mut memory, Tier::Ram, 0x90200000, ZERO_BYTES, 16384, 1).unwrap();
        let object = kv.extents()[0];
        let retained: alloc::vec::Vec<_> = (0..15)
            .map(|_| {
                memory
                    .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                    .unwrap()
            })
            .collect();
        let managed = Range {
            address: 1 << 30,
            bytes: 4 << 30,
        };
        let mut addresses = AddressReservations::<32>::new(managed).unwrap();
        let lease = addresses.reserve(object.bytes, ZERO_BYTES).unwrap();
        let root = Location {
            tier: Tier::Ram,
            address: 0x1000,
        };
        let mut tables = PageTables::<16>::new_in(root, managed, Tier::Ram);
        let mut mmu = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let before = memory.occupancy();
        let refused = tables
            .map(
                &mut memory,
                &mut mmu,
                object.id,
                lease.range.address,
                &quiet,
            )
            .map(|_| true)
            .map_err(Error::from);
        assert_eq!(refused, Err(Error::Capacity));
        let mut waiting = None;
        assert_eq!(mapping_progress(&mut waiting, refused), Ok(false));
        assert_eq!(waiting, Some(Tier::Ram));
        assert_eq!(memory.get(object.id), Ok(object));
        assert_eq!(memory.occupancy(), before, "unpublished tables rolled back");
        assert!(
            mmu.words.values().all(|&word| word == 0),
            "only zeroed directories, no PTE publication or completion"
        );
        assert_eq!(mmu.translate(root, lease.range.address), None);
        let reserved_va = addresses.stats();
        // The policy frees idle cached Objects, not the KV or its lease.
        for id in retained {
            memory.free(id).unwrap();
        }
        let pending = tables
            .map(
                &mut memory,
                &mut mmu,
                object.id,
                lease.range.address,
                &quiet,
            )
            .unwrap();
        assert_eq!(mapping_progress(&mut waiting, Ok(false)), Ok(false));
        assert_eq!(waiting, None, "a posted map waits for its own fence");
        let mapped = pending.finish(&mut tables, &mut mmu).ok().unwrap();
        assert_eq!(mapping_progress(&mut waiting, Ok(true)), Ok(true));
        assert_eq!(addresses.stats(), reserved_va);
        assert_eq!(
            (mapped.object(), mapped.virtual_address(), mapped.bytes()),
            (object.id, lease.range.address, 0x90200000)
        );
        assert_eq!(
            mmu.translate(root, lease.range.address + object.bytes - 4096),
            Some(Location {
                address: object.location.address + object.bytes - 4096,
                tier: Tier::Ram
            })
        );
        assert_eq!(memory.free(object.id), Err(memory::Error::Busy));
        tables
            .unmap(&mut memory, &mut mmu, mapped, &quiet)
            .ok()
            .unwrap()
            .finish(&mut tables, &mut mmu)
            .ok()
            .unwrap()
            .release(&mut memory);
        addresses.release(lease.ticket).unwrap();
        assert!(kv.retire(&mut memory).is_ok());
    }

    #[test]
    fn a_failed_map_never_becomes_a_capacity_wait() {
        let mut waiting = Some(Tier::Ram);
        let failed = Err(Error::Engine);
        assert_eq!(mapping_progress(&mut waiting, failed), failed);
        assert_eq!(waiting, None);
    }
}
