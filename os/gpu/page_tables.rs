// SPDX-License-Identifier: MIT
//! Owner-serialized VRAM objects and Blackwell VER3 page-table updates.
//! Memory owns the backing; hardware table pages are retained until reset.
//! Ordinary mappings and first-touch replay use the same walker.

use crate::memory::{Error, Kind, Lease, Location, ObjectId, ObjectMemory, Range, Tier};
pub mod bar;
pub mod demand;
pub mod mmu;

const PAGE: u64 = 4096;
const LARGE: u64 = 2 << 20;
const LEAF_ENTRIES: usize = PAGE as usize / core::mem::size_of::<u64>();
/// Physical alignment and loading span stay identical for either leaf size.
pub const BACKING_ALIGNMENT: u64 = LARGE;
pub const BACKING_SPAN: u64 = LARGE * (LEAF_ENTRIES / leaf_stride(LARGE)) as u64;

const ADDRESS: u64 = 0x000f_ffff_ffff_f000;

/// An MMU completion is distinct from a work completion. The caller must
/// quiesce work using the affected VA range before changing its translations.
pub trait Hardware {
    type Fence;
    fn read(&mut self, at: Location) -> Result<u64, Error>;
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error>;
    /// Contiguous PTEs, bounded by one leaf. Implementations may hold a
    /// device aperture for the whole range; flush publishes the update.
    fn read_entries(&mut self, at: Location, values: &mut [u64]) -> Result<(), Error> {
        for (i, value) in values.iter_mut().enumerate() {
            *value = self.read(Location {
                address: at.address + i as u64 * 8,
                ..at
            })?;
        }
        Ok(())
    }
    fn write_entries(&mut self, at: Location, values: &[u64]) -> Result<(), Error> {
        for (i, value) in values.iter().enumerate() {
            self.write(
                Location {
                    address: at.address + i as u64 * 8,
                    ..at
                },
                *value,
            )?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Error>;
    fn invalidate(&mut self, root: Location) -> Result<Self::Fence, Error>;
    /// Post the MMU replay of faulted work once its mapping is in place.
    /// A fake without its own replay answers it as an invalidate.
    fn replay(&mut self, root: Location) -> Result<Self::Fence, Error> {
        self.invalidate(root)
    }
    fn completed(&mut self, fence: &Self::Fence) -> Result<bool, Error>;
    fn zero_table(&mut self, at: Location) -> Result<(), Error> {
        self.write_entries(at, &[0; 512])
    }
}

/// Construct only after the owner has fenced every Op that can use the VA.
pub struct Quiescent(());
impl Quiescent {
    /// # Safety
    /// No device/worker may use the affected virtual range until the returned
    /// mapping update has completed. An idle CPU alone is not sufficient.
    pub unsafe fn after_work_fence() -> Self {
        Self(())
    }
}

fn aperture(tier: Tier) -> u64 {
    if tier == Tier::Vram {
        1
    } else {
        2
    }
}
// One walk covers the remainder of a hardware table page: 512 small leaves
// or 256 PD0 large leaves, each followed by its unused small-directory half.
fn leaf_count(va: u64, bytes: u64, granule: u64) -> usize {
    let capacity = LEAF_ENTRIES / leaf_stride(granule);
    core::cmp::min(
        (bytes / granule) as usize,
        capacity - ((va / granule) as usize & (capacity - 1)),
    )
}
const fn leaf_stride(granule: u64) -> usize {
    if granule == LARGE {
        2
    } else {
        1
    }
}
// A mapping's leaf runs as (offset, bytes, leaf). With 2 MiB leaves the
// object's 2 MiB-aligned body uses them and only a tail below 2 MiB takes
// 4 KiB leaves, so a large object never needs one small table per 2 MiB.
fn runs(bytes: u64, granule: u64) -> [(u64, u64, u64); 2] {
    let body = if granule == LARGE {
        bytes & !(LARGE - 1)
    } else {
        bytes
    };
    [(0, body, granule), (body, bytes - body, PAGE)]
}
fn at(tier: Tier, address: u64) -> Location {
    Location { tier, address }
}
fn pte(location: Location) -> u64 {
    // VID remains cached. CPU/GPU-shared RAM uses SYS_COH and VER3 PCF1:
    // REGULAR_RW_ATOMIC_UNCACHED_ACE, including after a live relocation.
    location.address
        | 1
        | if location.tier == Tier::Ram {
            (2 << 1) | (1 << 3)
        } else {
            0
        }
}
fn child(entry: u64, alignment: u64) -> Result<Location, Error> {
    let tier = match (entry >> 1) & 3 {
        1 => Tier::Vram,
        2 | 3 => Tier::Ram,
        _ => return Err(Error::Invalid),
    };
    Ok(at(tier, entry & (ADDRESS | (PAGE - alignment))))
}

/// Empty directory slots in inherited pages, recorded before ModelOS installs
/// any runtime mapping. A subtree we create has exactly one link here. Restore
/// that link while all its page-table slabs are still pinned, then invalidate
/// the corresponding root before the next image can reuse the slabs.
#[derive(Default)]
pub(crate) struct Vacancies(alloc::vec::Vec<(Location, u64)>);
impl Vacancies {
    pub(crate) fn detach(&self, hw: &mut impl Hardware) -> Result<(), Error> {
        for &(slot, original) in &self.0 {
            if hw.read(slot)? != original {
                hw.write(slot, original)?;
            }
        }
        hw.flush()
    }
}

/// A managed user-VA interval excludes firmware/server reserved addresses.
/// Placement and batch membership can change every round. Only the root and
/// hardware format are inherited from bring-up. Aligned whole objects use
/// 2MiB PDE0 PTEs; other objects keep4KiB leaves. Existing mappings and
/// directory topology are never silently split or replaced.
pub struct PageTables<const TABLES: usize> {
    root: Location,
    managed: Range,
    table_tier: Tier,
    tables: [Option<Lease>; TABLES],
    table_page: u64,
    table_left: u64,
}
impl<const TABLES: usize> PageTables<TABLES> {
    pub fn root(&self) -> Location {
        self.root
    }
    pub fn new(root: Location, managed: Range) -> Self {
        Self::new_in(root, managed, Tier::Vram)
    }
    /// Table storage is a device-owner decision, separate from model backing.
    /// Host tables remain pinned and GPU accessible through the same aperture
    /// encoding and invalidation protocol as device-local tables.
    pub fn new_in(root: Location, managed: Range, table_tier: Tier) -> Self {
        Self {
            root,
            managed,
            table_tier,
            tables: [const { None }; TABLES],
            table_page: 0,
            table_left: 0,
        }
    }
    /// Visit directory intervals already owned by the inherited Image.
    /// Stop at PDE0: even an empty leaf table belongs to that Image and may
    /// not be assigned to a different object owner. Read directory pages in
    /// batches; do not scan every4KiB/64KiB PTE or mutate inherited entries.
    pub fn inherited_ranges<H: Hardware>(
        &self,
        hw: &mut H,
        excluded: &[Range],
        visit: impl FnMut(Range) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.walk_directories(hw, excluded, visit, |_, _| Ok(()))
    }
    pub(crate) fn save_vacancies(
        &self, hw: &mut impl Hardware, excluded: &[Range],
    ) -> Result<Vacancies, Error> {
        let mut saved = Vacancies::default();
        self.walk_directories(hw, excluded, |_| Ok(()), |slot, word| {
            saved.0.try_reserve(1).map_err(|_| Error::Capacity)?;
            saved.0.push((slot, word));
            Ok(())
        })?;
        Ok(saved)
    }
    fn walk_directories<H: Hardware>(
        &self, hw: &mut H, excluded: &[Range],
        mut visit: impl FnMut(Range) -> Result<(), Error>,
        mut vacant: impl FnMut(Location, u64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        fn walk<H: Hardware>(
            hw: &mut H,
            table: Location,
            depth: usize,
            base: u64,
            managed: Range,
            excluded: &[Range],
            visit: &mut impl FnMut(Range) -> Result<(), Error>,
            vacant: &mut impl FnMut(Location, u64) -> Result<(), Error>,
        ) -> Result<(), Error> {
            let shift = [56, 47, 38, 29, 21][depth];
            let (count, stride) = if depth == 0 {
                (2, 1)
            } else if depth == 4 {
                (256, 2)
            } else {
                (512, 1)
            };
            let mut entries = [0u64; 512];
            hw.read_entries(table, &mut entries[..count * stride])?;
            for i in 0..count {
                let start = base + ((i as u64) << shift);
                let end = start + (1u64 << shift);
                if start >= managed.address + managed.bytes || end <= managed.address {
                    continue;
                }
                if excluded
                    .iter()
                    .any(|r| r.address <= start && end <= r.address + r.bytes)
                {
                    continue;
                }
                let entry = entries[i * stride];
                if entry & 1 != 0 || depth == 4 && (entry | entries[i * stride + 1]) & 6 != 0 {
                    let begin = start.max(managed.address);
                    let limit = end.min(managed.address + managed.bytes);
                    visit(Range {
                        address: begin,
                        bytes: limit - begin,
                    })?;
                } else if entry & 6 != 0 {
                    walk(
                        hw,
                        child(entry, PAGE)?,
                        depth + 1,
                        start,
                        managed,
                        excluded,
                        visit, vacant,
                    )?;
                } else {
                    // Both halves of an empty PD0 are ours. Retain PCF bits
                    // in invalid firmware descriptors rather than zeroing them.
                    for j in i * stride..(i + 1) * stride {
                        vacant(at(table.tier, table.address + j as u64 * 8), entries[j])?;
                    }
                }
            }
            Ok(())
        }
        walk(hw, self.root, 0, 0, self.managed, excluded, &mut visit, &mut vacant)
    }
    fn allocate_table<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
    ) -> Result<Location, Error> {
        if self.table_left == 0 {
            let slot = self.tables.iter().position(Option::is_none).ok_or(Error::Capacity)?;
            // Small leaves need one table per 2 MiB. Charge pages in one slab,
            // rather than consuming one Object record for every table page.
            let bytes = if memory.largest_free_aligned(self.table_tier, PAGE)? >= LARGE { LARGE } else { PAGE };
            let id = memory.allocate(Kind::Program, self.table_tier, bytes, PAGE)?;
            self.tables[slot] = Some(memory.pin(id)?);
            self.table_page = memory.get(id)?.location.address;
            self.table_left = bytes;
        }
        let location = at(self.table_tier, self.table_page);
        self.table_page += PAGE;
        self.table_left -= PAGE;
        hw.zero_table(location)?;
        hw.flush()?;
        Ok(location)
    }
    fn slot<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        va: u64,
        mut staged: Option<&mut [Option<(Location, u64)>]>,
        granule: u64,
    ) -> Result<Option<Location>, Error> {
        let mut table = self.root;
        for (depth, shift) in [56, 47, 38, 29, 21].iter().enumerate() {
            let index = (va >> shift)
                & if depth == 0 {
                    1
                } else if depth == 4 {
                    255
                } else {
                    511
                };
            let slot = at(
                table.tier,
                table.address + index * if depth == 4 { 16 } else { 8 },
            );
            let entry = staged
                .as_ref()
                .and_then(|links| links.iter().flatten().find(|(at, _)| *at == slot))
                .map_or_else(|| hw.read(slot), |(_, value)| Ok(*value))?;
            if depth == 4 && granule == LARGE {
                // VER3's128-bit PD0 slot is a2MiB PTE when bit0 is set.
                // Both inherited directory apertures must be invalid;
                // PCF bits can remain set in an invalid firmware entry.
                if (entry & 1 == 0 && entry & 6 != 0)
                    || hw.read(at(slot.tier, slot.address + 8))? & 6 != 0
                {
                    return Err(Error::Busy);
                }
                return Ok(Some(slot));
            }
            if entry & 1 != 0 {
                return Err(Error::Invalid);
            }
            let selected = if depth == 4 {
                if (entry >> 1) & 3 != 0 {
                    let big = child(entry, 256)?;
                    let large = hw.read(at(big.tier, big.address + ((va >> 16) & 31) * 8))?;
                    if large != 0 {
                        return Err(Error::Invalid);
                    }
                }
                at(slot.tier, slot.address + 8)
            } else {
                slot
            };
            let existing = if depth == 4 {
                staged
                    .as_ref()
                    .and_then(|links| links.iter().flatten().find(|(at, _)| *at == selected))
                    .map_or_else(|| hw.read(selected), |(_, value)| Ok(*value))?
            } else {
                entry
            };
            table = if (existing >> 1) & 3 == 0 {
                if staged.is_none() {
                    return Ok(None);
                }
                let table = self.allocate_table(memory, hw)?;
                *staged
                    .as_deref_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|link| link.is_none())
                    .ok_or(Error::Capacity)? = Some((
                    selected,
                    table.address | (aperture(table.tier) << 1) | 0x10,
                ));
                table
            } else {
                child(existing, PAGE)?
            };
        }
        Ok(Some(at(table.tier, table.address + ((va >> 12) & 511) * 8)))
    }
    /// First retained small-page directory in the proposed large-leaf body.
    /// Read-only topology; an empty small directory remains owned and cannot
    /// be replaced by a large PTE. Other failures retain their original error.
    pub(crate) fn large_slot_conflict<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        va: u64,
        bytes: u64,
    ) -> Result<Option<u64>, Error> {
        let mut offset = 0;
        let mut entries = [0; 512];
        while offset < bytes {
            let count = leaf_count(va + offset, bytes - offset, LARGE);
            match self.slot(memory, hw, va + offset, None, LARGE) {
                Err(Error::Busy) => return Ok(Some(va + offset)),
                Err(error) => return Err(error),
                Ok(Some(slot)) => {
                    hw.read_entries(slot, &mut entries[..count * 2])?;
                    for (index, entry) in entries[..count * 2].chunks_exact(2).enumerate() {
                        if (entry[0] & 1 == 0 && entry[0] & 6 != 0) || entry[1] & 6 != 0 {
                            return Ok(Some(va + offset + index as u64 * LARGE));
                        }
                    }
                }
                Ok(None) => {}
            }
            offset += count as u64 * LARGE;
        }
        Ok(None)
    }

    /// Direct page-table writes retain directory storage for the device owner.
    /// MMU backpressure returns a retained operation which retries on finish.
    /// Hardware failures retain leases for the existing reset owner.
    pub fn map<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        id: ObjectId,
        va: u64,
        _quiescent: &Quiescent,
    ) -> Result<PendingMap<H::Fence>, Error> {
        let bytes = memory.get(id)?.bytes;
        unsafe { self.map_part(memory, hw, id, 0, bytes, va) }
    }
    /// Map `bytes` of an Object, starting `offset` bytes into it, at `va`.
    /// A graph Image's banks share one class arena and each appears at its
    /// own alias VA, so one Object carries several part mappings. The part
    /// starts on a page inside the Object; the lease pins the whole Object.
    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This owner excludes other writers and holds prior users drained, or
    /// maps an absent first-touch extent whose faulted users await replay.
    pub unsafe fn map_part<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        id: ObjectId,
        offset: u64,
        bytes: u64,
        va: u64,
    ) -> Result<PendingMap<H::Fence>, Error> {
        let object = memory.get(id)?;
        let location = Location {
            tier: object.location.tier,
            address: object.location.address + offset,
        };
        let mut granule = PAGE;
        let body = bytes & !(LARGE - 1);
        if !cfg!(feature = "no-large-pages") && body != 0 && (va | location.address) & (LARGE - 1) == 0
            && self.large_slot_conflict(memory, hw, va, body)?.is_none()
        {
            granule = LARGE;
        }
        let lease = memory.pin(id)?;
        let result = self.map_backing(memory, hw, location, bytes, va, granule);
        match result {
            Ok(fence) => {
                // The ledger keeps the physical range these PTEs now name,
                // until the unmap fences (`Mapping::release`).
                let _ = memory.note_mapped(id);
                Ok(PendingMap {
                    mapping: Mapping {
                        offset,
                        va,
                        bytes,
                        granule,
                        lease,
                    },
                    update: PendingUpdate { root: self.root, fence },
                })
            }
            Err(e) => {
                if matches!(e, Error::Capacity | Error::NoSpace) {
                    memory.unpin(lease);
                }
                Err(e)
            }
        }
    }
    fn map_backing<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        location: Location,
        bytes: u64,
        va: u64,
        granule: u64,
    ) -> Result<Option<H::Fence>, Error> {
        // Prepare empty directories before writing valid leaves. Small-page
        // batches keep fixed staging and retain any published table storage.
        let before = core::array::from_fn::<_, TABLES, _>(|i| self.tables[i].is_some());
        let cursor = (self.table_page, self.table_left);
        let mut links = [None; TABLES];
        let mut linked = false;
        let publish = |hw: &mut H, links: &mut [Option<(Location, u64)>]| -> Result<(), Error> {
            for (at, value) in links.iter_mut().filter_map(Option::take) {
                hw.write(at, value)?;
            }
            hw.flush()
        };
        let prepare = (|| {
            for (start, length, leaf) in runs(bytes, granule) {
                let mut off = start;
                while off < start + length {
                    // Empty directories may be published before any valid leaf.
                    // No heap growth is allowed inside the Memory borrow.
                    if cfg!(feature = "no-large-pages") && links.get(TABLES.saturating_sub(5)).is_some_and(Option::is_some) {
                        linked = true;
                        publish(hw, &mut links)?;
                    }
                    self.slot(memory, hw, va + off, Some(&mut links), leaf)?;
                    off += leaf_count(va + off, start + length - off, leaf) as u64 * leaf;
                }
            }
            Ok(())
        })();
        if let Err(error) = prepare {
            if !linked && matches!(error, Error::Capacity | Error::NoSpace) {
                (self.table_page, self.table_left) = cursor;
                for i in (0..TABLES).rev() {
                    if !before[i] {
                        if let Some(lease) = self.tables[i].take() {
                            let id = lease.object();
                            memory.unpin(lease);
                            memory.free(id)?;
                        }
                    }
                }
            }
            return Err(error);
        }
        publish(hw, &mut links)?;
        let result = (|| {
            let mut entries = [0; 512];
            for (start, length, leaf) in runs(bytes, granule) {
                let mut off = start;
                while off < start + length {
                    let slot = self
                        .slot(memory, hw, va + off, None, leaf)?
                        .ok_or(Error::Invalid)?;
                    let count = leaf_count(va + off, start + length - off, leaf);
                    let stride = leaf_stride(leaf);
                    for i in 0..count {
                        entries[i * stride] =
                            pte(at(location.tier, location.address + off + i as u64 * leaf));
                    }
                    hw.write_entries(slot, &entries[..count * stride])?;
                    off += count as u64 * leaf;
                }
            }
            hw.flush()?;
            match hw.invalidate(self.root) {
                Ok(fence) => Ok(Some(fence)),
                Err(Error::Busy) => Ok(None),
                Err(e) => Err(e),
            }
        })();
        result
    }
    /// Map the Move-owned destination alias, replace drained source leaves
    /// retaining their granule and pin, then retire the alias. Keep the Move
    /// and both VA ranges until COPY and all three updates fence.
    pub(crate) fn update_move<const O: usize, const R: usize, H: Hardware>(
        &mut self, memory: &mut ObjectMemory<O, R>, hw: &mut H,
        plan: &crate::memory::Move, mapping: &Mapping, alias: Option<Range>, phase: u8,
    ) -> Result<PendingUpdate<H::Fence>, Error> {
        let fence = match phase {
            0 => self.map_backing(memory, hw, plan.destination(), plan.object().bytes, alias.unwrap().address, PAGE)?,
            1 => self.map_backing(memory, hw, plan.destination(), mapping.bytes, mapping.va, mapping.granule)?,
            _ => {
                let alias = alias.unwrap();
                self.clear_backing(memory, hw, alias.address, alias.bytes, PAGE)?
            }
        };
        Ok(PendingUpdate { root: self.root, fence })
    }
    fn clear_backing<const O: usize, const R: usize, H: Hardware>(
        &mut self, memory: &mut ObjectMemory<O, R>, hw: &mut H,
        va: u64, bytes: u64, granule: u64,
    ) -> Result<Option<H::Fence>, Error> {
        let zeros = [0; 512];
        for (start, length, leaf) in runs(bytes, granule) {
            let mut off = start;
            while off < start + length {
                let slot = self
                    .slot(memory, hw, va + off, None, leaf)?
                    .ok_or(Error::Invalid)?;
                let count = leaf_count(va + off, start + length - off, leaf);
                hw.write_entries(slot, &zeros[..count * leaf_stride(leaf)])?;
                off += count as u64 * leaf;
            }
        }
        hw.flush()?;
        match hw.invalidate(self.root) {
            Ok(fence) => Ok(Some(fence)),
            Err(Error::Busy) => Ok(None),
            Err(e) => Err(e),
        }
    }

    pub fn unmap<const O: usize, const R: usize, H: Hardware>(
        &mut self,
        memory: &mut ObjectMemory<O, R>,
        hw: &mut H,
        mapping: Mapping,
        _quiescent: &Quiescent,
    ) -> Result<PendingMap<H::Fence>, (Error, Mapping)> {
        let result = self.clear_backing(memory, hw, mapping.va, mapping.bytes, mapping.granule);
        match result {
            Ok(fence) => Ok(PendingMap { update: PendingUpdate { root: self.root, fence }, mapping }),
            Err(e) => Err((e, mapping)),
        }
    }
}

/// An MMU update whose backing is retained by the original Move owner.
#[must_use = "Keep the Move and both VA ranges until this update fences"]
pub(crate) struct PendingUpdate<F> {
    root: Location,
    fence: Option<F>,
}
impl<F> PendingUpdate<F> {
    pub(crate) fn poll<H: Hardware<Fence = F>>(&mut self, hw: &mut H) -> Result<bool, Error> {
        if self.fence.is_none() {
            match hw.invalidate(self.root) {
                Ok(fence) => self.fence = Some(fence),
                Err(Error::Busy) => return Ok(false),
                Err(error) => return Err(error),
            }
        }
        hw.completed(self.fence.as_ref().unwrap())
    }
}

#[must_use = "A mapping keeps its model object pinned until unmap completes"]
pub struct Mapping {
    /// Where `va` falls inside the Object: 0 for a whole-Object mapping.
    offset: u64,
    va: u64,
    bytes: u64,
    granule: u64,
    lease: Lease,
}
impl Mapping {
    /// Retain an Object mapped by the Linux vendor driver.
    /// # Safety
    /// The driver has mapped this whole Object at `va` and completed its mapping
    /// operation. The owner retains that allocation, context and this Mapping
    /// through every reader, then unmaps with that driver before `release`.
    #[cfg(target_os = "linux")]
    pub unsafe fn after_vendor_mapping<const O: usize, const R: usize>(
        memory: &mut ObjectMemory<O, R>, id: ObjectId, va: u64,
    ) -> Result<Self, Error> {
        let object = memory.get(id)?;
        let lease = memory.pin(id)?;
        memory.note_mapped(id)?;
        Ok(Self { offset: 0, va, bytes: object.bytes, granule: PAGE, lease })
    }
    /// The retained Object this MMU-fenced mapping pins.
    /// Borrowing it creates no second assignment or initialization fence.
    pub(crate) fn owner(&self) -> &Lease {
        &self.lease
    }
    pub fn object(&self) -> ObjectId {
        self.lease.object()
    }
    /// Where this mapping's first byte lies inside its Object.
    pub fn object_offset(&self) -> u64 {
        self.offset
    }
    pub fn virtual_address(&self) -> u64 {
        self.va
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Once the unmap's fence completed, no PTE names the range any more: it
    /// leaves the ledger, and only now may the Object be freed or its range
    /// reused.
    pub fn release<const O: usize, const R: usize>(self, memory: &mut ObjectMemory<O, R>) {
        memory.note_unmapped(self.object(), self.offset, self.va);
        // This lease is the one acquired by map(); no caller can fabricate it.
        memory.unpin(self.lease);
    }
}
#[must_use = "Poll the MMU fence before allowing any device to use this VA"]
pub struct PendingMap<F> {
    mapping: Mapping,
    update: PendingUpdate<F>,
}
impl<F> PendingMap<F> {
    /// Whether this map's own invalidate was refused Busy (the MMU takes
    /// one at a time): a later one, posted after its PTE writes, fences it.
    pub fn unfenced(&self) -> bool {
        self.update.fence.is_none()
    }
    /// Wait on `fence`, an invalidate of all VA posted after this map's PTE
    /// writes, when the map has no fence of its own.
    pub fn adopt(&mut self, fence: F) {
        self.update.fence.get_or_insert(fence);
    }
    pub fn finish<const T: usize, H: Hardware<Fence = F>>(
        mut self,
        _tables: &mut PageTables<T>,
        hw: &mut H,
    ) -> Result<Mapping, (Error, Self)> {
        let result = self.update.poll(hw);
        match result {
            Ok(true) => Ok(self.mapping),
            Ok(false) => Err((Error::Busy, self)),
            Err(error) => Err((error, self)),
        }
    }
}

#[cfg(test)]
extern crate std;
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    struct Device {
        words: BTreeMap<(u32, u64), u64>,
        ready: bool,
        fail: Option<usize>,
        writes: usize,
        busy: bool,
    }
    impl Device {
        fn new() -> Self {
            Self {
                words: BTreeMap::new(),
                ready: false,
                fail: None,
                writes: 0,
                busy: false,
            }
        }
    }
    impl Hardware for Device {
        type Fence = u64;
        fn read(&mut self, p: Location) -> Result<u64, Error> {
            Ok(*self.words.get(&(p.tier as u32, p.address)).unwrap_or(&0))
        }
        fn write(&mut self, p: Location, value: u64) -> Result<(), Error> {
            self.writes += 1;
            if self.fail == Some(self.writes) {
                return Err(Error::Uncertain);
            }
            self.words.insert((p.tier as u32, p.address), value);
            Ok(())
        }
        fn flush(&mut self) -> Result<(), Error> {
            Ok(())
        }
        fn invalidate(&mut self, _: Location) -> Result<u64, Error> {
            if self.busy {
                Err(Error::Busy)
            } else {
                Ok(7)
            }
        }
        fn replay(&mut self, _: Location) -> Result<u64, Error> {
            Ok(9)
        }
        fn completed(&mut self, _: &u64) -> Result<bool, Error> {
            Ok(self.ready)
        }
    }
    fn setup() -> (ObjectMemory<32, 64>, PageTables<16>, Device, Quiescent) {
        let mut m = ObjectMemory::new(77);
        m.add_range(Tier::Vram, Range { address: 0x100000, bytes: 0x100000 }).unwrap();
        let managed = Range { address: 0x4000000, bytes: 0x800000 };
        let pt = PageTables::new(at(Tier::Vram, 0x80000), managed);
        (m, pt, Device::new(), unsafe { Quiescent::after_work_fence() })
    }
    fn large_word(hw: &Device, root: u64, va: u64) -> (u64, u64) {
        let mut table = root;
        for (depth, shift) in [56, 47, 38, 29].into_iter().enumerate() {
            let index = (va >> shift) & if depth == 0 { 1 } else { 511 };
            let word = hw.words[&(Tier::Vram as u32, table + index * 8)];
            assert_eq!(word & 7, 2); // VID directory, not a large PTE
            table = word & ADDRESS;
        }
        let at = table + ((va >> 21) & 255) * 16;
        (hw.words[&(Tier::Vram as u32, at)], hw.words[&(Tier::Vram as u32, at + 8)])
    }
    fn small_word(hw: &Device, root: u64, va: u64) -> u64 {
        let directory = large_word(hw, root, va).1;
        let leaf = (directory & ADDRESS) + ((va >> 12) & 511) * 8;
        *hw.words.get(&(Tier::Vram as u32, leaf)).unwrap_or(&0)
    }
    #[test]
    fn replacement_restores_empty_links_without_erasing_inherited_translations() {
        let (mut m, mut pt, mut hw, quiet) = setup();
        hw.ready = true;
        let va = pt.managed.address;
        let first = m.allocate(Kind::Program, Tier::Vram, PAGE, PAGE).unwrap();
        let _inherited = pt.map(&mut m, &mut hw, first, va, &quiet).unwrap()
            .finish(&mut pt, &mut hw).ok().unwrap();
        let original = small_word(&hw, pt.root.address, va);
        let mut successor = PageTables::<16>::new(pt.root, pt.managed);
        let saved = successor.save_vacancies(&mut hw, &[]).unwrap();
        let second = m.allocate(Kind::Program, Tier::Vram, PAGE, PAGE).unwrap();
        let _added = successor.map(&mut m, &mut hw, second, va + LARGE, &quiet).unwrap()
            .finish(&mut successor, &mut hw).ok().unwrap();
        assert_ne!(small_word(&hw, pt.root.address, va + LARGE), 0);
        saved.detach(&mut hw).unwrap();
        assert_eq!(large_word(&hw, pt.root.address, va + LARGE), (0, 0));
        assert_eq!(small_word(&hw, pt.root.address, va), original);
    }
    // Both page sizes cover the same Image-sized body and unaligned tail.
    #[test]
    fn unaligned_tail_keeps_large_leaves_for_the_body() {
        let mut m = ObjectMemory::<32, 64>::new(93);
        for (tier, address) in [(Tier::Vram, 0x200000), (Tier::Ram, 0x100000000)] {
            m.add_range(tier, Range { address, bytes: 64 << 20 }).unwrap();
        }
        let va = 0x4000000000;
        let mut pt = PageTables::<16>::new(at(Tier::Vram, 0x80000), Range { address: va, bytes: 256 << 20 });
        let mut hw = Device::new();
        hw.ready = true;
        let q = unsafe { Quiescent::after_work_fence() };
        let body = if cfg!(feature = "no-large-pages") { 40 << 20 } else { 6 << 20 };
        let bytes = body + 3 * PAGE;
        let id = m.allocate(Kind::Tensor, Tier::Vram, bytes, LARGE).unwrap();
        let original = m.get(id).unwrap().location.address;
        let mapping = pt.map(&mut m, &mut hw, id, va, &q).ok().unwrap()
            .finish(&mut pt, &mut hw).ok().unwrap();
        let page = if cfg!(feature = "no-large-pages") { PAGE } else { LARGE };
        assert_eq!(mapping.granule, page);
        assert_eq!(pt.tables.iter().flatten().count(), 1);
        for offset in (0..body).step_by(page as usize) {
            let word = if page == PAGE { small_word(&hw, 0x80000, va + offset) }
                else { large_word(&hw, 0x80000, va + offset).0 };
            assert_eq!(word, (original + offset) | 1);
        }
        for page in 0..3 {
            let offset = body + page * PAGE;
            assert_eq!(small_word(&hw, 0x80000, va + offset), (original + offset) | 1);
        }
        // The Mapping pin survives relocation of its large body and small tail.
        let user = m.pin(id).unwrap();
        assert_eq!(unsafe { m.begin_mapped_move(mapping.owner(), Tier::Ram) }.err(), Some(Error::Busy));
        m.unpin(user);
        for (reset, tier, version) in [(true, Tier::Ram, 1), (false, Tier::Ram, 2), (false, Tier::Vram, 3)] {
            let plan = unsafe { m.begin_mapped_move(mapping.owner(), tier) }.unwrap();
            let alias = va + (128 << 20);
            let mut update = pt.update_move(&mut m, &mut hw, &plan, &mapping, Some(Range { address: alias, bytes }), 0).unwrap();
            hw.ready = false;
            assert!(!update.poll(&mut hw).unwrap());
            assert_eq!(m.get(id).unwrap().location, plan.object().location);
            assert_eq!(m.pin(id).err(), Some(Error::Busy));
            hw.ready = true;
            assert!(update.poll(&mut hw).unwrap());
            if reset { hw.fail = Some(hw.writes + 2); }
            let remap = pt.update_move(&mut m, &mut hw, &plan, &mapping, None, 1);
            let mut update = if reset {
                assert!(matches!(remap, Err(Error::Uncertain)));
                hw.fail = None;
                let original = crate::memory::Move::reserved(plan.object(), plan.object().location);
                pt.update_move(&mut m, &mut hw, &original, &mapping, None, 1).unwrap()
            } else { remap.unwrap() };
            hw.ready = false;
            assert!(!update.poll(&mut hw).unwrap());
            assert_eq!(m.stats(Tier::Ram).allocated_bytes, bytes);
            hw.ready = true;
            assert!(update.poll(&mut hw).unwrap());
            let mut update = pt.update_move(&mut m, &mut hw, &plan, &mapping, Some(Range { address: alias, bytes }), 2).unwrap();
            hw.ready = false;
            assert!(!update.poll(&mut hw).unwrap());
            hw.ready = true;
            assert!(update.poll(&mut hw).unwrap());
            if reset { m.abort_move(plan).unwrap(); } else { m.commit_move(plan).unwrap(); }
            let moved = m.get(id).unwrap();
            assert_eq!((moved.location.tier, moved.version), (if reset { Tier::Vram } else { tier }, version));
            assert_eq!(m.stats(Tier::Ram).allocated_bytes, if moved.location.tier == Tier::Ram { bytes } else { 0 });
            assert_eq!(if page == PAGE { small_word(&hw, 0x80000, va) } else { large_word(&hw, 0x80000, va).0 }, pte(moved.location));
            assert_eq!(small_word(&hw, 0x80000, va + body), pte(at(moved.location.tier, moved.location.address + body)));
            assert_eq!(small_word(&hw, 0x80000, alias), 0);
            assert_eq!(m.free(id), Err(Error::Busy));
        }
        pt.unmap(&mut m, &mut hw, mapping, &q).ok().unwrap()
            .finish(&mut pt, &mut hw).ok().unwrap().release(&mut m);
        assert_eq!(if page == PAGE { small_word(&hw, 0x80000, va) } else { large_word(&hw, 0x80000, va).0 }, 0);
        assert_eq!(small_word(&hw, 0x80000, va + body), 0);
        m.free(id).unwrap();
    }
    #[test]
    fn map_unmap_waits_for_device_fence_and_reuses_object_range() {
        let (mut m, mut pt, mut hw, q) = setup();
        let id = m.allocate(Kind::KvBlock, Tier::Vram, 8192, PAGE).unwrap();
        let old = m.get(id).unwrap().location;
        let pending = pt.map(&mut m, &mut hw, id, 0x4000000, &q).ok().unwrap();
        assert_eq!(m.free(id), Err(Error::Busy));
        let (error, pending) = pending.finish(&mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        hw.ready = true;
        let mapping = pending.finish(&mut pt, &mut hw).ok().unwrap();
        assert_eq!(mapping.object(), id);
        assert_eq!(mapping.virtual_address(), 0x4000000);
        assert_eq!(mapping.bytes(), 8192);
        assert_eq!(small_word(&hw, 0x80000, 0x4000000), pte(old));
        hw.ready = false;
        let pending = pt.unmap(&mut m, &mut hw, mapping, &q).ok().unwrap();
        let (error, pending) = pending.finish(&mut pt, &mut hw).err().unwrap();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.free(id), Err(Error::Busy));
        hw.ready = true;
        pending.finish(&mut pt, &mut hw).ok().unwrap()
            .release(&mut m);
        m.free(id).unwrap();
        let next = m.allocate(Kind::Expert, Tier::Vram, 8192, PAGE).unwrap();
        assert_eq!(m.get(next).unwrap().location, old);
        assert_eq!(next, id, "a freed slot is reused by the next object");
        // Driver-private page tables remain pinned, never free for a tensor.
        for object in m.objects().filter(|o| o.kind == Kind::Program) {
            assert_ne!(object.id, next);
        }
    }
    /// `demand.rs`: a KV tail declared from the model's state layouts and
    /// placed on first touch through the same object memory and MMU owner.
    mod first_touch {
        use super::setup;
        use crate::gpu::fault::{Binding, Fault};
        use crate::gpu::page_tables::demand::{
            KvTail, Served, Tail, Touch,
        };
        use crate::gpu::page_tables::{at, PageTables, PAGE};
        use crate::memory::state::kv::{KvBacking, KvPool};
        use crate::memory::{Error, Kind, ObjectMemory, Range, Tier};
        use crate::model::StateLayout;
        const VA: u64 = 0x4000000;
        const BINDING: Binding = Binding {
            version: 1,
            channel: 9,
            instance: 0x400000,
            bytes: 4096,
            aperture: 0,
            roots: 1,
            owned: 1,
            reserved: 0,
        };
        // Two planes (one layer's K and V) of 256-byte rows with slot zero.
        fn layout(tokens: u32, stride: u64) -> StateLayout {
            StateLayout {
                kv_tokens: tokens,
                kv_stride: stride,
                kv_prefix: 0,
                kv_bytes: stride * 2,
                input_bytes: 0,
                metadata_bytes: 0,
                metadata_source_bytes: 0,
                page_tokens: 1,
            }
        }
        // 255 tokens at the envelope (64 KiB planes), 32 at startup (0x2100,
        // a 12 KiB head), placed 16 KiB at a time: 52 KiB of tail a plane.
        fn tail() -> KvTail {
            KvTail::from_layouts(VA, &layout(32, 0x2100), &layout(255, 0x10000), 0x4000)
                .unwrap()
        }
        fn fault(address: u64) -> Fault {
            Fault {
                address,
                instance: 0x400000,
                instance_aperture: 0,
                info: 0xc0000082,
                ..Fault::default()
            }
        }
        fn context() -> &'static Binding {
            &BINDING
        }
        /// The KV pool the tail belongs to: its two backed 12 KiB heads.
        fn pool(m: &mut ObjectMemory<32, 64>) -> KvPool<4> {
            let pool_backing = KvBacking::reserve(m, Tier::Vram, 0x6000, PAGE, 64, 1).unwrap();
            KvPool::from_backing(pool_backing).unwrap()
        }
        /// KV blocks besides the pool's own extent.
        fn blocks(m: &ObjectMemory<32, 64>) -> usize {
            m.objects().filter(|o| o.kind == Kind::KvBlock).count() - 1
        }
        fn declared(range: KvTail) -> Tail<1> {
            let slots = |n| (0..n).map(|_| None).collect::<std::vec::Vec<_>>().leak();
            let mapped = slots(range.extents() as usize);
            let run = (0..mapped.len()).map(|_| None).collect::<std::vec::Vec<_>>().leak();
            Tail::new(range, mapped, &mut [], run).unwrap()
        }
        #[test]
        fn the_kv_tail_is_every_plane_beyond_the_startup_tokens() {
            let t = tail();
            assert_eq!(
                (t.virtual_address(), t.bytes(), t.extents()),
                (VA, 0x20000, 8)
            );
            // Interior extents align to their size; the first is clipped at its head.
            assert_eq!(
                t.touch(VA + 0x18123),
                Some(Touch {
                    va: VA + 0x18000,
                    bytes: 0x4000,
                    index: 6
                })
            );
            assert_eq!(
                t.touch(VA + 0xffff),
                Some(Touch {
                    va: VA + 0xc000,
                    bytes: 0x4000,
                    index: 3
                })
            );
            // The backed heads and everything beyond the pool are no extent.
            for address in [
                VA - 1,
                VA,
                VA + 0x2fff,
                VA + 0x10000,
                VA + 0x12fff,
                VA + 0x20000,
            ] {
                assert_eq!(t.touch(address), None);
            }
            let full = layout(255, 0x10000);
            assert_eq!(KvTail::from_layouts(VA, &full, &full, 0x4000), None);
            let startup = layout(32, 0x2100);
            let fixed = StateLayout { kv_stride: 1, ..full };
            assert_eq!(KvTail::from_layouts(VA, &startup, &fixed, 0x4000), None);
            let prefixed = |l: StateLayout| StateLayout {
                kv_prefix: 0x8100, kv_bytes: l.kv_bytes + 0x8e00, ..l
            };
            let t = KvTail::from_layouts(VA, &prefixed(startup), &prefixed(full), 0x4000).unwrap();
            assert_eq!(t.head(0), (VA, VA + 0xb000));
            assert_eq!(t.head(1), (VA + 0x18000, VA + 0x1b000));
            assert_eq!(t.head_bytes(), 0xe000);
            assert_eq!(t.touch(VA + 0x8000), None);
            assert_eq!(t.touch(VA + 0x28000).unwrap().bytes, 0x1000);
            assert!(matches!(Tail::<0>::new(t, &mut [], &mut [], &mut []), Err(Error::Capacity)));
        }
        #[test]
        fn planes_that_are_not_whole_pages_share_a_boundary_page_with_the_next_head() {
            // A model's plane holds its slots' rows, not whole pages: 0x10100
            // bytes a plane here, so plane 1 starts 0x100 into a page.
            let t = KvTail::from_layouts(VA, &layout(32, 0x2100), &layout(255, 0x10100), 0x4000)
                .unwrap();
            assert_eq!((t.bytes(), t.extents()), (0x20200, 10));
            // Plane 1's head starts at the page its first row is in.
            assert_eq!(t.head(0), (VA, VA + 0x3000));
            assert_eq!(t.head(1), (VA + 0x10000, VA + 0x13000));
            assert_eq!(t.head_bytes(), 0x6000);
            // Plane 0's last rows share that page: backed, no extent.
            assert_eq!(t.touch(VA + 0x100ff), None);
            assert_eq!(
                t.touch(VA + 0xfff0),
                Some(Touch {
                    va: VA + 0xc000,
                    bytes: 0x4000,
                    index: 3
                })
            );
            // The last plane's tail runs to the page past the pool.
            assert_eq!(
                t.touch(VA + 0x20100),
                Some(Touch {
                    va: VA + 0x20000,
                    bytes: 0x1000,
                    index: 9
                })
            );
            assert_eq!(t.touch(VA + 0x21000), None);
            assert_eq!(t.at(VA + 0x200000).head(1).0, VA + 0x210000);
        }
        #[test]
        fn a_fault_in_the_tail_maps_one_kv_block_and_one_replay_serves_it() {
            let (mut m, mut pt, mut hw, _) = setup();
            hw.ready = true;
            let pool = pool(&mut m);
            let mut declared = declared(tail());
            let placed = unsafe {
                declared.fault(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x18000),
                )
            };
            let Ok(Served::Mapped) = placed else {
                panic!("not mapped");
            };
            assert_eq!(blocks(&m), 1);
            assert!(declared.is_placed(VA + 0x1a000) && !declared.is_placed(VA + 0x1c000));
            assert_eq!((0..4).map(|_| declared.poll(&mut pt, &mut hw).unwrap()).sum::<usize>(), 1);
            let mapping = declared.mapping(VA + 0x18000).unwrap();
            assert_eq!(
                (
                    mapping.virtual_address(),
                    mapping.bytes(),
                    mapping.granule
                ),
                (VA + 0x18000, 0x4000, PAGE)
            );
            let block = m.get(mapping.object()).unwrap();
            assert_eq!(
                (block.kind, block.location.tier),
                (Kind::KvBlock, Tier::Vram)
            );
            assert!(pool.extents().iter().all(|extent| extent.id != block.id));
            // First-touch backing stays retained while its mapping is live.
            assert_eq!(m.free(block.id), Err(Error::Busy));
            // Each of its four pages is a VRAM leaf to the new block.
            for page in 0..4 {
                let leaf = (block.location.address + page * PAGE) | 1;
                assert!(hw.words.values().any(|word| *word == leaf));
            }
        }
        #[test]
        fn a_fault_outside_the_tail_is_reported_and_places_nothing() {
            let (mut m, mut pt, mut hw, _) = setup();
            let pool = pool(&mut m);
            let mut declared = declared(tail());
            for address in [VA - PAGE, VA + 0x1000, VA + 0x11000, VA + 0x20000] {
                let placed = unsafe {
                    declared.fault(&pool, &mut pt, &mut m, &mut hw, context(), fault(address))
                };
                assert!(matches!(placed, Ok(Served::Outside)));
            }
            // A protection fault inside the tail is no first touch either.
            let mut protection = fault(VA + 0x4000);
            protection.info = 0xc0000081;
            let placed =
                unsafe { declared.fault(&pool, &mut pt, &mut m, &mut hw, context(), protection) };
            assert!(matches!(placed, Err(Error::Invalid)));
            assert_eq!((blocks(&m), hw.writes), (0, 0));
            assert!(!declared.is_placed(VA + 0x4000));
        }
        #[test]
        fn a_repeated_fault_in_a_placed_extent_allocates_and_maps_nothing_again() {
            let (mut m, mut pt, mut hw, _) = setup();
            hw.ready = true;
            let pool = pool(&mut m);
            let mut declared = declared(tail());
            let placed = unsafe {
                declared.fault(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x3000),
                )
            };
            let Ok(Served::Mapped) = placed else {
                panic!("not mapped");
            };
            let (writes, records) = (hw.writes, m.objects().count());
            for address in [VA + 0x3000, VA + 0x3fff] {
                let placed = unsafe {
                    declared.fault(&pool, &mut pt, &mut m, &mut hw, context(), fault(address))
                };
                assert!(matches!(placed, Ok(Served::Repeated)));
            }
            assert_eq!((hw.writes, m.objects().count()), (writes, records));
            // The neighbouring extent is a second block; one replay serves both.
            let placed = unsafe {
                declared.fault(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x7000),
                )
            };
            let Ok(Served::Mapped) = placed else {
                panic!("not mapped");
            };
            assert_eq!(blocks(&m), 2);
            assert_eq!((0..4).map(|_| declared.poll(&mut pt, &mut hw).unwrap()).sum::<usize>(), 2);
            let (first, second) = (declared.mapping(VA + 0x3000).unwrap(), declared.mapping(VA + 0x7000).unwrap());
            assert_eq!(
                (first.virtual_address(), second.virtual_address()),
                (VA + 0x3000, VA + 0x4000)
            );
            let placed = unsafe {
                declared.fault(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x3000),
                )
            };
            assert!(matches!(placed, Ok(Served::Repeated)));
            assert_eq!(blocks(&m), 2);
        }
        #[test]
        fn a_first_touch_extent_comes_from_the_pools_tier_else_ram() {
            let (mut m, _, mut hw, _) = setup();
            hw.ready = true;
            m.add_range(
                Tier::Ram,
                Range {
                    address: 0x10000000,
                    bytes: 0x100000,
                },
            )
            .unwrap();
            // Tables in RAM, so VRAM's last page is all it has left.
            let mut pt = PageTables::<16>::new_in(
                at(Tier::Vram, 0x80000),
                Range {
                    address: 0x4000000,
                    bytes: 0x800000,
                },
                Tier::Ram,
            );
            let pool = pool(&mut m);
            let rest = m.stats(Tier::Vram).free_bytes - PAGE;
            m.allocate(Kind::Tensor, Tier::Vram, rest, PAGE).unwrap();
            let mut declared = declared(tail());
            let placed = unsafe {
                declared.fault(
                    &pool,
                    &mut pt,
                    &mut m,
                    &mut hw,
                    context(),
                    fault(VA + 0x18000),
                )
            };
            let Ok(Served::Mapped) = placed else {
                panic!("not mapped");
            };
            while declared.poll(&mut pt, &mut hw).unwrap() == 0 {}
            let mapping = declared.mapping(VA + 0x18000).unwrap();
            let block = m.get(mapping.object()).unwrap();
            // VRAM had no 16 KiB extent, and one touch takes no pieces: the
            // block is in RAM, its leaves SYS_COH.
            assert_eq!(
                (block.kind, block.location.tier, block.bytes),
                (Kind::KvBlock, Tier::Ram, 0x4000)
            );
            assert_eq!(m.stats(Tier::Vram).free_bytes, PAGE);
            for page in 0..4 {
                let leaf = (block.location.address + page * PAGE) | 1 | (2 << 1) | (1 << 3);
                assert!(hw.words.values().any(|word| *word == leaf));
            }
            assert_eq!(m.free(block.id), Err(Error::Busy));
        }
    }
}
