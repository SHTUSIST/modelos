// SPDX-License-Identifier: MIT
//! Model-object placement and retained RAM byte allocations, serialized by the owner.
//!
//! Feed usable E820 RAM ranges after subtracting kernel/firmware/device ranges.
//! The identical range code manages VRAM (and optional disk byte extents).
//! RAM addresses are physical; VRAM addresses are device-local byte offsets;
//! optional disk ranges are byte extents. GPU virtual mappings are owned by hw.
//! Alignment belongs to each object/engine; neither size nor alignment is tied
//! to a page. Metadata capacity is a deployment bound, not a fixed placement.

use core::mem::MaybeUninit;

pub use crate::resources::{
    Error, Kind, Location, Move, Object, ObjectId, Range, Result, Tier, TIERS,
};

pub mod access;
mod region;
pub use region::{CoherentRam, MemoryRegion};
/// Coalescing byte allocations over retained original RAM Objects.
pub mod heap;
pub mod tier;

/// Sorted allocations within caller-declared ranges, not a buddy or page map.
/// Backing bytes and logical address domains share this same range mechanism.
/// Gaps between live spans are free; release needs no new metadata and gaps
/// coalesce automatically. First-fit is bounded by R regions and live ranges.
pub struct RangeAllocator<const R: usize> {
    regions: [Range; R],
    region_count: usize,
    live: [Range; R],
    live_count: usize,
}
impl<const R: usize> RangeAllocator<R> {
    pub const fn new() -> Self {
        Self {
            regions: [Range::EMPTY; R],
            region_count: 0,
            live: [Range::EMPTY; R],
            live_count: 0,
        }
    }
    pub fn add_range(&mut self, range: Range) -> Result<()> {
        range.end()?;
        if self.regions[..self.region_count]
            .iter()
            .any(|r| r.overlaps(range))
        {
            return Err(Error::Invalid);
        }
        let at = self.regions[..self.region_count].partition_point(|r| r.address < range.address);
        let left = usize::from(at > 0
            && self.regions[at - 1].address + self.regions[at - 1].bytes == range.address);
        let right = usize::from(at < self.region_count
            && range.address + range.bytes == self.regions[at].address);
        if self.region_count + 1 - left - right > R {
            return Err(Error::Capacity);
        }
        let merged = Range {
            address: if left != 0 { self.regions[at - 1].address } else { range.address },
            bytes: range.bytes + if left != 0 { self.regions[at - 1].bytes } else { 0 }
                + if right != 0 { self.regions[at].bytes } else { 0 },
        };
        self.regions.copy_within(at + right..self.region_count, at + 1 - left);
        self.regions[at - left] = merged;
        self.region_count = self.region_count + 1 - left - right;
        Ok(())
    }
    fn take(&mut self, bytes: u64, alignment: u64, within: Option<Range>) -> Result<Range> {
        let bounds = within
            .map(|r| r.end().map(|end| (r.address, end)))
            .transpose()?;
        if bytes == 0 || !alignment.is_power_of_two() {
            return Err(Error::Invalid);
        }
        if self.live_count == R {
            return Err(Error::Capacity);
        }
        for i in 0..self.region_count {
            let region = self.regions[i];
            let end = region.end()?.min(bounds.map_or(u64::MAX, |(_, end)| end));
            let mut cursor = region.address.max(bounds.map_or(0, |(start, _)| start));
            if cursor >= end {
                continue;
            }
            for (at, occupied) in self.live[..self.live_count].iter().copied()
                .chain(core::iter::once(Range { address: end, bytes: 0 })).enumerate()
            {
                if occupied.address + occupied.bytes <= cursor {
                    continue;
                }
                if let Some(start) = cursor.checked_next_multiple_of(alignment) {
                    if start.checked_add(bytes).is_some_and(|n| n <= occupied.address.min(end)) {
                        let range = Range { address: start, bytes };
                        self.live.copy_within(at..self.live_count, at + 1);
                        self.live[at] = range;
                        self.live_count += 1;
                        return Ok(range);
                    }
                }
                if occupied.address >= end {
                    break;
                }
                cursor = occupied.address + occupied.bytes;
            }
        }
        Err(Error::NoSpace)
    }
    fn release(&mut self, range: Range) -> Result<()> {
        let at = self.live[..self.live_count]
            .iter()
            .position(|r| *r == range)
            .ok_or(Error::Missing)?;
        self.live.copy_within(at + 1..self.live_count, at);
        self.live_count -= 1;
        self.live[self.live_count] = Range::EMPTY;
        Ok(())
    }
    pub fn stats(&self) -> Stats {
        self.stats_aligned(1)
    }
    /// Free extents usable by an allocation with this alignment. Other
    /// accounting remains physical bytes, including unusable prefix slack.
    fn stats_aligned(&self, alignment: u64) -> Stats {
        let align = |address: u64| {
            address.checked_next_multiple_of(alignment).unwrap_or(u64::MAX)
        };
        let (mut total_bytes, mut allocated_bytes, mut largest_free) = (0, 0, 0);
        // Both tables are ordered; each allocation belongs to one region.
        let mut live = self.live[..self.live_count].iter().peekable();
        for region in &self.regions[..self.region_count] {
            total_bytes += region.bytes;
            let mut cursor = region.address;
            let end = region.address + region.bytes;
            while let Some(r) = live.next_if(|r| r.address < end) {
                allocated_bytes += r.bytes;
                let gap = r.address.saturating_sub(align(cursor));
                largest_free = largest_free.max(gap);
                cursor = r.address + r.bytes;
            }
            let gap = end.saturating_sub(align(cursor));
            largest_free = largest_free.max(gap);
        }
        Stats {
            total_bytes,
            allocated_bytes,
            free_bytes: total_bytes - allocated_bytes,
            largest_free,
            allocations: self.live_count,
        }
    }
}
impl<const R: usize> Default for RangeAllocator<R> {
    fn default() -> Self {
        Self::new()
    }
}
/// Logical address reservation, independent of physical object backing.
/// Device VA and native KV token domains use this SAME range/ticket mechanism.
/// A fresh ticket prevents a retired Instance from releasing a reused address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddressLease {
    pub ticket: u64,
    pub range: Range,
}
pub struct AddressReservations<const R: usize> {
    ranges: RangeAllocator<R>,
    tickets: [u64; R],
    next: u64,
}
impl<const R: usize> AddressReservations<R> {
    pub fn new(range: Range) -> Result<Self> {
        let mut ranges = RangeAllocator::new();
        ranges.add_range(range)?;
        Ok(Self {
            ranges,
            tickets: [0; R],
            next: 0,
        })
    }
    /// Remove inherited device-owned intervals before issuing any lease.
    /// Exclusions consume region geometry, never releasable lease tickets.
    /// Repeated/overlapping exclusions are idempotent; all cuts are clipped
    /// to this broker's domain. No physical memory is inferred or reclaimed.
    pub fn exclude(&mut self, range: Range) -> Result<()> {
        let end = range.end()?;
        if self.next != 0 {
            return Err(Error::Busy);
        }
        let count = self.ranges.region_count;
        let regions = &mut self.ranges.regions;
        let first = regions[..count].partition_point(|r| r.address + r.bytes <= range.address);
        let last = regions[..count].partition_point(|r| r.address < end);
        if first == last {
            return Ok(());
        }
        let head = regions[first];
        let tail_end = regions[last - 1].address + regions[last - 1].bytes;
        let left = usize::from(head.address < range.address);
        let right = usize::from(end < tail_end);
        let new_count = count - (last - first) + left + right;
        if new_count > R {
            return Err(Error::Capacity);
        }
        regions.copy_within(last..count, first + left + right);
        if left != 0 {
            regions[first] = Range { address: head.address, bytes: range.address - head.address };
        }
        if right != 0 {
            regions[first + left] = Range { address: end, bytes: tail_end - end };
        }
        self.ranges.region_count = new_count;
        Ok(())
    }
    pub fn reserve(&mut self, bytes: u64, alignment: u64) -> Result<AddressLease> {
        self.reserve_within(bytes, alignment, None)
    }
    /// Reserve through the same domain/ledger, excluding addresses below a
    /// caller's read-only mapping-topology observation. No second allocator.
    pub fn reserve_from(
        &mut self,
        bytes: u64,
        alignment: u64,
        minimum: u64,
    ) -> Result<AddressLease> {
        let bytes_after = u64::MAX
            .checked_sub(minimum)
            .filter(|bytes| *bytes != 0)
            .ok_or(Error::NoSpace)?;
        self.reserve_within(
            bytes,
            alignment,
            Some(Range {
                address: minimum,
                bytes: bytes_after,
            }),
        )
    }
    fn reserve_within(
        &mut self,
        bytes: u64,
        alignment: u64,
        within: Option<Range>,
    ) -> Result<AddressLease> {
        let ticket = self.next.checked_add(1).ok_or(Error::Capacity)?;
        let range = self.ranges.take(bytes, alignment, within)?;
        Ok(self.record(ticket, range))
    }
    /// Attach the ticket to the allocation's position in the one sorted ledger.
    fn record(&mut self, ticket: u64, range: Range) -> AddressLease {
        let at = self.ranges.live[..self.ranges.live_count]
            .partition_point(|r| r.address < range.address);
        self.tickets.copy_within(at..self.ranges.live_count - 1, at + 1);
        self.tickets[at] = ticket;
        self.next = ticket;
        AddressLease { ticket, range }
    }
    /// Preserve a compiled Image address inside an explicitly admitted domain.
    /// Metadata only: the page-table writer must separately reject live PTEs.
    pub fn reserve_at(&mut self, range: Range, alignment: u64) -> Result<AddressLease> {
        if !alignment.is_power_of_two() || range.address & (alignment - 1) != 0 {
            return Err(Error::Invalid);
        }
        let ticket = self.next.checked_add(1).ok_or(Error::Capacity)?;
        self.ranges.take(range.bytes, alignment, Some(range))?;
        Ok(self.record(ticket, range))
    }
    /// Current allocation accounting in this domain's caller-defined units.
    pub fn stats(&self) -> Stats {
        self.ranges.stats()
    }
    /// No logical lease remains live; physical mappings are a separate owner.
    pub fn is_empty(&self) -> bool {
        self.ranges.live_count == 0
    }
    /// The device owner must first retire every mapping, alias and pending
    /// device operation touching this range. This is address metadata only.
    pub fn release(&mut self, ticket: u64) -> Result<()> {
        let index = self.tickets[..self.ranges.live_count].iter()
            .position(|&held| held == ticket).ok_or(Error::Missing)?;
        self.ranges.release(self.ranges.live[index])?;
        self.tickets.copy_within(index + 1..self.ranges.live_count + 1, index);
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    pub total_bytes: u64,
    pub allocated_bytes: u64,
    pub free_bytes: u64,
    pub largest_free: u64,
    pub allocations: usize,
}

/// One allocation a room check counts (`ObjectMemory::room_query`):
/// an extent of `bytes` at `alignment`, or, with `pieces`, a KV backing not
/// yet reserved, which its reservation takes in one extent or in pieces
/// (`state::kv::split`). Zero bytes is an absent role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ask {
    pub bytes: u64,
    pub alignment: u64,
    pub pieces: bool,
}
impl Ask {
    /// An unreserved KV backing: one extent when one holds it, else pieces.
    pub const fn kv(bytes: u64, alignment: u64) -> Self {
        Self {
            bytes,
            alignment,
            pieces: true,
        }
    }
}
impl From<(u64, u64)> for Ask {
    fn from((bytes, alignment): (u64, u64)) -> Self {
        Self {
            bytes,
            alignment,
            pieces: false,
        }
    }
}
/// A room check's copy of one tier's ranges and of the free Object records.
struct Snapshot<const R: usize> {
    ranges: RangeAllocator<R>,
    records: usize,
}
impl<const R: usize> Snapshot<R> {
    fn initialize<'a>(
        slot: &'a mut MaybeUninit<Self>,
        ranges: &RangeAllocator<R>,
        records: usize,
    ) -> &'a mut Self {
        let snapshot = slot.as_mut_ptr();
        // SAFETY: The final slot and source are distinct. The range ledger
        // contains only numerical ranges and counts. Both fields are written
        // before the slot is borrowed as an initialized Snapshot.
        unsafe {
            core::ptr::copy_nonoverlapping(ranges, core::ptr::addr_of_mut!((*snapshot).ranges), 1);
            core::ptr::addr_of_mut!((*snapshot).records).write(records);
            slot.assume_init_mut()
        }
    }

    fn needs_room(&mut self, ask: Ask) -> Result<bool> {
        if ask.bytes == 0 {
            return Ok(false);
        }
        let taken = if ask.pieces {
            state::kv::split(
                self, ask.bytes, ask.alignment, state::kv::KV_EXTENTS,
                |snapshot, bytes| snapshot.take(bytes, ask.alignment),
                |snapshot| Ok(snapshot.ranges.stats_aligned(ask.alignment).largest_free),
            )
        } else {
            self.take(ask.bytes, ask.alignment)
        };
        match taken {
            Ok(()) => Ok(false),
            Err(Error::NoSpace | Error::Capacity) => Ok(true),
            Err(error) => Err(error),
        }
    }
    fn take(&mut self, bytes: u64, alignment: u64) -> Result<()> {
        if self.records == 0 {
            return Err(Error::Capacity);
        }
        self.ranges.take(bytes, alignment, None)?;
        self.records -= 1;
        Ok(())
    }
}

/// One Object's record. Besides its placement and pins, the ledger's facts:
/// the Instance that holds it, the live GPU mappings the page-table owner
/// published of it, and a KV Object's access counts, which end with it.
#[derive(Clone, Copy)]
struct Entry {
    object: Option<Object>,
    pins: u32,
    pending: bool,
    /// The holding Instance (0: the system's own memory).
    owner: u32,
    maps: u16,
    counts: access::Counts,
    heat: access::Heat,
}
impl Entry {
    const EMPTY: Self = Self {
        object: None,
        pins: 0,
        pending: false,
        owner: 0,
        maps: 0,
        counts: access::Counts {
            notifications: 0,
            accesses: 0,
            subregions: 0,
        },
        heat: access::Heat::EMPTY,
    };
}

/// Instances whose evicted Images hold RAM back for their wakes.
pub const HOLDS: usize = 32;

fn owner_word(owner: u64) -> u32 {
    u32::try_from(owner).unwrap_or(u32::MAX)
}

/// An in-flight Op pins the current version; consume this once after its fence.
#[derive(Debug)]
pub struct Lease {
    id: ObjectId,
}
impl Lease {
    pub fn object(&self) -> ObjectId {
        self.id
    }
}
/// Physical record capacity for an explicitly reserved metadata-byte budget.
/// This counts complete entries, including pins and in-flight Move state; it
/// is not a model, Request, batch, prompt or KV capacity.
pub const fn object_capacity_for_metadata(bytes: usize) -> usize {
    bytes / core::mem::size_of::<Entry>()
}

/// Use a distinct namespace per table. All methods are single-owner calls.
/// R bounds live ranges in EACH tier, including pending move destinations.
/// Capacity/NoSpace are admission failures, never a fallback to Linux memory.
///
/// The canonical Object placements, retained mapping/DMA counts, Instance
/// RAM holds and shares. Owners end mappings and transfers at their real
/// fences before releasing backing; the range allocator owns free geometry.
pub struct ObjectMemory<const O: usize, const R: usize> {
    namespace: u64,
    entries: [Entry; O],
    pools: [RangeAllocator<R>; 3],
    holds: [(u64, u64); HOLDS],
    shares: alloc::vec::Vec<(u64, u64)>,
    acting: u64,
    // Unclaimed, firmware-preserved VRAM and opaque provenance. The first
    // reservation that can overwrite any byte invalidates the whole extent.
    pub(crate) preserved_vram: Option<alloc::vec::Vec<(Range, [u64; 8])>>,
}
impl<const O: usize, const R: usize> ObjectMemory<O, R> {
    pub const fn new(namespace: u64) -> Self {
        assert!(O <= u32::MAX as usize);
        Self {
            namespace,
            entries: const { [Entry::EMPTY; O] },
            pools: const { [const { RangeAllocator::new() }; 3] },
            holds: [(0, 0); HOLDS],
            shares: alloc::vec::Vec::new(),
            acting: 0,
            preserved_vram: None,
        }
    }
    /// The Instance the owner acts for now: Objects allocated from here on
    /// belong to it. Returns the previous one, for the caller to restore.
    pub fn act_for(&mut self, owner: u64) -> u64 {
        core::mem::replace(&mut self.acting, owner)
    }
    /// The Instance that holds this Object (0: the system).
    pub fn owner(&self, id: ObjectId) -> Result<u64> {
        Ok(u64::from(self.entries[id.slot as usize].owner))
    }
    /// How many Objects `owner` holds in `tier`, and their bytes.
    pub fn owned(&self, owner: u64, tier: Tier) -> (usize, u64) {
        let owner = owner_word(owner);
        self.entries
            .iter()
            .filter(|e| e.owner == owner)
            .filter_map(|e| e.object)
            .filter(|o| o.location.tier == tier)
            .fold((0, 0), |(count, bytes), o| (count + 1, bytes + o.bytes))
    }
    pub fn hold(&mut self, owner: u64, bytes: u64) -> Result<()> {
        if let Some(hold) = self.holds.iter_mut().find(|h| h.0 == owner) {
            *hold = if bytes == 0 { (0, 0) } else { (owner, bytes) };
            return Ok(());
        }
        if bytes == 0 {
            return Ok(());
        }
        let free = self
            .holds
            .iter_mut()
            .find(|h| h.0 == 0)
            .ok_or(Error::Capacity)?;
        *free = (owner, bytes);
        Ok(())
    }
    /// RAM held back for every evicted Instance's wake.
    pub fn held(&self) -> u64 {
        self.holds
            .iter()
            .fold(0u64, |sum, h| sum.saturating_add(h.1))
    }
    /// The RAM share table, which the budget writes on owner changes
    /// (`policy::budget::divide` over RAM): each owner's RAM, caches included.
    /// Storage is prepared before borrowing the ledger; return the previous
    /// table so its storage is released after that borrow ends.
    pub fn replace_ram_shares(&mut self, shares: alloc::vec::Vec<(u64, u64)>) -> alloc::vec::Vec<(u64, u64)> {
        core::mem::replace(&mut self.shares, shares)
    }
    /// `owner`'s RAM share; `None` while the budget has written none.
    pub fn ram_share(&self, owner: u64) -> Option<u64> {
        self.shares
            .iter()
            .find(|row| owner != 0 && row.0 == owner)
            .map(|row| row.1)
    }
    /// The one rule every RAM cache sizes by (a prefix store, a RAM tier
    /// pool): the RAM `owner`'s cache, which holds `cache` bytes now, may
    /// hold in all. That is the free RAM plus what the cache holds, less
    /// `reserve` and less every wake's hold (`held`), and never more than
    /// `owner`'s RAM share less the RAM `owner` holds besides the cache;
    /// with no share written, the free RAM bound alone.
    pub fn cache_room(&self, owner: u64, reserve: u64, cache: u64) -> u64 {
        self.cache_room_after_reclaim(owner, reserve, cache, 0)
    }
    /// Prospective cache capacity after a peer returns duplicate staging.
    /// This is demand planning only: allocation still requires fenced free RAM.
    pub(crate) fn cache_room_after_reclaim(&self, owner: u64, reserve: u64, cache: u64, reclaimable: u64) -> u64 {
        let free = self
            .stats(Tier::Ram)
            .free_bytes
            .saturating_add(reclaimable)
            .saturating_add(cache)
            .saturating_sub(reserve)
            .saturating_sub(self.held());
        match self.ram_share(owner) {
            Some(share) => free.min(
                share
                    .saturating_add(cache)
                    .saturating_sub(self.owned(owner, Tier::Ram).1),
            ),
            None => free,
        }
    }
    /// Account for a live GPU mapping until its unmap fences.
    pub fn note_mapped(&mut self, id: ObjectId) -> Result<()> {
        self.entries[id.slot as usize].maps += 1;
        Ok(())
    }
    pub fn note_unmapped(&mut self, id: ObjectId, _offset: u64, _va: u64) {
        self.entries[id.slot as usize].maps -= 1;
    }
    pub fn add_range(&mut self, tier: Tier, range: Range) -> Result<()> {
        self.pools[tier as usize].add_range(range)
    }
    pub fn stats(&self, tier: Tier) -> Stats {
        self.pools[tier as usize].stats()
    }
    /// The first queried tier whose ordered asks cannot fit, sharing Object records
    /// across tiers. `preceding` counts metadata/command records allocated first;
    /// a shortage of those records needs RAM. With `peers`, optimistically reclaim
    /// other Instances' Objects, retaining this owner's and system Objects.
    /// The query never frees a grant, pin, map or Version.
    pub(crate) fn room_query<I>(
        &self,
        tiers: impl IntoIterator<Item = Tier>,
        peers: Option<u64>,
        preceding: usize,
        asks: I,
    ) -> Result<Option<Tier>>
    where
        I: IntoIterator<Item = Result<(Tier, Ask)>> + Clone,
    {
        let peers = peers.map(owner_word);
        let peer = |entry: &Entry| {
            peers.is_some_and(|owner| entry.owner != 0 && entry.owner != owner)
                && entry.object.is_some()
        };
        let available = self.occupancy().1 + self.entries.iter().filter(|e| peer(e)).count();
        let Some(mut records) = available.checked_sub(preceding) else {
            return Ok(Some(Tier::Ram));
        };
        // One live copy of a tier's ledger at a time: a `Snapshot<R>` is tens
        // of kilobytes, and holding three overflowed a host test's stack. The
        // tiers share only the Object record count, and an ask's tier alone
        // decides which pool it takes from, so asking tier by tier reaches
        // the same answer as asking in arrival order: the count falls once per
        // taken ask, and a tier's free ranges depend on no other tier.
        for tier in tiers {
            let mut slot = MaybeUninit::uninit();
            let snapshot = Snapshot::initialize(&mut slot, &self.pools[tier as usize], records);
            for entry in self.entries.iter().filter(|entry| peer(entry)) {
                let object = entry.object.unwrap();
                if object.location.tier == tier {
                    snapshot.ranges.release(Range {
                        address: object.location.address,
                        bytes: object.bytes,
                    })?;
                }
            }
            for ask in asks.clone() {
                let (ask_tier, ask) = ask?;
                if ask_tier == tier && snapshot.needs_room(ask)? {
                    return Ok(Some(tier));
                }
            }
            records = snapshot.records;
        }
        Ok(None)
    }
    pub fn largest_free_aligned(&self, tier: Tier, alignment: u64) -> Result<u64> {
        Ok(self.pools[tier as usize]
            .stats_aligned(alignment)
            .largest_free)
    }
    /// How many slots hold an object and how many are still free. A
    /// `Capacity` from an allocation names which of the two ran out only if
    /// the caller can see both numbers.
    pub fn occupancy(&self) -> (usize, usize) {
        self.entries.iter().fold((0, 0), |(used, free), e| {
            if e.object.is_some() {
                (used + 1, free)
            } else {
                (used, free + 1)
            }
        })
    }
    fn available_slot(&self) -> Result<usize> {
        self.entries
            .iter()
            .position(|e| e.object.is_none())
            .ok_or(Error::Capacity)
    }
    fn invalidate_preserved(&mut self, tier: Tier, range: Range) {
        if tier == Tier::Vram {
            if let Some(rows) = &mut self.preserved_vram {
                rows.retain(|(saved, _)| !saved.overlaps(range));
            }
        }
    }
    fn insert(&mut self, at: usize, kind: Kind, bytes: u64, location: Location) -> ObjectId {
        self.invalidate_preserved(location.tier, Range { address: location.address, bytes });
        let id = ObjectId {
            namespace: self.namespace,
            slot: at as u32,
        };
        self.entries[at] = Entry {
            object: Some(Object {
                id,
                kind,
                bytes,
                location,
                version: 1,
            }),
            owner: owner_word(self.acting),
            ..Entry::EMPTY
        };
        id
    }
    pub fn allocate(
        &mut self,
        kind: Kind,
        tier: Tier,
        bytes: u64,
        alignment: u64,
    ) -> Result<ObjectId> {
        let at = self.available_slot()?;
        let range = self.pools[tier as usize].take(bytes, alignment, None)?;
        Ok(self.insert(
            at,
            kind,
            bytes,
            Location {
                tier,
                address: range.address,
            },
        ))
    }
    /// Import an Image's initial placement. The range must belong to this pool
    /// and be free; importing never silently adopts an overlapping live object.
    pub fn import(&mut self, kind: Kind, tier: Tier, range: Range) -> Result<ObjectId> {
        let at = self.available_slot()?;
        self.pools[tier as usize].take(range.bytes, 1, Some(range))?;
        Ok(self.insert(
            at,
            kind,
            range.bytes,
            Location {
                tier,
                address: range.address,
            },
        ))
    }
    /// Snapshot of the published placement, or Missing for an unknown Object. During a move it remains the old
    /// location, but pin() refuses new users until commit or fenced rollback.
    pub fn get(&self, id: ObjectId) -> Result<Object> {
        self.entries.get(id.slot as usize).and_then(|e| e.object).filter(|object| object.id == id).ok_or(Error::Missing)
    }
    pub fn objects(&self) -> impl Iterator<Item = Object> + '_ {
        self.entries.iter().filter_map(|e| e.object)
    }
    pub fn pin(&mut self, id: ObjectId) -> Result<Lease> {
        let e = self.entries.get_mut(id.slot as usize).filter(|e| e.object.is_some_and(|object| object.id == id)).ok_or(Error::Missing)?;
        if e.pending {
            return Err(Error::Busy);
        }
        e.pins = e.pins.checked_add(1).ok_or(Error::Capacity)?;
        Ok(Lease { id })
    }

    /// Consume the original pin after its users have drained.
    pub fn unpin(&mut self, lease: Lease) {
        self.entries[lease.id.slot as usize].pins -= 1;
    }
    fn releasable(&mut self, id: ObjectId) -> Result<usize> {
        let at = id.slot as usize;
        let e = self.entries[at];
        if e.maps != 0 || e.pending || e.pins != 0 {
            return Err(Error::Busy);
        }
        Ok(at)
    }
    /// Release backing after all mapping, DMA and work owners have drained.
    pub fn free(&mut self, id: ObjectId) -> Result<()> {
        let o = self.get(id)?;
        let at = self.releasable(id)?;
        self.pools[o.location.tier as usize].release(Range {
            address: o.location.address,
            bytes: o.bytes,
        })?;
        self.entries[at].object = None;
        Ok(())
    }
    fn movable_with_pins(&self, id: ObjectId, pins: u32) -> Result<(usize, Object)> {
        let object = self.get(id)?;
        let at = id.slot as usize;
        let e = self.entries[at];
        if e.pins != pins || e.pending {
            return Err(Error::Busy);
        }
        Ok((at, object))
    }
    pub fn begin_move(&mut self, id: ObjectId, tier: Tier, alignment: u64) -> Result<Move> {
        let (at, object) = self.movable_with_pins(id, 0)?;
        self.reserve_move(at, object, tier, alignment, None)
    }
    /// Place a relocation within an explicitly admitted namespace in the SAME
    /// allocator. Immutable Disk source gaps must never become cache targets.
    pub fn begin_move_within(
        &mut self,
        id: ObjectId,
        tier: Tier,
        alignment: u64,
        within: Range,
    ) -> Result<Move> {
        let (at, object) = self.movable_with_pins(id, 0)?;
        self.reserve_move(at, object, tier, alignment, Some(within))
    }
    /// Borrow the owner's retained placement for an initialization transfer.
    /// The owner constructs the range and keeps the pin until its fence.
    pub fn region<'a>(&self, lease: &'a Lease, offset: u64, bytes: u64) -> MemoryRegion<&'a Lease> {
        let object = self.entries[lease.id.slot as usize].object.unwrap();
        MemoryRegion {
            backing: lease, object: Some(object.id), offset,
            address: object.location.address + offset, bytes,
        }
    }
    /// Describe a transfer between retained regions. The owner supplies the
    /// exact ranges and excludes destination readers until the transfer fences.
    /// # Safety
    /// Both original backing owners remain live through actual DMA drainage.
    pub unsafe fn copy_range<S, D>(
        &self,
        source: &MemoryRegion<S>,
        target: &mut MemoryRegion<D>,
    ) -> Move {
        let mut object = self.entries[source.object.unwrap().slot as usize].object.unwrap();
        object.location.address += source.offset;
        object.bytes = source.bytes();
        Move::reserved(object, Location {
            tier: self.entries[target.object.unwrap().slot as usize].object.unwrap().location.tier,
            address: self.entries[target.object.unwrap().slot as usize].object.unwrap().location.address + target.offset,
        })
    }
    fn reserve_move(
        &mut self,
        at: usize,
        object: Object,
        tier: Tier,
        alignment: u64,
        within: Option<Range>,
    ) -> Result<Move> {
        let range = self.pools[tier as usize].take(object.bytes, alignment, within)?;
        self.invalidate_preserved(tier, range);
        let destination = Location {
            tier,
            address: range.address,
        };
        self.entries[at].pending = true;
        Ok(Move::reserved(object, destination))
    }
    /// Reserve a placed demand block while its original Mapping keeps the
    /// sole pin. Its owner excludes work until COPY and replacement PTEs fence.
    /// # Safety
    /// Every user of this Mapping has drained. Keep that Mapping and this
    /// plan until data, remap and temporary-alias retirement complete.
    pub(crate) unsafe fn begin_mapped_move(
        &mut self, lease: &Lease, tier: Tier,
    ) -> Result<Move> {
        let (at, object) = self.movable_with_pins(lease.id, 1)?;
        self.reserve_move(at, object, tier, 2 << 20, None)
    }
    /// Exchange the sole mapping lease for a move reservation, atomically.
    /// The owner must first fence every user of that mapping. The page-table
    /// writer retains the old mapping and this non-Copy plan until both the
    /// data copy and replacement translations have completed. A second mapping
    /// or work lease blocks the exchange; admission errors return the original
    /// lease unchanged. Pending placement blocks all new pins and frees.
    ///
    /// `within` confines the destination to an explicitly admitted namespace:
    /// cache destinations cannot use a free gap in an Image disk. Refusal
    /// returns the unchanged source pin and reserves no destination.
    pub fn begin_move_from_lease(
        &mut self,
        lease: Lease,
        tier: Tier,
        alignment: u64,
        within: Option<Range>,
    ) -> core::result::Result<Move, (Error, Lease)> {
        let (at, object) = match self.movable_with_pins(lease.id, 1) {
            Ok(value) => value,
            Err(error) => return Err((error, lease)),
        };
        match self.reserve_move(at, object, tier, alignment, within) {
            Ok(plan) => {
                // No callback or hardware publication occurs between reserving
                // destination storage and consuming the unique source lease.
                self.entries[at].pins = 0;
                Ok(plan)
            }
            Err(error) => Err((error, lease)),
        }
    }
    /// Caller guarantees all data-copy AND GPU page-table/TLB operations have
    /// completed before publication. Hardware accessors must use pinned objects.
    pub fn commit_move(&mut self, plan: Move) -> core::result::Result<(), (Error, Move)> {
        self.finish(plan, true)
    }
    /// Caller guarantees the failed/cancelled move cannot perform further DMA.
    pub fn abort_move(&mut self, plan: Move) -> core::result::Result<(), (Error, Move)> {
        self.finish(plan, false)
    }
    fn finish(&mut self, plan: Move, commit: bool) -> core::result::Result<(), (Error, Move)> {
        let at = plan.object().id.slot as usize;
        let release = if commit {
            plan.object().location
        } else {
            plan.destination()
        };
        if let Err(e) = self.pools[release.tier as usize].release(Range {
            address: release.address,
            bytes: plan.object().bytes,
        }) {
            return Err((e, plan));
        }
        if commit {
            let o = self.entries[at].object.as_mut().unwrap();
            o.location = plan.destination();
            o.version += 1;
        }
        self.entries[at].pending = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fragmented_range_statistics_match_available_bytes_after_releases() {
        let regions = [
            Range { address: 3, bytes: 32 },
            Range { address: 48, bytes: 32 },
            Range { address: 96, bytes: 32 },
        ];
        let allocations = [
            Range { address: 101, bytes: 5 },
            Range { address: 8, bytes: 5 },
            Range { address: 66, bytes: 9 },
            Range { address: 114, bytes: 9 },
            Range { address: 21, bytes: 9 },
            Range { address: 53, bytes: 5 },
        ];
        for released in 0..1u32 << allocations.len() {
            let mut pool = RangeAllocator::<8>::new();
            let mut available = [false; 128];
            for region in regions.into_iter().rev() {
                pool.add_range(region).unwrap();
                available[region.address as usize..(region.address + region.bytes) as usize].fill(true);
            }
            for allocation in allocations {
                pool.take(allocation.bytes, 1, Some(allocation)).unwrap();
            }
            let mut held = 0;
            for (index, allocation) in allocations.iter().enumerate() {
                if released & (1 << index) != 0 {
                    pool.release(*allocation).unwrap();
                } else {
                    held += allocation.bytes;
                    available[allocation.address as usize..(allocation.address + allocation.bytes) as usize].fill(false);
                }
            }
            for alignment in [1, 2, 4, 8, 16, 32, 64, 256] {
                let largest = (0..available.len()).filter(|at| at % alignment == 0)
                    .map(|at| available[at..].iter().take_while(|&&free| free).count())
                    .max().unwrap_or(0) as u64;
                assert_eq!(pool.stats_aligned(alignment as u64), Stats {
                    total_bytes: 96, allocated_bytes: held, free_bytes: 96 - held,
                    largest_free: largest,
                    allocations: allocations.len() - released.count_ones() as usize,
                }, "released={released} alignment={alignment}");
            }
        }
        let mut high = RangeAllocator::<2>::new();
        high.add_range(Range { address: u64::MAX - 30, bytes: 30 }).unwrap();
        assert_eq!(high.stats_aligned(64).largest_free, 0);
        high.take(7, 1, Some(Range { address: u64::MAX - 7, bytes: 7 })).unwrap();
        assert_eq!(high.stats_aligned(16).largest_free, 8);
    }
    fn memory() -> ObjectMemory<8, 16> {
        let mut m = ObjectMemory::new(42);
        m.add_range(
            Tier::Ram,
            Range {
                address: 101,
                bytes: 1000,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Ram,
            Range {
                address: 2001,
                bytes: 1000,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Vram,
            Range {
                address: 0x10000,
                bytes: 1000,
            },
        )
        .unwrap();
        m
    }
    #[test]
    fn copy_range_pins_existing_backing_without_placement_or_scratch_allocation() {
        let mut m = ObjectMemory::<4, 4>::new(91);
        m.add_range(
            Tier::Disk,
            Range {
                address: 8192,
                bytes: 4096,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Ram,
            Range {
                address: 32768,
                bytes: 4096,
            },
        )
        .unwrap();
        let source = m.allocate(Kind::Tensor, Tier::Disk, 2048, 1).unwrap();
        let target = m.allocate(Kind::Tensor, Tier::Ram, 2048, 1).unwrap();
        let a = m.pin(source).unwrap();
        let b = m.pin(target).unwrap();
        let free = m.stats(Tier::Ram).free_bytes;
        let plan = unsafe { m.copy_range(&m.region(&a, 17, 1024), &mut m.region(&b, 29, 1024)) };
        assert_eq!(
            (
                plan.object().location.address,
                plan.destination().address,
                plan.object().bytes
            ),
            (8209, 32797, 1024)
        );
        assert_eq!(m.stats(Tier::Ram).free_bytes, free);
        assert_eq!(m.free(target), Err(Error::Busy));
        assert_eq!(m.begin_move(target, Tier::Ram, 1).unwrap_err(), Error::Busy);
        m.unpin(a);
        m.unpin(b);
        assert_eq!(m.get(target).unwrap().location.address, 32768);
        m.free(source).unwrap();
        m.free(target).unwrap();
    }
    #[test]
    fn move_retains_source_and_fences_version() {
        let mut m = memory();
        let id = m.allocate(Kind::Gradient, Tier::Ram, 73, 32).unwrap();
        let original = m.get(id).unwrap();
        let lease = m.pin(id).unwrap();
        assert_eq!(m.begin_move(id, Tier::Vram, 16).err(), Some(Error::Busy));
        m.unpin(lease);
        let plan = m.begin_move(id, Tier::Vram, 16).unwrap();
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.pin(id).err(), Some(Error::Busy));
        assert_eq!(m.free(id), Err(Error::Busy));
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 73);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 73);
        m.commit_move(plan).unwrap();
        let moved = m.get(id).unwrap();
        assert_eq!(moved.location.tier, Tier::Vram);
        assert_eq!(moved.version, original.version + 1);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
        m.free(id).unwrap();
    }
    #[test]
    fn mapped_move_exchanges_only_the_exclusive_lease_and_retains_both_ranges() {
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Vram, 73, 16).unwrap();
        let original = m.get(id).unwrap();
        let mapping = m.pin(id).unwrap();
        let user = m.pin(id).unwrap();
        let (error, mapping) = m.begin_move_from_lease(mapping, Tier::Ram, 16, None).unwrap_err();
        assert_eq!(error, Error::Busy);
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 0);
        m.unpin(user);
        // Failed destination admission leaves a usable mapping lease, rather
        // than leaking a pin or leaving an unguarded source interval.
        let (error, mapping) = m
            .begin_move_from_lease(mapping, Tier::Disk, 16, None)
            .unwrap_err();
        assert_eq!(error, Error::NoSpace);
        assert_eq!(m.free(id), Err(Error::Busy));
        let plan = m.begin_move_from_lease(mapping, Tier::Ram, 16, None).unwrap();
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 73);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 73);
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.pin(id).err(), Some(Error::Busy));
        assert_eq!(m.free(id), Err(Error::Busy));
        assert_eq!(m.begin_move(id, Tier::Ram, 16).err(), Some(Error::Busy));
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 73);
        assert_eq!(m.stats(Tier::Ram).allocated_bytes, 73);
        m.commit_move(plan).unwrap();
        let published = m.get(id).unwrap();
        assert_eq!(published.id, original.id);
        assert_eq!(published.version, original.version + 1);
        assert_eq!(published.location.tier, Tier::Ram);
        assert_eq!(m.stats(Tier::Vram).allocated_bytes, 0);
        let mapping = m.pin(id).unwrap();
        m.unpin(mapping);
        m.free(id).unwrap();
    }
    #[test]
    fn adjacent_e820_regions_merge_even_with_full_region_metadata() {
        let mut m = ObjectMemory::<2, 2>::new(5);
        m.add_range(
            Tier::Ram,
            Range {
                address: 10,
                bytes: 10,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Ram,
            Range {
                address: 30,
                bytes: 10,
            },
        )
        .unwrap();
        m.add_range(
            Tier::Ram,
            Range {
                address: 20,
                bytes: 10,
            },
        )
        .unwrap();
        let id = m.allocate(Kind::Tensor, Tier::Ram, 30, 1).unwrap();
        assert_eq!(m.get(id).unwrap().location.address, 10);
        assert_eq!(m.objects().count(), 1);
    }
    const MIB: u64 = 1 << 20;
    fn ledger() -> ObjectMemory<16, 32> {
        let mut m = ObjectMemory::new(5);
        for (tier, address) in [(Tier::Ram, 1 << 30), (Tier::Vram, 0), (Tier::Disk, 0)] {
            m.add_range(
                tier,
                Range {
                    address,
                    bytes: 64 * MIB,
                },
            )
            .unwrap();
        }
        m
    }
    #[test]
    fn owner_records_follow_park_wake_and_shrink() {
        let mut m = ledger();
        // Flash (1) adopts a pool of two chunks; the 27B (2) reads its body.
        m.act_for(1);
        let kept = m
            .allocate(Kind::Expert, Tier::Ram, 4 * MIB, 2 * MIB)
            .unwrap();
        let surplus = m
            .allocate(Kind::Expert, Tier::Ram, 4 * MIB, 2 * MIB)
            .unwrap();
        assert_eq!(m.act_for(2), 1);
        let body = m
            .allocate(Kind::Tensor, Tier::Ram, 16 * MIB, 2 * MIB)
            .unwrap();
        let weights = m
            .allocate(Kind::Tensor, Tier::Vram, 8 * MIB, 2 * MIB)
            .unwrap();
        assert_eq!(m.owned(1, Tier::Ram), (2, 8 * MIB));
        assert_eq!(m.owned(2, Tier::Ram), (1, 16 * MIB));
        assert_eq!(m.owner(body), Ok(2));
        // Park: the VRAM goes, the body stays retained under its owner.
        m.free(weights).unwrap();
        assert_eq!(m.owned(2, Tier::Vram), (0, 0));
        assert_eq!(m.owned(2, Tier::Ram), (1, 16 * MIB));
        // RAM eviction: the body goes back and its wake's need is held.
        m.free(body).unwrap();
        m.hold(2, 16 * MIB).unwrap();
        assert_eq!(m.owned(2, Tier::Ram), (0, 0));
        assert_eq!(m.held(), 16 * MIB);
        // Shrink: Flash gives its surplus chunk back once its mapping retired.
        m.act_for(1);
        m.note_mapped(surplus)
            .unwrap();
        assert_eq!(m.free(surplus), Err(Error::Busy));
        m.note_unmapped(surplus, 0, 0x7f00_0000_0000);
        m.free(surplus).unwrap();
        assert_eq!(m.owned(1, Tier::Ram), (1, 4 * MIB));
        assert_eq!(m.owner(kept), Ok(1));
        // Wake: the body comes back under its owner and the hold ends.
        m.act_for(2);
        let body = m
            .allocate(Kind::Tensor, Tier::Ram, 16 * MIB, 2 * MIB)
            .unwrap();
        m.hold(2, 0).unwrap();
        assert_eq!(m.owned(2, Tier::Ram), (1, 16 * MIB));
        assert_eq!(m.held(), 0);
        let plan = m.begin_move(body, Tier::Vram, 2 * MIB).unwrap();
        m.commit_move(plan).unwrap();
        assert_eq!(m.owned(2, Tier::Vram), (1, 16 * MIB));
        for owner in 1..=HOLDS as u64 {
            m.hold(owner, MIB).unwrap();
        }
        assert_eq!(m.hold(HOLDS as u64 + 1, MIB), Err(Error::Capacity));
        assert_eq!(m.held(), HOLDS as u64 * MIB);
    }
    #[test]
    fn a_cache_takes_only_what_its_ram_share_leaves() {
        let mut m = ledger();
        m.hold(3, 8 * MIB).unwrap();
        assert_eq!(m.cache_room(1, 0, 0), 56 * MIB);
        assert_eq!(m.cache_room(1, 6 * MIB, 0), 50 * MIB);
        m.act_for(1);
        let body = m.allocate(Kind::Tensor, Tier::Ram, 12 * MIB, MIB).unwrap();
        let cache = m.allocate(Kind::Program, Tier::Ram, 4 * MIB, MIB).unwrap();
        m.replace_ram_shares(alloc::vec![(1, 20 * MIB)]);
        assert_eq!(m.cache_room(1, 0, 4 * MIB), 8 * MIB);
        assert_eq!(m.cache_room(1, 0, 0), 4 * MIB, "what more it may take");
        m.replace_ram_shares(alloc::vec![(1, 14 * MIB)]);
        assert_eq!(m.cache_room(1, 0, 4 * MIB), 2 * MIB);
        assert_eq!(m.cache_room(1, 0, 0), 0);
        m.replace_ram_shares(alloc::vec![(1, 64 * MIB)]);
        assert_eq!(m.cache_room(1, 0, 4 * MIB), 44 * MIB);
        assert_eq!(m.cache_room(2, 0, 0), 40 * MIB, "no share: free less holds");
        m.act_for(2);
        let staging = m.allocate(Kind::Tensor, Tier::Ram, 40 * MIB, MIB).unwrap();
        assert_eq!(m.cache_room(1, 0, 4 * MIB), 4 * MIB);
        assert_eq!(m.cache_room_after_reclaim(1, 0, 4 * MIB, 40 * MIB), 44 * MIB);
        m.replace_ram_shares(alloc::vec![(1, 20 * MIB)]);
        assert_eq!(m.cache_room_after_reclaim(1, 0, 4 * MIB, 40 * MIB), 8 * MIB);
        m.free(staging).unwrap();
        m.free(cache).unwrap();
        m.free(body).unwrap();
        m.replace_ram_shares(alloc::vec![(2, MIB)]);
        assert_eq!((m.ram_share(1), m.ram_share(2)), (None, Some(MIB)));
        m.replace_ram_shares((1..=97).map(|owner| (owner, MIB)).collect());
        for owner in 1..=97 { assert_eq!(m.ram_share(owner), Some(MIB)); }
    }
}

pub mod state;
pub use state::kv::{KvBacking, KvPool, KvReservation};
/// The state layer's names, at the root a model reads them by: a model
/// speaks of Regions and Versions, not of the module that holds them.
pub use state::{
    commit_batch, initialize, Commit, Region,
    SchemaWorkspace, Version,
};
