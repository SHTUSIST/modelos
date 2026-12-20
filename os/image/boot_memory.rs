// SPDX-License-Identifier: MIT
//! Image activation owns original system-disk RAM placements in the SAME
//! ObjectMemory table. This binding layer is outside the allocator.
//! The catalogue supplies extents; the existing allocator reserves them and
//! original non-Copy pins retain them. No payload bytes or Ready are produced.
use crate::image::{BootCatalogue, BootRamDescriptor as RamDescriptor};
use crate::memory::{Error, Kind, Lease, Object, ObjectId, ObjectMemory, Result, Tier};
/// Caller-charged dynamic bookkeeping for one original RAM descriptor.
/// A slot never owns a second allocator, mapping or copied source payload.
pub struct Slot {
    descriptor: Option<RamDescriptor>,
    object: Option<ObjectId>,
    lease: Option<Lease>,
}
impl Slot {
    /// Unoccupied metadata. Initial storage must contain only these slots.
    pub const FREE: Self = Self {
        descriptor: None,
        object: None,
        lease: None,
    };
}
pub(crate) fn kind(value: u32) -> Result<Kind> {
    [Kind::Tensor, Kind::KvBlock, Kind::Expert, Kind::Gradient, Kind::Program]
        .get(value as usize).copied().ok_or(Error::Invalid)
}
/// Retained original RAM imports, including any partial admission failure.
/// Leases borrow this owner before consumers form CPU aliases/submit DMA. Scope
/// metadata/header storage must remain charged and pinned through all consumers.
#[must_use = "Retain imported RAM until every reader drained, then retire on the same table"]
pub struct Scope<'image, 'storage> {
    catalogue: BootCatalogue<'image>,
    slots: &'storage mut [Slot],
    imported: usize,
}
impl<'image, 'storage> Scope<'image, 'storage> {
    /// Admit catalogue geometry/kinds and storage BEFORE changing the table.
    /// Each import/pin then uses only the existing ObjectMemory mechanism.
    /// A failure returns the exact partial owner for explicit rollback; it may
    /// not silently drop pins or claim that earlier imports did not happen.
    pub fn import<const O: usize, const R: usize>(
        memory: &mut ObjectMemory<O, R>,
        catalogue: BootCatalogue<'image>,
        slots: &'storage mut [Slot],
    ) -> core::result::Result<Self, (Error, Self)> {
        Self::import_retained(memory, catalogue, slots, None)
    }

    /// Warm entry pinned the predecessor's fixed RAM before the heap could
    /// allocate. Match the full set before transferring any one of the pins.
    pub(crate) fn import_retained<const O: usize, const R: usize>(
        memory: &mut ObjectMemory<O, R>,
        catalogue: BootCatalogue<'image>,
        slots: &'storage mut [Slot],
        mut held: Option<&mut [Option<Lease>]>,
    ) -> core::result::Result<Self, (Error, Self)> {
        let mut scope = Self {
            catalogue,
            slots,
            imported: 0,
        };
        let result = (|| {
            let count = scope.catalogue.ram_count();
            if count == 0 || scope.slots.len() < count {
                return Err(Error::Invalid);
            }
            if let Some(pins) = held.as_ref() {
                if pins.len() != count { return Err(Error::Invalid); }
                for (i, pin) in pins.iter().enumerate() {
                    let d = scope.catalogue.ram(i).map_err(|_| Error::Invalid)?;
                    let o = memory.get(pin.as_ref().ok_or(Error::Missing)?.object())?;
                    if (o.kind, o.location.tier, o.location.address, o.bytes)
                        != (kind(d.kind)?, Tier::Ram, d.range.address, d.range.bytes) {
                        return Err(Error::Invalid);
                    }
                }
            }
            for i in 0..count { kind(scope.catalogue.ram(i).map_err(|_| Error::Invalid)?.kind)?; }
            for i in 0..count {
                let descriptor = scope.catalogue.ram(i).map_err(|_| Error::Invalid)?;
                if let Some(pin) = held.as_mut().and_then(|pins| pins.get_mut(i)) {
                    let lease = pin.take().ok_or(Error::Missing)?;
                    scope.slots[i] = Slot {
                        descriptor: Some(descriptor), object: Some(lease.object()), lease: Some(lease),
                    };
                    scope.imported += 1;
                    continue;
                }
                let object = memory.import(kind(descriptor.kind)?, Tier::Ram, descriptor.range)?;
                let slot = &mut scope.slots[i];
                slot.descriptor = Some(descriptor);
                slot.object = Some(object);
                scope.imported += 1;
                slot.lease = Some(memory.pin(object)?);
            }
            Ok(())
        })();
        match result {
            Ok(()) => Ok(scope),
            Err(e) => Err((e, scope)),
        }
    }
    /// Original immutable catalogue; CRC parsing still proves no payload load.
    pub fn catalogue(&self) -> &BootCatalogue<'image> {
        &self.catalogue
    }
    /// Number of successfully imported retained Objects, including a partial
    /// owner returned after failure. External model disks are excluded.
    pub fn len(&self) -> usize {
        self.imported
    }
    /// Original descriptor, without inferring a model or canonical bank.
    pub fn descriptor(&self, index: usize) -> Result<RamDescriptor> {
        self.slots
            .get(index)
            .and_then(|s| s.descriptor)
            .ok_or(Error::Invalid)
    }
    /// Same current Object version and placement, not an address-derived id.
    pub fn object<const O: usize, const R: usize>(
        &self,
        memory: &ObjectMemory<O, R>,
        index: usize,
    ) -> Result<Object> {
        self.descriptor(index)?;
        memory.get(self.slots[index].object.ok_or(Error::Missing)?)
    }
    /// Borrow the SAME non-Copy original pin. A CPU/GPU reader carrying this
    /// borrow prevents moving Scope into retire until the reader is released.
    pub fn lease(&self, index: usize) -> Result<&Lease> {
        self.slots
            .get(index)
            .and_then(|s| s.lease.as_ref())
            .ok_or(Error::Missing)
    }
    /// Return original reservations only after all borrowed readers drained.
    /// The same table also refuses free when another real lease/mapping/Move
    /// still retains a region. Failure returns this exact remaining owner.
    pub fn retire<const O: usize, const R: usize>(
        mut self,
        memory: &mut ObjectMemory<O, R>,
    ) -> core::result::Result<&'storage mut [Slot], (Error, Self)> {
        while self.imported != 0 {
            let i = self.imported - 1;
            let slot = &mut self.slots[i];
            if let Some(lease) = slot.lease.take() {
                memory.unpin(lease);
            }
            if let Some(object) = slot.object {
                if let Err(e) = memory.free(object) {
                    return Err((e, self));
                }
            }
            *slot = Slot::FREE;
            self.imported -= 1;
        }
        Ok(self.slots)
    }
}

mod loads;
/// Retained initialization Move and its exact whole-Step fence observation.
pub use loads::{Load, Verification};

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{image::checksum::crc, resources::Range};
    const DISK: u64 = 1 << 20;

    // One sealed sector. An external model names only arenas, an internal
    // payload gives a physical address, byte length and starting sector.
    pub(crate) fn sector(arenas: &[(u64, u64, u32)], segment: (u32, u32, u64, u64, u64)) -> [u8; 512] {
        let mut raw = [0u8; 512];
        raw[..8].copy_from_slice(b"MOSGPU01");
        let (kind, device, physical, bytes, sector) = segment;
        for (at, word) in [(8, 5), (16, 1), (20, arenas.len() as u32), (24, 512), (28, 40),
                           (32, kind), (36, device), (64, 0xdead_beef)] {
            raw[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        for (at, word) in [(40, physical), (48, bytes), (56, sector)] {
            raw[at..at + 8].copy_from_slice(&word.to_le_bytes());
        }
        for (row, &(address, bytes, kind)) in raw[72..].chunks_exact_mut(24).zip(arenas) {
            row[..8].copy_from_slice(&address.to_le_bytes());
            row[8..16].copy_from_slice(&bytes.to_le_bytes());
            row[16..20].copy_from_slice(&kind.to_le_bytes());
        }
        let sum = crc(&raw);
        raw[12..16].copy_from_slice(&sum.to_le_bytes());
        raw
    }
    fn catalogue(arenas: &[(u64, u64, u32)]) -> [u8; 512] { sector(arenas, (6, 1, 0, 4096, 0)) }

    fn memory(ranges: &[(u64, u64)]) -> ObjectMemory<8, 16> {
        let mut memory = ObjectMemory::new(7);
        for &(address, bytes) in ranges { memory.add_range(Tier::Ram, Range { address, bytes }).unwrap(); }
        memory
    }

    #[test]
    fn warm_boot_adopts_the_exact_original_pin_before_loading_payloads() {
        let mut memory = memory(&[(0x1000, 0x2000)]);
        let range = Range { address: 0x1000, bytes: 0x1000 };
        let id = memory.import(Kind::Program, Tier::Ram, range).unwrap();
        let mut held = [Some(memory.pin(id).unwrap())];
        let mut storage = [Slot::FREE];
        for (address, kind) in [(0x2000, 4), (0x1000, 0), (0x1000, 4)] {
            let raw = catalogue(&[(address, 0x1000, kind)]);
            let c = BootCatalogue::parse(&raw, DISK).unwrap();
            let result = Scope::import_retained(&mut memory, c, &mut storage, Some(&mut held));
            if (address, kind) != (0x1000, 4) {
                assert!(result.is_err() && held[0].is_some());
                continue;
            }
            let scope = result.ok().expect("the held arena must have exactly one owner");
            assert_eq!(scope.lease(0).unwrap().object(), id);
            assert!(held[0].is_none());
            scope.retire(&mut memory).ok().unwrap();
            assert_eq!(memory.occupancy().0, 0);
        }
    }

    #[test]
    fn imported_arenas_are_pinned_objects_at_their_declared_placement() {
        let raw = catalogue(&[(0x1000, 0x1000, 1), (0x4000, 0x800, 4)]);
        let mut memory = memory(&[(0x1000, 0x1000), (0x4000, 0x1000)]);
        let mut slots = [Slot::FREE, Slot::FREE];
        let c = BootCatalogue::parse(&raw, DISK).unwrap();
        let scope = Scope::import(&mut memory, c, &mut slots).ok().unwrap();
        assert_ne!(scope.len(), 0);
        assert_eq!(scope.len(), 2);
        let object = scope.object(&memory, 1).unwrap();
        assert_eq!((object.kind, object.bytes), (Kind::Program, 0x800));
        assert_eq!((object.location.tier, object.location.address), (Tier::Ram, 0x4000));
        assert_eq!(scope.descriptor(0).unwrap().kind, 1);
        assert_eq!(memory.get(scope.lease(0).unwrap().object()).unwrap().kind, Kind::KvBlock);
        assert_eq!(scope.descriptor(2), Err(Error::Invalid));
        assert!(scope.lease(2).is_err());
    }

    #[test]
    fn retire_frees_every_reservation_and_returns_the_slots() {
        let raw = catalogue(&[(0x1000, 0x1000, 0), (0x2000, 0x1000, 2)]);
        let mut memory = memory(&[(0x1000, 0x2000)]);
        let mut slots = [Slot::FREE, Slot::FREE];
        let c = BootCatalogue::parse(&raw, DISK).unwrap();
        let scope = Scope::import(&mut memory, c, &mut slots).ok().unwrap();
        assert_eq!(memory.objects().count(), 2);
        assert_eq!(scope.payload_count(), 0, "neither arena is an internal payload");
        let slots = scope.retire(&mut memory).ok().unwrap();
        assert!(slots.iter().all(|s| s.descriptor.is_none() && s.object.is_none() && s.lease.is_none()));
        assert_eq!(memory.objects().count(), 0);
        // The reservation is gone: the same extents import again.
        assert!(Scope::import(&mut memory, BootCatalogue::parse(&raw, DISK).unwrap(), slots).is_ok());
    }

    #[test]
    fn a_partial_import_returns_the_owner_that_can_roll_it_back() {
        // The second arena is outside the pool, so only the first is imported.
        let raw = catalogue(&[(0x1000, 0x1000, 0), (0x9000, 0x1000, 0)]);
        let mut memory = memory(&[(0x1000, 0x1000)]);
        let mut slots = [Slot::FREE, Slot::FREE];
        let catalogue = BootCatalogue::parse(&raw, DISK).unwrap();
        let (_, scope) = Scope::import(&mut memory, catalogue, &mut slots).err().unwrap();
        assert_eq!((scope.len(), memory.objects().count()), (1, 1));
        let slots = scope.retire(&mut memory).ok().unwrap();
        assert!(slots.iter().all(|s| s.descriptor.is_none() && s.object.is_none() && s.lease.is_none()));
        assert_eq!(memory.objects().count(), 0);
    }

    #[test]
    fn a_payload_load_copies_its_sector_padded_extent_from_the_disk_to_its_ram_object() {
        let raw = sector(&[], (1, 0, 0x2000, 600, 8));
        let mut memory = memory(&[(0x2000, 0x1000)]);
        let disk = Range { address: 0x10_0000, bytes: DISK };
        memory.add_range(Tier::Disk, disk).unwrap();
        let disk = memory.import(Kind::Tensor, Tier::Disk, disk).unwrap();
        let source = memory.pin(disk).unwrap();
        let mut slots = [Slot::FREE];
        let c = BootCatalogue::parse(&raw, DISK).unwrap();
        let scope = Scope::import(&mut memory, c, &mut slots).ok().unwrap();
        assert_eq!(scope.payload_count(), 1);
        // SAFETY: the test posts nothing; the Move is only inspected.
        let load = unsafe { scope.payload(&memory, &source, 0) }.unwrap();
        assert_eq!((load.segment().sector, load.segment().bytes), (8, 600));
        assert_eq!(load.objects(), (source.object(), scope.lease(0).unwrap().object()));
        let crate::engine::Op::Move { plan } = load.node(3).op else { panic!("a load is one Move") };
        // The whole padded sector range is read, starting at the segment's sector.
        let from = plan.object();
        assert_eq!((from.location.tier, from.location.address, from.bytes), (Tier::Disk, 0x10_0000 + 8 * 512, 1024));
        assert_eq!((plan.destination().tier, plan.destination().address), (Tier::Ram, 0x2000));
        assert_eq!((load.node(3).device, load.segment().crc), (3, 0xdead_beef));
        assert_eq!(load.objects().1, scope.lease(0).unwrap().object());
        // An index past the last payload names no descriptor.
        assert!(unsafe { scope.payload(&memory, &source, 1) }.is_err());
    }
}
