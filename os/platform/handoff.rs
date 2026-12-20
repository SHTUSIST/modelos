// SPDX-License-Identifier: MIT
//! Handoff for a trusted image in the same guest. Only fixed-width values
//! cross the jump. Pins, Object IDs and CPU aliases belong to one boot.
use super::{envelope, objects};
use crate::{
    image::{boot_memory, BootCatalogue, BootRamSource},
    memory::{CoherentRam, Kind, Lease, MemoryRegion, ObjectMemory, Range, Tier},
    Error, Result,
};
use core::{mem::size_of, ptr};

// The tail after Linux's EDD buffer is reserved in the loader's zero page.
// A second word distinguishes a torn handoff from an ordinary cold boot.
const TAG: usize = 0xf00;
const MAGIC: [u8; 8] = *b"MOSWARM1";
const VERSION: u64 = 2;
// Keep the wire geometry independent of Rust's allocator metadata sizes.
const FIXED_RANGES: usize = 4096;
const _: () = assert!(objects::RANGES <= FIXED_RANGES);

#[derive(PartialEq, Eq)]
#[repr(C)]
struct FixedRam {
    range: Range,
    kind: u32,
    // Zero denotes an arena. A payload names its one-based segment index.
    source: u32,
}

impl FixedRam {
    fn from_catalogue(catalogue: &BootCatalogue<'_>, index: usize) -> Result<Self> {
        let row = catalogue.ram(index)?;
        let source = match row.source {
            BootRamSource::Arena(_) => 0,
            BootRamSource::Segment(i) => i.checked_add(1).ok_or(Error::Invalid)?,
        };
        Ok(Self { range: row.range, kind: row.kind, source })
    }
}

/// A page-aligned RAM object. Page zero remains the architectural parameter
/// page. The GPU and weight owners define the formats of their own words.
#[repr(C, align(4096))]
pub struct Record {
    page: [u8; 4096],
    version: u64,
    bytes: u64,
    physical: u64,
    generation: u64,
    ticks: u64,
    count: u64,
    rows: [FixedRam; FIXED_RANGES],
    /// Device state after the last completed submission.
    pub gpu: [u64; 1024],
    /// Placement and source information for retained native weights.
    pub weights: [u64; 65536],
}

impl Record {
    /// Pass this physical address unchanged as the successor's zero page.
    pub fn boot_params(&self) -> u64 { self.physical }

    /// The live record is excluded from every image load.
    pub fn range(&self) -> Range {
        Range { address: self.physical, bytes: size_of::<Self>() as u64 }
    }

    /// Number of replacements since the initial boot, including this one.
    pub fn generation(&self) -> u64 { self.generation }

    fn populate(
        &mut self, physical: u64, page: &[u8; 4096], generation: u64, ticks: u64,
        catalogue: Option<&BootCatalogue<'_>>,
    ) -> Result<()> {
        self.page.copy_from_slice(page);
        self.page[TAG..TAG + 8].copy_from_slice(&MAGIC);
        self.page[TAG + 8..TAG + 16].copy_from_slice(&(!u64::from_le_bytes(MAGIC)).to_le_bytes());
        self.version = VERSION;
        self.bytes = size_of::<Self>() as u64;
        self.physical = physical;
        self.generation = generation;
        self.ticks = ticks;
        self.count = 0;
        if let Some(catalogue) = catalogue {
            let count = catalogue.ram_count();
            for (i, row) in self.rows.get_mut(..count).ok_or(Error::Capacity)?.iter_mut().enumerate() {
                *row = FixedRam::from_catalogue(catalogue, i)?;
            }
            self.count = count as u64;
        }
        self.validate(physical)
    }

    fn verify_catalogue(&self, catalogue: &BootCatalogue<'_>) -> Result<()> {
        if self.count != catalogue.ram_count() as u64 { return Err(Error::Invalid); }
        for (i, row) in self.rows[..self.count as usize].iter().enumerate() {
            if *row != FixedRam::from_catalogue(catalogue, i)? { return Err(Error::Invalid); }
        }
        Ok(())
    }

    fn validate(&self, physical: u64) -> Result<()> {
        if !marked(&self.page)? || self.version != VERSION || self.bytes != size_of::<Self>() as u64
            || self.physical != physical || physical & 4095 != 0 || self.generation == 0
            || !(1_000_000..=u64::MAX / 1_000_000_000).contains(&self.ticks)
            || self.count > FIXED_RANGES as u64 {
            return Err(Error::Invalid);
        }
        self.range().end()?;
        for (i, row) in self.rows[..self.count as usize].iter().enumerate() {
            row.range.end()?;
            boot_memory::kind(row.kind)?;
            if row.range.overlaps(self.range())
                || self.rows[..i].iter().any(|other| row.range.overlaps(other.range)) {
                return Err(Error::Invalid);
            }
        }
        Ok(())
    }

    fn reserve<const O: usize, const R: usize>(
        &self, memory: &mut ObjectMemory<O, R>, pins: &mut [Option<Lease>],
    ) -> Result<()> {
        for (i, row) in self.rows[..self.count as usize].iter().enumerate() {
            let pin = pins.get_mut(i).ok_or(Error::Capacity)?;
            let id = memory.import(boot_memory::kind(row.kind)?, Tier::Ram, row.range)?;
            *pin = Some(memory.pin(id)?);
        }
        Ok(())
    }
}

fn marked(page: &[u8; 4096]) -> Result<bool> {
    let tag = page[TAG..TAG + 8] == MAGIC;
    let inverse = page[TAG + 8..TAG + 16] == (!u64::from_le_bytes(MAGIC)).to_le_bytes();
    if tag != inverse { return Err(Error::Invalid); }
    Ok(tag)
}

// The sole boot core owns each of these for the entire boot. Preparing a
// second candidate after refusal reuses the same outgoing allocation.
static mut IN: Option<MemoryRegion<CoherentRam>> = None;
static mut OUT: Option<MemoryRegion<CoherentRam>> = None;
static mut PINS: [Option<Lease>; FIXED_RANGES] = [const { None }; FIXED_RANGES];

/// The immutable state supplied by the predecessor, absent on cold boots.
///
/// # Safety
/// Only on the serialized owner after RAM admission. Never during admission.
pub unsafe fn incoming() -> Option<&'static Record> {
    (&*ptr::addr_of!(IN)).as_ref().map(|region| &*region.pointer().cast::<Record>())
}

/// Stage the next parameter page and fixed System RAM catalogue. Device and
/// weight owners fill their words after draining, before the final jump.
///
/// # Safety
/// Only the serialized owner, with the current System catalogue. The caller
/// must release all references to an earlier candidate before retrying.
pub unsafe fn prepare(catalogue: Option<&BootCatalogue<'_>>) -> Result<&'static mut Record> {
    let page = envelope::boot_params().cast::<[u8; 4096]>().as_ref().ok_or(Error::State)?;
    let slot = &mut *ptr::addr_of_mut!(OUT);
    if slot.is_none() {
        *slot = Some(MemoryRegion::allocate(Kind::Program, size_of::<Record>() as u64, 4096)?);
    }
    let region = slot.as_ref().unwrap();
    let next = incoming().map_or(0, Record::generation).checked_add(1).ok_or(Error::Capacity)?;
    let target = region.pointer().cast::<Record>();
    target.write_bytes(0, 1);
    let record = &mut *target;
    record.populate(region.address(), page, next, envelope::ticks_per_second(), catalogue)?;
    Ok(record)
}

/// Only the BSP, after E820 admission and before the first allocation. Even
/// a malformed record is never treated as a fresh hardware boot.
pub(super) unsafe fn admit(physical: u64) -> Result<()> {
    let page = &*envelope::boot_params().cast::<[u8; 4096]>();
    if !marked(page)? { return Ok(()); }
    if physical & 4095 != 0 { return Err(Error::Invalid); }
    // Check containment in usable, non-kernel memory before reading beyond
    // the loader page. A partial admission failure terminates this boot.
    let range = Range { address: physical, bytes: size_of::<Record>() as u64 };
    let id = objects::with_memory(|m| m.import(Kind::Program, Tier::Ram, range))?;
    let region = MemoryRegion::from_object(id)?;
    let record = &*region.pointer().cast::<Record>();
    record.validate(physical)?;
    objects::with_memory(|m| record.reserve(m, &mut *ptr::addr_of_mut!(PINS)))?;
    envelope::set_ticks_per_second(record.ticks);
    IN = Some(region);
    Ok(())
}

/// Only System admission borrows the original pins, once on the boot core.
pub(super) unsafe fn take_reservations(catalogue: &BootCatalogue<'_>) -> Result<Option<&'static mut [Option<Lease>]>> {
    let Some(record) = incoming() else { return Ok(None) };
    record.verify_catalogue(catalogue)?;
    Ok(Some(&mut (&mut *ptr::addr_of_mut!(PINS))[..record.count as usize]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn warm_boot_excludes_live_arenas_and_padded_payloads_until_system_import() {
        let _pool = objects::HostPool::new(1 << 20);
        let region = unsafe { MemoryRegion::allocate_ram(Kind::Program, size_of::<Record>() as u64, 4096) }.unwrap();
        let record = unsafe { &mut *region.pointer().cast::<Record>() };
        let at = region.address();
        assert!(record.populate(at, &[0; 4096], 1, 0, None).is_err());
        let raw = boot_memory::tests::sector(&[(4096, 4096, 4)], (1, 0, 8192, 600, 8));
        let c = BootCatalogue::parse(&raw, 1 << 20).unwrap();
        record.populate(at, &[0; 4096], 2, 3_000_000_000, Some(&c)).unwrap();
        assert_eq!((record.generation(), record.ticks), (2, 3_000_000_000));
        let mut m = ObjectMemory::<4, 4>::new(1);
        m.add_range(Tier::Ram, Range { address: 4096, bytes: 12288 }).unwrap();
        let mut pins = [None, None];
        record.reserve(&mut m, &mut pins).unwrap();
        let heap = m.allocate(Kind::Program, Tier::Ram, 4096, 4096).unwrap();
        assert_eq!(m.get(heap).unwrap().location.address, 12288, "the first heap extent must skip the padded payload");
        assert_eq!(m.get(pins[1].as_ref().unwrap().object()).unwrap().bytes, 1024);
        record.verify_catalogue(&c).unwrap();
        record.rows[1].source = 0;
        assert!(record.verify_catalogue(&c).is_err());
        record.rows[1].source = 1;
        assert_eq!(m.free(pins[0].as_ref().unwrap().object()), Err(crate::memory::Error::Busy));
        let mut slots = [boot_memory::Slot::FREE, boot_memory::Slot::FREE];
        let scope = boot_memory::Scope::import_retained(&mut m, c, &mut slots, Some(&mut pins)).ok().unwrap();
        assert_eq!((scope.payload_count(), m.occupancy().0), (1, 3));
        for address in [at, 4096, u64::MAX] {
            record.rows[1].range = Range { address, bytes: 4096 };
            assert!(record.validate(at).is_err());
        }
        record.count = 1;
        record.page[TAG] ^= 1;
        assert!(record.validate(at).is_err());
    }
}
