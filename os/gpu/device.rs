// SPDX-License-Identifier: MIT
//! Claim the Program's actual PCI function, size its BARs with decoding off,
//! and map registers UC and BAR1 WC through the retained CPU MMIO mapper.
use crate::pci;
use crate::platform::mmio::{self, Cache, Mapping};
use crate::{
    gpu::{
        bootstrap::{
            execution::Program,
            hardware::{self, Facts},
            ports::{Bar, Pci},
        },
        Error, Result,
    },
    resources::{self, Range},
};
use core::{
    cell::UnsafeCell,
    sync::atomic::{AtomicBool, Ordering},
};
// One physical GPU/reset owner in this boot. Intentionally never released by
// Drop or an error: only a future actual reset/drain handoff can retire it.
static CLAIMED: AtomicBool = AtomicBool::new(false);
/// Retained original failure owner, including every successful MMIO mapping.
/// No destructor reenables decode, clears the global claim or frees resources.
#[must_use = "Retain failure ownership until actual GPU reset or reboot"]
pub struct Failure {
    /// Admission or config/mapping failure; never an implicit completion.
    pub error: Error,
    /// Exact mapper failure when present, without losing its uncertainty class.
    pub mapping_error: Option<resources::Error>,
    /// None only if refusal occurred before the actual claim was acquired.
    pub claim: Option<Claim>,
}
/// Actual exclusive function claim. The six BAR slots are PCI header geometry.
/// Page-table owners are held by the same permanent platform MMIO mechanism.
#[must_use = "Retain PCI and MMIO ownership through all DMA readers or actual reset"]
pub struct Claim {
    facts: Facts,
    resources: [Option<Range>; 6],
    mappings: [Option<Mapping>; 6],
    original_command: u16,
    enabled: bool,
}
impl Claim {
    /// Read back the exact actual identity BEFORE selecting the claim, then
    /// disable decode/master, probe BARs and map required register/BAR1 windows.
    /// # Safety
    /// BSP/owner only after original firmware/previous DMA has actually been
    /// quiesced. PCI configuration cycles are exclusive across the machine;
    /// no other BAR aliases/readers or GPU/reset owner remain. RAM E820 and
    /// canonical ObjectMemory/PAT/core rendezvous have already been initialized.
    /// This function does not make any of those proofs from metadata.
    pub unsafe fn for_program(program: &Program<'_>) -> core::result::Result<Self, Failure> {
        Self::acquire(program, None)
    }
    unsafe fn acquire(
        program: &Program<'_>, warm: Option<&WarmGpu>,
    ) -> core::result::Result<Self, Failure> {
        let before = |error| Failure {
            error,
            mapping_error: None,
            claim: None,
        };
        let facts = program.hardware().ok_or_else(|| before(Error::Missing))?;
        let actual = pci::config_read(facts.bdf(), 0);
        if actual as u16 == 0xffff {
            return Err(before(Error::Missing));
        }
        if actual != facts.identity() || (pci::config_byte(facts.bdf(), 0x0e) & 0x7f) != 0 {
            return Err(before(Error::Invalid));
        }
        CLAIMED
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| before(Error::Busy))?;
        let mut claim = Self {
            facts,
            resources: [None; 6],
            mappings: core::array::from_fn(|_| None),
            original_command: pci::config_read(facts.bdf(), 4) as u16,
            enabled: false,
        };
        let result = match warm {
            None => claim.prepare(program),
            Some(record) => claim.adopt(program, record),
        };
        match result {
            Ok(()) => Ok(claim),
            Err((error, mapping_error)) => Err(Failure {
                error,
                mapping_error,
                claim: Some(claim),
            }),
        }
    }
    unsafe fn prepare(
        &mut self,
        program: &Program<'_>,
    ) -> core::result::Result<(), (Error, Option<resources::Error>)> {
        let invalid = || (Error::Invalid, None);
        let bdf = self.facts.bdf();
        pci::command(bdf, 0, 7);
        if pci::config_read(bdf, 4) & 7 != 0 {
            return Err(invalid());
        }
        let mut i = 0;
        while i < 6 {
            let low = pci::config_read(bdf, 16 + i * 4);
            if low == 0 || low & 1 != 0 {
                i += 1;
                continue;
            }
            let wide = match (low >> 1) & 3 {
                0 => false,
                2 if i < 5 => true,
                _ => return Err(invalid()),
            };
            let (base, bytes) = pci::bar(bdf, i).ok_or_else(invalid)?;
            self.resources[i as usize] = Some(Range {
                address: base,
                bytes,
            });
            // The high half of a 64-bit BAR is never probed as a second BAR.
            i += if wide { 2 } else { 1 };
        }
        self.map_windows(program)?;
        // Preserve all other command bits. Actual readback precedes any port
        // exposure; a possible write failure retains the same Claim on error.
        pci::Write::new(bdf, 4, 2, (self.original_command | 6) as u32)
            .map_err(|e| (Error::Invalid, Some(e)))?
            .issue();
        if pci::config_read(bdf, 4) as u16 != self.original_command | 6 {
            return Err(invalid());
        }
        self.enabled = true;
        Ok(())
    }
    // The active GSP must keep DMA enabled. Read the original configuration
    // and borrow the predecessor's sizes. Never write PCI command or probe BARs.
    unsafe fn adopt(
        &mut self, program: &Program<'_>, record: &WarmGpu,
    ) -> core::result::Result<(), (Error, Option<resources::Error>)> {
        let bdf = self.facts.bdf();
        record.validate_pci(bdf, self.facts.identity(), self.original_command,
            Self::bar_config(bdf)).map_err(|e| (e, None))?;
        self.resources = record.bars.map(|[address, bytes]| (bytes != 0).then_some(Range { address, bytes }));
        self.map_windows(program)?;
        self.enabled = true;
        Ok(())
    }
    unsafe fn map_windows(
        &mut self, program: &Program<'_>,
    ) -> core::result::Result<(), (Error, Option<resources::Error>)> {
        let windows = hardware::windows(program, self.resources).map_err(|e| (e, None))?;
        for (i, window) in windows.into_iter().enumerate() {
            if let Some(r) = window {
                let cache = if i == 1 { Cache::WriteCombining } else { Cache::Uncached };
                let mapping = mmio::map_resource(r.address, r.bytes, cache)
                    .map_err(|e| (Error::Busy, Some(e)))?;
                self.mappings[i] = Some(mapping);
            }
        }
        Ok(())
    }
    /// Immutable original hardware facts, checked against actual PCI identity.
    pub fn facts(&self) -> Facts {
        self.facts
    }
    /// Actual physical parent BAR; a 64-bit high word returns None.
    pub fn resource(&self, index: usize) -> Option<Range> {
        self.resources.get(index).copied().flatten()
    }
    /// Borrow the SAME retained UC CPU alias, never a new raw direct-map guess.
    /// The borrow keeps the Claim live through Executor/Channel users.
    pub fn bar(&self, index: usize) -> Result<Bar<'_>> {
        if !self.enabled {
            return Err(Error::Busy);
        }
        let mapping = self
            .mappings
            .get(index)
            .and_then(|m| m.as_ref())
            .ok_or(Error::Missing)?;
        let range = mapping.physical();
        let bytes = usize::try_from(range.bytes).map_err(|_| Error::Bounds)?;
        let cells = unsafe {
            core::slice::from_raw_parts(mapping.pointer().cast::<UnsafeCell<u8>>(), bytes)
        };
        Ok(unsafe { Bar::after_mapping(range.address, cells) })
    }
    /// Resolve an original channel doorbell through this SAME retained UC
    /// mapping. No guessed direct-map pointer or independent BAR mapping.
    /// # Safety
    /// Actual bootstrap fenced, and the one channel owner serializes posts.
    pub(super) unsafe fn doorbell(&self, wanted: Range) -> Result<Bar<'_>> {
        for (index, mapping) in self.mappings.iter().enumerate() {
            if mapping.as_ref().is_some_and(|mapping|
                mapping.cache() == Cache::Uncached
                    && mapping.physical().contains(wanted.address, wanted.bytes))
            {
                return self.bar(index);
            }
        }
        Err(Error::Missing)
    }
    /// Exact-width config adapter tied to this same claimed function lifetime.
    pub fn configuration(&self) -> Result<Configuration<'_>> {
        if !self.enabled {
            return Err(Error::Busy);
        }
        Ok(Configuration { claim: self })
    }
}
/// PCI writes from the bootstrap executor, serialized by its original owner.
pub struct Configuration<'a> {
    claim: &'a Claim,
}
unsafe impl Pci for Configuration<'_> {
    fn admit(&self, bdf: u64, offset: u64, width: u64) -> Result<()> {
        if !self.claim.enabled || bdf != self.claim.facts.bdf() as u64 {
            return Err(Error::Invalid);
        }
        let offset = u16::try_from(offset).map_err(|_| Error::Bounds)?;
        let width = u8::try_from(width).map_err(|_| Error::Bounds)?;
        pci::Write::new(bdf as u32, offset, width, 0)
            .map(|_| ())
            .map_err(|_| Error::Invalid)
    }
    fn write(&mut self, bdf: u64, offset: u64, width: u64, value: u64) -> Result<()> {
        self.admit(bdf, offset, width)?;
        let value = u32::try_from(value).map_err(|_| Error::Bounds)?;
        let write = pci::Write::new(bdf as u32, offset as u16, width as u8, value)
            .map_err(|_| Error::Invalid)?;
        // The Pci trait's unsafe contract is discharged by Claim::for_program.
        // No RMW or widening of the original operation occurs here.
        unsafe {
            write.issue();
        }
        Ok(())
    }
}

mod restore;
mod warm;
pub use warm::WarmGpu;
/// Actual system/PCI/RTC bootstrap resource producer over the existing Step.
pub use restore::{Checkpoint, Restore};

pub mod events;
/// `Op::Move` on a channel's copy engine, over the owner's COPY operands.
pub mod mover;
pub(crate) mod kv_move;
/// Actual private domain and original Memory/PTE resource ownership.
pub mod space;

/// Charged one-time handoff of the actual original compute/copy channel set.
pub mod channels;

/// Original access-counter clear Step over a retained native channel.
pub(crate) mod counter_clear;
pub(crate) mod slots;

#[cfg(test)]
mod warm_tests {
    use super::*;
    #[test]
    fn replacement_requires_the_original_live_pci_function_and_apertures() {
        let mut saved = WarmGpu { bdf: 8, identity: 0x123410de,
            config: [0x80000000, 0xc, 0x10, 0, 0, 0], ..Default::default() };
        saved.bars[0] = [0x80000000, 1 << 24];
        saved.bars[1] = [0x1000000000, 1 << 35];
        let check = |id, command, bars| saved.validate_pci(8, id, command, bars);
        assert!(check(saved.identity, 6, saved.config).is_ok());
        assert!(check(saved.identity ^ 1, 6, saved.config).is_err());
        assert!(check(saved.identity, 2, saved.config).is_err());
        let mut moved = saved.config;
        moved[2] += 1;
        assert!(check(saved.identity, 6, moved).is_err());
        let mut data = [0u64; 1024];
        saved.write(&mut data).unwrap();
        assert_eq!(WarmGpu::read(&data), Ok(saved));
        data[0] ^= 1;
        assert!(WarmGpu::read(&data).is_err());
    }
}
