// SPDX-License-Identifier: MIT
//! Transfer only a fully drained GPU between trusted images in the same VM.
//! No Rust references, BAR aliases or previous owner's allocations cross over.
use super::{Claim, Restore};
use crate::{
    disk::BlockQueue,
    gpu::{bootstrap::execution::GpuResume, Error, Result},
    pci,
};
use core::mem::{align_of, size_of};

/// Header and fixed-width device data following the outer handoff record.
/// Bootstrap identity is the catalogue's existing location, size and CRC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct WarmGpu {
    pub(super) bdf: u32,
    pub(super) identity: u32,
    pub(super) config: [u32; 6],
    pub(super) bars: [[u64; 2]; 6],
    pub(super) bootstrap: [u64; 5],
    pub(super) resume: GpuResume,
}
const VERSION: u64 = u64::from_le_bytes(*b"MOSGPU01");
const WORDS: usize = size_of::<WarmGpu>() / 8;
const _: () = {
    // Only full words may be copied into the integer handoff array.
    assert!(align_of::<WarmGpu>() == 8 && size_of::<WarmGpu>() == 664);
    assert!(size_of::<GpuResume>() == 496);
};

impl WarmGpu {
    /// Publish a complete device record into the outer handoff storage.
    pub fn write(&self, out: &mut [u64]) -> Result<()> {
        let words = out.get_mut(..WORDS + 1).ok_or(Error::Bounds)?;
        // repr(C), only integers and arrays, with no padding.
        unsafe {
            words.as_mut_ptr().add(1).cast::<Self>().write(*self);
        }
        words[0] = VERSION;
        Ok(())
    }
    /// Decode the trusted predecessor's in-RAM record. Device-dependent
    /// checks still happen when claiming the live function and channels.
    pub fn read(input: &[u64]) -> Result<Self> {
        let words = input.get(..WORDS + 1).ok_or(Error::Bounds)?;
        if words[0] != VERSION {
            return Err(Error::Invalid);
        }
        Ok(unsafe { words.as_ptr().add(1).cast::<Self>().read() })
    }
    pub(super) fn validate_pci(
        &self,
        bdf: u32,
        id: u32,
        command: u16,
        config: [u32; 6],
    ) -> Result<()> {
        if self.identity != id
            || self.bdf != bdf
            || id as u16 == 0xffff
            || command == u16::MAX
            || command & 6 != 6
            || config != self.config
        {
            return Err(Error::Invalid);
        }
        let mut i = 0;
        while i < 6 {
            let low = config[i];
            let [address, bytes] = self.bars[i];
            if low == 0 || low & 1 != 0 {
                if [address, bytes] != [0, 0] {
                    return Err(Error::Invalid);
                }
                i += 1;
                continue;
            }
            let high = match (low >> 1) & 3 {
                0 => 0,
                2 if i < 5 && self.bars[i + 1] == [0, 0] => {
                    i += 1;
                    u64::from(config[i]) << 32
                }
                _ => return Err(Error::Invalid),
            };
            if !bytes.is_power_of_two()
                || bytes < 4096
                || address & (bytes - 1) != 0
                || address == 0
                || address != high | u64::from(low & !15)
            {
                return Err(Error::Invalid);
            }
            i += 1;
        }
        Ok(())
    }
}

impl Claim {
    pub(super) unsafe fn bar_config(bdf: u32) -> [u32; 6] {
        core::array::from_fn(|i| pci::config_read(bdf, 16 + 4 * i as u8))
    }
}

impl<'a, S: BlockQueue> Restore<'a, S> {
    pub(super) fn bootstrap_id(&self) -> Result<[u64; 5]> {
        let segment = self
            .initialized
            .owner
            .parts
            .scope
            .catalogue()
            .bootstrap()
            .map_err(|_| Error::Invalid)?;
        Ok([
            segment.device as u64,
            segment.sector,
            segment.bytes,
            segment.physical,
            segment.crc as u64,
        ])
    }
    /// Seal the currently live producer positions only after every shared
    /// view has collected every GPU release and the three VAS roots are safe.
    /// Busy requires another frozen pass. All other errors require cold reset.
    /// # Safety
    /// Sole BSP user of these exact owners. Stop model work, disk/peer DMA,
    /// event service and all other device access before the first call. Keep
    /// the guest frozen and all memory pinned until transfer or actual reset.
    pub unsafe fn export_warm(
        &mut self,
        channels: &super::channels::Channels<'a>,
        space: &mut super::space::Space<'a>,
    ) -> Result<WarmGpu> {
        let resume = self.checkpoint(channels)?.0;
        let claim = self.claim.ok_or(Error::Missing)?;
        let bdf = claim.facts.bdf();
        let record = WarmGpu {
            bdf,
            identity: claim.facts.identity(),
            config: Claim::bar_config(bdf),
            bars: claim
                .resources
                .map(|bar| bar.map_or([0, 0], |r| [r.address, r.bytes])),
            bootstrap: self.bootstrap_id()?,
            resume,
        };
        record.validate_pci(
            bdf,
            pci::config_read(bdf, 0),
            pci::config_read(bdf, 4) as u16,
            record.config,
        )?;
        if !space.retire()? {
            return Err(Error::Busy);
        }
        Ok(record)
    }
}
