// SPDX-License-Identifier: MIT
//! Blackwell replayable C369 ring1 on the real VF MMU register interface.
//! The MMIO owner is borrowed per action so one GPU owner serializes this with
//! its existing MMU; no second BAR alias, allocation or IRQ owner is introduced.
use super::{
    fault::{self, Fault},
    notification::DmaRing,
};
use crate::platform::mmio::Registers;
use crate::resources::{Error, Result};
use core::sync::atomic::{fence, Ordering};
const LO: u64 = 0xb83020;
const HI: u64 = 0xb83024;
const GET: u64 = 0xb83028;
const PUT: u64 = 0xb8302c;
const SIZE: u64 = 0xb83030;
const ENABLE: u32 = 1 << 31;
const INDEX: u32 = 0xfffff;
/// `MMU_FAULT_STATUS`: bit 30 (BUSY) is clear once the fault unit wrote
/// nothing more. The actual fault producer has then stopped and its preceding
/// DMA writes drained; a work fence is not this proof.
const FAULT_STATUS: u64 = 0xb83094;
fn fault_dma_stopped(io: &mut impl Registers) -> Result<bool> {
    Ok(io.read32(FAULT_STATUS)? & 1 << 30 == 0)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    Disable,
    Drain,
    Configure,
    Live,
    StopDisable,
    StopDrain,
    Stopped,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Pending,
    Live,
    Stopped,
}
pub struct FaultBuffer<'a> {
    ring: DmaRing<'a>,
    address: u64,
    pub(super) stage: Stage,
}
impl<'a> FaultBuffer<'a> {
    /// # Safety
    /// Exclusive inherited ring1 engine/notification ownership, charged coherent
    /// backing mapped in the installed BAR2 VAS and all original channel/context leases.
    /// Caller retains every resource through explicit disable and actual drain,
    /// including faults, timeouts and partial register programming failures.
    pub unsafe fn bind(
        words: &'a mut [[u32; 8]],
        address: u64,
    ) -> Self {
        Self {
            ring: DmaRing::bind(words, 0),
            address,
            stage: Stage::Disable,
        }
    }
    fn disable(&mut self, io: &mut impl Registers) -> Result<()> {
        let size = io.read32(SIZE)?;
        io.write32(SIZE, size & !ENABLE)?;
        if io.read32(SIZE)? & ENABLE != 0 {
            return Err(Error::Uncertain);
        }
        Ok(())
    }
    /// Bounded initialization/stop actions, with no host spin or sleep.
    pub fn progress(&mut self, io: &mut impl Registers) -> Result<Progress> {
        match self.stage {
            Stage::Disable => {
                self.disable(io)?;
                self.stage = Stage::Drain;
            }
            Stage::Drain => {
                if fault_dma_stopped(io)? {
                    self.stage = Stage::Configure;
                }
            }
            Stage::Configure => {
                let get = io.read32(PUT)? & INDEX;
                unsafe {
                    self.ring.reset(get as usize)?;
                }
                // The ring is coherent RAM: a full fence orders its cleared entries
                // before the register writes that hand it to the device.
                fence(Ordering::SeqCst);
                io.write32(HI, (self.address >> 32) as u32)?;
                io.write32(LO, self.address as u32)?; // BAR2 virtual
                io.write32(GET, get)?;
                io.write32(GET, get | 0xc0000000)?;
                let size = self.ring.entries() as u32 | ENABLE;
                io.write32(SIZE, size)?;
                if io.read32(SIZE)? != size {
                    return Err(Error::Uncertain);
                }
                self.stage = Stage::Live;
                return Ok(Progress::Live);
            }
            Stage::Live => return Ok(Progress::Live),
            Stage::StopDisable => {
                self.disable(io)?;
                self.stage = Stage::StopDrain;
            }
            Stage::StopDrain => {
                if fault_dma_stopped(io)? {
                    self.stage = Stage::Stopped;
                    return Ok(Progress::Stopped);
                }
            }
            Stage::Stopped => return Ok(Progress::Stopped),
        }
        Ok(Progress::Pending)
    }
    /// Publish an entry to the owner only after its actual GET acknowledgement.
    /// This acknowledgement alone is not mapping completion or a replay grant.
    pub fn poll(&mut self, io: &mut impl Registers) -> Result<Option<Fault>> {
        if self.stage != Stage::Live {
            return Err(Error::Busy);
        }
        self.ring.take(io, (PUT, GET), (INDEX, 1 << 30, 1 << 31), |words| Ok(fault::decode(words)))
    }
    pub fn stop(&mut self, io: &mut impl Registers) -> Result<Progress> {
        if !matches!(
            self.stage,
            Stage::StopDisable | Stage::StopDrain | Stage::Stopped
        ) {
            self.stage = Stage::StopDisable;
        }
        self.progress(io)
    }
    pub fn release(self) -> core::result::Result<&'a mut [[u32; 8]], Self> {
        if self.stage == Stage::Stopped {
            Ok(self.ring.into_storage())
        } else {
            Err(self)
        }
    }
}
#[cfg(test)]
#[path = "fault_buffer_tests.rs"]
mod tests;
