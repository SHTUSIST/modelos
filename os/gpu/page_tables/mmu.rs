// SPDX-License-Identifier: MIT
//! Post-boot Blackwell VER3 table access and asynchronous MMU invalidation.
//! The owner borrows the real BAR0 mapping and charged RAM access together;
//! there is no RM call, C callback, allocator, timer or polling loop here.
use super::{Error, Hardware, Location, Tier};
use crate::platform::mmio::Registers;
use core::{
    marker::PhantomData,
    sync::atomic::{fence, Ordering},
};
const WINDOW: usize = 0x700000 / 4;
const PDB_LO: usize = 0xb830a0 / 4;
const PDB_HI: usize = 0xb830a4 / 4;
const INVALIDATE: usize = 0xb830b0 / 4;
const TRIGGER: u32 = 1 << 31;
/// The platform/Memory adapter must resolve only retained table Objects,
/// and publish CPU cache lines in flush.
pub trait Ram {
    fn read(&mut self, address: u64, words: &mut [u64]) -> Result<(), Error>;
    fn write(&mut self, address: u64, words: &[u64]) -> Result<(), Error>;
    fn flush(&mut self) -> Result<(), Error>;
}
pub struct Mmu<'a, R, B> {
    bar: B,
    _lifetime: PhantomData<&'a mut [u32]>,
    ram: R,
    next: u64,
    completed: u64,
}
impl<'a, R: Ram, B: Registers> Mmu<'a, R, B> {
    /// Use the same actual claimed BAR port as bootstrap/GSP without creating
    /// an exclusive mutable slice over MMIO aliases. Refusal returns both ports.
    /// No device write, allocation, root change or new invalidation is posted.
    pub fn inherit_ports(
        mut bar: B,
        ram: R,
    ) -> core::result::Result<Self, (Error, B, R)> {
        let value = match bar.read32(INVALIDATE as u64 * 4) {
            Ok(v) => v,
            Err(_) => return Err((Error::Uncertain, bar, ram)),
        };
        if value & TRIGGER != 0 {
            return Err((Error::Busy, bar, ram));
        }
        Ok(Self {
            bar,
            ram,
            _lifetime: PhantomData,
            next: 0,
            completed: 0,
        })
    }
    pub(crate) fn idle(&mut self) -> bool {
        self.get(INVALIDATE).is_ok_and(|value| value & TRIGGER == 0)
    }
    fn get(&mut self, at: usize) -> Result<u32, Error> {
        self.bar.read32(at as u64 * 4).map_err(|_| Error::Uncertain)
    }
    fn put(&mut self, at: usize, value: u32) -> Result<(), Error> {
        self.bar
            .write32(at as u64 * 4, value)
            .map_err(|_| Error::Uncertain)
    }
    fn invalidate_request(&mut self, root: Location, replay: bool) -> Result<u64, Error> {
        if self.get(INVALIDATE)? & TRIGGER != 0 {
            return Err(Error::Busy);
        }
        let next = self.next + 1;
        self.completed = self.next;
        self.flush()?;
        self.put(
            PDB_LO,
            ((root.address >> 12) as u32) << 4 | if root.tier == Tier::Vram { 0 } else { 2 },
        )?;
        self.put(PDB_HI, (root.address >> 40) as u32)?;
        fence(Ordering::SeqCst);
        // ALL_VA, SYS_MEMBAR, global ACK, all caches/TLBs, TRIGGER.
        self.put(INVALIDATE, 0x800000c1 | if replay { 2 << 3 } else { 0 })?;
        fence(Ordering::SeqCst);
        self.next = next;
        Ok(next)
    }
}
impl<R: Ram, B: Registers> Hardware for Mmu<'_, R, B> {
    type Fence = u64;
    fn read(&mut self, at: Location) -> Result<u64, Error> {
        let mut value = [0];
        self.read_entries(at, &mut value)?;
        Ok(value[0])
    }
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error> {
        self.write_entries(at, &[value])
    }
    fn read_entries(&mut self, at: Location, values: &mut [u64]) -> Result<(), Error> {
        if at.tier == Tier::Ram {
            self.ram.read(at.address, values)
        } else {
            let bytes = unsafe {
                core::slice::from_raw_parts_mut(
                    values.as_mut_ptr().cast::<u8>(),
                    core::mem::size_of_val(values),
                )
            };
            super::super::aperture::read(&mut self.bar, at.address, bytes)
                .map_err(|_| Error::Uncertain)
        }
    }
    fn write_entries(&mut self, at: Location, values: &[u64]) -> Result<(), Error> {
        if at.tier == Tier::Ram {
            self.ram.write(at.address, values)
        } else {
            let bytes = unsafe {
                core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
            };
            super::super::aperture::write(&mut self.bar, at.address, bytes)
                .map_err(|_| Error::Uncertain)
        }
    }
    fn flush(&mut self) -> Result<(), Error> {
        self.ram.flush()?;
        fence(Ordering::SeqCst);
        self.get(WINDOW)?;
        Ok(())
    }
    fn invalidate(&mut self, root: Location) -> Result<u64, Error> {
        self.invalidate_request(root, false)
    }
    /// Fault service calls only after its exact Object placement and PTE writes
    /// complete. This posts replay; only completed(ticket) proves its fence.
    fn replay(&mut self, root: Location) -> Result<u64, Error> {
        self.invalidate_request(root, true)
    }
    fn completed(&mut self, ticket: &u64) -> Result<bool, Error> {
        if *ticket <= self.completed {
            return Ok(true);
        }
        if self.get(INVALIDATE)? & TRIGGER != 0 {
            return Ok(false);
        }
        fence(Ordering::Acquire);
        self.completed = self.next;
        Ok(true)
    }
}

impl<R: Ram, B: Registers> Registers for Mmu<'_, R, B> {
    fn read32(&mut self, offset: u64) -> crate::resources::Result<u32> { self.bar.read32(offset) }
    fn write32(&mut self, offset: u64, value: u32) -> crate::resources::Result<()> { self.bar.write32(offset, value) }
}
