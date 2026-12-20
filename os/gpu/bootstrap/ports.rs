// SPDX-License-Identifier: MIT
//! Actual retained physical aliases for bootstrap. No allocation or discovery:
//! the platform imports/pins original RAM and maps the actual PCI BARs first.
//! GSP publishes through the ONE existing Queue; VRAM shares the MMU aperture.
use super::{
    execution::{Hardware, Space},
    Ram,
};
use crate::{
    gpu::{
        gsp::{Frame, Queue, Received},
        Error, Result,
    },
    platform::mmio::{Mmio, Registers},
    resources::{self, Range},
};
use core::{
    cell::{RefCell, UnsafeCell},
    ptr,
    sync::atomic::{fence, Ordering},
};
/// The original actual PCI BAR resource and its retained uncached CPU alias.
/// It does not assert GPU bootstrap completion or grant peer/P2P access.
pub struct Bar<'a> {
    pub(super) physical: Range,
    pub(super) cpu: &'a [UnsafeCell<u8>],
}
impl<'a> Bar<'a> {
    /// # Safety
    /// physical and cpu are the SAME actual claimed PCI resource with strong
    /// uncached MMIO attributes. The mapping/resource owner stays alive and
    /// excludes unrelated BAR/selector/config writers through drain/reset.
    pub unsafe fn after_mapping(physical: u64, cpu: &'a [UnsafeCell<u8>]) -> Self {
        Self {
            physical: Range {
                address: physical,
                bytes: cpu.len() as u64,
            },
            cpu,
        }
    }
    /// Actual BAR range; no RAM ownership may be inferred from its integers.
    pub fn physical(&self) -> Range {
        self.physical
    }
    /// Borrow this same BAR's cells as the sole GSP/register port. RefCell at
    /// the caller serializes these shared cells across executor and Queue.
    pub fn mmio(&self) -> Result<Mmio<'_>> {
        Ok(unsafe { Mmio::bind(self.cpu.as_ptr() as *mut u8, self.cpu.len())? })
    }
    fn raw(&self, address: u64) -> *mut u8 {
        unsafe {
            self.cpu
                .as_ptr()
                .cast::<u8>()
                .cast_mut()
                .add((address - self.physical.address) as usize)
        }
    }
    fn read(&self, address: u64, out: &mut [u8], direct: bool) -> Result<()> {
        let p = self.raw(address);
        if direct {
            unsafe {
                match out.len() {
                    1 => out[0] = ptr::read_volatile(p),
                    2 => out.copy_from_slice(&ptr::read_volatile(p.cast::<u16>()).to_le_bytes()),
                    4 => out.copy_from_slice(&ptr::read_volatile(p.cast::<u32>()).to_le_bytes()),
                    8 => out.copy_from_slice(&ptr::read_volatile(p.cast::<u64>()).to_le_bytes()),
                    _ => return Err(Error::Invalid),
                }
            }
        } else {
            for (i, v) in out.iter_mut().enumerate() {
                *v = unsafe { ptr::read_volatile(p.add(i)) };
            }
        }
        Ok(())
    }
    fn write(&self, address: u64, b: &[u8], direct: bool) -> Result<()> {
        let p = self.raw(address);
        if direct {
            unsafe {
                match b.len() {
                    1 => ptr::write_volatile(p, b[0]),
                    2 => ptr::write_volatile(
                        p.cast::<u16>(),
                        u16::from_le_bytes(b.try_into().unwrap()),
                    ),
                    4 => ptr::write_volatile(
                        p.cast::<u32>(),
                        u32::from_le_bytes(b.try_into().unwrap()),
                    ),
                    8 => ptr::write_volatile(
                        p.cast::<u64>(),
                        u64::from_le_bytes(b.try_into().unwrap()),
                    ),
                    _ => return Err(Error::Invalid),
                }
            }
        } else {
            for (i, v) in b.iter().enumerate() {
                unsafe { ptr::write_volatile(p.add(i), *v) }
            }
        }
        fence(Ordering::SeqCst);
        Ok(())
    }
}
/// Actual wall-clock provider, not boot-relative TSC elapsed or captured time.
/// # Safety
/// Return a live system real-time nanosecond sample. An unavailable/uncertain
/// clock returns an error. Retain its actual hardware/timekeeping owner.
pub unsafe trait Clock {
    fn realtime_ns(&mut self) -> Result<u64>;
}
/// Actual claimed PCI function, using its platform's ONE config mechanism.
/// # Safety
/// Metadata admission enforces actual BDF/range/width. Writes issue exact-width
/// config cycles (no read-modify-write of W1C status), bounded and serialized.
pub unsafe trait Pci {
    fn admit(&self, bdf: u64, offset: u64, width: u64) -> Result<()>;
    fn write(&mut self, bdf: u64, offset: u64, width: u64, value: u64) -> Result<()>;
}
/// Same retained serialized BAR register port used by GSP and MMU.
pub struct Shared<'a>(pub(super) &'a RefCell<Mmio<'a>>);
impl Registers for Shared<'_> {
    fn read32(&mut self, a: u64) -> resources::Result<u32> {
        self.0
            .try_borrow_mut()
            .map_err(|_| resources::Error::Busy)?
            .read32(a)
    }
    fn write32(&mut self, a: u64, v: u32) -> resources::Result<()> {
        self.0
            .try_borrow_mut()
            .map_err(|_| resources::Error::Busy)?
            .write32(a, v)
    }
}
/// One real mapped bootstrap hardware owner. RAM pins, PCI claims, BAR aliases,
/// clocks and scratch remain outside any allocator/transport duplication.
#[must_use = "Retain actual aliases and firmware DMA storage through reset/drain"]
pub struct Mapped<'a> {
    pub(super) bar: &'a RefCell<Mmio<'a>>,
    bars: &'a [Bar<'a>],
    pub(super) ram: &'a [Ram<'a>],
    clock: &'a mut dyn Clock,
    pci: &'a mut dyn Pci,
    queue: Option<Queue<'a, Shared<'a>>>,
    /// Host GSP (tx, rx) the queue binds at: (0, 0) on the ring the tape
    /// initialized, or a predecessor's recorded cursors (`resume_at`).
    at: (u32, u32),
    pub(super) mmu_taken: bool,
}
impl<'a> Mapped<'a> {
    /// # Safety
    /// All inputs belong to the SAME actual GPU's current exclusive reset/
    /// bring-up owner. RAM is imported/pinned in the SAME ObjectMemory, coherent
    /// aliases are current and kernel-free. BAR0 is the same actual device BAR
    /// among bars; no concurrent selector/GSP/config submitter exists. Initial
    /// queue CPU writes precede firmware use; later CPU writes never overwrite
    /// its live ring. No resource may be freed/moved even if execution errors.
    pub unsafe fn after_resources(
        bar: &'a RefCell<Mmio<'a>>,
        bars: &'a [Bar<'a>],
        ram: &'a [Ram<'a>],
        clock: &'a mut dyn Clock,
        pci: &'a mut dyn Pci,
    ) -> Self {
        Self {
            bar,
            bars,
            ram,
            clock,
            pci,
            queue: None,
            at: (0, 0),
            mmu_taken: false,
        }
    }
    /// Bind the GSP queue at a predecessor's host cursors instead of (0, 0),
    /// so a resumed `Booted` continues the ring where it stopped.
    /// # Safety
    /// `tx` and `rx` are the cursors that predecessor last published on
    /// this same ring, and nothing has posted or received on it since.
    pub unsafe fn resume_at(mut self, tx: u32, rx: u32) -> Self {
        self.at = (tx, rx);
        self
    }
    fn ram(&self, a: u64, n: u64) -> Result<&Ram<'a>> {
        self.ram
            .iter()
            .find(|r| r.physical().contains(a, n))
            .ok_or(Error::Missing)
    }
    fn bar_at(&self, a: u64, n: u64) -> Result<&Bar<'a>> {
        self.bars
            .iter()
            .find(|b| b.physical.contains(a, n))
            .ok_or(Error::Missing)
    }
    pub(super) fn positions(&self, address: u64) -> Result<(u32, u32)> {
        let queue = self.queue.as_ref().ok_or(Error::Missing)?;
        if queue.physical() != address { return Err(Error::Invalid); }
        Ok(queue.positions())
    }
    /// Verify both directions of the retained ring before any control post.
    pub(super) fn verify_resume(&mut self, address: u64, tx: u32, rx: u32) -> Result<()> {
        if self.queue.is_some() || self.at != (tx, rx) { return Err(Error::Invalid); }
        self.queue = Some(self.bind(address, tx, rx)?);
        Ok(())
    }
    /// Stage a fresh binding using the live queue's own cursors. No writes
    /// or ownership changes until all four registers have been checked.
    pub(super) fn rebind(&mut self, address: u64) -> Result<()> {
        let (tx, rx) = self.positions(address)?;
        let queue = self.bind(address, tx, rx)?;
        self.queue = Some(queue);
        Ok(())
    }
    fn bind(&self, address: u64, tx: u32, rx: u32) -> Result<Queue<'a, Shared<'a>>> {
        let ram = self.ram(address, crate::gpu::gsp::RING_BYTES as u64)?;
        let offset = (address - ram.physical().address) as usize;
        // The one serialized port retains this pin. Binding reads MMIO
        // only, so a failed attempt leaves its previous queue usable.
        unsafe { Queue::after_ring_init(Ram { ..*ram }, Shared(self.bar), offset, tx, rx) }
            .map_err(|(e, _, _)| e)
    }
    fn queue(&mut self, address: u64) -> Result<&mut Queue<'a, Shared<'a>>> {
        if self.queue.is_none() {
            self.queue = Some(self.bind(address, self.at.0, self.at.1)?);
        }
        let q = self.queue.as_mut().unwrap();
        if q.physical() != address {
            return Err(Error::Invalid);
        }
        Ok(q)
    }
}
unsafe impl Hardware for Mapped<'_> {
    fn read32(&mut self, a: u64) -> Result<u32> {
        Ok(Shared(self.bar).read32(a)?)
    }
    fn write32(&mut self, a: u64, v: u32) -> Result<()> {
        fence(Ordering::SeqCst);
        Ok(Shared(self.bar).write32(a, v)?)
    }
    fn read(&mut self, s: Space, a: u64, out: &mut [u8]) -> Result<()> {
        match s {
            Space::Vram => super::super::aperture::read(&mut Shared(self.bar), a, out),
            Space::Ram => {
                let r = self.ram(a, out.len() as u64)?;
                r.read_bytes((a - r.physical().address) as usize, out)
            }
            Space::PhysicalBarOrRam => {
                if let Ok(r) = self.ram(a, out.len() as u64) {
                    r.read_bytes((a - r.physical().address) as usize, out)
                } else {
                    self.bar_at(a, out.len() as u64)?.read(a, out, false)
                }
            }
            Space::Bar => self.bar_at(a, out.len() as u64)?.read(a, out, true),
        }
    }
    fn write(&mut self, s: Space, a: u64, b: &[u8]) -> Result<()> {
        if self.queue.as_ref().is_some_and(|q| {
            Range {
                address: q.physical(),
                bytes: crate::gpu::gsp::RING_BYTES as u64,
            }
            .overlaps(Range {
                address: a,
                bytes: b.len() as u64,
            })
        }) && s != Space::Vram
        {
            return Err(Error::Busy);
        }
        match s {
            Space::Vram => super::super::aperture::write(&mut Shared(self.bar), a, b),
            Space::Ram => {
                let r = self.ram(a, b.len() as u64)?;
                r.write_bytes((a - r.physical().address) as usize, b)
            }
            Space::PhysicalBarOrRam => {
                if let Ok(r) = self.ram(a, b.len() as u64) {
                    r.write_bytes((a - r.physical().address) as usize, b)?;
                    r.flush_bytes((a - r.physical().address) as usize, b.len())
                } else {
                    self.bar_at(a, b.len() as u64)?.write(a, b, false)
                }
            }
            Space::Bar => self.bar_at(a, b.len() as u64)?.write(a, b, true),
        }
    }
    fn flush(&mut self, a: u64, n: u64) -> Result<()> {
        let r = self.ram(a, n)?;
        r.flush_bytes(
            (a - r.physical().address) as usize,
            usize::try_from(n).map_err(|_| Error::Bounds)?,
        )?;
        self.read32(0)?;
        Ok(())
    }
    fn pci_write(&mut self, bdf: u64, offset: u64, width: u64, value: u64) -> Result<()> {
        self.pci.admit(bdf, offset, width)?;
        self.pci.write(bdf, offset, width, value)
    }
    fn realtime_ns(&mut self) -> Result<u64> {
        self.clock.realtime_ns()
    }
    fn gsp_post(&mut self, ring: u64, frame: Frame<'_>) -> Result<()> {
        self.queue(ring)?.post(frame)
    }
    fn gsp_receive(&mut self, ring: u64, out: &mut [u8]) -> Result<Option<Received>> {
        let result = match self.queue(ring) {
            Ok(queue) => queue.receive(out),
            Err(error) => {
                crate::log::note(
                    b"ROLE_GSP_RECEIVE_QUEUE_ERROR",
                    &[(b" code=", error as u64), (b" ring=", ring)],
                );
                return Err(error);
            }
        };
        if let Err(error) = result {
            if let Some(observed) = self.queue.as_ref().and_then(Queue::receive_observation) {
                crate::log::note(
                    b"ROLE_GSP_RECEIVE_ERROR",
                    &[
                        (b" code=", error as u64),
                        (b" ring=", ring),
                        (b" head=", observed.head as u64),
                        (b" tail=", observed.tail as u64),
                        (b" header=", u64::from(observed.header.is_some())),
                    ],
                );
                if let Some(header) = observed.header {
                    crate::log::note(
                        b"ROLE_GSP_RECEIVE_HEADER",
                        &[
                            (b" magic=", header[0] as u64),
                            (b" total=", header[1] as u64),
                            (b" flags=", header[2] as u64),
                            (b" kind=", header[3] as u64),
                            (b" bytes=", header[4] as u64),
                            (b" reserved=", header[5] as u64),
                        ],
                    );
                }
            }
        }
        result
    }
}

/// Only original retained boot arenas resolve RAM page-table words. Immutable
/// Program/tokenizer payloads and unrelated Kernel objects are not admitted.
pub struct ArenaRam<'a>(pub(super) &'a [Ram<'a>]);
impl ArenaRam<'_> {
    fn at(&self, address: u64, words: usize) -> crate::memory::Result<(&Ram<'_>, usize)> {
        let bytes = words.checked_mul(8).ok_or(crate::memory::Error::Invalid)?;
        let r = self
            .0
            .iter()
            .find(|r| r.physical().contains(address, bytes as u64))
            .ok_or(crate::memory::Error::Invalid)?;
        Ok((r, (address - r.physical().address) as usize))
    }
}
impl super::super::page_tables::mmu::Ram for ArenaRam<'_> {
    fn read(&mut self, address: u64, words: &mut [u64]) -> crate::memory::Result<()> {
        let (r, offset) = self.at(address, words.len())?;
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                words.as_mut_ptr().cast::<u8>(),
                core::mem::size_of_val(words),
            )
        };
        r.read_bytes(offset, bytes)
            .map_err(|_| crate::memory::Error::Uncertain)
    }
    fn write(&mut self, address: u64, words: &[u64]) -> crate::memory::Result<()> {
        let (r, offset) = self.at(address, words.len())?;
        let bytes = unsafe {
            core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), core::mem::size_of_val(words))
        };
        r.write_bytes(offset, bytes)
            .and_then(|_| r.flush_bytes(offset, bytes.len()))
            .map_err(|_| crate::memory::Error::Uncertain)
    }
    fn flush(&mut self) -> crate::memory::Result<()> {
        fence(Ordering::SeqCst);
        Ok(())
    }
}
