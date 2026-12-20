// SPDX-License-Identifier: MIT
//! The boot's own disk: PCI function to a polled NVMe queue, and that queue
//! as the source the `image_metadata` stage reads.
//!
//! `os/disk` owns the controller state machine, the queues and the block
//! queue; this module owns only what a boot must do before any of it exists:
//! find the function, map BAR0 and hand the controller its DMA objects.
//! Startup advances once per existing owner pass, retaining pending resources. Nothing here is a second driver: every register access
//! goes through `nvme::Mmio`, and every command through the controller.
//!
//! All storage is model objects from the one pool, so the device's addresses
//! are those objects' physical addresses and the CPU sees the same bytes
//! through the direct map.

use super::Refusal;
use crate::disk::nvme::{self, Controller, ControllerRegisters, PrpLists, Queue};
use crate::disk::{BlockQueue, DmaTransfer, NvmeBlockQueue};
use crate::memory::{CoherentRam, MemoryRegion};
use crate::pci;
use crate::platform::mmio::{Mmio, Registers};
use crate::resources;
use crate::{memory::Location, step::Posted, Result};

/// The NVMe class code: mass storage, non-volatile memory.
const CLASS: u16 = 0x0108;
/// The one namespace an Image disk exposes.
const NAMESPACE: u32 = 1;
/// Boot controller deadline. Expiry never proves completion or DMA drainage.
const BOOT_IO_TIMEOUT_NS: u64 = 5_000_000_000;

/// BAR0 as the controller's registers.
pub(crate) struct Bar {
    mmio: Mmio<'static>,
    bdf: u32,
}

impl Registers for Bar {
    fn read32(&mut self, offset: u64) -> resources::Result<u32> {
        self.mmio.read32(offset)
    }
    fn write32(&mut self, offset: u64, value: u32) -> resources::Result<()> {
        self.mmio.write32(offset, value)
    }
}

impl ControllerRegisters for Bar {
    /// Bus mastering is the command register's bit 2; the controller requires
    /// it off before its own reset and on before its queues may run.
    fn bus_master(&mut self, enabled: bool) -> nvme::Result<()> {
        unsafe {
            if enabled {
                pci::command(self.bdf, 4, 0);
            } else {
                pci::command(self.bdf, 0, 4);
            }
        }
        Ok(())
    }
    /// The device has stopped its DMA when its status register's ready bit is
    /// clear. A controller that is still ready is still the bus master, so no
    /// object it can write is freed until this answers true.
    fn dma_stopped(&mut self) -> nvme::Result<bool> {
        Ok(self.mmio.read32(0x1c)? & 1 == 0)
    }
}

// These CPU-only metadata slices are embedded in the controller or block
// queue. Disk retains the matching allocator region for that entire life.
unsafe fn slots<T>(region: &mut MemoryRegion<CoherentRam>) -> &'static mut [T] {
    core::slice::from_raw_parts_mut(
        region.pointer().cast(),
        region.bytes() as usize / core::mem::size_of::<T>(),
    )
}

/// The disk the boot reads its Image from: one controller, one queue.
pub struct Disk {
    pub(crate) reader: super::source::SourceReader,
    pub(crate) address: super::PeerDma<'static>,
    /// Original CPU-only queue/transfer metadata borrowed by the queue.
    _held: [MemoryRegion<CoherentRam>; 3],
    namespace_bytes: u64,
    block_bytes: u32,
    pub(crate) requester: (u32, u32),
}

/// The SAME controller and all its original buffers while Identify/queue
/// creation are pending. A deadline/error retains every accepted DMA owner.
pub struct Startup {
    controller: Option<Controller<'static, Bar>>,
    held: Option<[MemoryRegion<CoherentRam>; 3]>,
    prps: Option<MemoryRegion<CoherentRam>>,
    started: u64,
    failed: bool,
    requester: (u32, u32),
}

impl Startup {
    /// One existing controller action per owner pass. The five-second boot
    /// deadline is cancellation policy, never a completion or a DMA drain.
    /// # Safety
    /// Same owner core and resource lifetime as Disk::begin. Retain this owner
    /// after an error; neither timeout nor controller error frees its buffers.
    pub unsafe fn poll(&mut self, now: u64) -> core::result::Result<Option<Disk>, Refusal> {
        if self.failed {
            return Err(Refusal::Io);
        }
        let c = self.controller.as_mut().ok_or(Refusal::Invalid)?;
        let phase = c.phase();
        if now.saturating_sub(self.started) >= BOOT_IO_TIMEOUT_NS {
            self.failed = true;
            report(phase, Refusal::Timeout);
            return Err(Refusal::Timeout);
        }
        match c.poll() {
            Ok(nvme::Progress::Pending) => return Ok(None),
            Ok(nvme::Progress::Ready) => {}
            Err(error) => {
                self.failed = true;
                let code = match error {
                    nvme::Error::Invalid => Refusal::Invalid,
                    nvme::Error::Capacity => Refusal::Capacity,
                    nvme::Error::Uncertain => Refusal::Io,
                    nvme::Error::Io(status) => Refusal::Status(status),
                };
                report(phase, code);
                return Err(code);
            }
        }
        let namespace = c.namespace().ok_or(Refusal::Io)?;
        let namespace_bytes = namespace.capacity();
        let block_bytes = namespace.alignment() as u32;
        let held = self.held.as_mut().ok_or(Refusal::Invalid)?;
        let prp_region = self.prps.take().ok_or(Refusal::Invalid)?;
        let prps = PrpLists::bind(prp_region, c.page_bytes());
        let transfers = slots::<DmaTransfer>(&mut held[2]);
        let controller = self.controller.take().ok_or(Refusal::Invalid)?;
        let queue = NvmeBlockQueue::new(controller, namespace, prps, super::PeerDma::new(), transfers);
        crate::log::note(b"ROLE_NVME_READY namespace_bytes=", &[(b"", namespace_bytes), (b" block_bytes=", block_bytes as u64)]);
        let address = queue.address.clone();
        Ok(Some(Disk {
            reader: super::Reader::new(alloc::boxed::Box::new(queue) as alloc::boxed::Box<dyn BlockQueue>),
            address,
            _held: self.held.take().unwrap(),
            namespace_bytes,
            block_bytes,
            requester: self.requester,
        }))
    }
}
unsafe fn report(phase: &str, code: Refusal) {
    crate::log::note(b"ROLE_NVME_ERROR code=", &[(b"", code.code())]);
    crate::log::note(phase.as_bytes(), &[]);
}

impl Disk {
    /// Find the NVMe function and construct its original asynchronous owner.
    /// It has not yet disabled, identified or enabled the I/O queue.
    ///
    /// # Safety
    /// Once, on the boot core, before any other device is claimed. The
    /// platform owns PCIe configuration space and the RAM pool.
    pub unsafe fn begin(now: u64) -> core::result::Result<Startup, Refusal> {
        let bdf = pci::find(|bdf, _| (pci::config_read(bdf, 0x08) >> 16) as u16 == CLASS)
            .ok_or(Refusal::Missing)?;
        let requester = (bdf, pci::config_read(bdf, 0));
        // The existing firmware owner has drained before bring-up. Keep
        // memory/I/O decode and bus mastering OFF while sizing actual BARs.
        pci::command(bdf, 0, 7);
        if pci::config_read(bdf, 4) & 7 != 0 {
            report("decode_off", Refusal::Io);
            return Err(Refusal::Io);
        }
        let (base, length) = match pci::bar(bdf, 0) {
            Some(bar) => bar,
            None => {
                report("bar", Refusal::Missing);
                return Err(Refusal::Missing);
            }
        };
        if length < 0x1008 {
            report("bar_length", Refusal::Invalid);
            return Err(Refusal::Invalid);
        }
        let registers = match crate::platform::mmio::map_resource(
            base,
            length,
            crate::platform::mmio::Cache::Uncached,
        ) {
            Ok(mapped) => mapped.pointer(),
            Err(_) => {
                report("bar_map", Refusal::Invalid);
                return Err(Refusal::Invalid);
            }
        };
        // Actual shared UC mapping/cache-TLB fence completed before decode.
        pci::command(bdf, 2, 0);
        if pci::config_read(bdf, 4) & 7 != 2 {
            report("decode_on", Refusal::Io);
            return Err(Refusal::Io);
        }
        crate::platform::update::nvme(bdf, registers);
        let mmio = Mmio::bind(registers, length as usize).map_err(|_| Refusal::Invalid)?;
        let mut bar = Bar { mmio, bdf };
        let cap = bar
            .mmio
            .read32(0)
            .and_then(|low| {
                bar.mmio
                    .read32(4)
                    .map(|high| (high as u64) << 32 | low as u64)
            })
            .map_err(|_| {
                report("capability", Refusal::Invalid);
                Refusal::Invalid
            })?;
        // CAP.MPSMIN is the same geometry Configure will admit. Queue/data
        // DMA must already obey it before any enable or command publication.
        let page_bytes = 1u64 << (12 + ((cap >> 48) & 15));
        // Admin commands are serial. Model reads use one full SQ page,
        // bounded by CAP.MQES, with a PRP page and record for every slot.
        let limit = (cap as usize & 65535) + 1;
        let admin_depth = limit.min(4);
        let io_depth = limit.min(page_bytes as usize / core::mem::size_of::<nvme::Command>());

        // Admin and I/O queue pairs, one Identify region and one PRP list
        // region: every one an object, and every one retained to the end.
        let allocate = |bytes, alignment| MemoryRegion::allocate_ram(crate::memory::Kind::Program, bytes, alignment)
            .map_err(|_| Refusal::Capacity);
        let mut admin_slots = allocate(admin_depth as u64 * core::mem::size_of::<nvme::Slot>() as u64, 64)?;
        let mut io_slots = allocate(io_depth as u64 * core::mem::size_of::<nvme::Slot>() as u64, 64)?;
        let identify = allocate(4096, page_bytes)?;
        let prps = allocate(page_bytes * io_depth as u64, page_bytes)?;
        let stride = 4u32 << ((cap >> 32) & 15);
        let bind = |qid, depth, metadata, phase| {
            Queue::bind(qid,
                allocate(depth as u64 * 64, page_bytes)?,
                allocate(depth as u64 * 16, page_bytes)?,
                metadata, stride,
            ).map_err(|_| { report(phase, Refusal::Invalid); Refusal::Invalid })
        };
        let admin = bind(0, admin_depth, slots(&mut admin_slots), "admin_queue")?;
        let io = bind(1, io_depth, slots(&mut io_slots), "io_queue")?;
        let controller = Controller::bind(bar, admin, io, identify, NAMESPACE);
        let commands = allocate(io_depth as u64 * core::mem::size_of::<DmaTransfer>() as u64, 64)?;
        // Rust command metadata is initialized as its actual type, not by
        // assuming all-zero bytes are the Option/Result representation.
        for at in 0..io_depth {
            commands
                .pointer()
                .cast::<DmaTransfer>()
                .add(at)
                .write(DmaTransfer::empty());
        }
        Ok(Startup {
            controller: Some(controller),
            held: Some([admin_slots, io_slots, commands]),
            prps: Some(prps),
            started: now,
            failed: false,
            requester,
        })
    }

    /// Actual Identify namespace geometry, not the Image's 512-byte sector unit.
    pub fn block_bytes(&self) -> u32 {
        self.block_bytes
    }

    /// The disk's length in bytes.
    pub(crate) fn capacity(&self) -> u64 {
        self.namespace_bytes
    }
}

/// The header page a boot reads first, so the stage can name the offset of the
/// directory that follows it.
pub const HEADER: usize = 4096;

// All reads use this controller queue through the disk Step adapter.
impl BlockQueue for Disk {
    fn max_in_flight(&self) -> usize { self.reader.max_in_flight() }
    fn max_bytes(&self, source: u64, destination: Location, bytes: u32) -> u32 {
        self.reader.max_bytes(source, destination, bytes)
    }
    fn post(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        self.reader.post(source, destination, bytes)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        self.reader.poll()
    }
}
