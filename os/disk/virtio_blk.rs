// SPDX-License-Identifier: MIT
//! The model disks: one virtio-blk `BlockQueue` over the shared split-ring
//! transport in `pci::virtio`.
//!
//! Catalogue devices above zero select this transport; device zero shares the
//! original System NVMe queue. Both project through the same retained Reader
//! and SourceDisk, and each transport supplies only its own queue.
//!
//! One request is a three-descriptor chain: a read/write header the driver
//! writes, the data buffer, and a one-byte status the device writes. The
//! status byte is what a completion means: zero is success, and the spec makes
//! every other value a device-side failure for that request alone.

use super::Refusal;
use crate::pci::virtio;
use crate::{
    disk::BlockQueue,
    memory::Location,
    step::Posted,
    Error, Result,
};

// Per-controller budget; the negotiated ring may be smaller. Three
// descriptors per request leave up to 42 independent reads in flight.
const QUEUE_MAX: usize = 128;
// A bounded physical request avoids handing a whole model bank to one
// command; adjacent slices can occupy distinct chains at the same time.
const REQUEST_BYTES: u32 = 4 * 1024 * 1024;

/// The request header: type, reserved, and the 64-bit 512-byte sector.
pub const HEADER_BYTES: usize = 16;
/// One request's whole staging: its header, then its status byte.
pub const SLOT_BYTES: usize = 32;
/// Where in a slot the device writes the status byte.
pub const STATUS_AT: usize = HEADER_BYTES;
/// Descriptors one request's chain takes: header, data, status.
pub const CHAIN: usize = 3;

/// A read: the device writes the data buffer.
pub const TYPE_IN: u32 = 0;
/// A write: the device reads the data buffer.
pub const TYPE_OUT: u32 = 1;
/// A flush: no data, and what makes a preceding write durable.
pub const TYPE_FLUSH: u32 = 4;

/// The device's success status. Every other value is that request failing.
pub const STATUS_OK: u8 = 0;

/// The region a request's header and status live in, as both the CPU and the
/// device address them. Both are needed because the header is written by the
/// driver through the pointer and read by the device through the address.
#[derive(Clone, Copy)]
pub struct Staging {
    pub cpu: *mut u8,
    pub bus: u64,
}

/// One virtio-blk disk: its transport queue, its request staging, and the
/// requests the device holds.
pub struct VirtioBlockQueue {
    queue: virtio::Queue,
    staging: Staging,
    slots: usize,
    /// One ownership bit per three-descriptor request slot.
    live: [bool; QUEUE_MAX / CHAIN],
    /// The used-ring index this queue has consumed to, free running.
    seen: u16,
}

impl VirtioBlockQueue {
    /// Bind a live transport queue and the request staging it writes into.
    ///
    /// # Safety
    /// `staging.cpu` is `slots * SLOT_BYTES` writable bytes that outlive the
    /// queue, `staging.bus` is that same region as the device sees it, and the
    /// queue's rings are the device's.
    pub unsafe fn new(
        queue: virtio::Queue,
        staging: Staging,
        slots: usize,
    ) -> Result<Self> {
        // A chain needs CHAIN descriptors, so the queue must hold at least one
        // whole chain, and each request needs its own slot.
        if !queue.live() || queue.num as usize / CHAIN < slots {
            return Err(Error::Capacity);
        }
        Ok(Self {
            queue,
            staging,
            slots,
            live: [false; QUEUE_MAX / CHAIN],
            seen: 0,
        })
    }
    /// How many requests the device holds, for a boot's own count.
    pub fn active(&self) -> usize {
        self.live.iter().filter(|&&held| held).count()
    }
    /// Post one chain on a free descriptor head, or report `Busy`. Every
    /// write the device will read is complete before the transport publishes
    /// the descriptor.
    ///
    /// # Safety
    /// The staging region and the destination both stay live until the device
    /// returns this chain, and the destination is `bytes` writable bytes at
    /// its device address.
    unsafe fn post_chain(
        &mut self,
        kind: u32,
        source: u64,
        destination: u64,
        bytes: u32,
        device_writes: bool,
    ) -> Result<Posted> {
        let Some(slot) = self.live[..self.slots].iter().position(|held| !held)
        else {
            return Ok(Posted::Busy);
        };
        let head = (slot * CHAIN) as u16;
        let at = self.staging.cpu.add(slot * SLOT_BYTES);
        core::ptr::write_unaligned(at.cast::<u32>(), kind);
        core::ptr::write_unaligned(at.add(4).cast::<u32>(), 0);
        // The device's sector is a 512-byte unit whatever logical block it
        // reports, which is the fixed geometry virtio-blk addresses.
        core::ptr::write_unaligned(at.add(8).cast::<u64>(), source / 512);
        let status = at.add(STATUS_AT);
        // A status the driver pre-set to anything but success cannot be
        // mistaken for the device's answer if the chain is never returned.
        core::ptr::write_volatile(status, 0xff);
        let header_bus = self.staging.bus + (slot * SLOT_BYTES) as u64;
        let status_bus = header_bus + STATUS_AT as u64;
        let data_flags = if device_writes { virtio::DESC_WRITE } else { 0 };
        let chain = [
            (header_bus, HEADER_BYTES as u32, 0u16),
            (destination, bytes, data_flags),
            (status_bus, 1u32, virtio::DESC_WRITE),
        ];
        // FLUSH has no payload descriptor. Keeping each request's reserved
        // three-slot head geometry does not put a zero-length data descriptor
        // on the device wire.
        if kind == TYPE_FLUSH {
            self.queue.submit(head, &[chain[0], chain[2]]);
        } else {
            self.queue.submit(head, &chain);
        }
        self.live[slot] = true;
        Ok(Posted::Accepted)
    }
}

impl BlockQueue for VirtioBlockQueue {
    fn max_in_flight(&self) -> usize {
        self.slots
    }

    fn max_bytes(&self, _disk: u64, _memory: Location, bytes: u32) -> u32 {
        bytes.min(REQUEST_BYTES)
    }
    fn post(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        // Safety: the staging region is the queue's, the destination is live
        // and `bytes` long, and the device writes only that data and this
        // slot's status byte.
        unsafe { self.post_chain(TYPE_IN, source, destination.address, bytes, true) }
    }
    fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        unsafe { self.post_chain(TYPE_OUT, destination, source, bytes, false) }
    }
    fn post_flush(&mut self) -> Result<Posted> {
        if self.active() != 0 {
            return Ok(Posted::Busy);
        }
        unsafe { self.post_chain(TYPE_FLUSH, 0, 0, 0, false) }
    }
    /// One completion, if the device published one. `Ok(None)` means the
    /// device is still working; `Err(_)` means this call's ownership is
    /// uncertain and nothing else may start.
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        // Safety: the queue is live and the device owns only its used ring.
        unsafe {
            let published = self.queue.used();
            if published == self.seen {
                return Ok(None);
            }
            // The entry for the completion being consumed is at the index
            // `seen`; publishing `seen + 1` is what tells the owner it exists.
            let (head, _written) = self.queue.completion(self.seen);
            self.seen = self.seen.wrapping_add(1);
            if head as usize >= self.slots * CHAIN || head as usize % CHAIN != 0 {
                return Err(Error::Engine);
            }
            // The device returns the chain's head, not the status descriptor.
            let slot = head as usize / CHAIN;
            if !core::mem::take(&mut self.live[slot]) {
                // A completion for a chain this queue does not own: the ring
                // and the request table disagree, which is uncertain state.
                return Err(Error::Engine);
            }
            let status = core::ptr::read_volatile(self.staging.cpu.add(slot * SLOT_BYTES + STATUS_AT));
            if status == STATUS_OK {
                Ok(Some(Ok(())))
            } else {
                // The device failed this one request and fenced its DMA, so
                // later requests may still run; the error is the request's.
                Ok(Some(Err(Error::Engine)))
            }
        }
    }
}

impl ModelDisk<'_> {
    /// The namespace capacity declared by the device, shared by all queues.
    pub fn bytes(&self) -> u64 { self.bytes }
    /// Offer one command to each ring in turn, starting after the last one
    /// used, until a ring accepts it or every ring is Busy.
    fn rotate(
        &mut self,
        mut post: impl FnMut(&mut VirtioBlockQueue) -> Result<Posted>,
    ) -> Result<Posted> {
        for _ in 0..self.queues.len() {
            let index = self.post;
            self.post = (index + 1) % self.queues.len();
            if post(&mut self.queues[index])? == Posted::Accepted {
                return Ok(Posted::Accepted);
            }
        }
        Ok(Posted::Busy)
    }
}
impl BlockQueue for ModelDisk<'_> {
    fn max_in_flight(&self) -> usize {
        self.queues.iter().map(BlockQueue::max_in_flight).sum()
    }
    fn read_lanes(&self) -> usize {
        self.queues.len()
    }
    fn read_lane_capacity(&self, lane: usize) -> usize {
        self.queues[lane].max_in_flight()
    }
    fn post_read_lane(
        &mut self,
        lane: usize,
        source: u64,
        destination: Location,
        bytes: u32,
    ) -> Result<Posted> {
        self.queues[lane].post(source, destination, bytes)
    }
    fn poll_read_lane(&mut self, lane: usize) -> Result<Option<Result<()>>> {
        self.queues[lane].poll()
    }
    fn max_bytes(&self, _source: u64, _destination: Location, bytes: u32) -> u32 {
        bytes.min(REQUEST_BYTES)
    }
    fn post(&mut self, source: u64, destination: Location, bytes: u32) -> Result<Posted> {
        self.rotate(|q| q.post(source, destination, bytes))
    }
    fn post_write(&mut self, source: u64, destination: u64, bytes: u32) -> Result<Posted> {
        self.rotate(|q| q.post_write(source, destination, bytes))
    }
    fn post_flush(&mut self) -> Result<Posted> {
        // DiskDevice normally calls this only after every data completion.
        // Enforce that ordering over ALL rings, including a direct caller.
        if self.queues.iter().any(|q| q.active() != 0) {
            return Ok(Posted::Busy);
        }
        let index = self.post;
        self.post = (index + 1) % self.queues.len();
        self.queues[index].post_flush()
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        for _ in 0..self.queues.len() {
            let index = self.poll;
            self.poll = (index + 1) % self.queues.len();
            let result = self.queues[index].poll()?;
            if result.is_some() {
                return Ok(result);
            }
        }
        Ok(None)
    }
}

/// VIRTIO_BLK_F_MQ: device configuration's num_queues is at byte34, as in
/// the original virtio-blk config layout. Without MQ only queue0 is usable.
const FEATURE_MQ: u32 = 1 << 12;
fn negotiated_queues(features: u32, config: u16, common: u16) -> Result<usize> {
    let count = if features & FEATURE_MQ != 0 {
        config
    } else {
        1
    };
    if count == 0 || count > common {
        return Err(Error::Invalid);
    }
    Ok(count as usize)
}

/// VIRTIO_BLK_F_RO: write authority is explicit, never inferred from a
/// namespace's free sectors. The same queue initializer serves both modes.
const FEATURE_RO: u32 = 1 << 5;
fn accepted_features(offered: u32, writable: bool) -> Result<u32> {
    if writable && (offered & FEATURE_RO != 0 || offered & FEATURE_FLUSH == 0) {
        return Err(Error::Invalid);
    }
    Ok((offered & FEATURE_MQ) | if writable { FEATURE_FLUSH } else { 0 })
}

/// The stage a model disk's bring-up refused, so one code in the log names
/// its own cause.
///
/// # Safety
/// The boot core owns the serial port.
/// `os/pci` reports its own errno-shaped code; this device's class is what
/// the log and the caller use, and the report names the stage it failed in.
fn adopted(index: u16, stage: &str, code: i32) -> Refusal {
    let refusal = Refusal::from_code(code);
    unsafe { report_stage(index, stage, refusal) };
    refusal
}
unsafe fn report_stage(index: u16, stage: &str, code: Refusal) {
    crate::log::note(b"ROLE_MODEL_DISK_STAGE index=", &[(b"", index as u64), (b" code=", code.code())]);
    crate::log::note(stage.as_bytes(), &[]);
}

mod discovery;
pub use discovery::{CLASS, DEVICE, DEVICE_TRANSITIONAL, VENDOR};

/// `VIRTIO_F_VERSION_1`: bit 0 of the features' high word, the only feature
/// this driver requires. A modern PCI function refuses to run without it.
pub const VERSION_1: u32 = 1;
/// `VIRTIO_BLK_F_FLUSH`: bit 9 of the low word. A read-only model disk needs
/// no durability and does not negotiate this feature; a cache must offer it.
pub const FEATURE_FLUSH: u32 = 1 << 9;

/// One block namespace, brought up with explicit access authority.
///
/// The device is claimed once and its request staging is an object, so the
/// region the device writes the status into is the same bytes the CPU reads.
/// One model's Image disk: a virtio-blk function and its queue.
///
/// Each model has exactly one Image on its own disk, so this is that disk's
/// device and all negotiated queues, with three retained RAM Objects for
/// their rings, header/status slots and stationary queue records.
pub struct ModelDisk<'a> {
    /// The mapped device windows, as `pci` found and mapped them.
    _device: virtio::Device,
    queues: &'a mut [VirtioBlockQueue],
    post: usize,
    poll: usize,
    bytes: u64,
    _held: [crate::memory::MemoryRegion<crate::memory::CoherentRam>; 3],
}

impl ModelDisk<'static> {
    /// Inspect only the separately appended device's write/flush authority.
    /// Read-only Image devices are never reset or re-opened by this probe.
    /// # Safety
    /// The owner selects the ordinal after every catalogued model/source disk;
    /// the job owns this extra device exclusively as its cache volume.
    pub unsafe fn appended_cache(index: u16) -> Result<Option<Self>> {
        let Some(bdf) = virtio_block_function(index as usize) else {
            return Ok(None);
        };
        let mut device = virtio::Device::empty();
        virtio::map_capabilities(bdf, &mut device).map_err(|_| Error::Engine)?;
        crate::pci::command(bdf, 2, 0);
        let offered = virtio::device_features(&device, 0);
        if offered & FEATURE_RO != 0 || offered & FEATURE_FLUSH == 0 {
            return Ok(None);
        }
        Self::open(index, true).map(Some).map_err(|_| Error::Engine)
    }
    /// Find the virtio-blk function at `index` (in PCI enumeration order),
    /// reset it, bind every negotiated queue, and read its declared capacity.
    ///
    /// # Safety
    /// Once, on the boot core, before any other device is claimed. The RAM
    /// pool is live and the function's BARs stay mapped for its life.
    pub(crate) unsafe fn open(index: u16, writable: bool) -> core::result::Result<Self, Refusal> {
        let slots = QUEUE_MAX / CHAIN;
        let bdf = virtio_block_function(index as usize).ok_or(Refusal::Missing)?;
        // Memory and bus-master decode off while the BARs are sized and
        // mapped, then on: the device must not touch its rings yet.
        crate::pci::command(bdf, 0, 7);
        let mut device = virtio::Device::empty();
        virtio::map_capabilities(bdf, &mut device)
            .map_err(|code| adopted(index, "capabilities", code))?;
        // Mapping a BAR does not enable PCI memory decode. Common-config
        // MMIO must be live before reset/features/queue setup, with DMA off.
        crate::pci::command(bdf, 2, 0);
        if crate::pci::config_read(bdf, 4) & 7 != 2 {
            return Err(Refusal::Io);
        }
        virtio::reset(&mut device);
        if virtio::device_features(&device, 1) & 1 == 0 {
            return Err(Refusal::ReadOnly);
        }
        // Accept exactly what the device offers out of what this driver uses:
        // MQ, and FLUSH only for an explicitly writable cache, in the low
        // word; `VIRTIO_F_VERSION_1` in the high one,
        // which a modern PCI function requires and a transitional one also
        // offers. Accepting a bit the device did not offer is what makes a
        // device clear `FEATURES_OK`.
        let offered_low = virtio::device_features(&device, 0);
        let offered_high = virtio::device_features(&device, 1);
        crate::log::note(
            b"ROLE_MODEL_DISK_FEATURES index=",
            &[(b"", index as u64), (b" low=", offered_low as u64), (b" high=", offered_high as u64)],
        );
        let low = accepted_features(offered_low, writable).map_err(|_| {
            report_stage(index, "write_authority", Refusal::ReadOnly);
            Refusal::ReadOnly
        })?;
        virtio::set_driver_features(&device, 0, low);
        virtio::set_driver_features(&device, 1, offered_high & VERSION_1);
        virtio::features_ok(&device).map_err(|code| adopted(index, "features", code))?;
        let mut queue_config = [0u8; 2];
        if offered_low & FEATURE_MQ != 0 {
            virtio::read_config(&device, 34, &mut queue_config)
                .map_err(|code| adopted(index, "queue_config", code))?;
        }
        let count = negotiated_queues(
            offered_low,
            u16::from_le_bytes(queue_config),
            virtio::queue_count(&device),
        )
        .map_err(|_| Refusal::Invalid)?;
        // Three Objects cover every queue: disjoint ring extents, header/status
        // slots, and stationary queue records. Payload DMA never uses scratch.
        let ring_stride = (virtio::Queue::ring_bytes(QUEUE_MAX as u16) as u64 + 4095) & !4095;
        let staging_stride = (slots * SLOT_BYTES) as u64;
        let records = crate::memory::MemoryRegion::allocate(
            crate::memory::Kind::Program,
            (count as u64)
                .checked_mul(core::mem::size_of::<VirtioBlockQueue>() as u64)
                .ok_or(Refusal::Capacity)?,
            4096,
        )
        .map_err(|_| Refusal::Capacity)?;
        let ring = crate::memory::MemoryRegion::allocate(
            crate::memory::Kind::Program,
            ring_stride
                .checked_mul(count as u64)
                .ok_or(Refusal::Capacity)?,
            4096,
        )
        .map_err(|_| Refusal::Capacity)?;
        let staging = crate::memory::MemoryRegion::allocate(
            crate::memory::Kind::Program,
            staging_stride
                .checked_mul(count as u64)
                .ok_or(Refusal::Capacity)?,
            4096,
        )
        .map_err(|_| Refusal::Capacity)?;
        // The capacity the device declares, in 512-byte sectors.
        let mut capacity = [0u8; 8];
        virtio::read_config(&device, 0, &mut capacity)
            .map_err(|code| adopted(index, "config", code))?;
        let sectors = u64::from_le_bytes(capacity);
        let bytes = sectors.checked_mul(512).ok_or(Refusal::Invalid)?;
        if bytes == 0 {
            return Err(Refusal::Missing);
        }
        let pointers = records.pointer().cast::<VirtioBlockQueue>();
        for index in 0..count {
            let mut queue = virtio::Queue::empty();
            virtio::bind_queue(
                &device,
                index as u16,
                QUEUE_MAX as u16,
                &ring,
                index as u64 * ring_stride,
                &mut queue,
            )
            .map_err(|code| adopted(index as u16, "queue_bind", code))?;
            let actual_slots = slots.min(queue.num as usize / CHAIN);
            let offset = index as u64 * staging_stride;
            let reader = VirtioBlockQueue::new(
                queue,
                Staging {
                    cpu: staging.pointer().add(offset as usize),
                    bus: staging.physical().address + offset,
                },
                actual_slots,
            )
            .map_err(|_| Refusal::Invalid)?;
            pointers.add(index).write(reader);
        }
        let queues = core::slice::from_raw_parts_mut(pointers, count);
        // No request can be posted until every negotiated queue is initialized.
        crate::platform::update::virtio(bdf, device.common);
        virtio::driver_ok(&mut device);
        crate::pci::command(bdf, 6, 0);
        if crate::pci::config_read(bdf, 4) & 7 != 6 {
            return Err(Refusal::Io);
        }
        crate::log::note(
            b"ROLE_MODEL_DISK queues=",
            &[
                (b"", count as u64),
                (b" capacity=", queues.iter().map(BlockQueue::max_in_flight).sum::<usize>() as u64),
                (b" request_bytes=", REQUEST_BYTES as u64),
                (b" writable=", writable as u64),
            ],
        );
        Ok(Self {
            _device: device,
            queues,
            post: 0,
            poll: 0,
            bytes,
            _held: [records, ring, staging],
        })
    }
}

/// Find one model disk in PCI enumeration order and stop at its actual BDF.
/// Later buses cannot change that ordinal. Do not walk unrelated devices on
/// the serving owner's path or build a second device inventory.
///
/// # Safety
/// The owner exclusively holds PCI configuration space for this walk.
pub unsafe fn virtio_block_function(index: usize) -> Option<u32> {
    discovery::find(index, |bdf, offset| crate::pci::config_read(bdf, offset))
}

#[cfg(test)]
mod tests;
