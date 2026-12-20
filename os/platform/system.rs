// SPDX-License-Identifier: MIT
//! The actual boot System Image: the same NVMe owner, checked GPT partition,
//! charged immutable catalogue and original Scope/Object pins. All
//! metadata and payload reads use DiskDevice -> Step, advanced by the same
//! startup owner passes without a second transport or polling loop.
use crate::memory::{CoherentRam, MemoryRegion, Move};
use crate::{engine::{Node, Op, Step}, model::program::StepTicket, Error};
use super::objects;
use crate::{
    disk::{nvme_device::Disk, BlockQueue, DiskDevice, ExtentQueue},
    image::{
        boot_memory::{Scope, Slot},
        gpt::{Header, Partition},
        BootCatalogue,
    },
    memory::{Kind, Lease, Tier},
    resources::{Range, SourceExtent},
};
use core::{
    mem::{align_of, size_of},
    ptr,
};
type Result<T> = crate::Result<T>;

/// All original owners survive partial construction or possible DMA failure.
/// No destructor drops pins, frees memory, resets a controller or grants Ready.
#[must_use = "Retain the same original source and imported Scope through all users"]
pub struct System<S: BlockQueue = Disk> {
    source: Option<DiskDevice<S>>,
    capacity: u64,
    block_bytes: u32,
    block: Option<MemoryRegion<CoherentRam>>,
    gpt: Option<Header>,
    step: Option<StepTicket<'static, ()>>,
    phase: u64,
    started: u64,
    failed: Option<Error>,
    partition: Option<Partition>,
    arrays: Option<MemoryRegion<CoherentRam>>,
    header: Option<MemoryRegion<CoherentRam>>,
    metadata: Option<MemoryRegion<CoherentRam>>,
    scope: Option<Scope<'static, 'static>>,
    source_pin: Option<Lease>,
    extent: *mut SourceExtent,
}
impl<S: BlockQueue> System<S> {
    /// Begin reading the actual firmware namespace, then import original
    /// RAM extents/pins in the SAME platform ObjectMemory table. A failure
    /// stays in the owner for poll to report, retaining every accepted resource.
    /// # Safety
    /// Boot/serialized owner only after actual RAM/direct-map/cache setup. The
    /// source is the actual retained, exclusively owned read-only system
    /// namespace; poll publishes metadata only after the Step fence. No
    /// consumer writes this catalogue or metadata, or original boot placements,
    /// while their retained owners are live. Failure is not a reset/fence.
    pub unsafe fn open(
        source: S,
        capacity: u64,
        block_bytes: u32,
        now: u64,
    ) -> Self {
        let mut system = Self {
            source: Some(DiskDevice::new(source, u32::MAX)),
            capacity, block_bytes, block: None, gpt: None, step: None,
            phase: 0, started: now, failed: None,
            partition: None,
            arrays: None,
            header: None,
            metadata: None,
            scope: None,
            source_pin: None,
            extent: ptr::null_mut(),
        };
        system.failed = system.begin().err();
        system
    }
    unsafe fn begin(&mut self) -> Result<()> {
        if !self.block_bytes.is_power_of_two() || !(512..=4096).contains(&self.block_bytes) {
            return Err(Error::Invalid);
        }
        let object = objects::with_memory(|memory| {
            let range = Range { address: 0, bytes: self.capacity };
            memory.add_range(Tier::Disk, range)?;
            memory.import(Kind::Program, Tier::Disk, range)
        }).map_err(|_| Error::Invalid)?;
        self.source_pin = Some(objects::with_memory(|m| m.pin(object))?);
        // One stable Move cell followed by a block reused for the two small headers.
        self.block = Some(MemoryRegion::allocate(crate::memory::Kind::Program, 8192, 4096)?);
        self.read(self.block_bytes as u64, self.block_bytes as u64)
    }
    unsafe fn read(&mut self, offset: u64, bytes: u64) -> Result<()> {
        let cell = self.block.as_ref().unwrap().pointer().cast::<Move>();
        let (target, at) = match self.phase {
            0 | 2 => (self.block.as_mut().unwrap(), 4096),
            1 => (self.arrays.as_mut().unwrap(), 0),
            _ => (self.header.as_mut().unwrap(), 0),
        };
        let mut target = target.slice_mut(at, bytes);
        cell.write(objects::with_memory(|m| {
            m.copy_range(&m.region(self.source_pin.as_ref().unwrap(), offset, bytes), &mut target)
        }));
        self.step = Some(StepTicket::new(Step::new(self.phase, &[Node {
            device: 0, op: Op::Move { plan: &*cell }, after: 0,
        }], &[]), (), None));
        Ok(())
    }
    /// Advance the same metadata Step once; errors retain all accepted DMA owners.
    /// # Safety
    /// Same serialized boot owner and original RAM mappings as open.
    pub unsafe fn poll(&mut self, now: u64) -> Result<bool> {
        if let Some(error) = self.failed { return Err(error); }
        let result = self.advance(now);
        if let Err(error) = result {
            self.failed = Some(error);
            if let Some(step) = self.step.as_mut() { step.cancel(); }
        }
        result
    }
    unsafe fn advance(&mut self, now: u64) -> Result<bool> {
        let Some(step) = self.step.as_mut() else { return Ok(true) };
        step.poll(&mut [self.source.as_mut().unwrap()])?;
        let Some(done) = step.retirement() else {
            if now.saturating_sub(self.started) >= 5_000_000_000 {
                let read = (&*self.block.as_ref().unwrap().pointer().cast::<Move>()).object();
                crate::log::note(b"ROLE_METADATA_READ_ERROR code=", &[
                    (b"", (-110i64) as u64), (b" offset=", read.location.address),
                    (b" bytes=", read.bytes), (b" elapsed_ns=", now.saturating_sub(self.started)),
                ]);
                return Err(Error::Engine);
            }
            return Ok(false);
        };
        if !done.succeeded() { return Err(step.step.failure().unwrap_or(Error::Engine)); }
        self.step = None;
        self.started = now;
        let block_bytes = self.block_bytes as u64;
        let block = core::slice::from_raw_parts(
            self.block.as_ref().unwrap().pointer().add(4096), block_bytes as usize,
        );
        match self.phase {
            0 => {
                let header = Header::parse(block, self.capacity, self.block_bytes)?;
                let array = header.entry_read();
                self.arrays = Some(MemoryRegion::allocate(crate::memory::Kind::Program, array.bytes, 4096)?);
                self.gpt = Some(header);
                self.phase = 1;
                self.read(array.address, array.bytes)?;
            }
            1 => {
                let header = self.gpt.take().unwrap();
                let entries = core::slice::from_raw_parts(
                    self.arrays.as_ref().unwrap().pointer(), header.entry_bytes(),
                );
                let partition = header.image(entries)?;
                self.partition = Some(partition);
                self.phase = 2;
                self.read(partition.translate(0, block_bytes).map_err(|_| Error::Invalid)?, block_bytes)?;
            }
            2 => {
                let partition = self.partition.unwrap();
                let n = BootCatalogue::header_bytes(&block[..32], partition.range().bytes)?;
                let retained = (n as u64).checked_add(block_bytes - 1)
                    .ok_or(Error::Capacity)? & !(block_bytes - 1);
                if retained > partition.range().bytes || retained > isize::MAX as u64 {
                    return Err(Error::Capacity);
                }
                self.header = Some(MemoryRegion::allocate(crate::memory::Kind::Program, retained, 4096)?);
                self.phase = 3;
                self.read(partition.translate(0, retained).map_err(|_| Error::Invalid)?, retained)?;
            }
            _ => {
                self.prepare()?;
                MemoryRegion::retire_slot(&mut self.arrays)?;
                MemoryRegion::retire_slot(&mut self.block)?;
                return Ok(true);
            }
        }
        Ok(false)
    }
    unsafe fn prepare(&mut self) -> Result<()> {
        let partition = self.partition.unwrap();
        let cpu = self.header.as_ref().unwrap().pointer();
        let n = BootCatalogue::header_bytes(
            core::slice::from_raw_parts(cpu, 32), self.header.as_ref().unwrap().bytes(),
        )?;
        // Both aliases refer to the SAME original pinned allocation, retained
        // by System for boot lifetime. No public API exports this static slice.
        let catalogue =
            BootCatalogue::parse(core::slice::from_raw_parts(cpu, n), partition.range().bytes)
                .map_err(crate::Error::from)?;
        let count = catalogue.ram_count();
        // Parsed record counts are u32; their metadata fits the x86-64 address space.
        let extent_at = (count * size_of::<Slot>() + align_of::<SourceExtent>() - 1)
            & !(align_of::<SourceExtent>() - 1);
        let bytes = extent_at + size_of::<SourceExtent>();
        self.metadata = Some(
            MemoryRegion::allocate(
                crate::memory::Kind::Program,
                bytes as u64,
                align_of::<Slot>().max(align_of::<SourceExtent>()) as u64,
            )
            .map_err(|_| crate::Error::Capacity)?,
        );
        let metadata = self.metadata.as_ref().unwrap().pointer();
        for i in 0..count {
            metadata.cast::<Slot>().add(i).write(Slot::FREE);
        }
        self.extent = metadata.add(extent_at).cast::<SourceExtent>();
        self.extent.write(partition.extent());
        let storage = core::slice::from_raw_parts_mut(metadata.cast::<Slot>(), count);
        let pins = super::handoff::take_reservations(&catalogue)?;
        let scope = objects::with_memory(|memory| Scope::import_retained(memory, catalogue, storage, pins));
        match scope {
            Ok(scope) => self.scope = Some(scope),
            Err((_, scope)) => {
                self.scope = Some(scope);
                return Err(crate::Error::Invalid);
            }
        }
        Ok(())
    }
    /// Parsed catalogue is metadata only, never loaded bootstrap/model bytes.
    pub fn catalogue(&self) -> &BootCatalogue<'_> {
        self.scope.as_ref().unwrap().catalogue()
    }
}
/// Split borrows of the SAME original owners for one initialization Step.
/// The transport and pins keep the whole System borrowed through drainage.
pub struct Parts<'a, S: BlockQueue> {
    /// Original RAM reservations, not unowned raw physical addresses.
    pub scope: &'a Scope<'static, 'static>,
    /// Original whole logical system Image pin at Disk0.
    pub source: &'a Lease,
    /// Existing device over the original partition's same immutable extent.
    pub disk: DiskDevice<ExtentQueue<'a, S>>,
}
impl<S: BlockQueue> System<S> {
    /// Transfer the SAME live transport into the existing disk Step adapter.
    /// GPT admission already bounded its immutable partition; repeated takes are refused.
    pub fn take_parts(&mut self, max_bytes: u32) -> Result<Parts<'_, S>> {
        let scope = self.scope.as_ref().ok_or(crate::Error::State)?;
        let source = self.source.take().ok_or(crate::Error::State)?;
        let extents = unsafe { core::slice::from_raw_parts(self.extent, 1) };
        let queue = ExtentQueue::new(source.queue, extents);
        let disk = DiskDevice::new(queue, max_bytes);
        Ok(Parts {
            scope,
            source: self.source_pin.as_ref().unwrap(),
            disk,
        })
    }
}

mod initialize;
/// Same original disk activation, advanced by the existing owner passes.
pub use initialize::{Initialize, Initialized};

#[cfg(test)]
mod tests;
