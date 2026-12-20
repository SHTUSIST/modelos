// SPDX-License-Identifier: MIT
//! A model source disk and the reader over it. Every read of a model source
//! (an Image's header and directory, a native body, a graph's metadata and
//! its weights, Flash's missed Experts) is an `Op::Move` Step posted through
//! a `SourceDisk`'s lanes.
//!
//! Moved here from `os/image/activation/body.rs` with G5 (docs/todo.md:46):
//! the reader and the disk are `os`'s, not the body's. One `Move` node a
//! lane at a time into the caller's retained destination. Sector neighbours
//! are saved until the same Move fences.
use crate::{
    engine::{step::Storage, Device, Node, Op, Step},
    image::FileRange,
    memory::{CoherentRam, MemoryRegion, Move},
    model::program::StepTicket,
    platform::objects,
    Error, Result,
};
use alloc::{boxed::Box, vec::Vec};
use core::{
    mem::{align_of, size_of, MaybeUninit},
    ptr,
};

/// The front pad a read's arena must leave: one sector, so a payload that
/// starts part-way into its sector still has its whole command in the arena.
/// Measured on the shipped Image: 1,100 of 1,839 disk loads are not
/// sector-aligned and the largest leading offset is 504 B.
pub const FRONT: u64 = 512;

/// A model source disk: a device a lane, each over the same extents. A
/// weight disk's extents are the catalogue's own record of where each
/// logical object lives; an Image's own disk maps its whole domain to the
/// device at zero. Nothing here guesses a physical offset.
pub struct SourceDisk {
    /// Extent table, borrowed by the queues for the disk's whole life.
    _extents: Option<MemoryRegion<CoherentRam>>,
    /// The devices, their rings and queue records, for every lane's life:
    /// one per negotiated queue, so independent Image pieces and runtime
    /// weight reads fill those queues without waiting for another piece.
    pub(crate) devices: Vec<crate::disk::DiskDevice<SourceQueue>>,
    /// That object's current pin, borrowed by every plan it sources.
    pub(crate) _pin: Option<crate::memory::Lease>,
    pub(crate) capacity: u64,
}

/// Maximum concurrent logical weight lanes; the canonical reader arbitrates
/// their access to the one physical source and preserves completion ownership.
pub const LANES: usize = 4;
pub type SourceQueue = crate::disk::ExtentQueue<
    'static,
    Box<dyn crate::disk::BlockQueue>,
>;
impl SourceDisk {
    /// A device a port, each over the same `extents`, up to `LANES`.
    ///
    /// # Safety
    /// `extents` are admitted against the source device and stay live for its life.
    pub(crate) unsafe fn over<Q: crate::disk::BlockQueue + 'static>(
        reader: &crate::disk::Reader<Q>,
        extents: &'static [crate::resources::SourceExtent],
        source: crate::resources::SourceExtent,
    ) -> Self {
        let mut devices = Vec::with_capacity(LANES);
        let lanes = reader.facts(|q| q.read_lanes().min(LANES));
        for lane in 0..lanes {
            let port = reader.fork_port(Some(lane));
            let queue = crate::disk::ExtentQueue::new(Box::new(port) as Box<dyn crate::disk::BlockQueue>, extents);
            devices.push(crate::disk::DiskDevice::new(queue, u32::MAX));
        }
        Self {
            _extents: None,
            devices,
            _pin: None,
            capacity: source.bytes,
        }
    }
    /// Bind the same source reader to a Linux file transport and Image extents.
    /// # Safety
    /// Serialized owner; `count` decoded Image extents were admitted against `capacity`.
    #[cfg(target_os = "linux")]
    pub unsafe fn from_queue<Q: crate::disk::BlockQueue + 'static>(
        queue: Q, table: MemoryRegion<CoherentRam>, count: usize, capacity: u64,
    ) -> Result<Self> {
        let extents = core::slice::from_raw_parts(table.pointer().cast::<crate::resources::SourceExtent>(), count);
        let mut disk = Self::over(&crate::disk::Reader::new(queue), extents, crate::resources::SourceExtent { logical: 0, physical: 0, bytes: capacity });
        let logical = extents.iter().map(|e| e.logical + e.bytes).max().ok_or(Error::Invalid)?;
        let id = objects::with_memory(|m| {
            m.add_range(crate::memory::Tier::Disk, crate::memory::Range { address: 0, bytes: logical })?;
            m.allocate(crate::memory::Kind::Tensor, crate::memory::Tier::Disk, logical, 1)
        })?;
        disk._pin = Some(objects::with_memory(|m| m.pin(id))?);
        disk._extents = Some(table);
        Ok(disk)
    }
    /// `(remaining, in flight)` over every lane's active transfer.
    pub(crate) fn progress(&self) -> (u64, usize) {
        self.devices
            .iter()
            .fold((0, 0), |(bytes, flight), device| {
                let (remaining, held) = device.progress();
                (bytes.saturating_add(remaining), flight + held)
            })
    }
    /// Bring up the device the Image names and project the catalogue's
    /// extents through each of its queues, a lane each.
    ///
    /// # Safety
    /// Boot core, before any GPU work; the device's BARs and rings stay live
    /// for this body's life.
    pub unsafe fn open(
        source_device: u32,
        catalogue: &'static [u8],
    ) -> core::result::Result<Self, Error> {
        let sources = crate::image::Sources::parse(catalogue)?;
        let count = sources.extent_count();
        let bytes = u64::from(count) * size_of::<crate::resources::SourceExtent>() as u64;
        let table = MemoryRegion::allocate(
            crate::memory::Kind::Program,
            bytes,
            align_of::<crate::resources::SourceExtent>() as u64,
        )?;
        let slice = core::slice::from_raw_parts_mut(
            table.pointer().cast::<crate::resources::SourceExtent>(),
            count as usize,
        );
        for (index, extent) in slice.iter_mut().enumerate() {
            *extent = sources.extent(index as u32).unwrap();
        }
        let port = crate::disk::source::Source::open(source_device)?;
        let logical = port.extent.logical;
        // The catalogue's own logical offsets start at zero; every address
        // this disk is asked about is in the domain above, because the plan's
        // source is that object's base plus the Image's offset. Prefix each
        // extent into the same space, or `slice` searches below every one of
        // them and refuses the span as a gap (measured: r14/r15, `detail=0`).
        crate::resources::SourceExtent::admit(slice, port.extent.bytes)?;
        for extent in slice.iter_mut() {
            extent.logical = extent.logical.checked_add(logical).ok_or(Error::Capacity)?;
            extent.physical += port.extent.physical;
        }
        let extents: &'static [crate::resources::SourceExtent] =
            core::slice::from_raw_parts(table.pointer().cast(), count as usize);
        let mut disk = Self::over(&port.reader, extents, port.extent);
        let object = port.object();
        disk._pin = Some(objects::with_memory(|m| m.pin(object))?);
        disk._extents = Some(table);
        Ok(disk)
    }
    pub(crate) unsafe fn retire(&mut self) -> Result<()> {
        self.devices.clear();
        if let Some(pin) = self._pin.take() {
            objects::with_memory(|m| m.unpin(pin));
        }
        Ok(MemoryRegion::retire_slot(&mut self._extents)?)
    }
}

/// Device-held intervals may overlap across lanes: `busy_ns_sum` is a
/// sum of per-read latencies, never elapsed wall time or a partition of it.
#[derive(Clone, Copy, Default)]
pub struct ReadTiming {
    pub busy_ns_sum: u64,
    pub copy_ns: u64,
    pub bytes: u64,
}
/// The weight source disk after the body's own loads. A model that reads its
/// own logical ranges later (Flash's missed Experts, the RAM seed) reads them
/// through it, one `Move` node a lane at a time in the owner's Step, each
/// directly into retained caller buffers, preserving their sector neighbours.
#[must_use = "Retain the disk and any Step in flight"]
pub struct WeightReader {
    disk: SourceDisk,
    lanes: ReadLanes,
    /// All live lane reads share the owner's open Step and its retained storage.
    step: Option<StepTicket<'static, ()>>,
    spare: Storage<'static>,
    next: u64,
    reads: u64,
    timing: ReadTiming,
}
impl WeightReader {
    /// Take the disk and allocate each lane's stable plan. `first_step`
    /// is the Step ID after the body's own loads.
    ///
    /// # Safety
    /// Boot core; each lane's buffers stay live for the reader's life.
    pub unsafe fn new(
        disk: SourceDisk,
        first_step: u64,
        lanes: usize,
    ) -> Self {
        Self {
            disk,
            lanes: ReadLanes::new(lanes, 0),
            step: None,
            spare: Storage::default(),
            next: first_step,
            reads: 0,
            timing: ReadTiming::default(),
        }
    }
    pub fn capacity(&self) -> u64 {
        self.disk.capacity
    }
    /// Whether any read is in flight.
    pub fn busy(&self) -> bool {
        self.lanes.busy()
    }
    pub(crate) unsafe fn retire(&mut self) -> Result<()> {
        self.lanes.slots.clear();
        self.disk.retire()
    }
    /// Reads completed.
    pub fn timing(&self) -> ReadTiming {
        self.timing
    }
    pub fn reads(&self) -> u64 {
        self.reads
    }
    /// Begin reading `source`, a logical range of the weight source disk, to
    /// `to`, on a free lane; `tag` comes back from `poll` when it is done.
    /// False when every lane holds a read.
    ///
    /// # Safety
    /// Owner core. `to` retains a sector of padding around the payload at
    /// `offset`; no reader or writer touches its rounded span until `poll`.
    pub unsafe fn read(&mut self, source: FileRange, to: &MemoryRegion<CoherentRam>, offset: u64, tag: u32) -> Result<bool> {
        if self.lanes.slots.is_empty()
            || self.step.as_ref().is_some_and(|step| step.step.node_count() > usize::from(u16::MAX))
        {
            return Ok(false);
        }
        if self.step.is_none() {
            self.step = Some(StepTicket::new(
                Step::open_in(self.next, &[], core::mem::take(&mut self.spare)), (), None,
            ));
            self.next += 1;
        }
        self.lanes.read(&mut self.step.as_mut().unwrap().step, self.disk._pin.as_ref().unwrap(), source, to, offset, tag)
    }
    /// Advance every read in flight; the tag of one that drained and whose
    /// payload is at its destination, if any.
    ///
    /// # Safety
    /// Owner core.
    pub unsafe fn poll(&mut self) -> Result<Option<u32>> {
        let Some(step) = self.step.as_mut() else { return Ok(None) };
        let mut ports = [const { core::mem::MaybeUninit::<&mut dyn Device>::uninit() }; LANES];
        for (port, device) in ports.iter_mut().zip(&mut self.disk.devices) {
            port.write(device);
        }
        let devices = core::slice::from_raw_parts_mut(ports.as_mut_ptr().cast(), self.disk.devices.len());
        // A read already fenced by an earlier pass needs no new device scan.
        let mut start = crate::platform::envelope::now_ns();
        let mut landed = self.lanes.landed(&step.step)?;
        if landed.is_none() {
            let before = step.busy().copy_ns;
            let result = step.poll(devices);
            self.timing.busy_ns_sum = self.timing.busy_ns_sum.saturating_add(step.busy().copy_ns - before);
            result?;
            start = crate::platform::envelope::now_ns();
            landed = self.lanes.landed(&step.step)?;
        }
        if let Some((_, bytes)) = landed {
            self.timing.copy_ns = self.timing.copy_ns
                .saturating_add(crate::platform::envelope::now_ns().saturating_sub(start));
            self.timing.bytes = self.timing.bytes.saturating_add(bytes);
            self.reads += 1;
        }
        if !self.lanes.busy() {
            step.step.seal();
            self.spare = self.step.take().unwrap().retire().ok().unwrap().1;
        }
        Ok(landed.map(|(tag, _)| tag))
    }
}
/// One disk load's command geometry, computed from the Image's own offset.
///
/// Split out of `prepare` so the host can run it over the shipped
/// manifest's every load without a boot, which is where its three refusals
/// were found (graph-image-r3, r6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// How far the payload lies into the command: the source's own offset
    /// inside its sector.
    pub leading: usize,
    /// The payload's length, which is what the caller asked for.
    pub logical: usize,
    /// The whole aligned span the command covers.
    pub transfer: u64,
}

impl Plan {
    /// The command for one load: a sector-aligned span of `source.bytes`
    /// starting at the sector at or below `source.offset`, whole sectors
    /// long.
    pub fn of(source: FileRange) -> Self {
        let first = source.offset & !511;
        // A sector offset is under the arena's one-sector front pad.
        let leading = (source.offset - first) as usize;
        Self {
            leading,
            logical: source.bytes as usize,
            transfer: (source.bytes + leading as u64 + 511) & !511,
        }
    }
}

/// A direct sector read owns its saved neighbours until the same node fences.
struct ReadCompletion {
    node: u16,
    tag: u32,
    geometry: Plan,
    to: *mut u8,
    padding: [u8; 1024],
}
/// A stable Move cell and its fenced completion, retained until tag delivery.
struct ReaderLane {
    plan: Box<MaybeUninit<Move>>,
    pending: Option<ReadCompletion>,
}
/// The lanes every Body, cache fill and runtime read goes through, whoever
/// owns the Step (`read` and `landed`, nodes of that same Step, lane
/// `i` its device `first + i`). A lane's plan cell is rewritten only after its
/// node fenced and its payload landed.
pub struct ReadLanes {
    slots: Vec<ReaderLane>,
    /// The Step's device index of lane 0.
    first: usize,
}
impl ReadLanes {
    /// A stable plan cell for each of `count` lanes.
    pub fn new(count: usize, first: usize) -> Self {
        Self {
            slots: (0..count).map(|_| ReaderLane {
                plan: Box::new(MaybeUninit::uninit()),
                pending: None,
            }).collect(),
            first,
        }
    }
    /// Whether any read is in flight.
    pub fn busy(&self) -> bool {
        self.slots.iter().any(|s| s.pending.is_some())
    }
    /// Begin reading `source` to `to` as a node of `step` on a free lane;
    /// `tag` comes back from `landed`. False when every lane holds a read.
    ///
    /// # Safety
    /// As `WeightReader::read`; `from` stays pinned and `step` is posted
    /// with its source disk's devices.
    pub unsafe fn read(
        &mut self,
        step: &mut Step<'static>,
        from: &crate::memory::Lease,
        source: FileRange,
        to: &MemoryRegion<CoherentRam>,
        offset: u64,
        tag: u32,
    ) -> Result<bool> {
        // Lowering the limit never withdraws a posted Move. Count even
        // high-numbered lanes until their completion tags have been collected.
        let limit = crate::tuning::READ_LANES.get();
        if limit < self.slots.len() && self.slots.iter().filter(|s| s.pending.is_some()).count() >= limit {
            return Ok(false);
        }
        let Some(lane) = self.slots.iter().position(|s| s.pending.is_none()) else {
            return Ok(false);
        };
        let planned = Plan::of(source);
        let start = to.pointer().add(offset as usize).sub(planned.leading);
        // Saved padding must include every earlier overlapping payload. Retry
        // after its tag is collected, even if another hardware lane is free.
        if self.slots.iter().filter_map(|s| s.pending.as_ref()).any(|read| {
            (start as usize) < read.to as usize + read.geometry.transfer as usize
                && (read.to as usize) < start as usize + planned.transfer as usize
        }) { return Ok(false); }
        let slot = &mut self.slots[lane];
        let mut target = to.slice(offset - planned.leading as u64, planned.transfer);
        slot.plan.write(objects::with_memory(|m| {
            m.copy_range(&m.region(from, source.offset & !511, planned.transfer), &mut target)
        }));
        let plan = &*slot.plan.as_ptr();
        let node = step.append(Node {
            device: self.first + lane,
            op: Op::Move { plan },
            after: 0,
        });
        let mut read = ReadCompletion { node, tag, geometry: planned, to: start, padding: [0; 1024] };
        let end = planned.leading + planned.logical;
        ptr::copy_nonoverlapping(start, read.padding.as_mut_ptr(), planned.leading);
        ptr::copy_nonoverlapping(start.add(end), read.padding.as_mut_ptr().add(512),
            planned.transfer as usize - end);
        slot.pending = Some(read);
        Ok(true)
    }
    /// The tag and byte count of a fenced read whose sector neighbours are restored.
    ///
    /// # Safety
    /// Owner core; `step` is the Step `read` appended to.
    pub unsafe fn landed(
        &mut self,
        step: &Step<'static>,
    ) -> Result<Option<(u32, u64)>> {
        if let Some(error) = step.failure() { return Err(error); }
        for slot in self.slots.iter_mut() {
            let Some(read) = slot.pending.as_ref() else { continue };
            if step.completed_node(read.node).is_err() { continue; }
            let read = slot.pending.take().unwrap();
            let Plan { leading, logical, transfer } = read.geometry;
            let end = leading + logical;
            ptr::copy_nonoverlapping(read.padding.as_ptr(), read.to, leading);
            ptr::copy_nonoverlapping(read.padding.as_ptr().add(512), read.to.add(end),
                transfer as usize - end);
            return Ok(Some((read.tag, logical as u64)));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    impl SourceDisk {
        /// Handoff/admission fixture only: no queue exists that could accept I/O.
        pub(crate) fn without_io_fixture(capacity: u64) -> Self {
            Self { _extents: None, devices: Vec::new(), _pin: None, capacity }
        }
    }
    /// Delayed, overlapping and failed reads retain their original node ownership.
    #[test]
    fn every_lane_posts_its_read_on_its_own_device() {
        use crate::{engine::{Completion, Posted, Ticket}, memory::{Kind, Tier}};
        struct Lane {
            ticket: Option<Ticket>,
            ready: bool,
            result: Result<()>,
            to: *mut u8,
            bytes: usize,
            value: u8,
        }
        impl Device for Lane {
            fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[crate::Work]) -> Result<Posted> {
                if self.ticket.is_some() { return Ok(Posted::Busy); }
                let Op::Move { plan } = op else { panic!("expected Move") };
                self.to = (objects::map_base() + plan.destination().address) as *mut u8;
                self.bytes = plan.object().bytes as usize;
                self.ticket = Some(ticket);
                Ok(Posted::Accepted)
            }
            fn poll(&mut self) -> Result<Option<Completion>> {
                if !self.ready { return Ok(None); }
                Ok(self.ticket.take().map(|ticket| {
                    unsafe { self.to.write_bytes(self.value, self.bytes); }
                    Completion { ticket, result: self.result, busy_ns: 7 }
                }))
            }
        }
        let _pool = objects::HostPool::new(8 << 20);
        unsafe {
            let object = objects::with_memory(|m| m.allocate(Kind::Tensor, Tier::Ram, 1 << 20, 4096)).unwrap();
            let mut disk = SourceDisk::without_io_fixture(1 << 20);
            disk._pin = Some(objects::with_memory(|m| m.pin(object)).unwrap());
            let target = MemoryRegion::allocate_ram(crate::memory::Kind::Expert, 8192, 4096).unwrap();
            let before = objects::with_memory(|m| m.objects().count());
            let mut reader = WeightReader::new(disk, 1, 3);
            assert_eq!(objects::with_memory(|m| m.objects().count()), before);
            let source = FileRange { offset: 100, bytes: 512 };
            for tag in 0..3u64 {
                assert!(reader.read(FileRange { offset: tag * 8192 + 100, ..source }, &target, 512 + tag * 2048, tag as u32).unwrap());
            }
            assert!(!reader.read(source, &target, 6656, 3).unwrap());
            let capped = |reader: &mut WeightReader, offset, tag| {
                let limit = |n| {
                    let mut out = crate::server::http::Buffer { bytes: &mut [0; 8192], used: 0 };
                    crate::tuning::control(&mut out, None, Some(std::format!("disk.read_lanes={n}").as_bytes()), None).unwrap();
                    assert_eq!(crate::tuning::READ_LANES.get(), n);
                };
                limit(1);
                let result = reader.read(source, &target, offset, tag);
                limit(LANES);
                result.unwrap()
            };
            let [a, b, c]: &mut [Lane; 3] = &mut core::array::from_fn(|i| Lane {
                ticket: None, ready: false, result: Ok(()), to: ptr::null_mut(), bytes: 0, value: (i + 1) as u8,
            });
            let task = reader.step.as_mut().unwrap();
            task.poll(&mut [a, b, c]).unwrap();
            assert_eq!((a.ticket.unwrap().op, b.ticket.unwrap().op, c.ticket.unwrap().op), (0, 1, 2));
            assert_eq!(a.to, target.pointer().add(412));
            assert_eq!(reader.lanes.landed(&task.step), Ok(None));
            b.ready = true;
            task.poll(&mut [a, b, c]).unwrap();
            assert_eq!(reader.lanes.landed(&task.step), Ok(Some((1, 512))));
            let bytes = core::slice::from_raw_parts(target.pointer(), 8192);
            assert_eq!(&bytes[2560..3072], &[2; 512]);
            assert!(bytes[..2560].iter().chain(&bytes[3072..]).all(|&v| v == 0));
            // A free lane cannot snapshot padding over another pending payload.
            assert!(!reader.read(source, &target, 1024, 3).unwrap());
            assert!(!capped(&mut reader, 3072, 3), "two reads remain in flight");
            assert!(reader.read(source, &target, 3072, 3).unwrap());
            let task = reader.step.as_mut().unwrap();
            for _ in 0..2 { task.poll(&mut [a, b, c]).unwrap(); }
            assert_eq!(reader.lanes.landed(&task.step), Ok(Some((3, 512))));
            assert_eq!(&bytes[2560..3072], &[2; 512], "padding retains the previous payload");
            (a.ready, c.ready) = (true, true);
            task.poll(&mut [a, b, c]).unwrap();
            assert_eq!(reader.lanes.landed(&task.step), Ok(Some((0, 512))));
            assert!(!capped(&mut reader, 512, 4), "lane 2 still owns a read even with lane 0 free");
            let task = reader.step.as_mut().unwrap();
            assert_eq!(reader.lanes.landed(&task.step), Ok(Some((2, 512))));
            assert_eq!((&bytes[512..1024], &bytes[4608..5120]), (&[1; 512][..], &[3; 512][..]));
            assert_eq!(task.busy().copy_ns, 28);
            task.step.seal();
            assert!(task.retirement().unwrap().succeeded());
            reader.spare = reader.step.take().unwrap().retire().ok().unwrap().1;
            a.result = Err(Error::Engine);
            assert!(capped(&mut reader, 512, 4), "the final tag released the lane");
            let task = reader.step.as_mut().unwrap();
            assert_eq!(task.step.id(), 2);
            for _ in 0..2 { task.poll(&mut [a, b, c]).unwrap(); }
            assert_eq!(reader.lanes.landed(&task.step), Err(Error::Engine));
            assert!(reader.lanes.busy(), "uncertain destinations remain retained without a tag");
        }
    }
}
