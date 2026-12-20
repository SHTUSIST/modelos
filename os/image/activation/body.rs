// SPDX-License-Identifier: MIT
//! Image bank records into pinned RAM through the same reader and
//! DiskDevice/Move/Step. The directory supplies source, bank and staging geometry.
use super::Parts;
use crate::{
    disk::weights::{Plan, ReadLanes, SourceDisk, WeightReader},
    engine::{Device, Node, Op, Status, Step},
    image::{
        loading::{ImageLoads, LoadBank, LoadSource, BANK_ALIGN, BANK_GAP},
        FileRange, ModelSource,
    },
    memory::{CoherentRam, MemoryRegion, Move, ObjectId, Tier},
    model::program::StepTicket,
    platform::objects,
    Error, Result,
};
use core::{
    mem::MaybeUninit,
    ptr,
};
/// Same original RAM backing after its exact disk Step. Only logical bytes
/// belong to the immutable payload; transfer/page padding is not model data.
pub struct LoadedPart {
    pub source: FileRange,
    pub(super) owner: &'static MemoryRegion<CoherentRam>,
    pub(super) payload: MemoryRegion<&'static CoherentRam>,
}
impl LoadedPart {
    /// Logical payload's byte offset inside its SAME full RAM backing.
    pub fn offset(&self) -> u64 {
        self.payload.address() - self.owner.address()
    }
}
/// One arena's retained backing, its extent, and its Step bookkeeping. A
/// graph body has the program arena, then one arena per tensor bank, then one
/// per control bank (`slot`).
#[derive(Default)]
struct Arena {
    pub(super) buffer: Option<MemoryRegion<CoherentRam>>,
    /// Bytes the plan's destinations reach, which is what the arena holds.
    pub(super) bytes: u64,
}

/// One load's retained owners, from its plan to its drained Step.
pub(super) struct Read {
    /// Native and disposable graph reads own their backing; retained graph
    /// reads land in an arena. Only one destination is set.
    pub(super) buffer: Option<MemoryRegion<CoherentRam>>,
    /// Which arena the destination lives in, and where inside it.
    pub(super) arena: usize,
    pub(super) destination: u64,
    pub(super) source: FileRange,
    plan: Plan,
    /// Initialized by a COPY node of the activation Step.
    pub(super) zero: bool,
    /// Read through the weight source disk rather than the metadata disk.
    weight: bool,
    /// Its node fenced and its neighbours' bytes are restored.
    pub(super) finished: bool,
}

impl Body {
    /// Project this Image's admitted directory into the common load records.
    /// The source keeps its own model/alias geometry; every transfer is driven
    /// by this Body's one bounded Step lifecycle.
    pub unsafe fn new(parts: Parts, now: u64) -> core::result::Result<Self, (Error, Self)> {
        let mut body = Self::empty(
            parts.disk,
            parts.source,
            parts.next_step,
            parts.instance,
            now,
        );
        body.segment = parts.segment;
        body.model = parts.model;
        body.directory = Some(parts.directory);
        let result = if body.is_native() { body.prepare_records() } else { body.prepare(&parts.directory) };
        match result {
            Ok(()) => Ok(body),
            Err(Error::Capacity)
                if body.is_native() && body.waiting_ram.is_some() && body.metadata.is_none() =>
            {
                Ok(body)
            }
            Err(error) => {
                body.failed = Some(error);
                Err((error, body))
            }
        }
    }
    unsafe fn prepare_records(&mut self) -> Result<()> {
        // Source banks share the directory's bounded load records.
        self.count = self.loads(&self.directory())?.iter().try_fold(0, |count, load| {
            match load.source { LoadSource::Disk { .. } => Ok(count + 1), _ => Err(Error::Invalid) }
        })?;
        let layout = self.metadata_layout()?;
        match self.prepare_metadata(&layout) {
            Err(Error::Capacity) => {
                self.waiting_ram = Some(layout.layout);
                Err(Error::Capacity)
            }
            result => result,
        }
    }
    /// One staging piece's sector-aligned read and its RAM backing: the
    /// bytes before its first byte in its first sector, the transfer, the
    /// backing it is read into and that backing's alignment.
    fn staging(source: FileRange) -> (Plan, u64, u64) {
        let plan = Plan::of(source);
        let alignment = crate::gpu::page_tables::BACKING_ALIGNMENT;
        let backing = (plan.transfer + alignment - 1) & !(alignment - 1);
        (plan, backing, alignment)
    }
    /// Reserve this Body's original staging geometry before accepting I/O.
    /// A byte-only hold does not protect aligned extents or Object records.
    /// On refusal, every unposted backing goes back; an existing read's
    /// targets are never replaced or released by this admission.
    pub(crate) unsafe fn reserve_ram(&mut self) -> Result<bool> {
        if !self.is_native() {
            let directory = self.directory();
            if self.waiting_ram.is_some() && self.prepared == 0 {
                self.prepare(&directory)?;
            }
            return Ok(self.waiting_ram.is_none());
        }
        if self.done || self.prepared != 0 || self.step.is_some() {
            return Ok(true);
        }
        if self.metadata.is_none() {
            match self.prepare_records() {
                Ok(()) => {}
                Err(Error::Capacity) if self.waiting_ram.is_some() => return Ok(false),
                Err(error) => return Err(error),
            }
        }
        let directory = self.directory();
        let loads = self.loads(&directory)?;
        if super::retention::reuse(self) {
            self.count = 0;
            self.done = true;
            return Ok(true);
        }
        let admitted = Self::reserve_pieces(
            self.reads, &mut self.prepared, &mut self.waiting_ram,
            loads.iter().map(|load| {
                let LoadSource::Disk { range, .. } = load.source else { unreachable!() };
                (slot(load.bank, directory.tensors.banks()), range)
            }),
        )?;
        if admitted { self.next += self.prepared as u64; }
        Ok(admitted)
    }
    pub(super) fn loads<'a>(&self, directory: &'a crate::image::Directory<'static>) -> Result<ImageLoads<'a, 'static>> {
        let metadata = unsafe { objects::with_memory(|m| m.get(self.source.object()).map(|o| o.bytes)) }
            .map_err(|_| Error::Invalid)?;
        Ok(ImageLoads::new(self.segment, directory, metadata)?)
    }
    pub(crate) fn staging_room_asks(&self) -> Result<impl Iterator<Item = (Tier, crate::memory::Ask)> + Clone + '_> {
        let layout = self.metadata_layout()?.layout;
        let native = self.is_native();
        let loads = if native { Some(self.loads(self.directory.as_ref().unwrap())?.iter()) } else { None };
        Ok(native.then_some((layout.size() as u64, layout.align() as u64))
            .filter(|_| self.metadata.is_none()).into_iter()
            .chain(loads.into_iter().flatten().map(|load| {
                let LoadSource::Disk { range, .. } = load.source else { unreachable!() };
                let (_, bytes, alignment) = Self::staging(range);
                (bytes, alignment)
            }))
            .chain((!native).then_some(()).into_iter()
                .flat_map(move |_| graph_ram_requests(&self.arenas, &self.arena_order, layout)))
            .map(|ask| (Tier::Ram, ask.into())))
    }
    /// Build the original read table during atomic staging admission. No
    /// second owner list or per-piece preparation remains in the I/O loop.
    unsafe fn reserve_pieces(
        reads: *mut Read,
        prepared: &mut usize,
        waiting: &mut Option<core::alloc::Layout>,
        sources: impl IntoIterator<Item = (usize, FileRange)>,
    ) -> Result<bool> {
        for source in sources {
            let (arena, source) = source;
            let (plan, bytes, alignment) = Self::staging(source);
            let layout = core::alloc::Layout::from_size_align(bytes as usize, alignment as usize)
                .map_err(|_| Error::Capacity)?;
            match MemoryRegion::allocate(crate::memory::Kind::Program, bytes, alignment) {
                Ok(buffer) => {
                    reads.add(*prepared).write(Read {
                        source, buffer: Some(buffer), plan, arena, destination: 0,
                        zero: false, weight: false, finished: false,
                    });
                    *prepared += 1;
                }
                Err(crate::memory::Error::NoSpace | crate::memory::Error::Capacity) => {
                    *waiting = Some(layout);
                    while *prepared != 0 {
                        MemoryRegion::retire_slot(&mut (*reads.add(*prepared - 1)).buffer)
                            .map_err(|_| super::upload::engine(line!()))?;
                        *prepared -= 1;
                    }
                    return Ok(false);
                }
                Err(_) => return Err(super::upload::engine(line!())),
            }
        }
        *waiting = None;
        Ok(true)
    }
    /// Charged RAM retained by the original staging pieces or graph arenas.
    pub(crate) fn retained_ram(&self) -> u64 {
        (0..self.prepared).map(|index| unsafe { &*self.reads.add(index) })
            .filter_map(|read| read.buffer.as_ref())
            .chain(self.arenas.iter().filter_map(|arena| arena.buffer.as_ref()))
            .chain(self.metadata.iter()).chain(self.resident.buffers())
            .map(MemoryRegion::bytes).sum()
    }
    pub(crate) fn staging_missing(&self) -> bool {
        self.is_native() && ((self.done && self.count == 0)
            || (0..self.prepared).any(|i| unsafe { (*self.reads.add(i)).buffer.is_none() }))
    }
    /// One original Device/Step action per existing owner pass. Cancellation
    /// deadline is policy and never retires source/target or fabricates data.
    /// One pass of this body's own reads, whichever format it is: a native
    /// Image's records or a graph Image's banks. The two differ in what a
    /// read's destination is, not in how a pass is driven, so the budget
    /// and the failure record are one body's.
    pub fn poll(&mut self, now: u64) -> Result<bool> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.done {
            return Ok(true);
        }
        // Admission has posted no read and owns no read table yet. The
        // owner reclaims/reserves via reserve_ram before its watchdog
        // starts (admitted resets started at that boundary).
        if self.is_native() && self.metadata.is_none() && self.waiting_ram.is_some() {
            return Ok(false);
        }
        let result = (|| unsafe {
            // A directory projects aliases into arenas; an extent header
            // projects bounded private pieces. Neither owns a transfer loop.
            if self.waiting_ram.is_some() {
                if !self.is_native() && self.prepared == 0 {
                    self.prepare(&self.directory())?;
                }
            }
            if self.step.is_some() {
                self.first_move.get_or_insert(now);
                self.last_move = self.last_move.max(now);
            }
            self.advance(now)
        })();
        if let Err(error) = result {
            self.failed = Some(error);
        }
        result
    }

    /// Logs the finished transfer loop. It posts no device work.
    unsafe fn finish_body(&mut self) -> Result<bool> {
        if self.directory.and_then(|directory| directory.native).is_some() {
            super::retention::loaded(self.read_bytes);
            crate::log::note(
                b"ROLE_NATIVE_BODY disk_io_complete instance=",
                &[
                    (b"", self.instance),
                    (b" logical_transfer_bytes=", self.read_bytes),
                    (b" first_accepted_ns=", self.first_dma.ok_or(Error::State)?),
                    (b" last_fenced_ns=", self.last_dma),
                    (b" elapsed_ns=", self.last_dma.saturating_sub(self.first_dma.unwrap())),
                    (b" read_steps_ns=", self.read_ns),
                ],
            );
        }
        else {
        let (first, last) = (self.first_move, self.last_move);
        crate::log::note(
            b"ROLE_GRAPH_BODY disk_steps_complete loads=",
            &[
                (b"", self.count as u64),
                (b" bytes=", (0..self.current).map(|i| (*self.reads.add(i)).plan.logical as u64).sum::<u64>()),
                (b" zero_filled=", (0..self.current).filter(|&i| (*self.reads.add(i)).zero).count() as u64),
                (b" weight_loads=", self.weight as u64),
                // The transfer's own interval, nothing gated on it (quote 157).
                (b" first_move_ns=", first.unwrap_or(0)),
                (b" last_move_ns=", last),
                (b" move_elapsed_ns=", last.saturating_sub(first.unwrap_or(0))),
            ],
        );
        }
        self.done = true;
        Ok(true)
    }
    /// An original disk Move still owns accepted DMA. Observation only;
    /// it grants no access to a source that has not passed its own disk fence.
    pub fn disk_in_flight(&self) -> bool {
        self.disk.devices.iter().any(|device| device.in_flight())
    }
    /// Reserved Objects in bank order. Payload access and COPY remain
    /// unavailable until each original Read's own disk fence.
    pub(super) fn pieces(&self, bank: u32) -> impl Iterator<Item = Result<(ObjectId, Option<LoadedPart>)>> + '_ {
        (0..self.prepared).map(|index| unsafe { &*self.reads.add(index) })
            .filter(move |read| read.arena == bank as usize + 1).map(|read| {
                if let Some(e) = self.failed { return Err(e); }
                let owner = read.buffer.as_ref().ok_or_else(|| super::upload::state(line!()))?;
                Ok((owner.object(), read.finished.then(|| LoadedPart {
                    source: FileRange { offset: read.source.offset - self.segment.initializer().sector * 512, bytes: read.source.bytes },
                    owner,
                    payload: owner.slice(read.plan.leading as u64, read.plan.logical as u64),
                })))
            })
    }
    /// Original complete logical Image extent, independent of staging pieces.
    pub fn source(&self, bank: u32) -> FileRange {
        self.directory().tensors.extent(bank).unwrap()
    }
    pub(crate) fn programs(&self) -> Result<&'static [crate::image::Program<'static>]> {
        Ok(self.programs.as_ref().ok_or(Error::State)?.list)
    }
    fn metadata_layout(&self) -> Result<MetadataLayout> {
        let count = match self.directory.and_then(|directory| directory.native) {
            Some(directory) => directory.metadata().program_count as usize,
            None => self.model().kernel_bindings().len(),
        };
        MetadataLayout::new(self.count, count, self.is_native())
    }
    /// Reads, native Programs and cached demand share one charged frame.
    unsafe fn prepare_metadata(&mut self, layout: &MetadataLayout) -> Result<()> {
        self.metadata = Some(MemoryRegion::allocate(crate::memory::Kind::Program, layout.layout.size() as u64, layout.layout.align() as u64)
            .map_err(|error| match error {
                crate::memory::Error::NoSpace | crate::memory::Error::Capacity => Error::Capacity,
                _ => super::upload::engine(line!()),
            })?);
        let base = self.metadata.as_ref().unwrap().pointer();
        self.reads = base.cast();
        let count = layout.program_count;
        let target = base.add(layout.programs).cast::<crate::image::Program<'static>>();
        let list = if let Some(directory) = self.directory.and_then(|directory| directory.native) {
            for (index, program) in directory.programs().enumerate() {
                target.add(index).write(program);
            }
            core::slice::from_raw_parts(target, count)
        } else {
            self.model().kernel_bindings()
        };
        let requests = base.add(layout.requests).cast::<crate::memory::Ask>();
        for index in 0..layout.request_count {
            requests.add(index).write(crate::memory::Ask::from((0, 4096)));
        }
        let modules = base.add(layout.modules).cast::<crate::image::modules::upload::ModuleInfo>();
        for index in 0..count {
            modules.add(index).write(crate::image::modules::upload::ModuleInfo::new(list[index], index));
        }
        self.programs = Some(ProgramTable {
            modules: core::slice::from_raw_parts_mut(modules, count),
            list,
            requests: core::slice::from_raw_parts_mut(requests, layout.request_count),
            code: None,
            remaining: None,
            execution: None,
        });
        self.waiting_ram = None;
        Ok(())
    }
    /// Inspect immutable modules once; placement and Code admission retries
    /// borrow the same layout and ordered module asks from this charged frame.
    pub(crate) unsafe fn code_requests(&mut self) -> Result<(crate::image::modules::upload::Layout, &'static [crate::memory::Ask], &'static [crate::image::modules::upload::ModuleInfo<'static>])> {
        if self.programs.as_ref().ok_or(Error::State)?.code.is_none() {
            let directory = self.directory();
            let table = self.programs.as_mut().unwrap();
            let (count, mut layout) = super::code::Code::device_requests(table.modules, directory.program_payload(), table.requests)?;
            // Captured QMDs declare their stack beyond the module's local size.
            for index in 0..directory.graphs.count() {
                let Ok(template) = directory.graphs.get(index) else { continue };
                for q in 0..template.qmds() {
                    let words = template.qmd(q).words[37];
                    layout.local_bytes = layout.local_bytes.max(((words & 0xffff) + (words >> 16)).saturating_mul(16));
                }
            }
            table.code = Some((count, layout));
        }
        let table = self.programs.as_ref().unwrap();
        let (count, layout) = table.code.unwrap();
        Ok((layout, core::slice::from_raw_parts(table.requests.as_ptr(), count),
            core::slice::from_raw_parts(table.modules.as_ptr(), table.modules.len())))
    }
    pub(crate) fn execution_layout(&mut self, model: &'static dyn crate::model::Model<'static>, bank: usize, units: u32) -> Result<crate::model::ExecutionLayout> {
        let execution = &mut self.programs.as_mut().unwrap().execution;
        if execution.is_none() { *execution = Some(model.execution_layout(bank, units)?); }
        Ok(execution.unwrap())
    }
    /// Cache the mandatory device demand once beside the same Program list.
    /// Placement retries reuse it while other Images release their allocations.
    pub(crate) unsafe fn remaining_device_requests(
        &mut self,
        tokens: u32,
        compute_units: Option<u32>,
    ) -> Result<&'static [crate::memory::Ask]> {
        let model = self.model();
        let (layout, modules, _) = self.code_requests()?;
        let code = modules.len();
        if self.programs.as_ref().unwrap().remaining.is_none() {
            let resources = super::resources::Resources::device_requests(model, layout, tokens)?;
            let execution = compute_units.map(|units| self.execution_layout(model, layout.largest_constant, units)).transpose()?;
            let table = self.programs.as_mut().unwrap();
            let out = &mut *table.requests;
            let end = code + resources.len();
            out[code..end].copy_from_slice(&resources);
            let mut next = end;
            if let Some(execution) = execution {
                out[next] = (super::large(execution.workspace_bytes)?, 2 << 20).into();
                next += 1;
            }
            table.remaining = Some(next);
        }
        let table = self.programs.as_ref().unwrap();
        Ok(core::slice::from_raw_parts(table.requests.as_ptr(), table.remaining.unwrap()))
    }
    /// Nonoverlapping GPU continuation after ALL reserved disk Step IDs,
    /// including reads not prepared yet. This grants no data readiness.
    pub fn next_step_id(&self) -> Result<u64> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        Ok(self.next + (self.count - self.prepared) as u64)
    }
    /// Retire original readers and staging after their last model/GPU user.
    /// # Safety
    /// Every accepted Step and every alias of these backings has drained.
    pub(crate) unsafe fn retire(&mut self) -> Result<bool> {
        if let Some(step) = self.step.as_mut() {
            if self.gpu.is_none() && self.current == self.count {
                step.step.seal();
            }
        }
        self.step = None;
        self.read_lanes = [None, None];
        if let Some(reader) = self.retained.as_mut() {
            reader.retire()?;
            self.retained = None;
        }
        if let Some(model) = self.model {
            if !model.drain_weights()? {
                return Ok(false);
            }
            self.retained = model.release_weights()?;
            self.model = None;
            if self.retained.is_some() {
                return Ok(false);
            }
        }
        if let Some(disk) = self.weight_disk.as_mut() {
            disk.retire()?;
            self.weight_disk = None;
        }
        while let Some(&(_, id)) = self.inherited.last() {
            objects::with_memory(|m| m.free(id)).map_err(|_| Error::Engine)?;
            self.inherited.pop();
        }
        if self.prepared != 0 {
            MemoryRegion::retire_slot(&mut (*self.reads.add(self.prepared - 1)).buffer)
                .map_err(|_| Error::Engine)?;
            self.prepared -= 1;
            return Ok(false);
        }
        for arena in &mut self.arenas {
            if arena.buffer.is_some() {
                MemoryRegion::retire_slot(&mut arena.buffer).map_err(|_| Error::Engine)?;
                return Ok(false);
            }
        }
        if self.resident.retire_next()? {
            return Ok(false);
        }
        MemoryRegion::retire_slot(&mut self.metadata).map_err(|_| Error::Engine)?;
        self.programs = None;
        self.reads = ptr::null_mut();
        self.count = 0;
        self.current = 0;
        self.prepared = 0;
        Ok(true)
    }
}

/// One charged Read/native Program/demand frame. Its size
/// follows the load plan and model declaration, including callable imports.
struct MetadataLayout {
    pub layout: core::alloc::Layout,
    pub programs: usize,
    pub program_count: usize,
    pub modules: usize,
    pub requests: usize,
    pub request_count: usize,
}
impl MetadataLayout {
    pub fn new(reads: usize, count: usize, native: bool) -> Result<Self> {
        use core::alloc::Layout;
        let (layout, programs) = Layout::array::<Read>(reads).map_err(|_| Error::Capacity)?
            .extend(Layout::array::<crate::image::Program<'_>>(if native { count } else { 0 }).map_err(|_| Error::Capacity)?)
            .map_err(|_| Error::Capacity)?;
        let (layout, modules) = layout
            .extend(Layout::array::<crate::image::modules::upload::ModuleInfo<'_>>(count).map_err(|_| Error::Capacity)?)
            .map_err(|_| Error::Capacity)?;
        // Resources supplies state/local/metadata and C7 descriptor backing
        // after at most one code allocation per declared Program;
        // Acceptance then supplies its workspace.
        let request_count = count.checked_add(5).ok_or(Error::Capacity)?;
        let (layout, requests) = layout
            .extend(Layout::array::<crate::memory::Ask>(request_count).map_err(|_| Error::Capacity)?)
            .map_err(|_| Error::Capacity)?;
        Ok(Self {
            layout: layout.pad_to_align(),
            programs,
            program_count: count,
            modules,
            requests,
            request_count,
        })
    }
}
struct ProgramTable {
    modules: &'static mut [crate::image::modules::upload::ModuleInfo<'static>],
    list: &'static [crate::image::Program<'static>],
    requests: &'static mut [crate::memory::Ask],
    code: Option<(usize, crate::image::modules::upload::Layout)>,
    remaining: Option<usize>,
    execution: Option<crate::model::ExecutionLayout>,
}

/// One retained graph body activation.
#[must_use = "Retain original body/reader/Step owners through actual drainage or reset"]
pub struct Body {
    pub(crate) banks: super::residency::Banks,
    pub(crate) disk: SourceDisk,
    source: &'static crate::memory::Lease,
    pub(super) segment: ModelSource,
    /// New grants for both untouched VRAM banks, transferred to Upload.
    pub(super) inherited: alloc::vec::Vec<(usize, ObjectId)>,
    metadata: Option<MemoryRegion<CoherentRam>>,
    /// The metadata disk's admitted extent, which the plan is bounded by.
    arenas: alloc::vec::Vec<Arena>,
    /// Largest retained arenas first; their identity stays in directory order.
    arena_order: alloc::vec::Vec<usize>,
    /// The resident Experts (`memory::tier::resident`): the model's in-place
    /// cache, a VRAM prefix and a RAM suffix.
    pub(crate) resident: crate::memory::tier::resident::Resident,
    /// The weight source device, brought up only when the plan names one.
    pub(crate) weight_disk: Option<SourceDisk>,
    /// The reader over it, when the model handed it back.
    pub(crate) retained: Option<WeightReader>,
    /// Metadata and weight reads in this Step; cache fill reuses the weight lanes.
    read_lanes: [Option<ReadLanes>; 2],
    pub(super) reads: *mut Read,
    pub(super) count: usize,
    pub(super) current: usize,
    pub(crate) next: u64,
    /// One activation Step joins Image disk lanes, weight lanes and GPU Ops.
    pub(crate) step: Option<StepTicket<'static, ()>>,
    /// Loads appended to the Step, a prefix of the plan.
    appended: usize,
    /// The channel's copy engine while Upload's Moves are nodes of this
    /// Step (device `Image lanes + weight lanes`): a native Image's loads and its
    /// copies into VRAM are one Step of disk and DMA Ops.
    pub(crate) gpu: Option<crate::gpu::device::mover::Mover<'static, 'static>>,
    /// Initialized read records, with their original admitted backing.
    prepared: usize,
    /// The backing admission a native read is waiting on, so the Engine can
    /// shed a drained parked body's RAM and retry.
    pub(crate) waiting_ram: Option<core::alloc::Layout>,
    pub(crate) failed: Option<Error>,
    /// Loads the plan names from the weight source.
    weight: u32,
    done: bool,
    pub(crate) started: u64,
    /// The first and last time a load was seen in flight: the raw evidence
    /// a GB/s figure is computed from, not a claim.
    first_move: Option<u64>,
    last_move: u64,
    /// A model frame bound before bank placement. The Qwen schema binds its
    /// tensor views in Code after their upload fence.
    model: Option<&'static dyn crate::model::Model<'static>>,
    programs: Option<ProgramTable>,
    /// The first and last accepted native DMA, and the read wall time.
    first_dma: Option<u64>,
    read_started: Option<u64>,
    last_dma: u64,
    read_ns: u64,
    read_bytes: u64,
    /// The common outer directory and its retained model-specific tables.
    directory: Option<crate::image::Directory<'static>>,
    pub(crate) instance: u64,
}

/// The cache fill's reads through the body's Step.
struct Fill<'r> {
    reader: &'r mut ReadLanes,
    step: &'r mut Step<'static>,
    source: &'r crate::memory::Lease,
}
impl crate::memory::tier::resident::SlotReads for Fill<'_> {
    unsafe fn landed(&mut self) -> Result<Option<u32>> {
        self.reader.landed(self.step).map(|done| done.map(|(tag, _)| tag))
    }
    fn busy(&self) -> bool {
        self.reader.busy()
    }
    unsafe fn read(&mut self, source: FileRange, to: &MemoryRegion<CoherentRam>, offset: u64, tag: u32) -> Result<bool> {
        self.reader.read(self.step, self.source, source, to, offset, tag)
    }
}

const PROGRAM: usize = 0;
use crate::model::MAX_CACHE_CHUNKS;
/// The retained allocation order, followed by the shared metadata frame.
fn graph_ram_requests<'a>(arenas: &'a [Arena], order: &'a [usize], metadata: core::alloc::Layout) -> impl Iterator<Item = (u64, u64)> + Clone + 'a {
    order.iter().map(|&index| (arenas[index].bytes, BANK_ALIGN))
        .chain(core::iter::once((metadata.size() as u64, metadata.align() as u64)))
}

impl Body {
    /// Whether tensor views bind from the embedded Qwen schema.
    pub fn is_native(&self) -> bool {
        self.directory.and_then(|directory| directory.native).is_some()
    }


    /// A body with every read field empty and nothing planned.
    fn empty(
        disk: crate::disk::weights::SourceDisk,
        source: &'static crate::memory::Lease,
        next: u64,
        instance: u64,
        now: u64,
    ) -> Self {
        Self {
            banks: super::residency::Banks::EMPTY,
            disk,
            source,
            inherited: alloc::vec::Vec::new(),
            segment: ModelSource::Native {
                image: crate::image::BootSegment {
                    kind: 0,
                    device: 0,
                    physical: 0,
                    bytes: 0,
                    sector: 0,
                    crc: 0,
                    source_device: 0,
                },
            },
            metadata: None,
            arenas: alloc::vec::Vec::new(),
            arena_order: alloc::vec::Vec::new(),
            resident: crate::memory::tier::resident::Resident::new(),
            weight_disk: None,
            retained: None,
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next,
            step: None,
            appended: 0,
            read_lanes: [None, None],
            gpu: None,
            prepared: 0,
            waiting_ram: None,
            failed: None,
            weight: 0,
            done: false,
            started: now,
            first_move: None,
            last_move: 0,
            model: None,
            programs: None,
            first_dma: None,
            read_started: None,
            last_dma: 0,
            read_ns: 0,
            read_bytes: 0,
            directory: None,
            instance,
        }
    }

    unsafe fn open_weight_disk(&mut self, catalogue: &'static [u8]) -> Result<()> {
        let ModelSource::Graph { source_device, .. } = self.segment else { return Err(Error::Invalid) };
        self.weight_disk = Some(SourceDisk::open(source_device, catalogue)?);
        Ok(())
    }

    unsafe fn prepare(&mut self, directory: &crate::image::Directory<'static>) -> Result<()> {
        let catalogue = directory.part(crate::image::Part::Catalogue)?.ok_or(Error::Invalid)?;
        // This immutable view borrows the admitted directory, not the mutable Body.
        let loads = self.loads(directory)?;
        self.count = loads.iter().count();
        let tensor_banks = directory.tensors.banks();
        // A RAM retry reuses the original geometry and allocation order.
        if self.arenas.is_empty() {
            let arenas = 1 + tensor_banks as usize + directory.controls().banks() as usize;
            self.arenas.try_reserve_exact(arenas).map_err(|_| Error::Capacity)?;
            self.arenas.resize_with(arenas, Arena::default);
            // Each arena's size is the furthest destination its class reaches.
            // The plan's destinations are the Image's own layout, so this is a
            // measurement of that layout, never a guessed capacity.
            for load in loads.iter() {
                if let LoadSource::LogicalDisk { .. } = load.source {
                    self.weight += 1;
                }
                let arena = slot(load.bank, tensor_banks);
                // A disk read's transfer is the span plus its leading offset
                // rounded out to a sector, so the arena must hold exactly what
                // the plan below is going to admit — computed the same way here,
                // or `copy_range`'s destination bound refuses the last span.
                let offset = match load.source {
                    LoadSource::Disk { range, .. } | LoadSource::LogicalDisk { range, .. } => range.offset,
                    LoadSource::Zero => 0,
                };
                let transfer = crate::disk::weights::Plan::of(FileRange { offset, bytes: load.bytes }).transfer;
                let end = load.destination_offset + transfer;
                self.arenas[arena].bytes = self.arenas[arena].bytes.max(end);
            }
            // Each tensor and control bank is mapped whole at its alias VA, so its
            // arena covers the bank to its end, not only the bytes the loads write.
            for (first, tensors) in [(1, &directory.tensors), (1 + tensor_banks as usize, directory.controls())] {
                for b in 0..tensors.banks() {
                    let bytes = tensors.bank(b).bytes;
                    if bytes != 0 {
                        let arena = &mut self.arenas[first + b as usize];
                        arena.bytes = arena.bytes.max(BANK_ALIGN + bytes + BANK_GAP);
                    }
                }
            }
            self.arena_order.try_reserve_exact(arenas).map_err(|_| Error::Capacity)?;
            for index in 0..arenas {
                if self.keeps_arena(index) {
                    self.arenas[index].bytes = self.arenas[index].bytes.next_multiple_of(BANK_ALIGN);
                    self.arena_order.push(index);
                }
            }
            let arenas = &self.arenas;
            self.arena_order.sort_unstable_by(|a, b| arenas[*b].bytes.cmp(&arenas[*a].bytes).then(a.cmp(b)));
        }
        // Cache backing is placed AFTER dense/program VRAM allocations. Its
        // immutable disk payload is streamed through one reused RAM chunk,
        // so retaining one RAM mirror per VRAM chunk cannot limit residency.
        let Some(model) = self.model else {
            return Ok(());
        };
        if model.cache().is_some() {
            // A RAM retry continues after chunks retained before admission.
            for index in self.resident.wanted_chunks()..MAX_CACHE_CHUNKS {
                let Some(next) = model.cache_chunk(index)? else { break };
                self.resident.push(next);
            }
        }
        // Mandatory arenas precede the optional cache. Ask the original RAM
        // allocator about their actual ordered extents before opening the
        // weight port or creating a partial body. Cache chunks already leave
        // room for descriptors and later activation stages.
        let metadata = self.metadata_layout()?;
        let room = objects::with_memory(|m| {
            m.room_query([Tier::Ram], None, 0, graph_ram_requests(&self.arenas, &self.arena_order, metadata.layout).map(|ask| Ok((Tier::Ram, ask.into()))))
        })
        .map_err(|_| Error::Capacity)?;
        if room.is_some() {
            let bytes: u64 = graph_ram_requests(&self.arenas, &self.arena_order, metadata.layout).map(|(bytes, _)| bytes).sum();
            self.waiting_ram = Some(
                core::alloc::Layout::from_size_align(
                    usize::try_from(bytes).map_err(|_| Error::Capacity)?,
                    BANK_ALIGN as usize,
                )
                .map_err(|_| Error::Capacity)?,
            );
            return Ok(());
        }
        self.waiting_ram = None;
        // The room query is a snapshot: a refusal of these allocations returns
        // every unposted backing and waits for RAM reclaim, like a refused
        // room query, instead of failing the wake.
        let staged = (|| -> Result<()> {
            for &index in &self.arena_order {
                let arena = &mut self.arenas[index];
                let bytes = arena.bytes;
                if bytes == 0 {
                    continue;
                }
                arena.buffer = Some(MemoryRegion::allocate(crate::memory::Kind::Program, bytes, BANK_ALIGN).map_err(|_| Error::Capacity)?);
            }
            // Device queue records are small RAM allocations too. Open the
            // weight port only after the mandatory arenas, or its own metadata
            // could split the very gap the largest arena was admitted against.
            // A model with a RAM expert tier reads its missed Experts through
            // this disk even when the wake loads no weights itself.
            if self.weight != 0 || self.resident.wanted_chunks() != 0 || model.ram_tier().is_some() {
                self.open_weight_disk(catalogue)?;
            }
            // Disk and zero records share the activation Step and Image order.
            self.prepare_metadata(&metadata)?;
            Ok(())
        })();
        if let Err(Error::Capacity) = staged {
            for arena in &mut self.arenas { arena.buffer = None; }
            self.weight_disk = None;
            self.metadata = None;
            self.waiting_ram = Some(metadata.layout);
            return Ok(());
        }
        staged?;
        for (count, load) in loads.iter().enumerate() {
            let (source, zero, weight) = match load.source {
                LoadSource::Disk { range, .. } => (range, false, false),
                LoadSource::Zero => (
                    FileRange {
                        offset: 0,
                        bytes: load.bytes,
                    },
                    true,
                    false,
                ),
                // A logical offset into the weight source: the same Move,
                // preserved by that device's own ExtentQueue.
                LoadSource::LogicalDisk { range, .. } => (range, false, true),
            };
            let arena = slot(load.bank, tensor_banks);
            self.reads.add(count).write(Read {
                buffer: None,
                arena,
                destination: load.destination_offset,
                source,
                plan: Plan::of(source),
                zero,
                weight,
                finished: false,
            });
        }
        // No cache slot is visible until the deferred disk/CE stream fenced.
        model.cache_filled(0);
        self.prepared = self.count;
        Ok(())
    }

    /// Post the Step's ready nodes to its admitted disk lanes.
    unsafe fn advance(&mut self, now: u64) -> Result<bool> {
        if self.waiting_ram.is_some() && !self.is_native() && self.prepared == 0 {
            return Ok(false);
        }
        if self.current == self.prepared && self.prepared < self.count {
            return Ok(false);
        }
        if self.current == self.count {
            return self.finish_body();
        }
        if self.step.is_none() {
            let id = self.next;
            let step = Step::open(id, &[]);
            self.next += 1;
            self.step = Some(StepTicket::new(step, (), None));
        }
        self.finish_fenced(now)?;
        self.append_ready()?;
        self.step_pass()?;
        if self.current < self.appended && self.step.as_ref().unwrap().step.has_posted_work() {
            self.first_dma.get_or_insert(now);
            self.read_started.get_or_insert(now);
        }
        self.finish_fenced(now)?;
        // The Step stays open after the last load, for either Image kind:
        // the activation's GPU stages append their reads, copies and
        // Programs to it (`attach_gpu`) and the last of them seals it.
        if self.step.as_ref().ok_or(Error::State)?.step.status() != Status::Complete {
            return Ok(false);
        }
        // Every load fenced and finished: the Step retires, and the next pass
        // checks what landed (`finish_body`).
        self.step = None;
        Ok(false)
    }
    /// Submit loads in plan order through the same lanes as cache/runtime
    /// reads. ReadLanes retains each Move and restores sector neighbours
    /// before its tag returns; Upload fences zero records on the same Step.
    unsafe fn append_ready(&mut self) -> Result<()> {
        while self.appended < self.prepared {
            let index = self.appended;
            if !self.is_native() && !(*self.reads.add(index)).zero
                && !self.prepare_streamed_read(index)? { break; }
            let read = &*self.reads.add(index);
            if read.zero {
                if !read.finished { break; }
                self.appended += 1;
                continue;
            }
            // Different disks have separate lanes; preserve Image ordering
            // when their rounded writes share an arena's bytes.
            if index > 0 {
                let previous = &*self.reads.add(index - 1);
                if previous.weight != read.weight && !previous.finished && !previous.zero
                    && previous.buffer.is_none() && read.buffer.is_none() && previous.arena == read.arena
                {
                    let before = previous.destination - previous.plan.leading as u64;
                    let start = read.destination - read.plan.leading as u64;
                    if before < start + read.plan.transfer && start < before + previous.plan.transfer { break; }
                }
            }
            let disk = usize::from(read.weight);
            if self.read_lanes[disk].is_none() {
                let (count, first) = if read.weight {
                    (self.weight_disk.as_ref().ok_or(Error::State)?.devices.len(), self.disk.devices.len())
                } else { (self.disk.devices.len(), 0) };
                self.read_lanes[disk] = Some(ReadLanes::new(count, first));
            }
            let (source, offset) = if read.buffer.is_some() {
                // Private staging keeps the whole transfer, including its padding.
                (FileRange { offset: read.source.offset & !511, bytes: read.plan.transfer }, 0)
            } else { (read.source, read.destination) };
            let target = read.buffer.as_ref()
                .or_else(|| self.arenas.get(read.arena)?.buffer.as_ref())
                .ok_or(Error::State)?;
            let from = if read.weight {
                self.weight_disk.as_ref().unwrap()._pin.as_ref().ok_or(Error::State)?
            } else { self.source };
            if !self.read_lanes[disk].as_mut().unwrap().read(
                &mut self.step.as_mut().ok_or(Error::State)?.step, from, source, target, offset, index as u32,
            )? { break; }
            self.appended += 1;
        }
        Ok(())
    }
    /// Advance the original ticket with one device order: the Image lanes,
    /// weight lanes, then the GPU. ReadLanes restores landed neighbours in
    /// the body's pass before their buffers can be reused.
    pub(crate) unsafe fn step_pass(&mut self) -> Result<()> {
        let step = self.step.as_mut().ok_or_else(|| super::upload::state(line!()))?;
        let mut ports = [const { MaybeUninit::<&mut dyn Device>::uninit() }; 2 * crate::disk::weights::LANES + 1];
        let mut count = 0;
        for lane in self.disk.devices.iter_mut()
            .chain(self.weight_disk.iter_mut().flat_map(|disk| &mut disk.devices)) {
            ports[count].write(lane);
            count += 1;
        }
        if let Some(gpu) = self.gpu.as_mut() {
            ports[count].write(gpu);
            count += 1;
        }
        let devices = core::slice::from_raw_parts_mut(ports.as_mut_ptr().cast(), count);
        step.poll(devices).map_err(|e| if matches!(e, Error::State) { super::upload::state(line!()) } else { e })
    }
    /// The channel's copy engine joins this Step for Upload's Moves. A body
    /// whose Step already retired opens a fresh one: a wake copies from the
    /// RAM the loads left and reads nothing.
    pub(crate) fn attach_gpu(
        &mut self,
        mut gpu: crate::gpu::device::mover::Mover<'static, 'static>,
        pool: &'static crate::gpu::copy::Pool<'static>,
    ) -> core::result::Result<(), crate::gpu::device::mover::Mover<'static, 'static>> {
        if self.gpu.is_some() {
            return Err(gpu);
        }
        if self.step.is_none() {
            let id = self.next;
            let step = Step::open(id, &[]);
            self.next += 1;
            self.step = Some(StepTicket::new(step, (), None));
        }
        gpu.pool = Some(pool);
        self.gpu = Some(gpu);
        Ok(())
    }
    /// One of Upload's Moves, a node of this Step on the copy engine.
    pub(crate) fn append_gpu(&mut self, plan: &'static Move) -> Result<u16> {
        let device = self.disk.devices.len() + self.weight_disk.as_ref().map_or(0, |d| d.devices.len());
        Ok(self.step.as_mut().ok_or_else(|| super::upload::state(line!()))?.step.append(Node {
            device,
            op: Op::Move { plan },
            after: 0,
        }))
    }
    /// Close this Step to further nodes: the joined stage's last node is in.
    pub(crate) fn seal_gpu(&mut self) -> Result<()> {
        self.step.as_mut().ok_or(Error::State)?.step.seal();
        Ok(())
    }
    /// Once the sealed Step fenced every node and every load finished, the
    /// channel's device and the Step itself: the Step is the activation's
    /// proof, which the Instance's binding names (`Resources::completed_step`).
    pub(crate) unsafe fn take_gpu_step(
        &mut self,
    ) -> Result<
        Option<(
            crate::gpu::execution::GpuDevice<'static, 'static>,
            StepTicket<'static, ()>,
        )>,
    > {
        let step = self.step.as_ref().ok_or_else(|| super::upload::state(line!()))?;
        if step.step.status() != Status::Complete || self.current != self.count {
            return Ok(None);
        }
        let gpu = self.gpu.take().ok_or(Error::State)?;
        match gpu.into_device() {
            Ok(device) => Ok(self.step.take().map(|step| (device, step))),
            Err(gpu) => {
                self.gpu = Some(gpu);
                Ok(None)
            }
        }
    }
    /// Whether node `node` of this Step fenced.
    pub(crate) fn gpu_node_done(&self, node: u16) -> bool {
        self.step
            .as_ref()
            .is_some_and(|step| step.step.completed_node(node).is_ok())
    }
    /// Collect landed tags; `current` publishes the prefix of finished loads.
    unsafe fn finish_fenced(&mut self, now: u64) -> Result<()> {
        let step = self.step.as_ref().ok_or_else(|| super::upload::state(line!()))?;
        for lanes in self.read_lanes.iter_mut().flatten() {
            while let Some((index, _)) = lanes.landed(&step.step)? {
                let read = &mut *self.reads.add(index as usize);
                read.finished = true;
                self.read_bytes += read.plan.transfer;
                if let Some(started) = self.read_started.take() {
                    self.read_ns += now.saturating_sub(started);
                }
                self.last_dma = now;
            }
        }
        while self.current < self.count && (*self.reads.add(self.current)).finished {
            self.current += 1;
        }
        Ok(())
    }
    /// The RAM tier chunks the model still holds RAM for.
    pub(crate) fn ram_tier_chunks(&self) -> usize {
        self.model().ram_tier().map_or(0, |tier| {
            (0..crate::memory::tier::POOL_CHUNKS)
                .take_while(|&index| tier.chunk(index).is_some())
                .count()
        })
    }
    /// Native cache parts had no Image VA. Their original MMU owner has now
    /// fenced all mappings; publish those exact addresses before any copy.
    pub(crate) fn bind_cache(
        &mut self,
        vram: &[Option<ObjectId>; MAX_CACHE_CHUNKS],
        mappings: &[&crate::gpu::page_tables::Mapping],
    ) -> Result<()> {
        if self.model().cache().is_some_and(|cache| cache.va == 0) {
            if let Some(base) = self.resident.bind_mappings(vram, mappings) {
                self.model().bind_cache(base, self.resident.layout())?;
            }
        }
        Ok(())
    }
    /// Fill a chunk from the weight disk as nodes of this Step on the weight
    /// lanes, so the activation's reads and copies are one Step. The caller
    /// polls and posts the Step (`step_pass`) and does not reset
    /// cursor/landed, or reuse the stage, until the chunk's copy fenced.
    pub(crate) unsafe fn fill_cache_chunk(
        &mut self,
        chunk: usize,
        cursor: &mut u32,
        landed: &mut u32,
    ) -> Result<bool> {
        // A park retired the weight port; a wake that refills cache chunks opens it again.
        if self.weight_disk.is_none() {
            let catalogue = self.directory().part(crate::image::Part::Catalogue)?.ok_or(Error::Invalid)?;
            self.open_weight_disk(catalogue)?;
        }
        let disk = self.weight_disk.as_ref().ok_or_else(|| super::upload::state(line!()))?;
        if self.read_lanes[1].is_none() {
            self.read_lanes[1] = Some(ReadLanes::new(disk.devices.len(), self.disk.devices.len()));
        }
        let model = self.model.ok_or_else(|| super::upload::state(line!()))?;
        let mut reads = Fill {
            reader: self.read_lanes[1].as_mut().unwrap(),
            step: &mut self.step.as_mut().ok_or_else(|| super::upload::state(line!()))?.step,
            source: disk._pin.as_ref().ok_or_else(|| super::upload::state(line!()))?,
        };
        self.resident.fill(
            chunk,
            cursor,
            landed,
            &mut reads,
            |slot, parts| model.cache_parts(slot, parts).map_err(|_| Error::Invalid),
            |slot| model.cache_slot_offset(slot),
        )
    }

    unsafe fn prepare_streamed_read(&mut self, index: usize) -> Result<bool> {
        let read = &*self.reads.add(index);
        if self.arenas[read.arena].buffer.is_none() && read.buffer.is_none() {
            if (0..self.prepared).any(|i| (*self.reads.add(i)).buffer.is_some()) { return Ok(false); }
            let pieces = || (0..self.prepared).filter(|&i| !(*self.reads.add(i)).zero && self.streamed_read(i).is_some());
            let bytes = pieces().map(|i| (*self.reads.add(i)).plan.transfer).max().unwrap().next_multiple_of(BANK_ALIGN);
            for i in pieces().take(2) {
                match MemoryRegion::allocate(crate::memory::Kind::Program, bytes, BANK_ALIGN) {
                    Ok(buffer) => (*self.reads.add(i)).buffer = Some(buffer),
                    // Short of RAM is a wait for reclaim, not a failed wake:
                    // return the first chunk and ask the owner for room.
                    Err(crate::memory::Error::NoSpace | crate::memory::Error::Capacity) => {
                        for j in pieces().take(2) {
                            MemoryRegion::retire_slot(&mut (*self.reads.add(j)).buffer).map_err(|_| Error::Engine)?;
                        }
                        self.waiting_ram = core::alloc::Layout::from_size_align(bytes as usize, BANK_ALIGN as usize).ok();
                        return Ok(false);
                    }
                    Err(_) => return Err(Error::Engine),
                }
            }
            self.waiting_ram = None;
        }
        Ok(true)
    }
    fn keeps_arena(&self, slot: usize) -> bool {
        if slot == 0 { return true; }
        let directory = self.directory();
        let (tensors, bank) = if slot <= directory.tensors.banks() as usize {
            (directory.tensors, slot - 1)
        } else { (*directory.controls(), slot - 1 - directory.tensors.banks() as usize) };
        let bank = tensors.bank(bank as u32);
        bank.keep_staging != 0 || bank.tier != 1 || bank.aliases == 0
    }
    pub(crate) unsafe fn allocate_arena(&mut self, slot: usize) -> Result<()> {
        let arena = &mut self.arenas[slot];
        if arena.buffer.is_none() && arena.bytes != 0 {
            arena.bytes = arena.bytes.next_multiple_of(BANK_ALIGN);
            arena.buffer = Some(MemoryRegion::allocate(crate::memory::Kind::Program, arena.bytes, BANK_ALIGN).map_err(|_| Error::Capacity)?);
        }
        Ok(())
    }
    pub(crate) unsafe fn streamed_read(&self, index: usize) -> Option<(usize, u64)> {
        let read = &*self.reads.add(index);
        (read.arena != 0 && self.arenas[read.arena].buffer.is_none())
            .then(|| (read.arena, read.destination - BANK_ALIGN))
    }
    pub(crate) unsafe fn read_source(&self, index: usize) -> Option<LoadedPart> {
        let read = &*self.reads.add(index);
        if !read.finished { return None; }
        let owner = read.buffer.as_ref()?;
        Some(LoadedPart { source: read.source, owner, payload: owner.slice(read.plan.leading as u64, read.source.bytes) })
    }
    /// Transfer a staging owner only after its COPY node fenced. Its GPU mapping
    /// stays pinned across reads; Upload retires both slots after the last COPY.
    pub(crate) unsafe fn release_read(&mut self, index: usize) {
        if let Some(next) = (index + 1..self.prepared).find(|&i| {
            let read = &*self.reads.add(i);
            !read.zero && read.buffer.is_none() && self.streamed_read(i).is_some()
        }) {
            (*self.reads.add(next)).buffer = (*self.reads.add(index)).buffer.take();
        }
    }
    /// One arena's extent, for a caller that maps it. Slot 0 is the program
    /// arena for bank-backed code; native ELF modules use the retained suffix.
    /// A tensor or control bank's slot is `bank_slot`.
    pub fn arena(&self, slot: usize) -> Result<(ObjectId, u64)> {
        let arena = self.arenas.get(slot).ok_or(Error::Invalid)?;
        Ok((
            arena.buffer.as_ref().ok_or(Error::State)?.object(),
            arena.bytes,
        ))
    }
    /// The arena slot of a tensor or control bank.
    pub fn bank_slot(&self, control: bool, bank: u32) -> usize {
        let bank = if control { LoadBank::Control(bank) } else { LoadBank::Tensor(bank) };
        slot(bank, self.directory().tensors.banks())
    }
    /// One arena's **actual** extent, which is the RAM object's own
    /// length. `Space::map` refuses when the reservation's range and the
    /// object disagree, and an object may hold more than the plan asked for,
    /// so a caller maps this number rather than the plan's high water mark.
    pub fn arena_bytes(&self, slot: usize) -> Option<u64> {
        let arena = self.arenas.get(slot)?;
        Some(arena.buffer.as_ref()?.bytes())
    }
    /// The model this body's Image was admitted for, which is what names the
    /// kernels inside each bank.
    pub fn model(&self) -> &'static dyn crate::model::Model<'static> {
        self.model.expect("a graph body carries its model")
    }
    /// The Image's own directory.
    pub fn directory(&self) -> crate::image::Directory<'static> {
        self.directory.expect("an admitted body carries its directory")
    }
}

/// The arena a bank's bytes land in: every program bank shares the program
/// arena, and each tensor or control bank has its own.
fn slot(bank: LoadBank, tensor_banks: u32) -> usize {
    match bank {
        LoadBank::Program(_) => PROGRAM,
        LoadBank::Tensor(b) => 1 + b as usize,
        LoadBank::Control(b) => 1 + (tensor_banks + b) as usize,
    }
}

#[cfg(test)]
#[path = "body_tests.rs"]
mod tests;
