// SPDX-License-Identifier: MIT
//! One selected Image, located by its final sector and read through the
//! existing DiskDevice/Move/Step. Retained directory storage and all
//! source/target pins remain owned through failure; metadata is not model Ready.
use crate::{
    disk::{source::{Source, SourceReader}, weights::SourceDisk},
    engine::{Device, Node, Op, Status, Step},
    image::{Directory, FileRange, ModelSource},
    memory::{CoherentRam, MemoryRegion, Lease, Move},
    platform::objects,
    resources::SourceExtent,
    Error, Result,
};
use core::{
    mem::{align_of, size_of},
};
/// `count` records of `bytes` at `alignment`, placed from offset `at`:
/// the start and end of that range in one metadata block.
pub(crate) fn region(at: usize, count: usize, bytes: usize, alignment: usize) -> Result<(usize, usize)> {
    let start = at
        .checked_add(alignment - 1)
        .map(|n| n & !(alignment - 1))
        .ok_or(Error::Capacity)?;
    let end = count
        .checked_mul(bytes)
        .and_then(|n| start.checked_add(n))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(Error::Capacity)?;
    Ok((start, end))
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Header,
    Directory,
    Payload,
    Done,
    Taken,
}
pub(crate) struct State {
    disk: Option<SourceDisk>,
    /// Source access stays available after the original port went to Body.
    /// A later activation forks a port, never reopens this physical device.
    reader: Option<SourceReader>,
    source_pin: Option<Lease>,
    directory_buffer: Option<MemoryRegion<CoherentRam>>,
    directory: Option<Directory<'static>>,
    model: Option<&'static dyn crate::model::Model<'static>>,
    model_storage: Option<MemoryRegion<CoherentRam>>,
    /// Independent pins on borrowed immutable metadata. Private activation
    /// state and every later Body/Resources remain this Instance's own.
    shared_metadata: alloc::vec::Vec<Lease>,
    /// The catalogue's placement of this source, kept for the body's plan.
    segment: Option<ModelSource>,
    phase: Phase,
    pub(crate) next: u64,
    instance: Option<u64>,
    pending: Option<MemoryRegion<CoherentRam>>,
    leading: usize,
    logical: usize,
    failed: Option<Error>,
}
/// Retained original reader, exact source namespace and pinned metadata.
/// No allocator/cache/transport or synchronous payload loop is duplicated here.
#[must_use = "Retain selected Image and every accepted DMA owner through recovery"]
pub struct Activation {
    metadata: MemoryRegion<CoherentRam>,
    factory: &'static dyn crate::model::activation::Factory,
    pub(crate) state: *mut State,
    extent: *mut SourceExtent,
    read: *mut Move,
    step: Option<Step<'static>>,
}
/// The SAME namespace/reader after metadata admission, handed off exactly once
/// to the actual weights/program activation. These pins and views remain in
/// the original retained Image frame, without automatic retirement on drop.
pub struct Parts {
    pub disk: SourceDisk,
    pub source: &'static Lease,
    /// Every producer supplies this same outer directory and load records.
    pub directory: Directory<'static>,
    pub segment: ModelSource,
    pub model: Option<&'static dyn crate::model::Model<'static>>,
    pub next_step: u64,
    /// Same logical registry owner; metadata alone grants no admission.
    pub instance: u64,
}
impl Activation {
    /// Open only the selected catalogue source; its device ordinal names the
    /// existing frozen attachment. The first selected Native source is the
    /// current 0.6B bring-up, never a path/name/compiled model table.
    /// # Safety
    /// Serialized activation owner after actual Memory/direct-map setup. This
    /// is the sole opener/reader of the selected PCI function. Keep all source,
    /// frame and target objects live through actual DMA or reset. Step IDs are
    /// this owner's unique non-reused activation IDs. Failure never grants drain.
    pub unsafe fn open(
        source: ModelSource,
        first_step: u64,
        factory: &'static dyn crate::model::activation::Factory,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let mut owner = Self::frame(first_step, factory)?;
        match (|| -> Result<()> {
            let part = source.initializer();
            let (device, bytes, part_sector) = (part.device, part.bytes, part.sector);
            let port = Source::open(device)?;
            let capacity = port.extent.bytes;
            (*owner.state).reader = Some(port.reader.fork());
            let part_base = part_sector.checked_mul(512).ok_or(Error::Invalid)?;
            if part_base
                .checked_add(bytes)
                .filter(|end| *end <= capacity)
                .is_none()
            {
                return Err(Error::Invalid);
            }
            (*owner.state).source_pin =
                Some(objects::with_memory(|m| m.pin(port.object())).map_err(|_| Error::State)?);
            owner.extent.write(port.extent);
            // Immutable extent and current Move live OUTSIDE State, so advancing
            // State never creates a mutable alias over a borrowed Step/extent.
            let extents: &'static [SourceExtent] = core::slice::from_raw_parts(owner.extent, 1);
            // The one source disk type, over this identity extent: the locator
            // and directory read on its lane 0, and the body that takes it reads
            // through the same lanes a weight disk has.
            let reader = (*owner.state).reader.as_ref().ok_or(Error::State)?;
            (*owner.state).disk = Some(SourceDisk::over(reader, extents, port.extent));
            (*owner.state).segment = Some(source);
            owner.start_read(FileRange {
                offset: part_base + bytes.checked_sub(512).ok_or(Error::Invalid)?,
                bytes: 512,
            })
        })() {
            Ok(()) => Ok(owner),
            Err(e) => {
                (*owner.state).failed = Some(e);
                Err((e, Some(owner)))
            }
        }
    }
    pub(crate) unsafe fn frame(
        first_step: u64,
        factory: &'static dyn crate::model::activation::Factory,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let extent_at = size_of::<State>().next_multiple_of(align_of::<SourceExtent>());
        let read_at =
            (extent_at + size_of::<SourceExtent>()).next_multiple_of(align_of::<Move>());
        let bytes = read_at
            .checked_add(size_of::<Move>())
            .ok_or((Error::Capacity, None))?;
        let metadata = MemoryRegion::allocate(
            crate::memory::Kind::Program,
            bytes as u64,
            align_of::<State>().max(align_of::<Move>()) as u64,
        )
        .map_err(|_| (Error::Capacity, None))?;
        let base = metadata.pointer();
        let state = base.cast::<State>();
        state.write(State {
            disk: None,
            reader: None,
            source_pin: None,
            directory_buffer: None,
            directory: None,
            model: None,
            model_storage: None,
            shared_metadata: alloc::vec::Vec::new(),
            segment: None,
            phase: Phase::Header,
            next: first_step,
            instance: None,
            pending: None,
            leading: 0,
            logical: 0,
            failed: None,
        });
        Ok(Self {
            metadata,
            factory,
            state,
            extent: base.add(extent_at).cast(),
            read: base.add(read_at).cast(),
            step: None,
        })
    }
    /// A fresh activation over this already admitted Image. Only immutable
    /// metadata and the existing read-only transport are shared. No Instance,
    /// Body, mapping, channel, compiler or binding owner is cloned.
    /// # Safety
    /// Same serialized owner as open; retain either returned owner on failure.
    pub unsafe fn fork(
        &self,
        first_step: u64,
    ) -> core::result::Result<Self, (Error, Option<Self>)> {
        let parent = &*self.state;
        let owner = Self::frame(first_step, self.factory)?;
        let prepare = (|| -> Result<()> {
            let state = &mut *owner.state;
            state
                .shared_metadata
                .try_reserve(
                    2usize
                        .checked_add(parent.shared_metadata.len())
                        .ok_or(Error::Capacity)?,
                )
                .map_err(|_| Error::Capacity)?;
            // Pin each actual metadata backing, not merely its parent handle.
            for id in [
                Some(self.metadata.object()),
                parent.directory_buffer.as_ref().map(MemoryRegion::object),
            ]
            .into_iter()
            .flatten()
            .chain(parent.shared_metadata.iter().map(Lease::object))
            {
                state
                    .shared_metadata
                    .push(objects::with_memory(|m| m.pin(id)).map_err(|_| Error::State)?);
            }
            let id = parent.source_pin.as_ref().ok_or(Error::State)?.object();
            state.source_pin = Some(objects::with_memory(|m| m.pin(id)).map_err(|_| Error::State)?);
            state.reader = Some(parent.reader.as_ref().ok_or(Error::State)?.fork());
            owner.extent.write(*self.extent);
            let extents = core::slice::from_raw_parts(owner.extent, 1);
            state.disk = Some(SourceDisk::over(
                state.reader.as_ref().unwrap(), extents, *owner.extent,
            ));
            state.directory = parent.directory;
            // The directory is immutable Image data; the model frame holds
            // private mutable cache and binding state and is built below by
            // model() through this Instance's original factory.
            state.segment = parent.segment;
            state.phase = Phase::Done;
            Ok(())
        })();
        match prepare {
            Ok(()) => Ok(owner),
            Err(e) => {
                (*owner.state).failed = Some(e);
                Err((e, Some(owner)))
            }
        }
    }

    unsafe fn start_read(&mut self, source: FileRange) -> Result<()> {
        let state = &mut *self.state;
        let first = source.offset & !511;
        let leading = (source.offset - first) as usize;
        let total = source
            .bytes
            .checked_add(leading as u64)
            .and_then(|n| n.checked_add(511))
            .map(|n| n & !511)
            .filter(|n| *n <= isize::MAX as u64)
            .ok_or(Error::Capacity)?;
        let logical = usize::try_from(source.bytes).map_err(|_| Error::Capacity)?;
        let buffer = MemoryRegion::allocate(crate::memory::Kind::Program, total, 4096).map_err(|_| Error::Capacity)?;
        let id = state.next;
        state.next = state.next.checked_add(1).ok_or(Error::Capacity)?;
        state.pending = Some(buffer);
        state.leading = leading;
        state.logical = logical;
        let mut target = state.pending.as_mut().unwrap().slice_mut(0, total);
        let plan = objects::with_memory(|m| {
            m.copy_range(&m.region(state.source_pin.as_ref().unwrap(), first, total), &mut target)
        });
        self.read.write(plan);
        let plan: &'static Move = &*self.read;
        self.step = Some(Step::new(
            id,
            &[Node {
                device: 0,
                op: Op::Move { plan },
                after: 0,
            }],
            &[],
        ));
        Ok(())
    }
    /// One bounded original disk/Step action per existing owner pass. Only the
    /// exact complete nonempty Step grants CPU parsing; timeout retains every
    /// accepted DMA owner and is never a reset, placement commit or Ready proof.
    pub fn poll(&mut self) -> Result<bool> {
        let state = unsafe { &mut *self.state };
        if let Some(e) = state.failed {
            return Err(e);
        }
        if state.phase == Phase::Done || state.phase == Phase::Taken {
            return Ok(true);
        }
        let result = (|| unsafe {
            let state = &mut *self.state;
            let step = self.step.as_mut().ok_or(Error::State)?;
            let disk = &mut state.disk.as_mut().ok_or(Error::State)?.devices[0];
            if let Some(completion) = disk.poll()? {
                step.complete(completion)?;
            }
            if step.status() != Status::Complete {
                step.post_ready(&mut [disk])?;
                return Ok(false);
            }
            let buffer = state.pending.as_ref().ok_or(Error::State)?;
            let payload = buffer.slice(state.leading as u64, state.logical as u64);
            let bytes: &'static [u8] =
                core::slice::from_raw_parts(payload.cpu(), payload.bytes() as usize);
            self.step = None; // release the exact Move borrow before moving its backing holder.
            let buffer = state.pending.take();
            match state.phase {
                Phase::Header => {
                    state.directory_buffer = buffer;
                    let part = state.segment.unwrap().initializer();
                    let range = Directory::directory_range(bytes, part.bytes)?;
                    MemoryRegion::retire_slot(&mut state.directory_buffer).map_err(|_| Error::Engine)?;
                    state.phase = Phase::Directory;
                    self.start_read(FileRange { offset: part.sector * 512 + range.offset, bytes: range.bytes })?;
                    Ok(false)
                }
                Phase::Directory | Phase::Payload => {
                    state.directory_buffer = buffer;
                    let part = state.segment.unwrap().initializer();
                    let directory = Directory::from_suffix(bytes, part.bytes)?;
                    if state.phase == Phase::Directory {
                        let range = directory.retained_range()?;
                        if range.bytes > bytes.len() as u64 {
                            MemoryRegion::retire_slot(&mut state.directory_buffer).map_err(|_| Error::Engine)?;
                            state.phase = Phase::Payload;
                            self.start_read(FileRange { offset: part.sector * 512 + range.offset, bytes: range.bytes })?;
                            return Ok(false);
                        }
                    }
                    if let Some(native) = directory.native {
                        self.factory.native_layout(&native)?;
                    } else {
                        self.factory.graph_layout(&directory)?;
                    }
                    state.directory = Some(directory);
                    state.phase = Phase::Done;
                    Ok(true)
                }
                _ => Err(Error::State),
            }
        })();
        if let Err(e) = result {
            unsafe { (*self.state).failed = Some(e) };
        }
        result
    }

    /// Return the original fenced Body reader for a later activation. Retain the
    /// exact metadata/source pin and logical Instance; never reopen the device.
    pub(crate) fn return_parts(&mut self, disk: SourceDisk, next: u64) {
        let state = unsafe { &mut *self.state };
        state.disk = Some(disk);
        state.next = next;
        state.phase = Phase::Done;
    }
    /// Pressure returned the original drained Body reader and removed every
    /// typed model view. A later activation constructs a fresh private frame.
    pub(crate) unsafe fn retire_graph_context(&mut self) -> Result<()> {
        let state = &mut *self.state;
        if let Some(model) = state.model.take() {
            // The model returned its idle transport and every stage/view has
            // retired; run concrete destructors before releasing its frame.
            core::ptr::drop_in_place(
                model as *const dyn crate::model::Model<'static>
                    as *mut dyn crate::model::Model<'static>,
            );
        }
        MemoryRegion::retire_slot(&mut state.model_storage).map_err(|_| Error::Engine)
    }
    /// `(remaining, in flight)` of the disk transfer, for a deadline that
    /// must say whether the device is moving or stuck.
    pub fn progress(&self) -> (u64, usize) {
        match unsafe { (*self.state).disk.as_ref() } {
            Some(disk) => disk.progress(),
            None => (0, 0),
        }
    }
    /// Current metadata action for a failure diagnostic, not a readiness flag.
    pub fn phase(&self) -> &'static str {
        match unsafe { (*self.state).phase } {
            Phase::Header => "header",
            Phase::Directory => "directory",
            Phase::Payload => "metadata_payload",
            Phase::Done => "admitted",
            Phase::Taken => "body_handoff",
        }
    }
    pub fn outer(&self) -> Result<Directory<'static>> {
        unsafe { (*self.state).directory.ok_or(Error::State) }
    }
    /// A bank-backed model, distinguished by its own embedded schema.
    pub fn graph(&self) -> Option<&Directory<'static>> {
        let state = unsafe { &*self.state };
        if state.failed.is_some() || !matches!(state.phase, Phase::Done | Phase::Taken) {
            return None;
        }
        state.directory.as_ref().filter(|d| d.native.is_none())
    }
    /// Logical Instance associated by the caller, never registered by Image.
    pub fn instance(&self) -> Option<u64> {
        unsafe { (*self.state).instance }
    }

    /// Prepare the graph model in one charged retained frame. The caller uses
    /// its admitted facts; this allocates no registry entry and initializes no
    /// tokenizer. A refused context retains its original buffer for recovery.
    pub fn model(&mut self) -> Result<&'static dyn crate::model::Model<'static>> {
        self.graph().ok_or(Error::State)?;
        let state = unsafe { &mut *self.state };
        if let Some(model) = state.model {
            return Ok(model);
        }
        let directory = state.directory.as_ref().ok_or(Error::State)?;
        let layout = self.factory.graph_layout(directory)?;
        let storage =
            unsafe { MemoryRegion::allocate(crate::memory::Kind::Program, layout.size() as u64, layout.align() as u64) }
                .map_err(|_| Error::Capacity)?;
        let base = storage.pointer();
        state.model_storage = Some(storage);
        let model = unsafe {
            self.factory.bind_graph(
                directory,
                core::slice::from_raw_parts_mut(base, layout.size()),
            )
        };
        match model {
            Ok(model) => {
                state.model = Some(model);
                Ok(model)
            }
            Err(error) => {
                state.failed = Some(error);
                Err(error)
            }
        }
    }

    /// Transfer either Image's admitted reader and parsed layout once.
    /// A reactivation reuses its old identity and performs no text work.
    pub fn take_parts(&mut self, instance: u64) -> Result<Parts> {
        let model = if self.graph().is_some() { Some(self.model()?) } else { None };
        let state = unsafe { &mut *self.state };
        let source: &'static Lease = unsafe { (&*self.state).source_pin.as_ref().unwrap() };
        let disk = state.disk.take().ok_or(Error::State)?;
        state.instance = Some(instance);
        state.phase = Phase::Taken;
        Ok(Parts {
            disk,
            source,
            directory: state.directory.ok_or(Error::State)?,
            segment: state.segment.unwrap(),
            model,
            next_step: state.next,
            instance,
        })
    }

}

/// `bytes` rounded up to the 2 MiB large page every device allocation uses.
pub(crate) fn large(bytes: u64) -> crate::Result<u64> {
    bytes
        .checked_add((2 << 20) - 1)
        .map(|n| n & !((2 << 20) - 1))
        .ok_or(crate::Error::Capacity)
}

/// Original logical parts loaded through this SAME retained reader and Step.
pub(crate) mod body;

/// RAM-tier parts mapped for the GPU in place.
pub mod residency;

/// Real mapped tensor upload on the original GPU transport.
pub(crate) mod timing;
pub mod upload;
pub(crate) mod retention;

/// Original module relocation and actual code-upload fence.
pub mod code;

/// Actual entry templates and initialized shader-local backing.
pub mod resources;

/// Fenced coherent command storage and same-Instance native binding.
pub(crate) mod acceptance;

pub(crate) mod registration;

pub(crate) mod retirement;

#[cfg(test)]
pub(crate) mod joined_acceptance_tests;

#[cfg(test)]
mod tests {
    use super::{large, region};
    use crate::Error;

    #[test]
    fn a_region_starts_at_the_next_alignment_and_ends_after_its_records() {
        assert_eq!(region(0, 3, 8, 8), Ok((0, 24)));
        assert_eq!(region(1, 3, 8, 8), Ok((8, 32)));
        assert_eq!(region(16, 0, 8, 16), Ok((16, 16)));
        assert_eq!(region(17, 2, 4, 4), Ok((20, 28)));
    }

    #[test]
    fn a_region_that_overflows_or_exceeds_the_address_space_is_refused() {
        assert_eq!(region(usize::MAX, 1, 1, 8), Err(Error::Capacity));
        assert_eq!(region(0, usize::MAX, 2, 1), Err(Error::Capacity));
        assert_eq!(region(0, 1, isize::MAX as usize + 1, 1), Err(Error::Capacity));
        assert_eq!(region(0, 1, isize::MAX as usize, 1), Ok((0, isize::MAX as usize)));
    }

    #[test]
    fn device_allocations_round_up_to_the_large_page_and_refuse_overflow() {
        assert_eq!(large(0), Ok(0));
        assert_eq!(large(1), Ok(2 << 20));
        assert_eq!(large(2 << 20), Ok(2 << 20));
        assert_eq!(large((2 << 20) + 1), Ok(4 << 20));
        assert_eq!(large(u64::MAX), Err(Error::Capacity));
    }
}
