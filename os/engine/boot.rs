// SPDX-License-Identifier: MIT
//! Disk, System payload and GPU firmware startup for the one owner pass.
//! Image activation owns all model stages, runtime creation and park/wake.
use crate::{image, platform::envelope};

const STAGES: [unsafe fn(&mut Owner); 3] = [Owner::disk, Owner::payloads, Owner::gpu_restore];


/// State shared only between the service and its own activation callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handoff { Idle, Requested, Running, Complete, Busy, Unavailable, Draining, Drained, Sealing, Failed }
impl Handoff {
    pub(crate) fn blocks(self) -> bool {
        matches!(self, Self::Requested | Self::Running | Self::Sealing | Self::Failed)
    }

    pub(crate) fn admission_closed(self) -> bool {
        self.blocks() || matches!(self, Self::Draining | Self::Drained)
    }
}

pub struct Owner {
    disk_startup:
        Option<core::result::Result<crate::disk::nvme_device::Startup, crate::disk::Refusal>>,
    disk_done: bool,
    initialization: Option<crate::platform::system::Initialize<'static, crate::disk::nvme_device::Disk>>,
    payloads_done: bool,
    restore: Option<
        core::result::Result<
            crate::gpu::device::Restore<'static, crate::disk::nvme_device::Disk>,
            (
                crate::engine::objects::Error,
                crate::gpu::device::Restore<'static, crate::disk::nvme_device::Disk>,
            ),
        >,
    >,
    restore_done: bool,
    pub(crate) images: crate::engine::image_activation::owner::Owner,
}

impl Owner {
    /// One startup adapter around the Image's same activation owner.
    pub unsafe fn new(
        system_ptr: *mut crate::platform::system::System,
        models: &'static dyn crate::model::activation::Factory,
    ) -> Self {
        let images = crate::engine::image_activation::owner::Owner::new(system_ptr, models);
        Self {
            disk_startup: Some(crate::disk::nvme_device::Disk::begin(
                envelope::role_now_ns(),
            )),
            disk_done: false,
            initialization: None,
            payloads_done: false,
            restore: None,
            restore_done: false,
            images,
        }
    }
    /// Every stage each pass, in dependency order. A stage with nothing to
    /// do returns at once, and one whose input the stage before it just
    /// finished starts in the same pass. One stage a pass made each
    /// mapping action of an activation wait a whole rotation of 14 passes:
    /// 0.6B's Code spent 343.7 ms mapping 32 slots and its Resources
    /// 209 ms, against 38 ms for its 1.2 GB upload
    /// (`bench-activation-modelos-qwen-head-r1`).
    pub unsafe fn poll(&mut self, budgets_only: bool) -> bool {
        if budgets_only {
            if let Some(retained) = self.images.retained_activations.as_mut() { retained.write_shares(); }
            return false;
        }
        let before = self.progress();
        let requested = super::image_activation::service_creation(&mut self.images);
        for stage in STAGES {
            stage(self);
        }
        let settled = match self.restore.as_ref() {
            Some(Ok(owner)) => owner.ready(),
            Some(Err((_, owner))) => owner.gpu_absent(),
            None => false,
        };
        self.images.poll(settled);
        let publication = super::image_activation::consume(&mut self.images);
        self.images.poll_prefix();
        let placed = self.images.finish_pass();
        placed || requested || publication || self.progress() != before
    }
    /// # Safety
    /// Run between passes with admission and all other device users paused.
    /// Keep this owner pinned and submissions closed after any polling error.
    pub(crate) unsafe fn poll_handoff(&mut self, state: &mut Handoff) {
        let Some(Ok(gpu)) = self.restore.as_mut().filter(|_| self.restore_done) else {
            *state = Handoff::Unavailable;
            return;
        };
        let preemption = self.images.schedule_table.preemption;
        if *state == Handoff::Requested {
            *state = Handoff::Busy;
            if !Self::instances_quiet() { return; }
            let Some(channels) = self.images.handoff_channels() else { return };
            let Ok(saved) = gpu.checkpoint(channels) else { return };
            if gpu.begin_handoff(channels, &saved, preemption).is_ok() {
                *state = Handoff::Running;
            }
        } else if *state == Handoff::Running {
            *state = match gpu.poll_with_preemption(preemption) {
                Ok(false) => Handoff::Running,
                Ok(true) => Handoff::Complete,
                Err(_) => Handoff::Failed,
            };
        }
    }

    /// Schedule observed from this same completed bootstrap's live replies.
    pub fn runlists(&self) -> Option<crate::gpu::runlist::Runlists> {
        self.restore
            .as_ref()?
            .as_ref()
            .ok()?
            .booted()
            .map(|booted| booted.runlists())
    }
    /// ModelOS's own runlist schedule (`policy::schedule::Table::choose`), posted
    /// on the restored GPU's GSP queue once its initial schedule is ready
    /// (`Restore::replace_schedule`). Without a GPU nothing is posted; a
    /// refused control stays in the posting and `runlists` keeps the levels
    /// the device acknowledged.
    pub fn post_schedule(&mut self, lists: &crate::gpu::runlist::Runlists) {
        if let Some(Ok(gpu)) = self.restore.as_mut() {
            if gpu.ready() {
                let _ = gpu.replace_schedule(lists);
            }
        }
    }
    fn progress(&self) -> u32 {
        u32::from(self.disk_done)
            | (u32::from(self.payloads_done) << 1)
            | (u32::from(self.restore_done) << 2)
            | (self.images.progress() << STAGES.len())
    }

    /// Advance controller and metadata Steps once per existing owner pass.
    unsafe fn disk(&mut self) {
        if self.disk_done { return; }
        if let Some(startup) = self.disk_startup.as_mut() {
            let polled = match startup {
                Ok(startup) => startup.poll(envelope::role_now_ns()),
                Err(code) => Err(*code),
            };
            match polled {
                Ok(None) => return,
                Err(code) => {
                    self.disk_done = true;
                    self.payloads_done = true;
                    self.images.startup_failed = true;
                    crate::log::note(b"ROLE_DISK_ERROR code=", &[(b"", code.code())]);
                    return;
                }
                Ok(Some(disk)) => {
                    self.disk_startup = None;
                    crate::log::note(b"ROLE_STARTUP phase=image_metadata", &[]);
                    let capacity = disk.capacity();
                    let block_bytes = disk.block_bytes();
                    self.images.system_ptr.write(crate::platform::system::System::open(
                        disk, capacity, block_bytes, envelope::role_now_ns(),
                    ));
                }
            }
        }
        match (&mut *self.images.system_ptr).poll(envelope::role_now_ns()) {
            Ok(false) => {}
            Ok(true) => {
                self.disk_done = true;
                let catalogue = (&*self.images.system_ptr).catalogue();
                crate::log::note(b"ROLE_SYSTEM_IMAGE segments=", &[(b"", catalogue.segment_count() as u64), (b" arenas=", catalogue.arena_count() as u64), (b" bytes=", catalogue.capacity() as u64)]);
                // The model disk the header selects, before
                // any device is claimed: the ordinal is the
                // reader's, and the bytes are the capacity a
                // bring-up must agree with.
                match catalogue.model(0) {
                    Ok(image::ModelSource::Native { image }) => {
                        crate::log::note(b"ROLE_MODEL_SOURCE device=", &[(b"", image.device as u64), (b" bytes=", image.bytes as u64)]);
                    }
                    Ok(_) => crate::log::note(b"ROLE_MODEL_SOURCE graph", &[]),
                    Err(code) => {
                        crate::log::note(b"ROLE_MODEL_SOURCE none code=", &[(b"", code as u64)]);
                    }
                }
                match (&mut *self.images.system_ptr).take_parts(u32::MAX).and_then(|parts| {
                    crate::disk::source::system(
                        parts.disk.queue.queue.reader.fork(), parts.disk.queue.extents[0], parts.source,
                    )?;
                    Ok(parts)
                }) {
                    Ok(parts) => {
                        self.initialization =
                            Some(crate::platform::system::Initialize::new(parts, 4))
                    }
                    Err(code) => {
                        self.payloads_done = true;
                        self.images.startup_failed = true;
                        crate::log::note(b"ROLE_BOOT_PAYLOADS handoff_error=", &[(b"", code as u64)]);
                    }
                }
            }
            Err(code) => {
                self.disk_done = true;
                self.payloads_done = true;
                self.images.startup_failed = true;
                crate::log::note(b"ROLE_SYSTEM_IMAGE_ERROR code=", &[(b"", code.code() as u64)]);
            }
        }
    }

    /// Fence the System's own payloads and take its parts once.
    unsafe fn payloads(&mut self) {
        if !self.payloads_done {
            if let Some(loads) = self.initialization.as_mut() {
                match loads.poll() {
                    Ok(true) => {
                        self.payloads_done = true;
                        crate::log::note(b"ROLE_BOOT_PAYLOADS fenced_crc_complete", &[]);
                        let initialized = self
                            .initialization
                            .take()
                            .unwrap()
                            .finish()
                            .ok()
                            .unwrap();
                        crate::log::note(b"ROLE_STARTUP phase=gpu_boot_restore", &[]);
                        // The selected model disk's header and directory
                        // are read here, before any GPU owner exists: its
                        // reader needs the disk and the catalogue, not
                        // the GPU. Its step id is the one the sealed
                        // payload owner leaves free.
                        let free_step = initialized.next_step_id();
                        let tokenizer = initialized.tokenizer().ok();
                        self.restore = Some(match crate::platform::handoff::incoming() {
                            None => crate::gpu::device::Restore::new(initialized),
                            Some(record) => {
                                // Never replay firmware on a retained device.
                                let warm = crate::gpu::device::WarmGpu::read(&record.gpu)
                                    .expect("invalid warm GPU record");
                                crate::image::activation::retention::import(&record.weights);
                                crate::gpu::device::Restore::resume(initialized, &warm)
                            }
                        });
                        self.images.start_catalogue(tokenizer, free_step);
                    }
                    Ok(false) => {}
                    Err(code) => {
                        self.payloads_done = true;
                        self.images.startup_failed = true;
                        crate::log::note(b"ROLE_BOOT_PAYLOADS_ERROR code=", &[(b"", code as u64)]);
                    }
                }
            }
        }
    }

    /// Restore the GPU from the Image, or record that it is absent.
    unsafe fn gpu_restore(&mut self) {
        if !self.restore_done {
            match self.restore.as_mut() {
                Some(Ok(gpu)) => match gpu.poll_with_preemption(self.images.schedule_table.preemption) {
                    Ok(true) => {
                        self.restore_done = true;
                        crate::log::note(b"ROLE_GPU_BOOTSTRAP fenced_complete", &[]);
                        self.images.attach_gpu(gpu);
                    }
                    Ok(false) => {}
                    Err(code) => {
                        self.restore_done = true;
                        self.images.startup_failed = true;
                        crate::log::note(b"ROLE_GPU_BOOTSTRAP_ERROR code=", &[(b"", code as u64)]);
                    }
                },
                Some(Err((code, owner))) => {
                    self.restore_done = true;
                    let failure = owner.claim_failure();
                    crate::log::note(
                        b"ROLE_GPU_PREPARE_ERROR core_code=",
                        &[
                            (b"", *code as u64),
                            (b" claim_code=", failure.as_ref().map_or(0, |f| f.error as u64)),
                            (b" mapping_code=", failure.as_ref().and_then(|f| f.mapping_error).map_or(0, |e| e as u64)),
                        ],
                    );
                    if let Some(claim) = failure.as_ref().and_then(|f| f.claim.as_ref()) {
                        for at in 0..6 {
                            if let Some(range) = claim.resource(at) {
                                crate::log::note(
                                    b"ROLE_GPU_PREPARE_ERROR bar=",
                                    &[(b"", at as u64), (b" base=", range.address), (b" bytes=", range.bytes)],
                                );
                            }
                        }
                    }
                    self.images.startup_failed = true;
                    if owner.gpu_absent() {
                        crate::log::note(b"ROLE_GPU_BOOTSTRAP not_present", &[]);
                    } else {
                        crate::log::note(b"ROLE_GPU_BOOTSTRAP prepare_error", &[]);
                    }
                }
                None => {}
            }
        }
    }
}


use crate::platform::{handoff, replace::Image as Successor, update::{self, Update}};

/// Private to the serialized BSP. Admission closes before any device moves.
/// A timeout while draining leaves the incumbent in service. Once any DMA
/// owner has stopped, a failure requires an actual cold restart.
pub(crate) struct Replacement {
    window: Update,
    image: Option<Successor>,
    advertised: bool,
    deadline: u64,
}

impl Replacement {
    pub(crate) unsafe fn discover() -> Option<Self> {
        Some(Self { window: Update::discover()?, image: None, advertised: false, deadline: 0 })
    }

    pub(crate) unsafe fn poll(&mut self, owner: &mut Owner, now: u64, state: &mut Handoff) {
        if self.image.is_none() {
            if now < self.deadline || state.admission_closed() { return; }
            self.deadline = now.saturating_add(1_000_000);
            if !self.advertised {
                if owner.images.startup_failed {
                    self.window.failed();
                    return;
                }
                if !owner.restore_done || !crate::net::stack::serving() { return; }
                let expected = (&*owner.images.system_ptr).catalogue().model_count();
                match Owner::models_ready(expected) {
                    Ok(true) => {}
                    Ok(false) => return,
                    Err(_) => {
                        self.window.failed();
                        return;
                    }
                }
                let (hits, misses) = crate::image::activation::retention::stats();
                self.window.ready(handoff::incoming().map_or(0, |r| r.generation()), hits, misses);
                self.advertised = true;
            }
            self.image = self.window.poll();
            if self.image.is_some() {
                *state = Handoff::Draining;
                let movable = owner.images.warm_owners().is_some_and(|(_, space)| space.can_retire());
                if !movable { crate::log::note(b"ROLE_WARM refused, GPU event rings incomplete", &[]); }
                // Refuse on the next pass, before the drain and any device stop.
                self.deadline = if movable { now.saturating_add(30_000_000_000) } else { now };
            }
            return;
        }
        if now < self.deadline {
            if *state != Handoff::Drained || !owner.quiet() { return; }
            let catalogue = (&*owner.images.system_ptr).catalogue();
            if let Ok(record) = handoff::prepare(Some(catalogue)) {
                if self.window.reuse {
                    if let Some(retained) = &owner.images.retained_activations {
                        crate::image::activation::retention::export(&mut record.weights, &retained.slots);
                    }
                }
                *state = Handoff::Sealing;
                self.window.transferring();
                if owner.seal(record).is_err() {
                    self.window.failed();
                    crate::log::note(b"ROLE_WARM failed after drain", &[]);
                    crate::platform::processor::halt();
                }
                self.window.sealed();
                self.image.take().unwrap().enter(record.boot_params());
            }
        }
        self.image.take().unwrap().retire().expect("release unstarted image");
        self.window.rejected();
        *state = Handoff::Idle;
        self.deadline = now;
    }
}

impl Owner {
    /// Whether every model of the catalogue takes requests. One that parked
    /// to make room for another during boot wakes for its next request.
    pub(crate) unsafe fn models_ready(expected: u32) -> crate::Result<bool> {
        use super::objects::InstanceState::{Ready, Retained};
        let mut ready = 0;
        for (_, _, instance) in super::owner::registry::entries().filter(|entry| !entry.0.copy) {
            if !matches!(instance.ok_or(crate::Error::State)?.state(), Ready | Retained) { return Ok(false); }
            ready += 1;
        }
        Ok(expected != 0 && ready == expected)
    }

    unsafe fn instances_quiet() -> bool {
        use super::objects::InstanceState::{Ready, Drained, Retired, Retained};
        !super::owner::registry::entries().any(|(_, _, instance)| instance.is_some_and(|i| {
            !matches!(i.state(), Ready | Drained | Retired | Retained)
                || i.holds_requests() || i.needs_poll() || i.engine.training_active()
                || !i.engine.prefix.is_idle()
                || i.engine.native.as_ref().is_some_and(|native| !native.is_idle())
        }))
    }

    unsafe fn quiet(&mut self) -> bool {
        if !Self::instances_quiet() { return false; }
        let Some(Ok(gpu)) = self.restore.as_mut().filter(|_| self.restore_done) else { return false };
        self.images.handoff_channels().is_some_and(|channels| gpu.checkpoint(channels).is_ok())
    }

    unsafe fn seal(&mut self, record: &mut handoff::Record) -> crate::Result<()> {
        use crate::Error::Engine;
        update::stop_io()?;
        let gpu = self.restore.as_mut().and_then(|r| r.as_mut().ok()).ok_or(Engine)?;
        let (channels, space) = self.images.warm_owners().ok_or(Engine)?;
        let deadline = envelope::role_now_ns().saturating_add(5_000_000_000);
        loop {
            match gpu.export_warm(channels, space) {
                Ok(saved) => {
                    saved.write(&mut record.gpu).map_err(|_| Engine)?;
                    break;
                }
                Err(crate::gpu::Error::Busy) if envelope::role_now_ns() < deadline => core::hint::spin_loop(),
                Err(_) => return Err(Engine),
            }
        }
        crate::platform::processor::stop_aps()
    }
}

#[cfg(test)]
mod progress_tests {
    use super::*;
    struct Factory;
    impl crate::model::activation::Factory for Factory {
        fn native_layout(&self, _: &image::NativeDirectory<'_>) -> crate::Result<core::alloc::Layout> {
            panic!("boot progress does not bind models")
        }
        unsafe fn bind_native<'a>(&self, _: image::NativeBinding<'a>, _: &'a mut [u8]) -> crate::Result<&'a dyn crate::model::Model<'a>> {
            panic!("boot progress does not bind models")
        }
    }
    #[test]
    fn startup_progress_and_idle_passes() {
        assert!(!Handoff::Draining.blocks() && Handoff::Draining.admission_closed());
        assert!(Handoff::Sealing.blocks() && Handoff::Sealing.admission_closed());
        assert!(!Handoff::Idle.admission_closed());
        let mut owner = Owner {
            disk_startup: Some(Err(crate::disk::Refusal::Missing)), disk_done: false,
            initialization: None, payloads_done: false, restore: None, restore_done: false,
            images: unsafe { super::super::image_activation::owner::Owner::new(core::ptr::null_mut(), &Factory) },
        };
        unsafe {
            let mut state = Handoff::Requested;
            owner.poll_handoff(&mut state);
            assert_eq!(state, Handoff::Unavailable);
            assert!(!owner.poll(true));
            assert_eq!(owner.progress(), 0);
            assert!(owner.poll(false));
            assert_eq!(owner.progress(), 3);
            assert!(!owner.poll(false));
        }
        for bits in 0..8 {
            owner.disk_done = bits & 1 != 0;
            owner.payloads_done = bits & 2 != 0;
            owner.restore_done = bits & 4 != 0;
            assert_eq!(owner.progress(), bits);
        }
        assert_eq!(STAGES, [Owner::disk as unsafe fn(&mut Owner), Owner::payloads, Owner::gpu_restore]);
        assert_eq!(STAGES.len() + super::super::image_activation::owner::Owner::STAGE_COUNT, 13);
    }
}
