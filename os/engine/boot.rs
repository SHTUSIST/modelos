// SPDX-License-Identifier: MIT
//! Disk, System payload and GPU firmware startup for the one owner pass.
//! Image activation owns all model stages, runtime creation and park/wake.
use crate::{image, platform::envelope};

const STAGES: [unsafe fn(&mut Owner); 3] = [Owner::disk, Owner::payloads, Owner::gpu_restore];


/// State shared only between the service and its own activation callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handoff { Idle, Requested, Running, Complete, Busy, Unavailable, Failed }
impl Handoff {
    pub(crate) fn blocks(self) -> bool {
        matches!(self, Self::Requested | Self::Running | Self::Failed)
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
        use super::objects::InstanceState::{Ready, Drained, Retired, Retained};
        let Some(Ok(gpu)) = self.restore.as_mut().filter(|_| self.restore_done) else {
            *state = Handoff::Unavailable;
            return;
        };
        let preemption = self.images.schedule_table.preemption;
        if *state == Handoff::Requested {
            *state = Handoff::Busy;
            if super::owner::registry::entries().any(|(_, _, instance)| instance.is_some_and(|i| {
                !matches!(i.state(), Ready | Drained | Retired | Retained)
                    || i.holds_requests() || i.needs_poll() || i.engine.training_active()
                    || !i.engine.prefix.is_idle()
                    || i.engine.native.as_ref().is_some_and(|native| !native.is_idle())
            })) { return; }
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
                        self.restore = Some(crate::gpu::device::Restore::new(initialized));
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
