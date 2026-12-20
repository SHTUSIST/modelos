// SPDX-License-Identifier: MIT
//! Image activation's single stage machine, for startup and runtime creation.
//! Original stage owners stay here through binding and transfer to Retained;
//! the engine boot adapter supplies only disk/System/GPU startup handoffs.
use crate::{image, platform::envelope};
use image::activation::resources::{resource_plan, ResourcePlan};
mod copies;
mod prefix;
pub(crate) mod suspended;


const STAGES: [unsafe fn(&mut Owner); 10] = [
    Owner::native_image,
    Owner::body_step,
    Owner::native_upload_start,
    Owner::native_upload,
    Owner::native_code_start,
    Owner::native_code,
    Owner::native_resources_start,
    Owner::native_resources,
    Owner::native_acceptance_start,
    Owner::native_acceptance,
];

/// The activation stages that started or finished, one bit each, in the
/// order `STAGES` runs them.
#[derive(Clone, Copy, Default)]
struct Stages(u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    Image,
    Body,
    UploadStarted,
    Uploaded,
    CodeStarted,
    Coded,
    ResourcesStarted,
    Resourced,
    AcceptanceStarted,
    Accepted,
}
impl Stages {
    fn has(self, stage: Stage) -> bool {
        self.0 & (1 << stage as u32) != 0
    }
    fn set(&mut self, stage: Stage) {
        self.0 |= 1 << stage as u32;
    }
}

/// A stage's owner while it runs, or its error with what of it is kept.
type Slot<X, E = crate::engine::objects::Error> = Option<core::result::Result<X, (E, Option<X>)>>;

pub(crate) struct Owner {
    pending_room: Option<(Stage, suspended::Room)>,
    stages: Stages,
    pub(crate) schedule_table: crate::engine::policy::schedule::Table,
    models: &'static dyn crate::model::activation::Factory,
    serving: bool,
    pub(crate) startup_failed: bool,
    /// Non-owning view of the driver's one pinned System; no copied catalogue.
    pub(in crate::engine) system_ptr: *mut crate::platform::system::System,
    gpu_settled: bool,
    gpu_space: Slot<crate::gpu::device::space::Space<'static>, crate::resources::Error>,
    native_channels: Slot<crate::gpu::device::channels::Channels<'static>, crate::gpu::Error>,
    next_native_source: u32,
    current_source: Option<u64>,
    source_publication: Option<crate::image::activation::registration::Source>,
    pub(super) runtime_operation: Option<u64>,
    restoring: Option<crate::step::PlacementRequest>,
    restore_failed: bool,
    restore_channel: Option<crate::gpu::device::channels::Taken<'static>>,
    restore_tokens: u32,
    restore_growth: Option<crate::image::activation::resources::ReservedState>,
    next_activation_step: u64,
    pub(in crate::engine) retained_activations: Option<crate::engine::image_activation::Retained>,
    cache_probed: bool,
    prefix_medium: Option<crate::memory::tier::Medium<crate::disk::virtio_blk::ModelDisk<'static>>>,
    prefix_bytes: u64,
    refused_activation: Option<crate::engine::image_activation::Resident>,
    native_catalogue_done: bool,
    native_image: Slot<image::activation::Activation>,
    native_tokenizer: Option<&'static [u8]>,
    /// The Image's loaded parts, whichever format it named itself in: both
    /// read the same plan through the same reader and Step.
    body: Option<
        core::result::Result<
            image::activation::body::Body,
            (crate::engine::objects::Error, image::activation::body::Body),
        >,
    >,
    /// Whether a first activation's body had its RAM admitted
    /// before its first read.
    body_admitted: bool,
    pub(crate) copies: copies::Copies,
    native_upload: Option<
        core::result::Result<
            image::activation::upload::Upload<'static>,
            (
                crate::engine::objects::Error,
                Option<image::activation::upload::Upload<'static>>,
                Option<crate::gpu::device::channels::Taken<'static>>,
            ),
        >,
    >,
    native_code: Slot<image::activation::code::Code<'static>>,
    native_resources: Slot<image::activation::resources::Resources<'static>>,
    native_acceptance: Slot<image::activation::acceptance::Acceptance>,
    /// When the activation or wake in the pipeline began, on the wall clock.
    timing: Option<image::activation::timing::Timing>,
    /// Whether the GPU event rings' refusal was reported.
    events_refused: bool,
}

/// Check and retain the same ordered asks for the first wait and its retry.
unsafe fn wait_room(
    images: Option<&mut crate::engine::image_activation::Retained>,
    pending: &mut Option<(Stage, suspended::Room)>,
    stage: Stage,
    records: usize,
    asks: crate::Result<impl Iterator<Item = (crate::memory::Tier, crate::memory::Ask)> + Clone>,
    asker: u64,
) -> bool {
    let Ok(asks) = asks else { return false };
    let peers = (stage == Stage::UploadStarted).then_some(asker);
    let Ok(admission) = crate::platform::objects::with_memory(|memory|
        resource_plan(memory, records, peers, asks.clone())) else { return false };
    if admission == ResourcePlan::Ready {
        return false;
    }
    if let (ResourcePlan::NeedsRoom(tier), Some(images)) = (admission, images) {
        images.request_room(tier, asker);
    }
    if let Ok(room) = suspended::Room::allocations(records, asks) {
        *pending = Some((stage, room));
    }
    true
}


impl Owner {
    /// The one Image pipeline, fed by startup and runtime catalogue requests.
    pub(crate) unsafe fn new(
        system_ptr: *mut crate::platform::system::System,
        models: &'static dyn crate::model::activation::Factory,
    ) -> Self {
        Self {
            schedule_table: crate::engine::policy::schedule::Table::configured(),
            models,
            serving: false,
            startup_failed: false,
            system_ptr,
            gpu_settled: false,
            gpu_space: None,
            native_channels: None,
            next_native_source: 0,
            current_source: None,
            source_publication: None,
            runtime_operation: None,
            restoring: None,
            restore_failed: false,
            restore_channel: None,
            restore_tokens: 0,
            restore_growth: None,
            next_activation_step: 1,
            retained_activations: None,
            cache_probed: false,
            prefix_medium: None,
            prefix_bytes: 0,
            refused_activation: None,
            native_catalogue_done: false,
            native_image: None,
            native_tokenizer: None,
            body: None,
            body_admitted: false,
            copies: copies::Copies::new(),
            native_upload: None,
            pending_room: None,
            stages: Stages(0),
            native_code: None,
            native_resources: None,
            native_acceptance: None,
            timing: None,
            events_refused: false,
        }
    }

    #[cfg(test)]
    pub(crate) const STAGE_COUNT: usize = STAGES.len();
    pub(crate) unsafe fn start_catalogue(
        &mut self,
        tokenizer: Option<&'static [u8]>,
        free_step: u64,
    ) {
        self.native_tokenizer = tokenizer;
        let start = (|| {
            let catalogue = (&*self.system_ptr).catalogue();
            self.retained_activations = Some(super::Retained::new(&catalogue)?);
            self.start_next_image(free_step + 1)
        })();
        if let Err(code) = start {
            self.stages.set(Stage::Image);
            self.startup_failed = true;
            crate::log::note(b"ROLE_NATIVE_IMAGE source_error code=", &[(b"", code as u64)]);
        }
    }
    pub(crate) unsafe fn poll(&mut self, gpu_settled: bool) {
        self.gpu_settled = gpu_settled;
        self.pending_room = None;
        if let Some(timing) = &mut self.timing { timing.resume(); }
        let instance = self
            .native_image
            .as_ref()
            .and_then(|r| r.as_ref().ok()?.instance())
            .unwrap_or(0);
        let previous = unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(instance)) };
        for stage in STAGES {
            stage(self);
        }
        unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(previous)) };
        if let Some(timing) = &mut self.timing { timing.collect(); }
    }
    pub(crate) unsafe fn finish_pass(&mut self) -> bool {
        if let Err(error) = self.yield_room() {
            crate::log::note(
                b"ROLE_IMAGE activation_defer_refused code=",
                &[(b"", error as u64)],
            );
        }
        if let (Some(Ok(channels)), Some(Ok(space))) =
            (self.native_channels.as_mut(), self.gpu_space.as_mut())
        {
            self.copies.collect(channels, space);
        }
        if let Some(Ok(space)) = self.gpu_space.as_mut() {
            if let Err(code) = self.copies.counter(space) {
                crate::log::note(b"ROLE_GPU_EVENTS clear_step_refused code=", &[(b"", code as u64)]);
            }
        }
        // The GPU's fault ring and access counters, every pass: a fault is
        // reported as it lands, not only by the Step deadline it stalls.
        // each fault of a bound channel then goes to
        // the KV tail its Instance declared (`Retained::serve_faults`).
        if let Some(Ok(space)) = self.gpu_space.as_mut() {
            let retained = &mut self.retained_activations;
            let mut faults = [None; crate::gpu::device::events::PER_PASS];
            let mut drained = 0;
            let serviced = space.service_events(
                |event, binding, range| {
                    if let Some(images) = retained.as_mut() {
                        images.observe_access(event, &binding, range);
                    }
                },
                |fault, binding| {
                    if let Some(slot) = faults.get_mut(drained) {
                        *slot = Some((fault, binding));
                        drained += 1;
                    }
                },
            );
            if let Err(code) = serviced {
                if !self.events_refused {
                    self.events_refused = true;
                    crate::log::note(b"ROLE_GPU_EVENTS start_refused code=", &[(b"", code as u64)]);
                }
            }
            if let Some(images) = self.retained_activations.as_mut() {
                images.serve_faults(space, &faults[..drained]);
            }
        }
        let block = match (self.retained_activations.as_mut(), self.gpu_space.as_mut()) {
            (Some(images), Some(Ok(_))) => match self.copies.place_blocks(images) {
                Ok(progress) => progress,
                Err(code) => {
                    crate::log::note(b"ROLE_MEMORY_BLOCK move_refused code=", &[(b"", code as u64)]);
                    false
                }
            },
            _ => false,
        };
        let placed = match (self.retained_activations.as_mut(), self.gpu_space.as_mut()) {
            (Some(images), Some(Ok(space))) => images.poll(space, &mut self.copies.block),
            _ => false,
        };
        placed || block
    }

    /// Every stage's position, as one number: which stages have started,
    /// which have finished. A pass that leaves it unchanged moved nothing,
    /// so the driver spins instead of re-polling devices that are idle.
    pub(crate) fn progress(&self) -> u32 {
        self.stages.0
    }

    /// Consume the original restored GPU's Space/channel ports exactly once.
    pub(crate) unsafe fn attach_gpu(
        &mut self,
        gpu: &mut crate::gpu::device::Restore<'static, crate::disk::nvme_device::Disk>,
    ) {
        self.gpu_space = Some(crate::gpu::device::space::Space::new(gpu));
        if matches!(self.gpu_space, Some(Ok(_))) {
            crate::log::note(b"ROLE_NATIVE_RESOURCES private_space_ready", &[]);
            // Number 10's ModelOS side, a record and not a gate:
            // what each tier holds once the OS and the GPU are
            // up, before any model activates.
            let (vram, ram) = crate::platform::objects::with_memory(|m| {
                (
                    m.stats(crate::memory::Tier::Vram),
                    m.stats(crate::memory::Tier::Ram),
                )
            });
            crate::log::note(b"ROLE_MEMORY before_models vram_total=", &[
                (b"", vram.total_bytes as u64), (b" vram_free=", vram.free_bytes as u64), (b" ram_total=", ram.total_bytes as u64), (b" ram_free=", ram.free_bytes as u64),
            ]);
            self.native_channels = Some(crate::gpu::device::channels::Channels::new(gpu));
            match self.native_channels.as_mut().unwrap() {
                Ok(channels) => {
                    crate::log::note(b"ROLE_NATIVE_RESOURCES channels_ready count=", &[
                        (b"", channels.len() as u64),
                    ]);
                }
                Err((code, _)) => {
                    self.startup_failed = true;
                    crate::log::note(b"ROLE_NATIVE_RESOURCES channels_error code=", &[
                        (b"", *code as u64),
                    ]);
                }
            }
        } else {
            self.startup_failed = true;
            crate::log::note(
                b"ROLE_NATIVE_RESOURCES private_space_error code=",
                &[(b"", self.gpu_space.as_ref().and_then(|s| s.as_ref().err()).map_or(0, |(code, _)| *code as u64))],
            );
        }
    }

    /// Accept Engine's actual Instance/ticket, preserving wake priority
    /// and every original Image/channel/grown-capacity owner.
    pub(crate) fn wake(
        &mut self,
        instance: u64,
        request: crate::step::PlacementRequest,
    ) -> crate::Result<()> {
        if !matches!(
            self.creation_state(),
            crate::image::activation::registration::CreationState::Vacant
        ) {
            return Err(crate::Error::State);
        }
        let wake = self
            .retained_activations
            .as_mut()
            .ok_or(crate::Error::State)?
            .take_wake(instance, request)?;
        self.resume_wake(wake);
        Ok(())
    }
    /// Only the serialized service owner may borrow the channels across
    /// this check. No activation, mapping or copy turn runs until release.
    pub(in crate::engine) unsafe fn handoff_channels(&mut self) -> Option<&crate::gpu::device::channels::Channels<'static>> {
        use crate::image::activation::registration::CreationState;
        if !matches!(self.creation_state(), CreationState::Vacant)
            || self.startup_failed || self.restore_failed || self.restoring.is_some()
            || self.pending_room.is_some() || self.copies.clear_lease.is_some()
            || self.copies.block.is_some() || self.copies.block_request.is_some()
            || !self.retained_activations.as_ref()?.handoff_idle()
            || !self.gpu_space.as_mut()?.as_mut().ok()?.handoff_idle()
        { return None; }
        self.native_channels.as_ref()?.as_ref().ok()
    }
    /// After handoff_channels established quiescence, the MMU may have a
    /// pending export fence of its own. Never run activation in this phase.
    pub(in crate::engine) fn warm_owners(&mut self) -> Option<(
        &crate::gpu::device::channels::Channels<'static>,
        &mut crate::gpu::device::space::Space<'static>,
    )> {
        Some((self.native_channels.as_ref()?.as_ref().ok()?, self.gpu_space.as_mut()?.as_mut().ok()?))
    }
    pub(crate) fn creation_state(&self) -> crate::image::activation::registration::CreationState {
        use crate::image::activation::registration::CreationState;
        if !self.native_catalogue_done {
            CreationState::Catalogue
        } else if self.runtime_operation.is_some() || self.native_image.is_some() {
            CreationState::Occupied(self.runtime_operation)
        } else {
            CreationState::Vacant
        }
    }
    /// Accept exactly one Engine-selected operation, using this retained
    /// Image source. Partial failure retains its original stage owner.
    pub(crate) unsafe fn create(&mut self, source: u64, operation: u64) -> crate::Result<()> {
        if !matches!(
            self.creation_state(),
            crate::image::activation::registration::CreationState::Vacant
        ) {
            return Err(crate::Error::State);
        }
        let retained = self
            .retained_activations
            .as_ref()
            .ok_or(crate::Error::State)?;
        let image = retained.slots.iter()
            .find(|owner| owner.source == source)
            .ok_or(crate::Error::Invalid)?
            .image.fork(self.next_activation_step);
        if let Err((error, None)) = &image {
            return Err(*error);
        }
        self.current_source = Some(source);
        self.runtime_operation = Some(operation);
        self.restore_failed = false;
        self.native_image = Some(image);
        self.reset_image_stages();
        // A created Instance's first activation is timed as a wake is.
        self.timing = Some(image::activation::timing::Timing::begin(envelope::role_now_ns()));
        Ok(())
    }
    pub(crate) fn source_publication(
        &mut self,
    ) -> Option<crate::image::activation::registration::Source> {
        // Enumeration promises copies/post can name this source. register()
        // publishes its key/name before take_parts associates the Instance;
        // start_next_image has only begun reading that metadata. RQ1-large
        // count-2 posted in that gap and routed Flash to an unregistered id.
        self.native_image.as_ref()?.as_ref().ok()?.instance()?;
        self.source_publication.take()
    }
    /// Move the original retained owners into the already vacant pipeline:
    /// a fully evicted Image starts from its reader, a parked one from what
    /// its park retained (its body, its parked Code and state, a graph
    /// Image's residency). The same stages run either way, as on first
    /// activation. wake checks that vacancy before taking another wake.
    fn resume_wake(&mut self, mut wake: super::lifecycle::Resident) {
        let pause = wake.suspended.take();
        let now = unsafe { envelope::role_now_ns() };
        self.restoring = pause.as_ref().is_none_or(|p| !p.initial).then_some(wake.request);
        // A deferred first activation has no channel: Upload takes a fresh
        // one for it, as for a first activation.
        self.current_source = Some(wake.source);
        self.restore_failed = false;
        self.restore_channel = wake.channel.take();
        self.restore_tokens = wake.state_tokens;
        self.restore_growth = wake.growth.take();
        self.next_activation_step = self.next_activation_step.max(wake.next);
        if pause.is_none() {
            self.next_activation_step = self.next_activation_step.max(wake.request.ticket);
        }
        self.native_image = Some(Ok(wake.image));
        self.reset_image_stages();
        self.body = wake.body.map(Ok);
        self.native_code = wake.code.map(Ok);
        self.native_resources = wake.resources.map(Ok);
        if let Some(pause) = pause {
            self.runtime_operation = pause.operation;
            self.native_upload = wake.upload.map(Ok);
            self.stages = pause.stages;
            self.body_admitted = pause.stage != Stage::Body;
            self.timing = pause.timing;
            return;
        }
        self.timing = Some(image::activation::timing::Timing::begin(now));
        if let Some(Ok(body)) = self.body.as_mut() {
            // Admitted at first activation: its parts are the body's.
            self.stages.set(Stage::Image);
            if body.is_native() {
                body.next = body.next.max(self.next_activation_step);
                body.started = now;
            }
        }
        // A growth kept its weights mapped, whether its body kept their RAM
        // copy or dropped it: nothing is copied, and the engine joins the body's
        // fresh Step over them (`Upload::rejoin`), where Code and Resources
        // follow as on any wake.
        if let Some(mut upload) = wake.upload {
            self.stages.set(Stage::UploadStarted);
            let joined = match (self.body.as_mut(), self.restore_channel.take()) {
                (Some(Ok(body)), Some(channel)) => unsafe { upload.rejoin(body, channel) },
                (_, channel) => Err((crate::Error::State, channel)),
            };
            match joined {
                Ok(()) => {
                    self.stages.set(Stage::Uploaded);
                    self.native_upload = Some(Ok(upload));
                }
                Err((error, channel)) => {
                    self.restore_channel = channel;
                    self.native_upload = Some(Err((error, Some(upload), None)));
                }
            }
        }
        if let Some(Ok(body)) = self.body.as_mut().filter(|body| body.as_ref().is_ok_and(|body| body.banks.residency.is_some())) {
            body.banks.rebind = true;
        }
    }
    /// A failed cold wake gives the serving pipeline back while Retained
    /// keeps its original owners. Graph failures before disk/GPU submission
    /// use the same eviction path; later graph and resource failures stay put
    /// until their accepted work can be drained by their original owner.
    pub(crate) unsafe fn retain_failed_wake(&mut self) -> crate::Result<bool> {
        if !self.restore_failed
            || self.restoring.is_none()
            || self.runtime_operation.is_some()
            || self.native_resources.is_some()
            || self.native_acceptance.is_some()
            || !self.serving
        {
            return Ok(false);
        }
        let Some(Ok(image)) = self.native_image.as_ref() else {
            return Ok(false);
        };
        if image.graph().is_some()
            && (self.native_code.is_some()
                || self.native_upload.as_ref().is_some_and(|upload|
                    !matches!(upload, Err((_, None, _))))
                || self.body.as_ref().is_some_and(|body| {
                    let (Ok(body) | Err((_, body))) = body;
                    body.step.is_some() || body.disk_in_flight()
                }))
        {
            return Ok(false);
        }
        let instance = image.instance().ok_or(crate::Error::State)?;
        // There is exactly one free channel capability: still in restore,
        // or returned by a refused Upload constructor. An Upload may itself
        // retain its accepted channel and cannot be dismantled here.
        if self.restore_channel.is_some()
            && self
                .native_upload
                .as_ref()
                .is_some_and(|upload| matches!(upload, Err((_, _, Some(_)))))
        {
            return Err(crate::Error::State);
        }
        let error = [
            self.body.as_ref().and_then(|body| match body {
                Ok(body) => body.failed,
                Err((error, _)) => Some(*error),
            }),
            self.native_upload.as_ref().and_then(|u| u.as_ref().err()).map(|(e, _, _)| *e),
            self.native_code.as_ref().filter(|_| self.stages.has(Stage::Uploaded))
                .and_then(|c| c.as_ref().err()).map(|(e, _)| *e),
        ].into_iter().flatten().next();
        let Some(error) = error else { return Ok(false) };
        self.retain_stages(None)?;
        // Like a refused wake: the Instance is `Retained` again, not left
        // `Restoring` for the owner to fail on every pass.
        crate::engine::owner::registry::get(instance)?.refuse_wake();
        crate::log::note(b"ROLE_IMAGE failed_wake_retained instance=", &[
            (b"", instance as u64), (b" code=", error as u64),
        ]);
        Ok(true)
    }
    /// Transfer the original stages once, whether a quiet admission wait
    /// preserves its Stage or a failed wake drains before another retry.
    unsafe fn retain_stages(&mut self, pause: Option<(suspended::Room, Stage)>) -> crate::Result<()> {
        let Some(Ok(image)) = self.native_image.as_ref() else { unreachable!() };
        let instance = image.instance().ok_or(crate::Error::State)?;
        let source = self.current_source.ok_or(crate::Error::State)?;
        self.retained_activations.as_mut().ok_or(crate::Error::State)?
            .slots.try_reserve(1).map_err(|_| crate::Error::Capacity)?;
        let initial = self.restoring.is_none();
        if pause.is_some() && !initial {
            crate::engine::owner::registry::get(instance)?.state = crate::InstanceState::Retained;
        }
        let suspended = pause.map(|(room, stage)| suspended::Suspension {
            stage,
            initial,
            operation: self.runtime_operation.take(),
            stages: self.stages,
            timing: self.timing.take(),
            room,
        });
        let Some(Ok(image)) = self.native_image.take() else { unreachable!() };
        let body = self.body.take().map(|body| match body {
            Ok(body) | Err((_, body)) => body,
        });
        let mut channel = self.restore_channel.take();
        let upload = self.native_upload.take().and_then(|upload| match upload {
            Ok(upload) => Some(upload),
            Err((_, upload, returned)) => {
                if returned.is_some() { channel = returned; }
                upload
            }
        });
        let code = self.native_code.take().and_then(|code| match code {
            Ok(code) => Some(code),
            Err((_, code)) => code,
        });
        let down = (suspended.is_none() && (body.is_some() || upload.is_some() || code.is_some()))
            .then_some(super::lifecycle::Down::Evicting);
        let owner = super::Resident {
            request: self.restoring.unwrap_or(crate::step::PlacementRequest { ticket: 0, resident: true }),
            body,
            upload,
            code,
            resources: self.native_resources.take().and_then(|r| r.ok()),
            channel,
            growth: self.restore_growth.take(),
            state_tokens: self.restore_tokens,
            down,
            suspended,
            ..super::Resident::deferred(image, source, instance, 0, self.next_activation_step)
        };
        let retained = self.retained_activations.as_mut().unwrap();
        crate::platform::objects::with_memory(|m| { let _ = m.hold(instance, 0); });
        let paused = owner.suspended.is_some();
        retained.slots.push(owner);
        retained.write_shares();
        self.restoring = None;
        self.restore_failed = false;
        self.current_source = None;
        if !paused { self.startup_failed = false; }
        self.reset_image_stages();
        if paused && initial && !self.native_catalogue_done {
            self.start_next_image(self.next_activation_step + 1)?;
        }
        Ok(())
    }
    /// A constructor Capacity refusal accepted no Code work. Withdraw the
    /// wake placement, retain all original owners for asynchronous drainage,
    /// and leave this same Instance eligible for a later wake.
    unsafe fn defer_code_capacity(&mut self) -> crate::Result<bool> {
        if self.restoring.is_none() || self.runtime_operation.is_some()
            || self.graph_body()
            || self.native_resources.is_some()
            || self.native_acceptance.is_some()
            || !matches!(self.body, Some(Ok(_)))
            || !matches!(self.native_upload, Some(Ok(_)))
            || !self.native_code.as_ref().is_some_and(|code| {
                matches!(code,
                Err((crate::Error::Capacity, Some(code))) if code.unposted_capacity())
            })
        {
            return Ok(false);
        }
        let Some(Ok(image)) = self.native_image.as_ref() else {
            return Ok(false);
        };
        let instance = image.instance().ok_or(crate::Error::State)?;
        self.retain_stages(None)?;
        crate::engine::owner::registry::get(instance)?.refuse_wake();
        Ok(true)
    }
    /// Return a stage refusal once; no control table is written by Image.
    pub(crate) fn creation_failure(
        &mut self,
    ) -> Option<crate::image::activation::registration::Failure> {
        if self.restore_failed || (self.runtime_operation.is_none() && self.restoring.is_none()) {
            return None;
        }
        let error = [
            self.native_image.as_ref().and_then(|r| r.as_ref().err()).map(|(e, _)| *e),
            self.body.as_ref().and_then(|r| r.as_ref().err()).map(|(e, _)| *e),
            self.native_upload.as_ref().and_then(|r| r.as_ref().err()).map(|(e, _, _)| *e),
            self.native_code.as_ref().filter(|_| self.stages.has(Stage::Uploaded))
                .and_then(|r| r.as_ref().err()).map(|(e, _)| *e),
            self.native_resources.as_ref().and_then(|r| r.as_ref().err()).map(|(e, _)| *e),
            self.native_acceptance.as_ref().and_then(|r| r.as_ref().err()).map(|(e, _)| *e),
            self.startup_failed.then_some(crate::Error::State),
        ].into_iter().flatten().next();
        let error = error?;
        if error == crate::Error::Capacity && unsafe { self.defer_code_capacity() }.unwrap_or(false)
        {
            return None;
        }
        self.restore_failed = true;
        Some(crate::image::activation::registration::Failure {
            operation: self.runtime_operation,
            instance: self
                .native_image
                .as_ref()
                .and_then(|r| r.as_ref().ok())
                .and_then(|i| i.instance()),
            error,
        })
    }

    /// Whether the body is a graph Image's, which the residency and
    /// programs stages belong to.
    fn graph_body(&self) -> bool {
        match &self.body {
            Some(Ok(body)) | Some(Err((_, body))) => !body.is_native(),
            None => false,
        }
    }

    fn reset_image_stages(&mut self) {
        self.pending_room = None;
        self.stages = Stages(0);
        self.body_admitted = false;
    }

    /// Start the next catalogue source with the same reader/stage pipeline.
    /// A fresh VA lease has no accepted users; earlier mappings and actual
    /// compiler/channel owners remain retained independently.
    unsafe fn start_next_image(&mut self, first_step: u64) -> crate::Result<()> {
        let catalogue = (&*self.system_ptr).catalogue();
        if self.next_native_source < catalogue.model_count() {
            let index = self.next_native_source;
            self.next_native_source += 1;
            let source = catalogue.model(index).map_err(|_| crate::Error::Invalid)?;
            self.current_source = Some(u64::from(index) + 1);
            crate::log::note(b"ROLE_NATIVE_CATALOGUE source_index=", &[(b"", index as u64)]);
            // Publish this source so the control plane can name it: a
            // copy request names `slot + 1`, and the row carries the
            // device and the admission the request will need.
            let (device, bytes) = match source {
                image::ModelSource::Native { image } => (image.device, image.bytes),
                image::ModelSource::Graph { initializer, .. } => {
                    (initializer.device, initializer.bytes)
                }
            };
            self.source_publication = Some(crate::image::activation::registration::Source {
                slot: u64::from(index),
                device: u64::from(device),
                bytes,
            });
            self.native_image = Some(image::activation::Activation::open(
                source,
                first_step,
                self.models,
            ));
            // A first activation is timed from here to ready, as a wake
            // is (`policy::budget::value`).
            self.timing = Some(image::activation::timing::Timing::begin(envelope::role_now_ns()));
        } else {
            self.native_catalogue_done = true;
            crate::log::note(b"ROLE_NATIVE_CATALOGUE exhausted loaded=", &[
                (b"", self.retained_activations.as_ref().map_or(0, |r| r.slots.len()) as u64),
            ]);
        }
        Ok(())
    }

    /// Read the selected Native Image and bind its tokenizer.
    unsafe fn native_image(&mut self) {
        if !self.stages.has(Stage::Image) {
            match self.native_image.as_mut() {
                Some(Ok(image)) => match image.poll() {
                    Ok(true) => {
                        // Metadata can overlap firmware. Returning registration
                        // facts waits for the same original GPU startup seam.
                        if !self.gpu_settled {
                            return;
                        }
                        self.stages.set(Stage::Image);
                    }
                    Ok(false) => {}
                    Err(code) => {
                        self.stages.set(Stage::Image);
                        self.startup_failed = true;
                        crate::log::note(
                            b"ROLE_NATIVE_IMAGE_ERROR code=",
                            &[(b"", code as u64), (b" remaining=", image.progress().0), (b" in_flight=", image.progress().1 as u64)],
                        );
                        crate::log::note(image.phase().as_bytes(), &[]);
                    }
                },
                Some(Err((code, _))) => {
                    self.stages.set(Stage::Image);
                    self.startup_failed = true;
                    crate::log::note(b"ROLE_NATIVE_IMAGE_ERROR prepare_code=", &[
                        (b"", *code as u64),
                    ]);
                }
                None => {}
            }
        }
    }

    /// Return original parsed Image facts; Engine owns publication, text and
    /// Instance registration. No body may consume the reader before its reply.
    pub(crate) unsafe fn registration(
        &mut self,
    ) -> Option<crate::Result<crate::image::activation::registration::Registration>> {
        if !self.stages.has(Stage::Image) || self.body.is_some() || self.startup_failed {
            return None;
        }
        let image = self.native_image.as_mut()?.as_mut().ok()?;
        Some((|| {
            use crate::image::activation::registration::Registration;
            let (description, native, name, weights, tokenizer) = if let Some(directory) = image.graph() {
                let facts = directory.description();
                let tokenizer = directory
                    .part(crate::image::Part::Tokenizer)
                    .map_err(crate::Error::from)?
                    .or(self.native_tokenizer)
                    .ok_or(crate::Error::State)?;
                (
                    image.model()?.facts(),
                    false,
                    facts.name,
                    image.outer()?.initializer_bytes(),
                    tokenizer,
                )
            } else {
                let directory = image.outer()?.native.ok_or(crate::Error::State)?;
                (
                    directory.envelope(),
                    true,
                    directory.name(),
                    image.outer()?.tensors.extent(0)?.bytes,
                    self.native_tokenizer.ok_or(crate::Error::State)?,
                )
            };
            let label: &[u8] = if native {
                b"ROLE_NATIVE_IMAGE admitted key="
            } else {
                b"ROLE_NATIVE_IMAGE graph_admitted key="
            };
            if let Some(directory) = image.graph() {
                crate::log::note(
                    label,
                    &[
                        (b"", description.key),
                        (b" directory_bytes=", directory.initializer_bytes()),
                        (b" context=", directory.description().context),
                        (b" vocab=", u64::from(directory.description().vocab)),
                    ],
                );
            } else {
                crate::log::note(label, &[(b"", description.key), (b" directory_bytes=", image.outer()?.initializer_bytes())]);
            }
            Ok(Registration {
                source: self.current_source.ok_or(crate::Error::State)?,
                operation: self.runtime_operation,
                instance: image.instance(),
                description,
                native,
                name,
                weights,
                tokenizer,
            })
        })())
    }
    /// Continue this same admitted Image with Engine's registered identity.
    /// Registration is not Ready; Body/Code/Resources/Acceptance must fence.
    pub(crate) unsafe fn registered(&mut self, result: crate::Result<u64>) {
        let mut graph = false;
        let parts = (|| {
            let instance = result?;
            crate::engine::owner::registry::get(instance)?.engine.copy_pool = Some(self.copies.pool());
            let image = self
                .native_image
                .as_mut()
                .and_then(|r| r.as_mut().ok())
                .ok_or(crate::Error::State)?;
            graph = image.graph().is_some();
            image.take_parts(instance)
        })();
        match parts {
            Ok(parts) => {
                let label: &[u8] = if graph {
                    b"ROLE_GRAPH_INSTANCE registered id="
                } else {
                    b"ROLE_NATIVE_INSTANCE registered id="
                };
                crate::log::note(label, &[(b"", parts.instance)]);
                self.body = Some(image::activation::body::Body::new(
                    parts,
                    envelope::role_now_ns(),
                ));
                // A constructor failure can reach creation_failure before
                // body_step polls it. Name this boundary permanently too.
                if let Some(Err((error, body))) = self.body.as_ref() {
                    crate::log::note(
                        b"ROLE_NATIVE_BODY_ERROR prepare_code=",
                        &[(b"", *error as u64), (b" instance=", body.instance)],
                    );
                }
            }
            Err(error) => {
                self.stages.set(Stage::Body);
                self.startup_failed = true;
                crate::log::note(b"ROLE_IMAGE_REGISTRATION_ERROR code=", &[(b"", error as u64)]);
            }
        }
    }

    /// One Body stage for every source projection. Alias placement waits
    /// before the same read lifecycle; allocation pressure and failures are
    /// handled once and retain the original Body and any accepted Step.
    unsafe fn body_step(&mut self) {
        if self.stages.has(Stage::Body) {
            return;
        }
        if let Some(Ok(body)) = self.body.as_mut() {
            if body.failed.is_none() {
                // Body's idempotent reservation keeps already held backing
                // out of admission. Both formats suspend the same original
                // reader and ordered asks only after an allocation refusal.
                if !self.body_admitted {
                    match body.reserve_ram() {
                        Ok(true) => {
                            if body.step.is_none() { body.started = envelope::role_now_ns(); }
                            self.body_admitted = true;
                        }
                        Ok(false) => {
                            wait_room(self.retained_activations.as_mut(), &mut self.pending_room,
                                Stage::Body, 0,
                                body.staging_room_asks(), body.instance);
                            return;
                        }
                        Err(error) => {
                            let Some(Ok(body)) = self.body.take() else { unreachable!() };
                            self.body = Some(Err((error, body)));
                        }
                    }
                }
            }
        }
        if let Some(Ok(body)) = self.body.as_mut().filter(|body| body.as_ref().is_ok_and(|body| !body.is_native() && body.failed.is_none())) {
            let (Some(Ok(space)), Some(Ok(channels))) = (self.gpu_space.as_mut(), self.native_channels.as_ref()) else { return };
            let instance = body.instance;
            if self.retained_activations.as_mut().is_some_and(|images| {
                images.request_graph_aliases(instance, &body.directory())
            }) { return; }
            match body.place(space, self.restore_tokens, channels.compute_units(), |settling| {
                self.retained_activations.as_mut().is_some_and(|images| {
                    if settling { images.settling(instance) }
                    else { images.request_room(crate::memory::Tier::Vram, instance) }
                })
            }) {
                Ok(true) => (),
                Ok(false) => return,
                Err(error) => {
                    let Some(Ok(body)) = self.body.take() else { unreachable!() };
                    self.body = Some(Err((error, body)));
                }
            }
        }
        let Some(result) = self.body.as_mut() else {
            return;
        };
        let (body, result) = match result {
            Ok(body) => {
                let result = body.poll(envelope::role_now_ns());
                (body, result)
            }
            Err((error, body)) => (body, Err(*error)),
        };
        match result {
            Ok(true) => {
                self.stages.set(Stage::Body);
                if body.is_native() {
                    crate::log::note(b"ROLE_NATIVE_BODY disk_steps_complete; original_modules_parsed weights_bytes=", &[
                        (b"", body.source(0).bytes as u64), (b" rotary_bytes=", body.source(1).bytes as u64), (b" programs=", body.programs().unwrap().len() as u64),
                    ]);
                }
            }
            Ok(false) => {
                if body.waiting_ram.is_some() {
                    if let Some(images) = self.retained_activations.as_mut() {
                        images.request_room(crate::memory::Tier::Ram, body.instance);
                    }
                }
            }
            Err(error) => {
                self.stages.set(Stage::Body);
                self.startup_failed = true;
                let label: &[u8] = if !body.is_native() {
                    b"ROLE_GRAPH_BODY_ERROR code="
                } else {
                    b"ROLE_NATIVE_BODY_ERROR code="
                };
                let demand = body.waiting_ram;
                let (ram_objects, objects) = crate::platform::objects::with_memory(|m| {
                    (
                        m.objects().filter(|o| o.location.tier == crate::memory::Tier::Ram).count() as u64,
                        m.objects().count() as u64,
                    )
                });
                crate::log::note(
                    label,
                    &[
                        (b"", error as u64),
                        (b" demand_bytes=", demand.map_or(0, |d| d.size() as u64)),
                        (b" demand_alignment=", demand.map_or(0, |d| d.align() as u64)),
                        (
                            b" largest_aligned=",
                            demand.map_or(0, |d| {
                                crate::platform::objects::with_memory(|m| {
                                    m.largest_free_aligned(crate::memory::Tier::Ram, d.align() as u64).unwrap_or(0)
                                })
                            }),
                        ),
                        (b" ram_objects=", ram_objects),
                        (b" objects=", objects),
                        (b" engine_line=", image::activation::upload::ENGINE_SITE.load(core::sync::atomic::Ordering::Relaxed) as u64),
                    ],
                );
            }
        }
    }

    unsafe fn native_upload_start(&mut self) {
        if !self.stages.has(Stage::UploadStarted) {
            if let (Some(Ok(body)), Some(Ok(space)), Some(Ok(channels))) = (
                self.body.as_mut(),
                self.gpu_space.as_mut(),
                self.native_channels.as_mut(),
            ) {
                if !self.body_admitted { return; }
                if !body.is_native() && !body.banks.residency.as_ref()
                    .is_some_and(|r| r.as_ref().is_ok_and(|r| r.mappings().is_ok())) {
                    return;
                }
                if body.is_native() {
                    let asks = image::activation::upload::Upload::room_asks(body);
                    if wait_room(self.retained_activations.as_mut(), &mut self.pending_room,
                        Stage::UploadStarted, 2,
                        asks.map(|asks| asks.into_iter().filter(|(_, ask)| ask.bytes != 0)),
                        body.instance) {
                        return;
                    }
                }
                self.stages.set(Stage::UploadStarted);
                let channel = match self.restore_channel.take() {
                    Some(channel) => Ok(channel),
                    None => super::super::owner::registry::workload_class(body.instance)
                        .map_err(|_| crate::gpu::Error::Missing)
                        .and_then(|class| {
                            channels.take_compute_for(self.schedule_table.priority(class))
                        }),
                };
                match channel {
                    Ok(channel) => {
                        self.native_upload = Some(image::activation::upload::Upload::new(
                            body,
                            channel,
                            space,
                            self.copies.pool(),
                        ));
                    }
                    Err(code) => {
                        self.stages.set(Stage::Uploaded);
                        self.startup_failed = true;
                        crate::log::note(b"ROLE_NATIVE_UPLOAD_ERROR channel_code=", &[
                            (b"", code as u64),
                        ]);
                    }
                }
            }
        }
    }

    /// Poll the upload to its fence, or its error.
    unsafe fn native_upload(&mut self) {
        if self.stages.has(Stage::Uploaded) { return; }
        let (Some(upload), Some(Ok(body)), Some(Ok(space))) = (
            self.native_upload.as_mut(), self.body.as_mut(), self.gpu_space.as_mut(),
        ) else { return; };
        let (result, label): (_, &[u8]) = match upload {
            Ok(upload) => (upload.poll(body, space, envelope::role_now_ns()), b"ROLE_NATIVE_UPLOAD_ERROR code="),
            Err((code, _, _)) => (Err(*code), b"ROLE_NATIVE_UPLOAD_ERROR prepare_code="),
        };
        match result {
            Ok(true) => {
                self.stages.set(Stage::Uploaded);
                if let Some(timing) = &mut self.timing { timing.mark(0, envelope::role_now_ns()); }
                if !body.is_native() { return; }
                let upload = upload.as_ref().ok().unwrap();
                let parts = upload.tensor_parts();
                crate::log::note(b"ROLE_NATIVE_UPLOAD tensors_fenced queue=", &[
                    (b"", upload.queue as u64),
                    (b" weights_bytes=", parts[0].source.bytes),
                    (b" rotary_bytes=", parts[1].source.bytes),
                    (b" weights_extents=", (1 + parts[0].more.len()) as u64),
                    (b" rotary_extents=", (1 + parts[1].more.len()) as u64),
                ]);
            }
            Ok(false) => {
                if let Some(tier) = upload.as_ref().ok().unwrap().map_waiting {
                    if !self.retained_activations.as_mut().is_some_and(|images| images.request_room(tier, body.instance)) {
                        self.pending_room = Some((Stage::Uploaded, suspended::Room::changed(tier)));
                    }
                }
            }
            Err(code) => {
                self.stages.set(Stage::Uploaded);
                self.startup_failed = true;
                crate::log::note(label, &[
                    (b"", code as u64),
                    (b" state_line=", image::activation::upload::STATE_SITE.load(core::sync::atomic::Ordering::Relaxed) as u64),
                ]);
            }
        }
    }

    /// One Code handoff for either Image: new modules or the retained modules
    /// rebound to this wake's actual tensor mappings and activation Step.
    unsafe fn native_code_start(&mut self) {
        if self.stages.has(Stage::CodeStarted) {
            return;
        }
        let parked = self
            .native_code
            .as_ref()
            .is_some_and(|c| c.as_ref().is_ok_and(|c| c.parked()));
        let (Some(Ok(body)), Some(Ok(tensors)), Some(Ok(space))) = (
            self.body.as_mut(),
            self.native_upload.as_mut(),
            self.gpu_space.as_mut(),
        ) else {
            return;
        };
        let instance = body.instance;
        if body.gpu.is_none() || (parked && !self.stages.has(Stage::Uploaded)) { return; }
        let result = if parked {
            let Some(Ok(mut code)) = self.native_code.take() else {
                unreachable!()
            };
            match code.bind_model(body, tensors) {
                Ok(()) => Ok(Some(code)),
                Err(error) => Err((error, Some(code))),
            }
        } else {
            image::activation::code::Code::new(body, tensors, space, self.models,
                |asks| !wait_room(self.retained_activations.as_mut(), &mut self.pending_room,
                    Stage::CodeStarted, 0, Ok(asks.iter().copied()), instance))
        };
        if let Ok(None) = result {
            return;
        }
        self.stages.set(Stage::CodeStarted);
        self.native_code = Some(result.map(|code| code.unwrap()));
    }

    /// Prepare code beside tensor DMA; bind, submit and report refusals only
    /// after the tensor upload drains, including a failed cold constructor.
    unsafe fn native_code(&mut self) {
        // Retained modules still carry their old completion. The current
        // wake must rebind them after its new tensor upload before polling.
        if self.stages.has(Stage::CodeStarted) && !self.stages.has(Stage::Coded) {
            if let (Some(code), Some(Ok(body)), Some(Ok(tensors)), Some(Ok(space))) =
                (self.native_code.as_mut(), self.body.as_mut(), self.native_upload.as_ref(), self.gpu_space.as_mut())
            {
                let result = match code {
                    Ok(code) => code.poll(body, tensors, space),
                    Err((error, _)) => Err(*error),
                };
                if result.is_err() && !self.stages.has(Stage::Uploaded) { return; }
                match result {
                    Ok(true) => {
                        self.stages.set(Stage::Coded);
                        let layout = code.as_ref().ok().unwrap().layout;
                        crate::log::note(b"ROLE_NATIVE_CODE modules_fenced count=", &[
                            (b"", layout.modules as u64), (b" entries=", layout.entries as u64), (b" functions=", layout.functions as u64), (b" scratch_bytes=", layout.scratch_bytes as u64),
                        ]);
                    }
                    Ok(false) => {}
                    Err(error) => {
                        self.stages.set(Stage::Coded);
                        self.startup_failed = true;
                        crate::log::note(b"ROLE_NATIVE_CODE_ERROR code=", &[(b"", error as u64)]);
                    }
                }
            }
        }
    }

    /// Start resources once code fenced.
    unsafe fn native_resources_start(&mut self) {
        if !self.stages.has(Stage::Coded) || self.stages.has(Stage::ResourcesStarted) { return; }
        // A parked state restores into the same Step (`Resources::resume_state`).
        if let (Some(Ok(code)), Some(Ok(resources)), Some(Ok(space))) = (
            self.native_code.as_mut(), self.native_resources.as_mut(), self.gpu_space.as_mut(),
        ) {
            if resources.parked_state() {
                if wait_room(self.retained_activations.as_mut(), &mut self.pending_room,
                    Stage::ResourcesStarted, 0, resources.restore_room_requests(), code.instance) {
                    return;
                }
                self.stages.set(Stage::ResourcesStarted);
                if let Err(error) = resources.resume_state(code, space) {
                    let Some(Ok(resources)) = self.native_resources.take() else { unreachable!() };
                    self.native_resources = Some(Err((error, Some(resources))));
                }
                return;
            }
        }
        let graph_body = self.graph_body();
        if let (Some(Ok(code)), Some(Ok(space))) =
            (self.native_code.as_mut(), self.gpu_space.as_mut())
        {
            let pending = if self.restoring.is_some() && !graph_body {
                crate::engine::owner::registry::get(code.instance)
                    .map_or(0, |instance| instance.pending_state_tokens())
            } else { 0 };
            // Admission and construction consume the same calculated
            // state, metadata and preparation geometry, before taking
            // any of the caller's reserved backing.
            let instance = code.instance;
            let result = image::activation::resources::Resources::new_for_tokens(
                code,
                space,
                self.restore_tokens,
                pending,
                &mut self.restore_growth,
                |asks| !wait_room(self.retained_activations.as_mut(), &mut self.pending_room,
                    Stage::ResourcesStarted, 0,
                    Ok(asks.room_asks()), instance),
            );
            if let Ok(None) = result {
                return;
            }
            self.stages.set(Stage::ResourcesStarted);
            self.native_resources = Some(result.map(|owner| owner.unwrap()));
        }
    }

    /// Poll resources to their fence, or their error.
    unsafe fn native_resources(&mut self) {
        // Parked Resources remain owned here before resume_state starts.
        if !self.stages.has(Stage::ResourcesStarted) || self.stages.has(Stage::Resourced) { return; }
        let (Some(resources), Some(Ok(body)), Some(Ok(space))) = (
            self.native_resources.as_mut(), self.body.as_mut(), self.gpu_space.as_mut(),
        ) else { return; };
        let (result, label): (_, &[u8]) = match resources {
            Ok(resources) => (resources.poll(body, space), b"ROLE_NATIVE_RESOURCES init_error code="),
            Err((error, _)) => (Err(*error), b"ROLE_NATIVE_RESOURCES init_error prepare_code="),
        };
        match result {
            Ok(true) => {
                self.stages.set(Stage::Resourced);
                if let Some(timing) = &mut self.timing { timing.mark(1, envelope::role_now_ns()); }
                let resources = resources.as_ref().ok().unwrap();
                let registry = resources.registry();
                let windows = resources.windows().unwrap();
                crate::log::note(b"ROLE_NATIVE_RESOURCES entries_local_fenced instance=", &[
                    (b"", resources.instance as u64), (b" entries=", registry.entries.len() as u64), (b" local_bytes=", resources.local_bytes as u64), (b" local_window=", windows.local as u64), (b" shared_window=", windows.shared as u64), (b" kv_bytes=", resources.kv_bytes as u64), (b" kv_slots=", u64::from(resources.kv_layout.state.kv_tokens + 1)),
                ]);
                crate::log::note(b"ROLE_NATIVE_INPUTS pool_inputs_fenced instance=", &[
                    (b"", resources.instance as u64),
                ]);
            }
            Ok(false) => {
                let resources = resources.as_ref().ok().unwrap();
                if let Some(tier) = resources.map_waiting {
                    if !self.retained_activations.as_mut().is_some_and(|images| images.request_room(tier, resources.instance)) {
                        self.pending_room = Some((Stage::Resourced, suspended::Room::changed(tier)));
                    }
                }
            }
            Err(error) => {
                if resources.is_ok() {
                    let Some(Ok(owner)) = self.native_resources.take() else { unreachable!() };
                    self.native_resources = Some(Err((error, Some(owner))));
                }
                self.stages.set(Stage::Resourced);
                self.startup_failed = true;
                crate::log::note(label, &[(b"", error as u64)]);
            }
        }
    }

    /// Start acceptance once resources fenced.
    unsafe fn native_acceptance_start(&mut self) {
        if self.stages.has(Stage::Resourced) && !self.stages.has(Stage::AcceptanceStarted) {
            if let (Some(Ok(resources)), Some(Ok(space))) =
                (self.native_resources.as_mut(), self.gpu_space.as_mut())
            {
                if resources.completed_step().is_ok() {
                    let execution = (|| {
                        let bank = resources.registry().entries.iter()
                            .map(|entry| entry.resources().constant0_bytes)
                            .max().ok_or(crate::Error::Invalid)?;
                        self.body.as_mut().and_then(|body| body.as_mut().ok()).ok_or(crate::Error::State)?
                            .execution_layout(resources.model, bank, resources.compute_units()?)
                    })();
                    let result = image::activation::acceptance::Acceptance::new(
                        resources,
                        execution,
                        space,
                        |asks| !wait_room(self.retained_activations.as_mut(), &mut self.pending_room,
                            Stage::AcceptanceStarted, 0, Ok(asks.into_iter()), resources.instance),
                    );
                    if let Ok(None) = result { return; }
                    self.stages.set(Stage::AcceptanceStarted);
                    self.native_acceptance = Some(result.map(|owner| owner.unwrap()));
                    // Resources already reserved the expert grant. The reader
                    // and those original pins transfer together before
                    // Acceptance can bind execution or publish Ready.
                    if self.native_acceptance.as_ref().is_some_and(|a| a.is_ok()) {
                        if let Some(Ok(body)) = self.body.as_mut() {
                            if !body.is_native() {
                                // The model's own reads follow the Instance's
                                // placement table: Flash's ranked seed keeps
                                // the share it names (`Placement::ram_keep`).
                                let table =
                                    crate::engine::owner::registry::get(resources.instance)
                                        .map(|instance| instance.policy_table())
                                        .unwrap_or(modelos_policy_abi::Placement::NONE);
                                let adopted = if body.retained.is_none() && body.weight_disk.is_none() {
                                    false
                                } else {
                                    let reader = match body.retained.take() {
                                        Some(reader) => reader,
                                        None => {
                                            let disk = body.weight_disk.take().unwrap();
                                            let lanes = disk.devices.len();
                                            crate::WeightReader::new(disk, body.next + (1 << 32), lanes)
                                        }
                                    };
                                    body.retained = resources.adopt_weights(reader, table);
                                    body.retained.is_none()
                                };
                                crate::log::note(b"ROLE_GRAPH_WEIGHTS adopted=", &[
                                    (b"", adopted as u64),
                                ]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Poll acceptance to its real fence. Engine consumes the prepared
    /// Binding; this stage alone cannot make its Instance Ready.
    unsafe fn native_acceptance(&mut self) {
        let error = match (
            self.native_acceptance.as_mut(),
            self.native_resources.as_mut(),
            self.gpu_space.as_mut(),
        ) {
            (Some(Err((_, Some(acceptance)))), Some(Ok(resources)), _) if self.stages.has(Stage::Accepted) => {
                if self.restore_channel.is_none() {
                    if let Some(channel) = acceptance.binding.as_mut().and_then(|binding| binding.detach().ok()) {
                        acceptance.binding = None;
                        self.restore_channel = Some(resources.original_channel(channel));
                    }
                }
                None
            }
            _ if self.stages.has(Stage::Accepted) => None,
            (Some(Ok(acceptance)), Some(Ok(resources)), Some(Ok(space))) => acceptance
                .poll(resources, space)
                .err(),
            (Some(Err((error, _))), _, _) => {
                self.stages.set(Stage::Accepted);
                self.startup_failed = true;
                crate::log::note(b"ROLE_NATIVE_ACCEPTANCE prepare_error code=", &[
                    (b"", *error as u64),
                ]);
                None
            }
            _ => None,
        };
        if let Some(error) = error {
            self.acceptance_failed(error);
        }
    }
    unsafe fn acceptance_failed(&mut self, error: crate::Error) {
        self.native_acceptance = self.native_acceptance.take().map(|owner| match owner {
            Ok(owner) => Err((error, Some(owner))),
            failed => failed,
        });
        self.stages.set(Stage::Accepted);
        self.startup_failed = true;
        crate::log::note(b"ROLE_NATIVE_ACCEPTANCE bind_error code=", &[(b"", error as u64)]);
    }
    pub(crate) fn prepared_binding(
        &mut self,
    ) -> Option<(
        u64,
        crate::Result<crate::image::activation::registration::PreparedBinding<'_>>,
    )> {
        if self.stages.has(Stage::Accepted) { return None; }
        let acceptance = self.native_acceptance.as_mut()?.as_mut().ok()?;
        if !acceptance.is_prepared() || acceptance.binding.is_none() { return None; }
        let instance = acceptance.instance;
        let result = self.native_resources.as_ref()
            .and_then(|r| r.as_ref().ok()).ok_or(crate::Error::State)
            .and_then(|resources| resources.completed_step())
            .map(|step| crate::image::activation::registration::PreparedBinding {
                acceptance,
                step,
                reactivation: self.restoring.map(|r| r.ticket),
            });
        Some((instance, result))
    }
    pub(crate) unsafe fn binding_completed(
        &mut self,
        instance: u64,
        result: crate::Result<()>,
    ) -> crate::Result<()> {
        if let Err(error) = result {
            self.acceptance_failed(error);
            self.restore_failed = true;
            return Err(error);
        }
        let ready_begin = envelope::role_now_ns();
        let a = self
            .native_acceptance
            .as_ref()
            .and_then(|a| a.as_ref().ok())
            .unwrap();
        self.stages.set(Stage::Accepted);
        crate::log::note(b"ROLE_NATIVE_ACCEPTANCE bound instance=", &[
            (b"", a.instance as u64),
        ]);
        crate::log::note(b"ROLE_NATIVE_ROUNDS work_data_ready instance=", &[
            (b"", a.instance), (b" image=", a.image_key),
            (b" workspace_bytes=", a.execution.workspace_bytes), (b" compute_units=", a.compute_units as u64),
        ]);
        // The boot ends here: the owner loop serves what this pass bound.
        // A wake's measured time, from its start to ready, is what waking this
        // Instance again costs, and it opens the window its demand is counted
        // over (`policy::budget::value`).
        if let Some(timing) = self.timing.take() {
            let now = envelope::role_now_ns();
            timing.finish(instance, false, self.restoring.is_none(), now, now.saturating_sub(ready_begin));
            if let Ok(registered) = crate::engine::owner::registry::get(instance) {
                registered.observe_wake(now.saturating_sub(timing.began), now);
            }
        }
        self.serving = true;
        // Binding fenced every stage. Retain those same pinned owners,
        // whichever format supplied their parts, before advancing the source.
        let continued = (|| -> crate::Result<()> {
            let Some(Ok(image)) = self.native_image.take() else { unreachable!() };
            let Some(Ok(body)) = self.body.take() else { unreachable!() };
            let Some(Ok(code)) = self.native_code.take() else { unreachable!() };
            let Some(Ok(resources)) = self.native_resources.take() else { unreachable!() };
            let Some(Ok(acceptance)) = self.native_acceptance.take() else { unreachable!() };
            let upload = self.native_upload.take().map(|upload| upload.ok().unwrap());
            let first_step = resources.completed_step()?.max(resources.id) + 1;
            let held = super::Resident {
                state_tokens: resources.kv_layout.backed_tokens(),
                body: Some(body),
                upload,
                code: Some(code),
                resources: Some(resources),
                acceptance: Some(acceptance),
                unbound: false,
                ..super::Resident::deferred(image, self.current_source.unwrap(), instance, 0, 0)
            };
            if let Err((error, held)) = self.retained_activations.as_mut().unwrap().push(held) {
                self.refused_activation = Some(held);
                return Err(error);
            }
            self.next_activation_step = first_step;
            if self.runtime_operation.take().is_some() {
                return Ok(());
            }
            if self.restoring.take().is_some() {
                self.restore_tokens = 0;
                return Ok(());
            }
            self.start_next_image(first_step)?;
            if !self.native_catalogue_done {
                self.reset_image_stages();
            }
            Ok(())
        })();
        if let Err(code) = continued {
            self.restore_failed = true;
            self.native_catalogue_done = true;
            self.startup_failed = true;
            crate::log::note(b"ROLE_NATIVE_IMAGE source_error continuation_code=", &[
                (b"", code as u64),
            ]);
            return Err(code);
        }
        Ok(())
    }
}

#[cfg(test)]
mod cold_tests {
    extern crate std;
    use super::*;
    use crate::{
        engine::image_activation::lifecycle::Resident,
        engine::objects::Image,
        gpu::{
            channel::{Aliases, Channel, Pending},
            device::channels::Taken,
        },
    };
    use std::{boxed::Box, vec};
    struct Factory;
    impl crate::model::activation::Factory for Factory {
        fn native_layout(
            &self,
            _: &crate::image::NativeDirectory<'_>,
        ) -> crate::Result<core::alloc::Layout> {
            panic!("handoff must not construct another model")
        }
        unsafe fn bind_native<'a>(
            &self,
            _: crate::image::NativeBinding<'a>,
            _: &'a mut [u8],
        ) -> crate::Result<&'a dyn crate::model::Model<'a>> {
            panic!("handoff is not Ready")
        }
    }
    static FACTORY: Factory = Factory;
    struct Entries(std::vec::Vec<u64>);
    impl Drop for Entries {
        fn drop(&mut self) {
            for id in &self.0 {
                unsafe {
                    let _ = crate::engine::owner::registry::tests::discard_unbound_fixture(*id);
                }
            }
        }
    }
    unsafe fn wake(source: u64, tokens: u32, entries: &mut Entries) -> Resident {
        fixture(source, tokens, entries, Stage::Waking)
    }
    /// How far a fixture's Instance gets: registered only (`Activating`),
    /// or parked with its wake posted (`Restoring`).
    #[derive(Clone, Copy, PartialEq)]
    enum Stage {
        Registered,
        Waking,
        ReadyRam,
        ReadyVram,
    }
    /// A registered Instance of Image `source` and the retained owner a
    /// table holds for it: its charged Image frame and a fenced channel.
    unsafe fn fixture(source: u64, tokens: u32, entries: &mut Entries, stage: Stage) -> Resident {
        use crate::engine::owner::registry;
        let image = Image::candidate(source, crate::Envelope {
            host: 2590, device: 2590, weights_host: 20, weights_device: 20,
            request_host: 10, request_device: 10, max_prompt: 32768, max_output: 32768,
            max_sequence: 65536, vocab: 100, max_batch: 4, prefill_quantum: 16,
        });
        let id = registry::prepare(image, crate::Policy::Deadline, false).unwrap();
        entries.0.push(id);
        let instance = registry::get(id).unwrap();
        let mut request = crate::step::PlacementRequest { ticket: 0, resident: false };
        if stage != Stage::Registered {
            instance.complete_activation();
        }
        if stage == Stage::Waking {
            instance.quiesce().unwrap();
            instance.park().unwrap();
            instance.complete_model_park().unwrap();
            instance.activate().unwrap();
            request = instance.placement_request().unwrap();
            assert_eq!(instance.state(), crate::InstanceState::Restoring);
        }
        let image = crate::image::activation::Activation::frame(1000 + source, &FACTORY)
            .unwrap_or_else(|_| panic!("real charged Image frame"));
        image.done_fixture(id, false);
        assert!(image.graph().is_none(), "native cold wake was formerly excluded");
        let fifo = Box::leak(Box::new([0u64; 8]));
        let userd = Box::leak(Box::new([0u32; 0x90 / 4]));
        let doorbell = Box::leak(Box::new([0u32; 0x94 / 4]));
        let pending = Box::leak(Box::new([Pending::FREE; 7]));
        let channel = Channel::inherit_engine(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 8,
                userd: userd.as_mut_ptr(),
                userd_bytes: 0x90,
                doorbell: doorbell.as_mut_ptr(),
                doorbell_bytes: 0x94,
                token: source as u32,
            },
            core::slice::from_raw_parts_mut(pending.as_mut_ptr(), 7),
            crate::gpu::channel::Engine::Compute,
        )
        .unwrap();
        Resident {
            instance: id,
            channel: Some(Taken {
                id: source as u32,
                rm_handle: 77,
                compute: None,
                channel,
            }),
            request, next: (2000 + source).max(request.ticket), state_tokens: tokens,
            growth: None, upload: None, body: None, code: None, resources: None,
            ..Resident::deferred(image, source, id, 0, (2000 + source).max(request.ticket))
        }
    }

    #[test]
    fn a_runtime_copy_wait_keeps_its_control_operation_while_another_image_wakes() {
        use super::suspended::Room;
        use super::Stage as WaitStage;
        use crate::engine::owner::{
            loading::{Queue, State},
            registry,
        };
        use crate::memory::{Ask, Tier};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let mut queue = Queue::new();
            let header = crate::image::Envelope {
                key: 17,
                bytes: 1 << 20,
                layers: 8,
                hidden: 512,
                kv_heads: 2,
                vocab: 1000,
                family: 1,
                programs: 12,
                sequence: 32,
                output: 16,
                batch: 2,
                rows: 4,
            };
            queue.publish(2797, 17, b"runtime-image").unwrap();
            for site in [
                WaitStage::Body,
                WaitStage::UploadStarted,
                WaitStage::CodeStarted,
                WaitStage::ResourcesStarted,
                WaitStage::AcceptanceStarted,
            ] {
                let op = queue
                    .copy_configured(
                        Some(2797),
                        crate::engine::policy::schedule::Class::default(),
                        None,
                    )
                    .unwrap();
                queue.begin(op.operation).unwrap();
                let id = queue
                    .register(
                        op.operation,
                        &header,
                        b"runtime-image",
                        1 << 18,
                        crate::Policy::Deadline,
                    )
                    .unwrap();
                entries.0.push(id);
                let image =
                    crate::image::activation::Activation::frame(9000 + op.operation, &FACTORY)
                        .ok()
                        .unwrap();
                image.done_fixture(id, false);
                let small = wake(2900 + op.operation, 8192, &mut entries);
                let small_id = small.image.instance().unwrap();
                let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
                owner.native_catalogue_done = true;
                owner.native_image = Some(Ok(image));
                owner.current_source = Some(2797);
                owner.runtime_operation = Some(op.operation);
                owner.stages.set(super::Stage::Image);
                if site != WaitStage::Body {
                    owner.stages.set(super::Stage::Body);
                }
                owner.body_admitted = site != WaitStage::Body;
                owner.retained_activations =
                    Some(super::super::Retained::evicted_fixture(vec![small]));
                let filler =
                    crate::memory::MemoryRegion::allocate(crate::memory::Kind::Program, 32 << 20, 4096).unwrap();
                assert!(owner
                    .suspend(
                        Room::allocations(0, [(Tier::Ram, Ask::from((48 << 20, 4096)))]).unwrap(),
                        site
                    )
                    .unwrap());
                assert!(
                    matches!(
                        owner.creation_state(),
                        crate::image::activation::registration::CreationState::Vacant
                    ),
                    "a deferred copy must return the common pipeline"
                );
                assert_eq!(owner.retained_activations.as_ref().unwrap().slots.len(), 2);
                assert_eq!(owner.runtime_operation, None);
                assert_eq!(queue.get(op.operation).unwrap().state, State::Loading);
                assert_eq!(queue.get(op.operation).unwrap().instance, id);
                assert!(crate::engine::image_activation::service_creation(
                    &mut owner
                ));
                assert_eq!(
                    owner
                        .native_image
                        .as_ref()
                        .unwrap()
                        .as_ref()
                        .ok()
                        .unwrap()
                        .instance(),
                    Some(small_id)
                );
                let other = owner.native_image.take();
                let other_channel = owner.restore_channel.take();
                owner.restoring = None;
                owner.reset_image_stages();
                filler.retire().ok().unwrap();
                assert!(crate::engine::image_activation::service_creation(
                    &mut owner
                ));
                assert_eq!(owner.runtime_operation, Some(op.operation));
                assert_eq!(
                    owner
                        .native_image
                        .as_ref()
                        .unwrap()
                        .as_ref()
                        .ok()
                        .unwrap()
                        .instance(),
                    Some(id)
                );
                assert_eq!(
                    owner.restoring, None,
                    "the copy keeps its original first-binding path"
                );
                assert_eq!(owner.body_admitted, site != WaitStage::Body);
                assert_eq!(owner.stages.has(super::Stage::Body), site != WaitStage::Body);
                assert!(!owner.stages.has(super::Stage::Accepted));
                assert_eq!(queue.get(op.operation).unwrap().status, 0);
                assert_eq!(
                    registry::get(id).unwrap().state(),
                    crate::InstanceState::Activating
                );
                drop(owner);
                drop(other);
                drop(other_channel);
            }
            drop(entries);
        }
    }
    #[test]
    fn cold_body_ram_waits_keep_the_original_read_table_and_wake_ticket() {
        mod paths {
            extern crate std;
            include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/support/paths.rs"));
        }
        use crate::engine::owner::registry;
        use crate::memory::{Kind, Range, Tier};
        for stage in [Stage::Registered, Stage::Waking, Stage::ReadyRam, Stage::ReadyVram] {
            unsafe {
                let _host = crate::platform::objects::HostPool::new(64 << 20);
                let mut entries = Entries(vec![]);
                let (directory, disk_bytes, _) = paths::image_directory(&paths::native_image("8b"));
                let (source, neighbour) = crate::platform::objects::with_memory(|memory| {
                    memory.add_range(Tier::Disk, Range { address: 0, bytes: disk_bytes }).unwrap();
                    let disk = memory.allocate(Kind::Tensor, Tier::Disk, disk_bytes, 512).unwrap();
                    // Physical RAM substitute; no disk Move or tensor access.
                    memory.add_range(Tier::Ram, Range { address: 1 << 40, bytes: 32 << 30 }).unwrap();
                    let neighbour = memory.allocate(Kind::Tensor, Tier::Ram, 32 << 30, 2 << 20).unwrap();
                    (Box::into_raw(Box::new(memory.pin(disk).unwrap())), neighbour)
                });
                let mut big = fixture(3031, 32768, &mut entries, stage);
                let id = big.instance;
                let small = wake(3032, 8192, &mut entries);
                let small_id = small.instance;
                let request = registry::get(id).unwrap().placement_request();
                let body = image::activation::body::Body::new(image::activation::Parts {
                    disk: crate::disk::weights::SourceDisk::without_io_fixture(disk_bytes),
                    source: &*source,
                    directory,
                    segment: image::ModelSource::Native { image: image::BootSegment { kind: 0, device: 1, physical: 0, sector: 0, bytes: disk_bytes, crc: 0, source_device: 0 } },
                    model: None,
                    next_step: big.next,
                    instance: id,
                }, 10).unwrap_or_else(|(error, _)| panic!("original read table must fit: {error:?}"));
                let programs = body.programs().unwrap().as_ptr();
                let cursor = body.next_step_id().unwrap();
                big.body = Some(body);
                if matches!(stage, Stage::ReadyRam | Stage::ReadyVram) {
                    let held = crate::platform::objects::with_memory(|m| {
                        m.act_for(id);
                        m.add_range(Tier::Vram, Range { address: 1 << 30, bytes: 64 << 20 }).unwrap();
                        let held = [Tier::Ram, Tier::Vram].map(|t| m.allocate(Kind::Tensor, t, 8 << 20, 4096).unwrap());
                        m.act_for(0); held
                    });
                    crate::platform::objects::with_memory(|m| { m.replace_ram_shares(vec![(id, m.owned(id, Tier::Ram).1)]); });
                    let mut retained = super::super::Retained::evicted_fixture(vec![big, small]);
                    registry::get(id).unwrap().state = crate::InstanceState::Retained;
                    for (tier, evict) in [(Tier::Vram, false), (Tier::Ram, true)] {
                        assert!(retained.request_room(tier, small_id));
                        assert_eq!(retained.slots[0].down == Some(super::super::lifecycle::Down::Evicting), evict);
                        assert!(retained.slots[0].body.is_some());
                        retained.slots[0].down = None;
                    }
                    registry::get(id).unwrap().state = crate::InstanceState::Ready;
                    registry::get(id).unwrap().engine.prefix.saved_fixture(id, 100, 1 << 20).unwrap();
                    registry::get(small_id).unwrap().engine.prefix.saved_fixture(small_id, 102, 1 << 20).unwrap();
                    assert!(retained.request_room(Tier::Ram, small_id));
                    assert!(retained.request_room(Tier::Ram, small_id));
                    assert_eq!(registry::get(small_id).unwrap().engine.prefix.ram_bytes(), 0);
                    let free = crate::platform::objects::with_memory(|m| m.stats(Tier::Ram).free_bytes);
                    retained.slots[1].wake_ram = free + crate::platform::objects::with_memory(|m| m.owned(id, Tier::Ram).1) + 1;
                    assert!(!retained.request_room(Tier::Ram, small_id));
                    assert_eq!(registry::get(id).unwrap().state(), crate::InstanceState::Ready);
                    retained.slots[1].wake_ram = free + 1;
                    let tier = if stage == Stage::ReadyRam { Tier::Ram } else { Tier::Vram };
                    registry::get(id).unwrap().bind_model_activation(crate::engine::objects::tests::host::gpu(false, None).0).ok().unwrap();
                    let handle = registry::get(id).unwrap().admit(crate::engine::objects::Admission {
                        session: 1, sharing_scope: 1, request: 1, output: 1, first_deadline: 10, token_interval: 5, sampling: Default::default(),
                    }, &[1]).unwrap();
                    registry::entries().find(|(info, _, _)| info.id == id).unwrap().1.write_policy_vram_share(u64::MAX);
                    assert!(!retained.request_room(tier, small_id));
                    registry::get(small_id).unwrap().note_waiting_deadline(1);
                    registry::set_vram_share(id, u64::MAX).unwrap();
                    let hz = crate::platform::envelope::ticks_per_second();
                    crate::platform::envelope::set_ticks_per_second(1_000_000_000);
                    if tier == Tier::Vram {
                        assert!(!retained.request_room(tier, small_id));
                        registry::entries().find(|(info, _, _)| info.id == id).unwrap().1.vram_share_set = false;
                    } else {
                        retained.slots[1].wake_ram = free + crate::platform::objects::with_memory(|m| m.owned(id, Tier::Ram).1) + 1;
                        assert!(!retained.request_room(tier, small_id), "draining still needs a RAM cover");
                        retained.slots[1].wake_ram = free + 1;
                    }
                    let mut pending = None;
                    assert!(super::wait_room(Some(&mut retained), &mut pending, super::Stage::ResourcesStarted,
                        0, Ok([(tier, crate::memory::Ask::from((64 << 20, 4096)))].into_iter()), small_id));
                    crate::platform::envelope::set_ticks_per_second(hz);
                    assert!(pending.is_some());
                    assert_eq!(registry::get(id).unwrap().state(), crate::InstanceState::Quiescing);
                    assert!(matches!(retained.slots[0].down, Some(super::super::lifecycle::Down::Draining)));
                    if tier == Tier::Ram { assert_eq!(registry::explicit_vram_share(id).unwrap(), Some(u64::MAX)); }
                    let instance = registry::get(id).unwrap(); assert!(instance.holds_requests(), "reclaim preserves the accepted request");
                    instance.cancel(1, handle).unwrap(); let mut events = vec![None; instance.event_capacity()];
                    while instance.holds_requests() {
                        crate::engine::owner_loop::post(instance, 0).unwrap();
                        crate::engine::owner_loop::poll(instance, &mut events, 0).unwrap();
                    }
                    instance.engine.detach_model().unwrap();
                    assert!(retained.settling(small_id));
                    while !retained.slots[0].body.as_mut().unwrap().retire().unwrap() {}
                    drop(retained); drop(entries);
                    crate::platform::objects::with_memory(|m| {
                        for object in held { m.free(object).unwrap(); }
                        m.free(neighbour).unwrap(); m.unpin(*Box::from_raw(source));
                    });
                    continue;
                }
                let channel = big.channel.as_ref().unwrap().id;
                let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
                owner.native_catalogue_done = true;
                owner.retained_activations = Some(super::super::Retained::evicted_fixture(vec![small]));
                owner.resume_wake(big);
                if stage == Stage::Registered { owner.restoring = None; }
                owner.body_step();
                assert!(matches!(owner.pending_room, Some((super::Stage::Body, _))));
                assert!(owner.yield_room().unwrap());
                assert!(crate::engine::image_activation::service_creation(&mut owner));
                assert_eq!(owner.native_image.as_ref().unwrap().as_ref().ok().unwrap().instance(), Some(small_id));
                let other = owner.native_image.take();
                let other_channel = owner.restore_channel.take();
                owner.body = None;
                owner.restoring = None;
                owner.reset_image_stages();
                crate::platform::objects::with_memory(|memory| memory.free(neighbour)).unwrap();
                assert!(crate::engine::image_activation::service_creation(&mut owner));
                assert!(!owner.body_admitted);
                let body = owner.body.as_mut().unwrap().as_mut().ok().unwrap();
                assert_eq!(body.programs().unwrap().as_ptr(), programs);
                assert_eq!(body.next_step_id().unwrap(), cursor);
                let previous = crate::platform::objects::with_memory(|m| m.act_for(id));
                assert!(body.reserve_ram().unwrap());
                crate::platform::objects::with_memory(|m| m.act_for(previous));
                reclaim_suspended_body(&mut owner, other.unwrap().ok().unwrap(), other_channel, id, request, channel);
                drop(owner); drop(entries);
                crate::platform::objects::with_memory(|memory| memory.unpin(*Box::from_raw(source)));
            }
        }
    }

    #[inline(never)]
    unsafe fn reclaim_suspended_body(owner: &mut Owner, image: image::activation::Activation, taken: Option<Taken<'static>>,
        id: u64, request: Option<crate::step::PlacementRequest>, channel: u32) {
        use crate::{engine::owner::registry, memory::Tier};
        assert!(owner.suspend(super::suspended::Room::allocations(0,
            [(Tier::Vram, crate::memory::Ask::from((u64::MAX, 4096)))]).unwrap(), super::Stage::Body).unwrap());
        let retained = owner.retained_activations.as_mut().unwrap();
        let (free, owned) = crate::platform::objects::with_memory(|m| (m.stats(Tier::Ram).free_bytes, m.owned(id, Tier::Ram).1));
        let asker_id = image.instance().unwrap();
        let asker = Resident { channel: taken, ..Resident::deferred(image, 3032, asker_id, free + owned + 1, 1) };
        retained.slots.push(asker);
        assert!(!retained.request_room(Tier::Vram, asker_id));
        assert_eq!((retained.request_room(Tier::Ram, asker_id), retained.slots[0].down.is_none()), (false, true), "an incomplete cover keeps suspended RAM intact");
        retained.slots[1].wake_ram = free + 1;
        assert!(retained.request_room(Tier::Ram, asker_id), "a stalled waiter supplies a complete RAM cover");
        assert!(retained.settling(asker_id) && !retained.slots[0].wakeable());
        assert_eq!((registry::get(id).unwrap().placement_request(), retained.slots[0].channel.as_ref().unwrap().id), (request, channel));
        while !retained.slots[0].body.as_mut().unwrap().retire().unwrap() {}
    }

    #[test]
    fn suspended_activations_resume_their_original_ticket_and_reader_after_room_returns() {
        unsafe {
            suspended_geometry(Stage::Registered, 3001);
            suspended_geometry(Stage::Waking, 3011);
        }
    }

    #[test]
    fn a_delayed_cold_wake_advances_the_original_reader_to_its_new_ticket() {
        unsafe { delayed_wake_cursor(3021, 32768, 10000) }
    }

    unsafe fn suspended_geometry(stage: Stage, source: u64) {
        use super::suspended::Room;
        use super::Stage as WaitStage;
        use crate::engine::owner::registry;
        use crate::memory::{Ask, Kind, Range, Tier};
        let _pool = crate::platform::objects::HostPool::new(64 << 20);
        let mut entries = Entries(vec![]);
        // Count-six's actual free/large/weight geometry. These are charged
        // ObjectMemory byte ranges, not simulated readiness or GPU fences.
        const FREE: u64 = 0x3491e2000;
        const LARGE: u64 = 0x137200000;
        const WEIGHTS: u64 = 0x3d0800000;
        let neighbour = crate::platform::objects::with_memory(|m| {
            for (address, bytes) in [
                (2 << 20, LARGE),
                (0x2000000000, LARGE),
                (0x3000000000, FREE - 2 * LARGE),
                (0x4000000000, 4 << 30),
            ] {
                m.add_range(Tier::Vram, Range { address, bytes }).unwrap();
            }
            let id = m
                .allocate(Kind::Tensor, Tier::Vram, 4 << 30, 2 << 20)
                .unwrap();
            assert_eq!(m.stats(Tier::Vram).free_bytes, FREE);
            assert_eq!(m.stats(Tier::Vram).largest_free, LARGE);
            id
        });
        let mut big = fixture(source, 32768, &mut entries, stage);
        let original_cursor = (*big.image.state).next;
        let small = wake(source + 1, 8192, &mut entries);
        let big_id = big.image.instance().unwrap();
        let small_id = small.image.instance().unwrap();
        registry::set_vram_share(small_id, 4 << 30).unwrap();
        let request = big.request;
        let channel = big.channel.as_ref().unwrap().id;
        let next = big.next;
        let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
        owner.native_catalogue_done = true;
        owner.retained_activations = Some(
            crate::engine::image_activation::Retained::evicted_fixture(vec![small]),
        );
        owner.resume_wake(big);
        if stage == Stage::Registered {
            owner.restoring = None;
        }
        let original = registry::get(big_id).unwrap().placement_request();
        // A zero-I/O frame stands at the same ownership handoff as a quiet
        // completed Body. Actual Body I/O/Step tests remain separate: this
        // test publishes no model, mapping, DMA completion or Ready state.
        owner.stages.set(super::Stage::Image);
        owner.stages.set(super::Stage::Body);
        owner.body_admitted = true;
        let asks = [(Tier::Vram, Ask::kv(WEIGHTS, 2 << 20))];
        assert!(owner
            .suspend(
                Room::allocations(2, asks).unwrap(),
                WaitStage::UploadStarted
            )
            .unwrap());
        assert!(matches!(
            owner.creation_state(),
            crate::image::activation::registration::CreationState::Vacant
        ));
        assert_eq!(registry::get(big_id).unwrap().placement_request(), original);
        assert_eq!((registry::vram_share(big_id).unwrap(), registry::vram_share(small_id).unwrap()), (0, 4 << 30), "incomplete Resources have no automatic cap; explicit shares stay set");
        for id in [big_id, small_id] {
            assert!(crate::platform::objects::with_memory(|m| m.ram_share(id)).is_some());
        }
        if stage == Stage::Waking {
            assert_eq!(
                registry::get(big_id).unwrap().state(),
                crate::InstanceState::Retained
            );
            assert_eq!(
                registry::get(big_id).unwrap().activate(),
                Err(crate::Error::State),
                "a request cannot replace a suspended ticket"
            );
        }
        assert!(
            !owner
                .retained_activations
                .as_mut()
                .unwrap()
                .reclaim_suspended(),
            "there is no idle neighbour or reclaim operation yet"
        );
        assert!(
            !owner.retained_activations.as_ref().unwrap().parked().any(|r| r.instance == big_id),
            "unchanged shortage cannot monopolize wake_next"
        );
        assert!(crate::engine::image_activation::service_creation(
            &mut owner
        ));
        assert_eq!((registry::vram_share(big_id).unwrap(), registry::vram_share(small_id).unwrap()), (0, 4 << 30), "incomplete Resources have no automatic cap; explicit shares stay set");
        assert_eq!(owner.native_image.as_ref().unwrap().as_ref().ok().unwrap().instance(), Some(small_id));
        // Retain the small frame outside the pipeline, with a later room ask,
        // then release exactly the neighbour's charged object as retirement
        // does after a real park fence. No fixture invents that GPU fence.
        assert!(owner
            .suspend(
                Room::allocations(0, [(Tier::Vram, Ask::kv(64 << 30, 2 << 20))]).unwrap(),
                WaitStage::ResourcesStarted
            )
            .unwrap());
        crate::platform::objects::with_memory(|m| m.free(neighbour).unwrap());
        assert!(owner.retained_activations.as_ref().unwrap().parked().any(|r| r.instance == big_id));
        assert!(crate::engine::image_activation::service_creation(
            &mut owner
        ));
        assert_eq!(
            owner
                .native_image
                .as_ref()
                .unwrap()
                .as_ref()
                .ok()
                .unwrap()
                .instance(),
            Some(big_id)
        );
        assert_eq!(owner.restore_channel.as_ref().unwrap().id, channel);
        assert_eq!(owner.restore_tokens, 32768);
        assert!(owner.next_activation_step >= next);
        assert_eq!(
            (*owner
                .native_image
                .as_ref()
                .unwrap()
                .as_ref()
                .ok()
                .unwrap()
                .state)
                .next,
            original_cursor,
            "the suspended reader was not rebased to the other Image's cursor"
        );
        assert!(owner.stages.has(super::Stage::Image) && owner.stages.has(super::Stage::Body) && owner.body_admitted);
        assert_eq!(owner.restoring, (stage == Stage::Waking).then_some(request));
        assert_eq!(registry::get(big_id).unwrap().placement_request(), original);
        assert_eq!(
            registry::get(big_id).unwrap().state(),
            if stage == Stage::Waking {
                crate::InstanceState::Restoring
            } else {
                crate::InstanceState::Activating
            }
        );
        drop(owner);
        drop(entries);
    }

    /// A cold wake keeps one ticket through RAM retries, then rebases its reader.
    unsafe fn delayed_wake_cursor(source: u64, tokens: u32, serial: u64) {
        use crate::engine::owner::registry;
        let _pool = crate::platform::objects::HostPool::new(32 << 20);
        let mut entries = Entries(vec![]);
        let mut waking = wake(source, tokens, &mut entries);
        let id = waking.image.instance().unwrap();
        let instance = registry::get(id).unwrap();
        instance.refuse_wake();
        instance.engine.serial = serial;
        instance.activate().unwrap();
        waking.request = instance.placement_request().unwrap();
        assert!(waking.request.ticket > waking.next);
        let request = waking.request;
        waking.wake_ram = u64::MAX;
        let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
        owner.native_catalogue_done = true;
        owner.retained_activations = Some(
            crate::engine::image_activation::Retained::evicted_fixture(vec![waking]),
        );
        for _ in 0..1024 {
            assert!(crate::engine::image_activation::service_creation(&mut owner));
            let instance = registry::get(id).unwrap();
            if instance.state() == crate::InstanceState::Retained { instance.activate().unwrap(); }
            assert_eq!(instance.placement_request(), Some(request));
            assert!(owner.native_image.is_none());
        }
        owner.retained_activations.as_mut().unwrap().slots[0].wake_ram = 0;
        assert!(crate::engine::image_activation::service_creation(&mut owner));
        assert_eq!(owner.restoring, Some(request));
        assert_eq!(owner.restore_tokens, tokens);
        assert_eq!(owner.restore_channel.as_ref().unwrap().id, source as u32);
        let image = owner.native_image.as_mut().unwrap().as_mut().ok().unwrap();
        // This is the cursor take_parts hands to Body. Looking at
        // Owner.next_activation_step alone missed the failed cold rebind.
        assert!((*image.state).next >= request.ticket);
        assert_eq!(registry::get(id).unwrap().state(), crate::InstanceState::Restoring);
        drop(owner);
        drop(entries);
    }
    #[test]
    fn refused_cold_wakes_keep_their_owners_and_release_the_pipeline_for_a_peer() {
        for graph in [false, true] {
            unsafe {
                let _pool = crate::platform::objects::HostPool::new(32 << 20);
                let mut entries = Entries(vec![]);
                let wake = wake(3041, 32768, &mut entries);
                let (instance, frame) = (wake.instance, wake.image.state);
                wake.image.done_fixture(instance, graph);
                assert_eq!(wake.image.graph().is_some(), graph);
                let channel = wake.channel.as_ref().unwrap().id;
                let peer = fixture(3042, 8192, &mut entries, Stage::Waking);
                let peer_id = peer.instance;
                let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
                owner.native_catalogue_done = true;
                owner.serving = true;
                owner.retained_activations = Some(super::super::Retained::evicted_fixture(vec![peer]));
                owner.resume_wake(wake);
                owner.native_upload = Some(Err((crate::Error::Capacity, None, owner.restore_channel.take())));
                owner.startup_failed = true;
                assert!(crate::engine::image_activation::consume(&mut owner));
                assert!(crate::engine::image_activation::service_creation(&mut owner));
                assert!(!owner.startup_failed && owner.native_image.is_none() && owner.native_upload.is_none());
                let retained = &owner.retained_activations.as_ref().unwrap().slots[1];
                assert_eq!((retained.image.state, retained.channel.as_ref().unwrap().id, retained.state_tokens), (frame, channel, 32768));
                assert_eq!(crate::engine::owner::registry::get(instance).unwrap().placement_request(), None);
                assert!(crate::engine::image_activation::service_creation(&mut owner));
                assert_eq!(owner.native_image.as_ref().unwrap().as_ref().ok().unwrap().instance(), Some(peer_id));
            }
        }
    }

    #[test]
    fn native_cold_wakes_share_one_pipeline_without_losing_instance_channel_or_grown_capacity() {
        unsafe {
            let _serial = crate::platform::objects::SERIAL
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Valid host backing, retained for this process just like registry tests;
            // no numerical fake RAM can escape into another test's allocations.
            let ram = Box::leak(vec![0u64; (32 << 20) / 8].into_boxed_slice());
            crate::platform::objects::with_memory(|memory| memory.add_range(crate::memory::Tier::Ram, crate::memory::Range {
                address: ram.as_mut_ptr() as u64,
                bytes: 32 << 20,
            }))
            .unwrap();
            let before = crate::engine::owner::registry::entries().next().map(|(info, _, _)| info.id);
            let mut entries = Entries(vec![]);
            let mut first = wake(901, 32768, &mut entries);
            first.wake_ram = u64::MAX;
            let second = wake(902, 16384, &mut entries);
            let ids = [
                first.image.instance().unwrap(),
                second.image.instance().unwrap(),
            ];
            let tickets = [first.request, second.request];
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(
                crate::engine::image_activation::Retained::evicted_fixture(vec![first, second]),
            );
            assert_eq!(owner.wake(u64::MAX, tickets[0]), Err(crate::Error::Invalid));
            assert_eq!(
                owner.retained_activations.as_ref().unwrap().slots.len(),
                2,
                "refused Engine inputs leave both original Frames and channels retained"
            );
            assert!(owner.native_image.is_none());
            assert!(crate::engine::image_activation::service_creation(&mut owner));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(ids[1])
            );
            assert_eq!(owner.restoring, Some(tickets[1]));
            assert_eq!(owner.restore_tokens, 16384);
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, 902);
            assert_eq!(owner.retained_activations.as_ref().unwrap().slots.len(), 1);
            assert_eq!(
                owner.wake(ids[0], tickets[0]),
                Err(crate::Error::State),
                "an occupied pipeline refuses without taking the second cold owner"
            );
            assert_eq!(owner.progress(), 0);
            assert!(
                !crate::engine::image_activation::service_creation(&mut owner),
                "busy cold pipeline cannot consume a second Image"
            );
            assert_eq!(owner.retained_activations.as_ref().unwrap().slots.len(), 1);
            for id in ids {
                assert_eq!(
                    crate::engine::owner::registry::get(id).unwrap().state(),
                    crate::InstanceState::Restoring
                );
            }
            // Remove only the handoff, without pretending the GPU stages completed.
            // Keep every original owner for the fixture's failure/recovery lifetime.
            let held = (
                owner.native_image.take(),
                owner.restore_channel.take(),
                owner.restoring.take(),
            );
            owner.retained_activations.as_mut().unwrap().slots[0].wake_ram = 0;
            assert!(crate::engine::image_activation::service_creation(&mut owner));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(ids[0])
            );
            assert_eq!(owner.restoring, Some(tickets[0]));
            assert_eq!(owner.restore_tokens, 32768);
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, 901);
            assert!(owner.next_activation_step >= 2902);
            assert_eq!(owner.progress(), 0);
            assert_eq!(
                held.0.as_ref().unwrap().as_ref().ok().unwrap().instance(),
                Some(ids[1])
            );
            // Image must report a stage failure even when its operation identifier
            // belongs to an external Engine queue. It must not consult that queue
            // or release the original Image/channel while reporting the refusal.
            owner.runtime_operation = Some(u64::MAX);
            owner.native_acceptance = Some(Err((crate::Error::Capacity, None)));
            let failure = owner
                .creation_failure()
                .expect("stage refusal is an Image result");
            assert_eq!(failure.operation, Some(u64::MAX));
            assert_eq!(failure.instance, Some(ids[0]));
            assert_eq!(failure.error, crate::Error::Capacity);
            owner.restore_failed = false;
            assert_eq!(owner.binding_completed(ids[0], Err(crate::Error::Capacity)), Err(crate::Error::Capacity));
            assert!(owner.creation_failure().is_none(), "the consumed binding error is not reported twice");
            assert!(
                owner.restore_failed,
                "a refusal cannot publish Ready"
            );
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(ids[0])
            );
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, 901);
            assert_eq!(owner.restore_tokens, 32768);
            for id in ids {
                assert_eq!(
                    crate::engine::owner::registry::get(id).unwrap().state(),
                    crate::InstanceState::Restoring
                );
            }
            drop(owner);
            drop(held);
            drop(entries);
            assert_eq!(
                crate::engine::owner::registry::entries().next().map(|(info, _, _)| info.id),
                before
            );
        }
    }

}
