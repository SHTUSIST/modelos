// SPDX-License-Identifier: MIT
//! Image-owned completed stages, park and final retirement. A wake hands
//! what the park retained to the one activation pipeline (`owner`), which
//! runs the same stages as first activation.
//! The same serialized owner pass progresses their original Steps; Engine
//! receives the fenced Binding while these exact Image/resource pins stay here.
use crate::image::activation::{
    acceptance::Acceptance,
    body::Body,
    code::Code,
    residency::Residency,
    resources::{Growth, ReservedState, Resources, ResourcePlan},
    upload::Upload,
    Activation,
};
use crate::{
    image::BootCatalogue,
    Error, Result,
};
use alloc::vec::Vec;

#[cfg(test)]
mod tests;

/// Same budget table and measured value; account for the native activation's
/// fixed objects as well as its aligned Image weights. Program/local allocations are
/// mandatory even when the KV is in RAM, so another Instance cannot receive
/// their bytes as divisible room.
fn native_vram_claim(
    weights: u64,
    resident: u64,
    kv_vram: u64,
    state: Option<(&crate::model::StateLayout, u32)>,
    measured: crate::engine::policy::budget::Measured,
    fixed: Option<u64>,
) -> crate::engine::policy::budget::Claim {
    use crate::engine::policy::budget;
    let one_request = state.map_or(0, |(layout, tokens)|
        (layout.kv_bytes / u64::from((layout.kv_tokens + 1).max(1)))
            .saturating_mul(u64::from(tokens)).min(layout.kv_bytes));
    budget::Claim {
        floor: weights.next_multiple_of(2 << 20).max(resident).saturating_add(one_request),
        value: budget::value(
            measured.holding(kv_vram.saturating_add(resident.saturating_sub(weights))),
        ),
        fixed,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Down {
    Staging,
    Draining,
    Pressure(crate::memory::Tier),
    Evicting,
    Retiring,
}
#[must_use = "Retain every original stage owner through its final users or reset"]
pub struct Resident {
    pub(crate) suspended: Option<super::owner::suspended::Suspension>,
    pub(crate) request: crate::step::PlacementRequest,
    pub(crate) image: Activation,
    pub(crate) source: u64,
    pub(crate) body: Option<Body>,
    pub(crate) upload: Option<Upload<'static>>,
    pub(crate) code: Option<Code<'static>>,
    pub(crate) resources: Option<Resources<'static>>,
    pub(super) acceptance: Option<Acceptance>,
    pub(crate) channel: Option<crate::gpu::device::channels::Taken<'static>>,
    pub(super) down: Option<Down>,
    /// RAM the stages held when pressure evicted them: what this Image's
    /// wake needs back, held for it only once its wake starts
    /// (`ObjectMemory::hold`). Zero while resident.
    pub(crate) wake_ram: u64,
    /// A live pool giving chunks back (`shrink_pool`): the chunks it keeps,
    /// and whether the tier has stopped naming the rest.
    pub(super) shrinking: Option<(usize, bool)>,
    /// Channel metadata the retired stages held, for the rebuild after an
    /// `unload`, whose detached channel is bare (`Gpu::released`).
    pub(super) released_meta: Option<(u32, u32, Option<crate::gpu::bootstrap::topology::Compute>)>,
    /// A deferred first activation takes a fresh channel on wake.
    pub(super) unbound: bool,
    pub(crate) growth: Option<ReservedState>,
    pub(super) growing: bool,
    pub(crate) state_tokens: u32,
    pub(super) growth_attempt: Option<(u64, u64, u64, u64, u64)>,
    /// Tokens and bytes a growth asks the reclaim path for until memory
    /// or demand changes and its reservation retries.
    pub(super) growth_wait: Option<(u32, u64)>,
    pub(super) operation: Option<crate::step::PlacementRequest>,
    pub(super) park_timing: Option<crate::image::activation::timing::Timing>,
    pub(crate) next: u64,
    pub(crate) instance: u64,
}
impl Resident {
    fn staging_bytes(&self) -> u64 {
        match (&self.upload, &self.body) {
            (Some(upload), Some(body)) => upload.staging_bytes(body),
            _ => 0,
        }
    }
    /// Parked or fully evicted with nothing in flight: the one activation
    /// pipeline wakes it over whatever its park retained (`take_wake`).
    pub(crate) fn wakeable(&self) -> bool {
        if let Some(pause) = &self.suspended {
            return self.down.is_none()
                && pause.room.admission(None).map_or(true, |a| a == ResourcePlan::Ready);
        }
        self.down.is_none() && self.shrinking.is_none()
            && self.operation.is_none()
            // A growth that keeps the weights mapped wakes over them
            // (`growth_keeps_weights`, `Upload::rejoin`).
            && (self.upload.is_none() || self.growth_keeps_weights())
            && self.stages_parked()
            && (self.channel.is_some() || self.released_meta.is_some() || self.unbound)
    }
    /// Whether every activation stage this Instance holds stands parked: no
    /// Acceptance, and Code and Resources each past their park. The one
    /// test both the wake and a RAM eviction ask.
    fn stages_parked(&self) -> bool {
        self.acceptance.is_none()
            && self.code.as_ref().is_none_or(|code| code.parked())
            && self.resources.as_ref().is_none_or(|resources| resources.parked_state())
    }
    /// A quiet room wait, even one holding admitted Resources, can restart
    /// from its Image: `retire_stages` unwinds Inputs, Resources, Local and Code.
    /// A completed Code can return the Body's joined channel before unmapping.
    fn suspended_ram_donor(&self) -> bool {
        self.suspended.as_ref().is_some_and(|pause|
            matches!(pause.room.admission(None), Ok(ResourcePlan::NeedsRoom(_) | ResourcePlan::Retain(_))))
            && self.resources.as_ref().is_none_or(Resources::admission_quiet) && self.acceptance.is_none() && self.growth.is_none()
            && (self.upload.is_none() || self.code.as_ref().is_some_and(|code| code.completed_step().is_ok()))
    }
    /// Start an owner over its original Image, with no stage or channel.
    /// A pressure eviction supplies the RAM held for its wake; a quiet
    /// admission suspension fills in the stages it already owns.
    pub(crate) fn deferred(image: Activation, source: u64, instance: u64, need: u64, next: u64) -> Self {
        Self {
            image,
            source,
            body: None,
            upload: None,
            code: None,
            resources: None,
            acceptance: None,
            channel: None,
            suspended: None,
            request: crate::step::PlacementRequest { ticket: 0, resident: true },
            down: None,
            wake_ram: need,
            shrinking: None,
            released_meta: None,
            unbound: true,
            growth: None,
            growing: false,
            state_tokens: 0,
            growth_attempt: None,
            growth_wait: None,
            operation: None,
            park_timing: None,
            next,
            instance,
        }
    }
    /// Whether a growth keeps the weights mapped for its wake
    /// (`Upload::rejoin`): when it extends the held KV in place (`ReservedState::in_place`), whose grown
    /// state was reserved beside them. A park that drops them lets another
    /// Instance take that VRAM first: RQ1-large count-2 on 0a24aac82 extended
    /// the 27B's 8.2 GB state by 0.68 GB in VRAM, parked it, and its wake then
    /// waited for room for 21 GB of weights with 2.5 GB of VRAM free beside
    /// Flash (ROLE_NATIVE_UPLOAD_WAIT, activation_room_deferred,
    /// bench-rq1-large-count-2-modelos-sample20-1795878738867071223).
    fn growth_keeps_weights(&self) -> bool {
        self.growing && self.growth.as_ref().is_some_and(ReservedState::in_place)
    }
    /// The original owner progresses this Image's placement once per pass.
    /// Returns service progress and actual memory-budget changes separately.
    /// # Safety
    /// Serialized with the registry/model owner and the same GPU Space. All
    /// returned/refused backing stays in this charged table through recovery.
    unsafe fn poll(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        block: &mut Option<alloc::boxed::Box<crate::gpu::device::kv_move::BlockMove>>,
    ) -> Result<(bool, bool)> {
        let instance = crate::engine::owner::registry::get(self.instance)?;
        if let Some(moving) = block.as_mut().filter(|b| b.instance == self.instance) {
            let resources = self.resources.as_ref().ok_or(Error::State)?;
            if !moving.poll(space, instance.engine.native.as_mut().ok_or(Error::State)?.device_mut(),
                (resources.command.as_ref().unwrap(), resources.mapping(3)?), self.down == Some(Down::Draining))? {
                return Ok((false, false));
            }
            *block = None;
            instance.kv_placement = false;
            return Ok((true, true));
        }
        // Same Image Space, same resource mappings, and the original model
        // Device service one prefix transfer between other owner Steps.
        let host = instance.accounting().host;
        let progress = if instance.engine.prefix.is_idle()
            && self.resources.as_ref().and_then(|r| r.tail.as_deref()).is_some_and(|tail| tail.reclaiming) {
            false
        } else { instance.service_prefix(
            space,
            matches!(self.down, Some(Down::Pressure(_) | Down::Evicting)) || instance.state() == crate::InstanceState::Retired,
            &mut |space, regions| match self.resources.as_mut() {
                Some(resources) => resources.back_restore(space, regions),
                None => Ok(true),
            },
        )? };
        let mut budget = host != instance.accounting().host;
        if self.suspended.is_some() {
            if instance.engine.prefix.enabled() { return Ok((progress, budget)); }
            return self.evict_ram(space).map(|progress| (progress, budget || self.down.is_none()));
        }
        if self.shrinking.is_none() && self.operation.is_none() && !self.growing {
            if let Some(resources) = self.resources.as_mut() {
                if resources.reclaim_unused(space, instance)? { instance.engine.planned_slot = None; budget = true; }
            }
        }
        if instance.kv_placement { return Ok((progress, budget)); }
        if self.down == Some(Down::Staging) {
            if !self.upload.as_mut().unwrap().shed_staging(self.body.as_mut().unwrap(), space)? {
                return Ok((true, budget));
            }
            self.down = None;
            return Ok((true, true));
        }
        if self.down == Some(Down::Draining) {
            if instance.state() == crate::InstanceState::Drained
                && !instance.holds_requests()
            {
                instance.park()?;
                self.down = Some(Down::Pressure(crate::memory::Tier::Vram));
            } else if instance.state() == crate::InstanceState::Retired {
                self.down = None;
            }
        }
        if matches!(self.down, None | Some(Down::Draining)) {
            let boundary = !instance.step_in_flight()
                && matches!(instance.state(), crate::InstanceState::Ready | crate::InstanceState::Retained);
            if boundary && instance.state() == crate::InstanceState::Ready
                && self.shrinking.is_none() && self.operation.is_none() && !self.growing {
                if let Some(resources) = self.resources.as_mut() { budget |= resources.grow_experts(instance.engine.serial)?; }
            }
            self.map_pool(space, boundary);
            if self.operation.is_none() && !self.growing {
                budget |= self.shrink_pool(space, boundary, instance.engine.serial)?;
            }
        }
        if self.down == Some(Down::Evicting) {
            if instance.engine.prefix.enabled() {
                return Ok((true, budget));
            }
            return self.evict_ram(space).map(|progress| (progress, budget));
        }
        // A parked neighbour may still hold code and device state. A VRAM
        // ask retires those stages without discarding its RAM wake source,
        // even if a queued wake has already marked it Restoring.
        if self.down == Some(Down::Pressure(crate::memory::Tier::Vram))
            && matches!(instance.state(), crate::InstanceState::Retained | crate::InstanceState::Restoring)
        {
            if instance.engine.prefix.enabled() { return Ok((true, budget)); }
            let retired = self.retire_stages(space, false)?;
            if retired { self.down = None; }
            return Ok((true, budget || retired));
        }
        // Demand is data from retained wires. Reserve the physical budget
        // before stopping admission; accepted Requests continue to drain.
        if !self.growing
            && self.operation.is_none()
            && instance.state() == crate::InstanceState::Ready
        {
            let pending = instance.pending_state_tokens();
            if pending == 0 {
                self.growth_attempt = None;
                self.growth_wait = None;
            } else {
                let (stats, ram) = crate::platform::objects::with_memory(|m| {
                    (
                        m.stats(crate::memory::Tier::Vram),
                        m.stats(crate::memory::Tier::Ram),
                    )
                });
                let stamp = (
                    pending,
                    stats.free_bytes,
                    stats.largest_free,
                    ram.free_bytes,
                    ram.largest_free,
                );
                if self.growth_attempt != Some(stamp) {
                    self.growth_attempt = Some(stamp);
                    self.growth_wait = None;
                    if let Some(resources) = self.resources.as_ref() {
                        match resources.reserve_growth(
                            instance.reserved_state_tokens(resources.kv_layout.state.page_tokens)?,
                            pending,
                            instance.largest_pending_state_tokens(),
                        )? {
                            Growth::Reserved(growth) => {
                                self.state_tokens = growth.tokens();
                                // A growth that extends the held KV takes its
                                // extents when the park retires this pool
                                // (`Resources::keep_kv`, `settle_kept_kv`).
                                let extends = growth.extends();
                                self.growth = Some(growth);
                                self.growing = true;
                                if extends {
                                    self.resources.as_mut().ok_or(Error::State)?.keep_kv();
                                }
                                instance.quiesce()?;
                                self.log(b"ROLE_IMAGE state_growth_reserved instance=");
                            }
                            // `Retained::poll` asks for what it lacks.
                            Growth::Lacking { tokens, bytes } => {
                                self.growth_wait = Some((tokens, bytes));
                            }
                            Growth::Unneeded => {}
                        }
                    }
                }
            }
        } else {
            self.growth_wait = None;
        }
        if self.growing {
            if instance.state() == crate::InstanceState::Drained {
                instance.park()?;
            }
            if instance.state() == crate::InstanceState::Retained {
                instance.activate()?;
            }
        }
        // An `unload` retires the Instance and drops the engine's binding,
        // but this owner's four stages outlive an Instance's state: a
        // completed Acceptance has already handed its binding to the model
        // whose engine `unload` released. Re-activation then finds that
        // stage, passes its `poll` (it is `done`), and the binding handoff fails on
        // the missing binding - `code=3` at `phase=acceptance` in job
        // `bench-activation-modelos-qwen-1795062281490111971`, after the
        // earlier "Model never registered" was fixed. Tear down the same
        // stages a park tears down, so `activate` rebuilds them.
        // A successful binding handoff also takes Acceptance's binding, while
        // the Engine still owns it. Only an actually released Engine binding
        // makes those stages recyclable; otherwise retirement unmaps live
        // command storage beneath the first submitted model Step.
        // A retirement spans passes: each stage's own allocation cursor
        // retires one map Step per pass. Recomputing the admission on every
        // pass lost it halfway: `Acceptance::retire` clears that stage's
        // `done` on entry, which makes `recycled` false at once, and the
        // scene's `load` moves the Instance out of `Retired` before the
        // remaining stages are done. The rebuild then reused a `Resources`
        // whose channel the old `Acceptance` had already taken (`take_channel`
        // -> `State`), which is `code=3 phase=resources` /
        // `code=3 phase=acceptance` in the activation runs. Latch the actual
        // admission, so an admitted retirement runs to completion.
        if self.down == Some(Down::Retiring)
            || (self.operation.is_none()
                && (self
                    .acceptance
                    .as_ref()
                    .is_some_and(|a| instance.engine.native.is_none() && a.is_prepared() && a.binding.is_none())
                    || instance.state() == crate::InstanceState::Retired))
        {
            // Retirement allocates its own MMU/VA serials above `next`, and
            // `Allocation::retire` refuses a zero one. Nothing has set
            // `next` on this path: an `unload` posts no placement of its
            // own, and this pass runs before the scene's `load`. Build on
            // the engine's own last serial, which every earlier activation
            // used, so no retirement step reuses a submitted id.
            if self.down != Some(Down::Retiring) {
                // Parked Code already ended these views. A live Code must
                // release them before Resources unmaps their actual backing.
                if let Some(model) = self.code.as_ref().and_then(|code| code.model().ok()) {
                    model.retire();
                }
                self.down = Some(Down::Retiring);
            }
            // The four stages know this Instance's queue id, RM handle and
            // compute geometry; the engine's own detached channel does not.
            // Capture them here, while the stages are still whole, for the
            // rebuild that follows an unload.
            if self.released_meta.is_none() && instance.engine.released.is_some() {
                if let Some(code) = self.code.as_ref() {
                    let (id, rm_handle, compute) = (code.queue, code.rm_handle, code.compute);
                    self.released_meta = Some((id, rm_handle, compute));
                }
            }
            self.next = self.next.max(instance.engine.serial).max(1);
            if !self.retire_stages(space, false)? {
                return Ok((true, budget));
            }
            self.down = None;
            // An unloaded Image holds no RAM back for a wake.
            self.wake_ram = 0;
        }
        let Some(request) = instance.placement_request() else {
            return Ok((progress || budget, budget));
        };
        // A resident request goes to the one activation pipeline, which wakes
        // this Image over what its park retained (`Retained::take_wake`).
        if request.resident && self.operation.is_none() {
            return Ok((progress || budget, budget));
        }
        if self.operation.is_none() {
            // A reclaimed duplicate is absent from Body. A later park returns
            // that reader for a cold wake rather than reusing missing staging.
            if self.body.as_ref().is_some_and(Body::staging_missing) && !self.growth_keeps_weights() {
                self.down = Some(Down::Pressure(crate::memory::Tier::Ram));
            }
            let code = self.code.as_ref().ok_or(Error::State)?;
            let (id, rm_handle, compute) = (code.queue, code.rm_handle, code.compute);
            let Some(channel) = instance.engine.detach_model()? else { return Ok((progress || budget, budget)); };
            self.park_timing = Some(crate::image::activation::timing::Timing::begin(crate::platform::envelope::now_ns()));
            self.operation = Some(request);
            self.next = request.ticket;
            self.channel = Some(crate::gpu::device::channels::Taken {
                id,
                rm_handle,
                compute,
                channel,
            });
            self.code.as_ref().ok_or(Error::State)?.model()?.retire();
        }
        if !self.retire_stages(space, !matches!(self.down, Some(Down::Pressure(_) | Down::Evicting)))? {
            return Ok((true, budget));
        }
        // These immutable backings are already charged and pinned in
        // RAM. Parking releases GPU state, never spends the retained RAM
        // again, and sheds it only after actual allocation pressure.
        let ready_begin = crate::platform::envelope::now_ns();
        instance.complete_model_park()?;
        let now = crate::platform::envelope::now_ns();
        let mut timing = self.park_timing.take().unwrap();
        timing.collect();
        timing.finish(self.instance, true, false, now, now.saturating_sub(ready_begin));
        self.operation = None;
        self.log(b"ROLE_IMAGE parked instance=");
        // VRAM pressure ends at the GPU retirement fence. Only a RAM ask
        // evicts the retained Body; a later wake reuses its parsed staging.
        self.down = match self.down {
            Some(Down::Pressure(crate::memory::Tier::Ram)) => Some(Down::Evicting),
            Some(Down::Pressure(_)) => None,
            other => other,
        };
        Ok((true, true))
    }
    /// Map the model's RAM tier pool for the GPU in place, one MMU step a
    /// pass, and give the model each chunk's address once every map
    /// fenced. A refusal leaves the share over PCIe off; the CPU workers
    /// still compute every miss.
    unsafe fn map_pool(&mut self, space: &mut crate::gpu::device::space::Space<'_>, boundary: bool) {
        let Some(body) = self.body.as_mut().filter(|body| !body.is_native()) else {
            return;
        };
        let count = body.ram_tier_chunks();
        let model = body.model();
        let memory = &mut body.banks;
        if memory.pool_settled {
            return;
        }
        if memory.pool.is_none() {
            let Some(tier) = model.ram_tier().filter(|_| count != 0) else {
                memory.pool_settled = true;
                return;
            };
            // These chunks stay owned until the pool's mappings retire.
            match Residency::new(count, |index| {
                let (object, bytes) = tier.chunk(index).ok_or(Error::State)?;
                Ok(crate::image::activation::residency::Part { object, offset: 0, bytes, va: 0 })
            }) {
                Ok(pool) => memory.pool = Some(pool),
                Err(error) => {
                    memory.pool_settled = true;
                    crate::log::note(b"ROLE_GRAPH_RAM_TIER_MAP refused=", &[(b"", error as u64)]);
                    return;
                }
            }
        }
        let pool = memory.pool.as_mut().unwrap();
        match pool.poll(space) {
            // The mapped aliases replace the owner's retained operand list;
            // publish only after the current Step's readers have drained.
            Ok(true) if boundary => {
                let mappings = pool.mappings().unwrap();
                if let Some(tier) = model.ram_tier() {
                    for (index, mapping) in mappings.iter().enumerate() {
                        tier.set_gpu(index, mapping.virtual_address());
                    }
                }
                model.set_ram_tier_mappings(mappings);
                memory.pool_published = true;
                memory.pool_settled = true;
            }
            Ok(_) => {}
            Err(error) => {
                memory.pool_settled = true;
                crate::log::note(b"ROLE_GRAPH_RAM_TIER_MAP failed=", &[(b"", error as u64)]);
            }
        }
    }
    /// Give a live pool's chunks back while its Instance keeps running: the
    /// tier stops naming them at the Instance's Step boundary (`boundary`,
    /// with no Step in flight), so no later Step reads them; each
    /// chunk's GPU mapping is retired and fenced; only then is its RAM freed
    /// (`memory::tier::shrink_step`). Memory the GPU may still read is never
    /// freed.
    unsafe fn shrink_pool(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        boundary: bool,
        serial: u64,
    ) -> Result<bool> {
        use crate::memory::tier::{shrink_step, Shrink};
        let Some((keep, detached)) = self.shrinking else {
            return Ok(false);
        };
        let Some(body) = self.body.as_mut().filter(|body| !body.is_native()) else {
            self.shrinking = None;
            return Ok(false);
        };
        let chunks = body.ram_tier_chunks();
        let model = body.model();
        let memory = &mut body.banks;
        let mapped = memory.pool.as_ref().map_or(0, Residency::progress);
        match shrink_step(keep, detached, mapped, chunks) {
            Shrink::Detach => {
                if !boundary {
                    return Ok(false);
                }
                if !model.ram_tier().is_some_and(|tier| unsafe { tier.detach(keep) }) {
                    self.shrinking = None;
                    return Ok(false);
                }
                // Steps compiled from here on see only the kept mappings.
                if memory.pool_published {
                    if let Some(Ok(mappings)) = memory.pool.as_ref().map(Residency::mappings) {
                        unsafe {
                            model.set_ram_tier_mappings(&mappings[..keep.min(mappings.len())])
                        };
                    }
                }
                self.shrinking = Some((keep, true));
            }
            Shrink::Unmap(_) => {
                // Retirement serials build on the engine's own, as unload's do.
                self.next = self.next.max(serial).max(1);
                let pool = memory.pool.as_mut().ok_or(Error::State)?;
                return pool.retire_to(keep, space);
            }
            Shrink::Free(index) => unsafe { model.ram_tier().ok_or(Error::State)?.give_back(index) }?,
            Shrink::Done => {
                self.shrinking = None;
            }
        }
        Ok(true)
    }
    /// Shed only an already-drained parked body's immutable staging. A new
    /// activation may queue meanwhile; it waits for this same retirement and
    /// then uses the returned original reader, never a partly freed body.
    unsafe fn evict_ram(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
    ) -> Result<bool> {
        // What the wake will need back, measured before the first stage
        // sheds anything; an eviction spans passes.
        if self.wake_ram == 0 {
            if self.suspended.is_some() {
                self.next = self.next.max(self.body.as_ref().map_or(Ok(0), Body::next_step_id)?);
            }
            self.wake_ram = self.body.as_ref().map_or(Ok::<u64, Error>(0), |body| {
                if body.is_native() {
                    Ok(body.staging_room_asks()?.map(|(_, ask)| ask.bytes).sum())
                } else { Ok(body.retained_ram()) }
            })?
                .saturating_add(self.resources.as_ref().map_or(0, Resources::retained_state_bytes));
        }
        // A refused Code constructor or a suspended admission left the joined
        // Body Step open. Drain it before retiring any tensor or RAM.
        if let Some(code) = self.code.as_mut().filter(|code| code.unposted_capacity() || self.suspended.is_some()) {
            if self.channel.is_none() {
                let body = self.body.as_mut().ok_or(Error::State)?;
                let Some(channel) = code.drain_body(body, &mut self.next)? else {
                    return Ok(true);
                };
                self.channel = Some(channel);
            }
        }
        // The same Down as a pressure park (`retire_stages`), then the body.
        if self.suspended.is_some() {
            if let Some(model) = self.code.as_ref().and_then(|code| code.model().ok()) { model.retire(); }
        }
        if !self.retire_stages(space, false)? {
            return Ok(true);
        }
        if let Some(body) = self.body.as_mut() {
            if !body.retire()? {
                return Ok(true);
            }
            let body = self.body.take().unwrap();
            self.image.return_parts(body.disk, self.next);
        }
        if self.image.graph().is_some() {
            self.image.retire_graph_context()?;
        }
        if let Some(pause) = self.suspended.as_mut() {
            pause.restart_body();
        }
        crate::engine::owner::registry::get(self.instance)?.prefix_ram_grant = 0;
        self.down = None;
        self.log(b"ROLE_IMAGE ram_evicted instance=");
        Ok(true)
    }
    /// Retire the four stage owners over the Image, newest first, each
    /// reporting `true` only after every selected retirement fenced. A park
    /// of either Image kind keeps the uploaded modules and moves the state to
    /// RAM; unload and pressure/body eviction retire code and state as well.
    /// Private model views always end before tensors are unmapped.
    unsafe fn retire_stages(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        keep_code: bool,
    ) -> Result<bool> {
        if let Some(owner) = self.acceptance.as_mut() {
            if !owner.retire(space, self.resources.as_mut().unwrap())? {
                return Ok(false);
            }
            self.acceptance = None;
        }
        if keep_code && !self.growing {
            if !self.resources.as_mut().ok_or(Error::State)?.park_state(
                space,
                &mut self.channel,
                &mut self.next,
            )? {
                return Ok(false);
            }
        } else if let Some(owner) = self.resources.as_mut() {
            if !owner.retire(space)? {
                return Ok(false);
            }
            let kept = owner.take_kept_kv();
            if let Some(&first) = kept.iter().flatten().next() {
                let mut ids = [first; crate::memory::state::kv::KV_EXTENTS];
                let mut count = 0;
                for &id in kept.iter().flatten() {
                    ids[count] = id;
                    count += 1;
                }
                let held = &ids[..count];
                let extending = self.growth.as_mut().filter(|growth| growth.extends());
                if !extending.is_some_and(|growth| growth.adopt(held).is_ok()) {
                    for &id in held {
                        crate::platform::objects::with_memory(|m| m.free(id)).map_err(|_| Error::Engine)?;
                    }
                    if self.growth.as_ref().is_some_and(ReservedState::extends) {
                        return Err(Error::Invalid);
                    }
                }
            }
            self.resources = None;
        }
        if keep_code {
            self.code.as_mut().ok_or(Error::State)?.park()?;
        } else if let Some(owner) = self.code.as_mut() {
            if !owner.retire(space)? {
                return Ok(false);
            }
            self.code = None;
        }
        // A growth that keeps the weights mapped (`growth_keeps_weights`):
        // its wake rejoins them (`Upload::rejoin`).
        let keep_weights = keep_code && self.growth_keeps_weights();
        if let Some(owner) = self.upload.as_mut().filter(|_| !keep_weights) {
            if !owner.retire(space)? {
                return Ok(false);
            }
            self.upload = None;
        }
        if matches!(self.down, Some(Down::Pressure(_) | Down::Evicting)) {
            if let Some(body) = self.body.as_mut() {
                // The drained model drops its aliases before their original maps retire.
                if !body.is_native() && body.banks.pool_published {
                    if let Some(pool) = body.banks.pool.as_ref() {
                        body.model().set_ram_tier_mappings(&[]);
                        if let Some(tier) = body.model().ram_tier() {
                            for index in 0..pool.count() { tier.set_gpu(index, 0); }
                        }
                    }
                    body.banks.pool_published = false;
                }
                if !body.banks.retire(space)? { return Ok(false); }
                self.shrinking = None;
            }
        }
        Ok(true)
    }
    fn log(&self, label: &[u8]) {
        // Safety: the serialized owner, as every log line of this table.
        let (vram_free, ram_free) = unsafe { crate::platform::objects::free_bytes() };
        crate::log::note(
            label,
            &[
                (b"", self.instance),
                (b" next_step=", self.next),
                (b" state_tokens=", u64::from(self.state_tokens)),
                (b" pressure=", u64::from(matches!(self.down, Some(Down::Pressure(_) | Down::Evicting)))),
                (b" reserved_state_bytes=", self.growth.as_ref().map_or(0, |growth| growth.bytes())),
                (b" vram_free=", vram_free),
                (b" ram_free=", ram_free),
            ],
        );
    }
}
/// One exact charged table keeps the original completed stage owners alive.
/// No second object registry, allocation policy, model cache or device loop.
#[must_use = "Keep completed activations until all original users drain or actual reset"]
pub struct Retained {
    pub(crate) slots: Vec<Resident>,
    claims: Vec<[crate::engine::policy::budget::Claim; 2]>,
    ram_shares: Vec<(u64, u64)>,
    faults: alloc::collections::VecDeque<(crate::gpu::fault::Fault, crate::gpu::fault::Binding)>,
}
impl Retained {
    pub(super) fn handoff_idle(&self) -> bool {
        self.faults.is_empty() && self.slots.iter().all(|r| {
            r.down.is_none() && r.operation.is_none() && !r.growing
                && r.shrinking.is_none() && r.suspended.is_none()
        })
    }
    /// # Safety
    /// The serialized owner; every handle points into its own pinned frame.
    pub unsafe fn new(catalogue: &BootCatalogue<'_>) -> Result<Self> {
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(catalogue.model_count() as usize)
            .map_err(|_| Error::Capacity)?;
        Ok(Self {
            slots,
            claims: Vec::new(), ram_shares: Vec::new(), faults: Default::default(),
        })
    }
    /// Admit table growth before transferring any original stage owner.
    pub fn push(&mut self, completed: Resident) -> core::result::Result<(), (Error, Resident)> {
        if let Err(error) = self.slots.try_reserve(1).map_err(|_| Error::Capacity)
        {
            return Err((error, completed));
        }
        // A woken Image is resident again: its RAM is its own, not held back.
        unsafe { crate::platform::objects::with_memory(|m| { let _ = m.hold(completed.instance, 0); }); }
        // Its Instance learns the most KV its model lays out, which bounds
        // every request it admits (`Instance::state_ceiling`).
        if completed.body.as_ref().is_some_and(|body| body.is_native()) {
            if let Some(resources) = completed.resources.as_ref() {
                // SAFETY: the serialized owner, as every registry read here.
                if let Ok(instance) =
                    unsafe { crate::engine::owner::registry::get(completed.instance) }
                {
                    instance.note_state_ceiling(u64::from(resources.state_ceiling()));
                }
            }
        }
        self.slots.push(completed);
        unsafe { self.write_shares(); }
        Ok(())
    }
    /// Whether a neighbour's pressure park or its RAM eviction is still
    /// under way. Its VRAM and RAM come back only once it finishes, so a
    /// placement decided before then sees a part of what it frees.
    pub fn settling(&self, exclude: u64) -> bool {
        self.slots.iter().any(|owner| {
            owner.instance != exclude && owner.down.is_some_and(|down| down != Down::Retiring)
        })
    }
    /// The same owner pass services park and retirement for retained Images.
    /// # Safety
    /// Original single owner, registry and GPU Space are serialized here.
    pub(crate) unsafe fn poll(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        block: &mut Option<alloc::boxed::Box<crate::gpu::device::kv_move::BlockMove>>,
    ) -> bool {
        let mut moved = false;
        let mut changed = false;
        let placement = |owner: &Resident| (
            owner.down, owner.operation, owner.shrinking, owner.growing,
            owner.resources.as_ref().map(Resources::parked_state),
            owner.body.as_ref().map(|body| (body.banks.pool.is_some(), body.banks.pool_settled)),
            owner.upload.is_some(), owner.code.is_some(),
        );
        for i in 0..self.slots.len() {
            if self.slots[i].suspended.is_some() && self.slots[i].down != Some(Down::Evicting) { continue; }
            let exclude = (*self.slots.as_ptr().add(i)).instance;
            // What this owner's stages allocate is its Instance's (the ledger).
            let previous = unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(exclude)) };
            let (waiting_save, growth_wait) = {
                let owner = &mut *self.slots.as_mut_ptr().add(i);
                let before = placement(owner);
                if let Some(timing) = &mut owner.park_timing { timing.resume(); }
                match owner.poll(space, block) {
                    Ok((progress, budget)) => {
                        moved |= progress;
                        changed |= budget;
                    },
                    Err(error) => {
                        if let Ok(instance) = crate::engine::owner::registry::get(owner.instance) {
                            instance.reset(b"ROLE_INSTANCE_FAILED step=owner image_layout=", error);
                        }
                        owner.down = Some(Down::Draining);
                    }
                }
                if let Some(timing) = &mut owner.park_timing { timing.collect(); }
                changed |= before != placement(owner);
                // A Ready Instance's growth that found no backing waits for RAM.
                let growth_wait = owner.growth_wait.is_some()
                    && !owner.growing
                    && owner.operation.is_none()
                    && matches!(owner.down, None | Some(Down::Draining));
                (
                    !matches!(owner.down, Some(Down::Pressure(_) | Down::Evicting))
                        && !owner.growing && owner.acceptance.is_none()
                        && owner.operation.is_some_and(|request| !request.resident)
                        && owner.body.is_some()
                        && owner.resources.as_ref().is_some_and(Resources::park_needs_ram),
                    owner.growth_wait.filter(|_| growth_wait),
                )
            };
            unsafe { crate::platform::objects::with_memory(|memory| memory.act_for(previous)) };
            // Saving retained state has the same real RAM admission as a
            // Body. Keep this Image's original state/channel while an OTHER
            // Image yields RAM; a still-activating neighbour may become that
            // victim on a later pass. Prefix/device work keeps progressing.
            if waiting_save {
                moved |= self.request_room(crate::memory::Tier::Ram, exclude);
            }
            // A growth that found no backing asks the same way.
            if let Some((tokens, bytes)) = growth_wait {
                if self.request_room(crate::memory::Tier::Ram, exclude) {
                    moved = true;
                } else if crate::engine::owner::registry::get(exclude)
                    .is_ok_and(|instance| instance.refuse_state_demand(u64::from(tokens)))
                {
                    self.slots[i].growth_wait = None;
                    let free = |tier| crate::platform::objects::with_memory(|m| m.stats(tier).free_bytes);
                    crate::log::note(b"ROLE_STATE_GROWTH refused instance=", &[
                        (b"", exclude), (b" tokens=", u64::from(tokens)), (b" bytes=", bytes),
                        (b" vram_free=", free(crate::memory::Tier::Vram)),
                        (b" ram_free=", free(crate::memory::Tier::Ram)),
                    ]);
                }
            }
        }
        if changed { self.write_shares(); }
        // Caches size from physical room, but duplicate upload sources are
        // available on demand. Ask only when reclaim would enable more slots;
        // a solo Image keeps its RAM mirror for the ordinary warm wake.
        for i in 0..self.slots.len() {
            let owner = &self.slots[i];
            if owner.down.is_some() || owner.operation.is_some() || owner.growing
                || !crate::engine::owner::registry::get(owner.instance).is_ok_and(|instance|
                    instance.state() == crate::InstanceState::Ready && !instance.step_in_flight()) { continue; }
            let reclaimable = self.slots.iter().filter(|peer| peer.instance != owner.instance)
                .map(Resident::staging_bytes).sum();
            if owner.resources.as_ref().is_some_and(|r| r.expert_needs_reclaim(reclaimable).unwrap_or(false)) {
                let id = owner.instance;
                moved |= self.shed_staging(id);
            }
        }
        moved |= self.reclaim_suspended();
        moved
    }
    /// Recompute live RAM/VRAM shares with `budget::divide` (design.md 6).
    /// RAM floors exclude saved prefixes and duplicate upload staging. The rest,
    /// less holds, follows measured value per byte and bounds every RAM cache.
    /// VRAM floors cover fixed Objects and one full Request's KV.
    /// All viable registered Instances participate, including activating and
    /// suspended members; explicit VRAM shares stay as set. Log RAM changes
    /// past one eighth. Reuse the returned ledger table and paired claims.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    pub(crate) unsafe fn write_shares(&mut self) {
        use crate::engine::{owner::registry, policy::budget};
        use crate::platform::objects;
        let now = crate::platform::envelope::role_now_ns();
        self.claims.clear();
        self.ram_shares.clear();
        let mut owned = 0u64;
        for (info, metadata, instance) in registry::entries() {
            let Some(instance) = instance.filter(|i| i.state() != crate::InstanceState::Retired) else { continue };
            let measured = instance.budget_measured(now);
            let held = objects::with_memory(|m| m.owned(info.id, crate::memory::Tier::Ram).1);
            self.ram_shares.push((info.id, 0));
            let bounds = instance.image().bounds();
            let owner = self.slots.iter().find(|o| o.instance == info.id);
            let (resident, kv_vram, state) = owner.and_then(|o| o.resources.as_ref()).map_or((0, 0, None), |r|
                    (r.fixed_vram_bytes(), r.kv_vram_bytes(), Some((&r.kv_layout.state, bounds.max_sequence))));
            self.claims.push([budget::Claim {
                floor: held.saturating_sub(instance.engine.prefix.ram_bytes())
                    .saturating_sub(owner.map_or(0, Resident::staging_bytes)),
                value: budget::value(measured.in_ram(held)),
                fixed: metadata.ram_share_set.then_some(metadata.ram_share),
            }, native_vram_claim(
                bounds.weights_device,
                resident,
                kv_vram,
                state,
                measured,
                metadata.vram_share_set.then_some(metadata.vram_share),
            )]);
            owned = owned.saturating_add(held);
        }
        // An Instance never measured (its first activation) would get only its
        // floor of RAM and start with no expert cache beside a measured peer
        // (RQ1-large count-2: the colocated Flash seeded 0 experts into RAM).
        // It weighs as the most valuable peer until its own wake measures it.
        if let Some(top) = self.claims.iter().filter_map(|c| c[0].value).max() {
            for claim in self.claims.iter_mut().filter(|c| c[0].value.is_none()) { claim[0].value = Some(top); }
        }
        let divisible = objects::with_memory(|m| {
            m.stats(crate::memory::Tier::Ram).free_bytes.saturating_add(owned).saturating_sub(m.held())
        });
        budget::divide_tier(crate::memory::Tier::Ram, divisible, self.claims.iter().map(|c| &c[0]), self.ram_shares.iter_mut().map(|r| &mut r.1));
        for ((_, metadata, _), &(_, bytes)) in registry::entries()
            .filter(|(_, _, i)| i.as_ref().is_some_and(|i| i.state() != crate::InstanceState::Retired)).zip(&self.ram_shares) {
            metadata.ram_share = bytes;
        }
        self.ram_shares = objects::with_memory(|m| {
            for (&(id, share), claim) in self.ram_shares.iter().zip(&self.claims) {
                let old = m.ram_share(id);
                if old.is_some_and(|old| old.abs_diff(share) <= old / 8) { continue; }
                crate::log::note(b"ROLE_RAM_SHARE instance=", &[
                    (b"", id), (b" share=", share), (b" floor=", claim[0].floor),
                    (b" divisible=", divisible),
                ]);
            }
            m.replace_ram_shares(core::mem::take(&mut self.ram_shares))
        });
        let device = objects::with_memory(|m| m.stats(crate::memory::Tier::Vram).total_bytes);
        self.ram_shares.resize(self.claims.len(), (0, 0));
        budget::divide_tier(crate::memory::Tier::Vram, device, self.claims.iter().map(|c| &c[1]), self.ram_shares.iter_mut().map(|r| &mut r.1));
        for ((info, metadata, _), &(_, bytes)) in registry::entries()
            .filter(|(_, _, i)| i.as_ref().is_some_and(|i| i.state() != crate::InstanceState::Retired)).zip(&self.ram_shares) {
            metadata.write_policy_vram_share(if self.slots.iter().any(|o| o.instance == info.id && o.resources.is_some()) { bytes } else { 0 });
        }
    }
    /// Keep drained faults until placement succeeds. Reclaim peers through
    /// the ordinary owner path while their park/unmap fences advance. Retry
    /// one ring-sized batch in FIFO order so pressure cannot monopolize a pass.
    /// # Safety
    /// Same serialized owner, Space and retained-stage table as poll.
    pub(crate) unsafe fn serve_faults(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        faults: &[Option<(crate::gpu::fault::Fault, crate::gpu::fault::Binding)>],
    ) {
        use crate::{gpu::page_tables::demand::Served, memory::{Error as MemoryError, Tier}};
        for &(fault, binding) in faults.iter().flatten() {
            if !self.faults.iter().any(|(f, b)| b.channel == binding.channel && f.address == fault.address) {
                self.faults.push_back((fault, binding));
            }
        }
        let began = crate::platform::envelope::now_ns();
        let (mut placed, mut count) = (0u64, 0u64);
        for _ in 0..self.faults.len().min(crate::tuning::FAULT_BATCH.get()) {
            let (fault, binding) = self.faults.pop_front().unwrap();
            let Some(owner) = self.slots.iter_mut().find(|o| o.suspended.is_none()
                && o.resources.as_ref().is_some_and(|r| r.access_channel(&binding))) else {
                crate::log::note(
                    b"ROLE_GPU_FAULT unmatched channel=",
                    &[(b"", binding.channel), (b" address=", fault.address)],
                );
                continue;
            };
            let instance = owner.instance;
            count += 1;
            let previous = crate::platform::objects::with_memory(|memory| memory.act_for(instance));
            let served = match owner.acceptance.as_mut().map(|a| a.serve_fault(space, fault)) {
                None | Some(Ok(Served::Outside)) => owner.resources.as_mut().unwrap().serve_fault(space, fault),
                Some(served) => served,
            };
            crate::platform::objects::with_memory(|memory| memory.act_for(previous));
            match served {
                Ok(Served::Mapped) => { placed += 1; crate::log::note(
                    b"ROLE_GPU_FAULT placed instance=", &[(b"", instance), (b" address=", fault.address)],
                ); },
                Ok(_) => {},
                Err(code) => {
                    crate::log::note(
                        b"ROLE_GPU_FAULT place_refused code=",
                        &[(b"", code as u64), (b" instance=", instance), (b" address=", fault.address)],
                    );
                    if code == MemoryError::NoSpace {
                        self.request_room(Tier::Ram, instance); self.request_room(Tier::Vram, instance);
                    }
                    if matches!(code, MemoryError::NoSpace | MemoryError::Capacity | MemoryError::Busy) {
                        self.faults.push_back((fault, binding));
                    }
                }
            }
        }
        let replay_began = crate::platform::envelope::now_ns();
        let place_ns = replay_began.saturating_sub(began);
        for owner in self.slots.iter_mut().filter(|o| o.suspended.is_none()) {
            for (label, replay) in [
                (b"ROLE_GPU_FAULT input_replay_refused code=".as_slice(), owner.acceptance.as_mut().map(|a| a.replay_faults(space))),
                (b"ROLE_GPU_FAULT replay_refused code=".as_slice(), owner.resources.as_mut().and_then(|r| r.tail.as_deref_mut()).map(|tail| space.replay_faults(tail))),
            ] {
                if let Some(Err(code)) = replay {
                    crate::log::note(label, &[(b"", code as u64), (b" instance=", owner.instance)]);
                }
            }
        }
        let replay_ns = crate::platform::envelope::now_ns().saturating_sub(replay_began);
        if count > 0 && place_ns + replay_ns >= 5_000_000 {
            crate::log::note(b"ROLE_GPU_FAULT_PASS count=", &[
                (b"", count), (b" placed=", placed), (b" place_ns=", place_ns), (b" replay_ns=", replay_ns),
            ]);
        }
        if placed > 0 { self.write_shares(); }
    }
    /// Attribute through each original Resources owner's retained KV alias.
    /// No policy table is changed while its accepted Step is running.
    pub(crate) unsafe fn observe_access(
        &mut self,
        event: crate::gpu::access::Event,
        binding: &crate::gpu::fault::Binding,
        range: (u64, u64),
    ) {
        for owner in self.slots.iter_mut().filter(|o| o.suspended.is_none()) {
            let Some(resources) = owner.resources.as_mut().filter(|r| r.access_channel(binding)) else { continue };
            let usage = resources.observe_access(event, range);
            if let Ok(instance) = crate::engine::owner::registry::get(owner.instance) {
                if let Ok(Some(usage)) = usage {
                    // Accumulate beside accepted work; observe publishes between Steps.
                    if instance.engine.native.is_some() {
                        let seen = &mut instance.engine.seen;
                        seen.kv_pending = Some(usage);
                        seen.kv_accesses = seen.kv_accesses.saturating_add(u64::from(event.count));
                    }
                }
                instance.stage_state_access(event, range);
            }
        }
    }
    /// One placement-table change at a time on the shared COPY pool. A hold
    /// requested while compute runs drains at its ordinary completion hook.
    pub(crate) unsafe fn block_placement(
        &mut self, only: Option<u64>, kv: bool,
    ) -> Option<(u64, &'static crate::gpu::page_tables::Mapping, crate::memory::Tier)> {
        use crate::engine::{objects::InstanceState, owner::registry};
        for owner in self.slots.iter_mut().filter(|owner| owner.suspended.is_none() && only.is_none_or(|id| owner.instance == id)
            && owner.down.is_none() && owner.shrinking.is_none() && owner.operation.is_none()
            && !owner.growing)
        {
            let Ok(instance) = registry::get(owner.instance) else { continue };
            if instance.state != InstanceState::Ready || instance.engine.training_active() || instance.placement_request().is_some() { continue }
            let Some(resources) = owner.resources.as_ref() else { continue };
            let share = registry::vram_share(owner.instance).unwrap_or(0);
            if let (Some(upload), Some(body)) = (owner.upload.as_mut(), owner.body.as_mut()) {
                if let Some(mapping) = upload.weight_placement(body, share, only.is_some()) {
                    return Some((owner.instance, mapping, crate::memory::Tier::Vram));
                }
            }
            if kv {
                if let Some((mapping, tier)) = resources.block_placement(share, crate::platform::envelope::now_ns(), instance) {
                    return Some((owner.instance, mapping, tier));
                }
            }
        }
        None
    }
    /// The one path by which a need for memory in `tier` asks for it back:
    /// a failed admission, a wake's or a body's RAM, a park's saved state
    /// and a live Instance's KV growth (`poll`) all come here, and
    /// `exclude` is the asking Instance. Which memory may come back, and in
    /// which order, is the policy's table (`policy::budget::reclaim_order`,
    /// lowest value first); the first row that starts a change, or has one
    /// under way, answers. Every change to memory another Instance holds
    /// happens in that Instance's own pass, at its Step boundary
    /// (no Step in flight): a pool shrink detaches there, a park drains
    /// first, and a RAM eviction frees only a parked body. Live Requests,
    /// their state, pending copies and anything a GPU reader maps are
    /// never taken. False: nothing is reclaimable, and the asker is refused
    /// (`poll`).
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    pub unsafe fn request_room(&mut self, tier: crate::memory::Tier, exclude: u64) -> bool {
        use crate::engine::policy::budget::{reclaim_order, Reclaim};
        reclaim_order(tier).iter().any(|source| match source {
            Reclaim::SavedPrefixes => self.shed_prefixes(exclude),
            Reclaim::PoolSurplus => self.shrink_surplus(exclude),
            Reclaim::IdleNeighbour => self.yield_idle(exclude, tier),
        })
    }
    /// `Reclaim::PoolSurplus`: a live neighbour's pool past its share gives
    /// chunks back while its Instance keeps running
    /// (`Resident::shrink_pool`), so the asker need not wait for that
    /// neighbour to idle. True while one gives chunks back; a shrink still
    /// waiting for its Step boundary leaves the later rows open.
    fn shrink_surplus(&mut self, exclude: u64) -> bool {
        let mut waiting = false;
        for owner in self.slots.iter().filter(|owner| owner.instance != exclude) {
            match owner.shrinking {
                Some((_, true)) => return true,
                Some((_, false)) => waiting = true,
                None => {}
            }
        }
        if waiting { return false; }
        self.slots.iter_mut().any(|owner| {
            if owner.suspended.is_some() || owner.instance == exclude
                || matches!(owner.down, Some(Down::Pressure(_) | Down::Evicting | Down::Retiring))
                || owner.growing
                || owner.operation.is_some()
            {
                return false;
            }
            let Some(body) = owner.body.as_ref().filter(|body| !body.is_native()) else {
                return false;
            };
            if !body.banks.pool_settled
                || body
                    .banks
                    .pool
                    .as_ref()
                    .is_some_and(|pool| pool.mappings().is_err())
            {
                return false;
            }
            let Some(resources) = owner.resources.as_ref() else { return false };
            let Some(keep) = body.model().ram_tier().and_then(|tier| tier.surplus(unsafe { resources.expert_room() })) else {
                return false;
            };
            owner.shrinking = Some((keep, false));
            true
        })
    }
    /// Optional cache growth may shed duplicates, without parking a peer.
    fn shed_staging(&mut self, exclude: u64) -> bool {
        if self.slots.iter().any(|owner| owner.instance != exclude && owner.down == Some(Down::Staging)) {
            return true;
        }
        if let Some(owner) = self.slots.iter_mut().find(|owner| owner.instance != exclude
            && owner.suspended.is_none() && owner.down.is_none() && owner.operation.is_none()
            && !owner.growing && owner.body.as_ref().is_some_and(Body::is_native)
            && owner.upload.as_ref().is_some_and(Upload::has_staging)) {
            owner.down = Some(Down::Staging);
            return true;
        }
        false
    }
    /// Reclaim only the requested tier, least valuable and coldest first.
    /// A RAM wake needs a cover before any neighbour is displaced; parked
    /// bodies keep the same value ordering as Ready Instances.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    unsafe fn yield_idle(&mut self, exclude: u64, tier: crate::memory::Tier) -> bool {
        if self.settling(exclude) {
            return true;
        }
        if tier == crate::memory::Tier::Ram && self.shed_staging(exclude) { return true; }
        let now = crate::platform::envelope::role_now_ns();
        let waiter = crate::engine::owner::registry::get(exclude).ok();
        // A startup activation holds no request yet, but its wait is demand
        // too: idle in-share neighbours park for it instead of holding it
        // until the first request arrives.
        let starting = self.slots.iter().any(|o| o.instance == exclude && o.suspended.as_ref().is_some_and(|p| p.initial));
        let demanded = starting || waiter.as_ref().is_some_and(|i| i.holds_requests() || i.pending_state_tokens() != 0);
        let overdue = waiter.is_some_and(|i| i.waiting_deadline().is_some_and(|due| due < now));
        // The floor guards VRAM bytes. When the one ledger is short of Object
        // records, parking (and the RAM eviction after it) is what frees them,
        // so the floor yields: RQ1 count-12's setup left 25 records for an
        // Image whose code asks one per module (30), beside 14.2 GB of free
        // VRAM, and no in-share Instance parked (ROLE_NATIVE_CODE_WAIT tier=1
        // records=0x19, bench-rq1-count-12-modelos-1795870456823848527).
        let records_short =
            crate::platform::objects::with_memory(|m| m.occupancy().1) < crate::tuning::RECORD_RESERVE.get();
        let candidate = |index, owner: &Resident| {
            if (owner.suspended.is_some() && (tier != crate::memory::Tier::Ram || !owner.suspended_ram_donor())) || owner.instance == exclude
                || owner.operation.is_some()
                || owner.growing
                || (owner.down == Some(Down::Retiring))
                || owner.body.is_none()
            {
                return None;
            }
            let Ok(instance) = crate::engine::owner::registry::get(owner.instance) else {
                return None;
            };
            if !instance.engine.prefix.is_idle() {
                return None;
            }
            if owner.suspended.is_some() && (instance.holds_requests() || instance.step_in_flight()) {
                return None;
            }
            // An overdue wake drains RAM donors too: capped weight tails can
            // otherwise keep a cold wake blocked indefinitely. VRAM caps stay set.
            let borrow = (overdue
                || (demanded || tier == crate::memory::Tier::Ram || instance.state() == crate::InstanceState::Drained)
                    && !instance.holds_requests() && instance.pending_state_tokens() == 0)
                && (tier == crate::memory::Tier::Ram || crate::engine::owner::registry::explicit_vram_share(owner.instance).is_ok_and(|share| share.is_none()));
            let held = crate::platform::objects::with_memory(|m| m.owned(owner.instance, tier).1);
            let share = match tier {
                crate::memory::Tier::Ram => crate::platform::objects::with_memory(|m| m.ram_share(owner.instance)).unwrap_or(0),
                _ => crate::engine::owner::registry::vram_share(owner.instance).unwrap_or(0),
            };
            if !crate::engine::policy::budget::may_displace(tier, held, share, records_short, borrow) {
                return None;
            }
            Some((
                instance.engine.seen.heat.at(now),
                crate::engine::policy::budget::value(instance.budget_measured(now)
                    .holding(owner.resources.as_ref().map_or(0, |r| r.kv_vram_bytes()))),
                instance.last_active_ns(), index,
            ))
        };
        if tier == crate::memory::Tier::Ram {
            let need = self.slots.iter().find(|o| o.instance == exclude).map_or(0, |o| o.wake_ram);
            let cover = self.slots.iter().enumerate().filter_map(|(index, owner)| {
                candidate(index, owner)?;
                let id = owner.instance;
                let instance = crate::engine::owner::registry::get(id).ok()?;
                ((owner.suspended.is_some() || matches!(instance.state(), crate::InstanceState::Ready | crate::InstanceState::Drained | crate::InstanceState::Retained))
                    && (overdue || !instance.holds_requests() && instance.pending_state_tokens() == 0))
                    .then(|| crate::platform::objects::with_memory(|m| m.owned(id, tier).1))
            }).fold(crate::platform::objects::with_memory(|m| m.stats(tier).free_bytes), u64::saturating_add);
            // Even returning all eligible bytes cannot fit this wake. Leave
            // neighbours resident until a change in demand makes a cover.
            if need > cover {
                crate::log::note(b"ROLE_WAKE_BLOCKED cover instance=", &[(b"", exclude), (b" need=", need), (b" cover=", cover), (b" overdue=", u64::from(overdue))]);
                return false;
            }
        }
        let need = self.vram_need(exclude);
        let within = need != 0 && need <= crate::engine::owner::registry::vram_share(exclude).unwrap_or(0);
        let worth = |id| {
            crate::engine::owner::registry::get(id)
                .ok()
                .and_then(|i| crate::engine::policy::budget::worth(i.budget_measured(now)))
        };
        // Try every idle donor before asking busy donors to drain their
        // accepted Requests. Advance by the same heat/value/recency/slot key.
        for draining in [false, true] {
            if draining && tier == crate::memory::Tier::Ram && !overdue { break; }
            let mut after = None;
            while let Some(key) = self.slots.iter().enumerate()
                .filter_map(|(index, owner)| candidate(index, owner))
                .filter(|key| after.is_none_or(|previous| *key > previous)).min()
            {
                after = Some(key);
                let owner = &mut self.slots[key.3];
                let Ok(instance) = crate::engine::owner::registry::get(owner.instance) else {
                    continue;
                };
                if draining {
                    if instance.state() == crate::InstanceState::Ready
                        && (overdue || within || crate::engine::policy::budget::drain_pays(worth(exclude), [worth(owner.instance)]))
                        && instance.quiesce().is_ok()
                    {
                        owner.down = Some(Down::Draining);
                        return true;
                    }
                } else if owner.suspended.is_some() {
                    owner.down = Some(Down::Evicting);
                    return true;
                } else if instance.state() == crate::InstanceState::Retained
                    && !instance.step_in_flight() && owner.upload.is_none() && owner.stages_parked()
                {
                    owner.down = Some(if tier == crate::memory::Tier::Ram || records_short {
                        Down::Evicting
                    } else { Down::Pressure(tier) });
                    return true;
                } else if instance.park_idle().unwrap_or(false) {
                    owner.down = Some(Down::Pressure(tier));
                    return true;
                }
            }
        }
        if tier == crate::memory::Tier::Ram {
            crate::log::note(b"ROLE_WAKE_BLOCKED donors instance=", &[(b"", exclude), (b" overdue=", u64::from(overdue))]);
        }
        false
    }
    /// `Reclaim::SavedPrefixes`: give back idle saved
    /// prefixes (`Store::shed`), the Instance whose RAM
    /// is worth least per byte first, the least recently active among
    /// equals (`policy::budget::park_order` over the RAM each holds); true
    /// when any RAM came back, named in one `ROLE_PREFIX_RAM reclaimed`
    /// line. A Store the RAM shares bound cannot take the RAM back while
    /// the asker's hold stands.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    unsafe fn shed_prefixes(&mut self, exclude: u64) -> bool {
        use crate::engine::{owner::registry, policy::budget};
        let now = crate::platform::envelope::role_now_ns();
        let mut after = None;
        while let Some(key) = self.slots.iter().enumerate().filter_map(|(index, owner)| {
            if owner.suspended.is_some() { return None; }
            let instance = registry::get(owner.instance).ok()?;
            if instance.engine.prefix.ram_bytes() == 0 { return None; }
            let held = crate::platform::objects::with_memory(|m| {
                m.owned(owner.instance, crate::memory::Tier::Ram).1
            });
            Some((budget::value(instance.budget_measured(now).in_ram(held)), instance.last_active_ns(), index))
        }).filter(|key| after.is_none_or(|previous| *key > previous)).min() {
            after = Some(key);
            let id = self.slots[key.2].instance;
            let Ok(instance) = registry::get(id) else {
                continue;
            };
            // The serial line is the guest's; a host test has none.
            match instance.shed_prefix(0) {
                Ok(0) => {}
                Ok(_bytes) => {
                    crate::log::note(b"ROLE_PREFIX_RAM reclaimed instance=", &[(b"", id as u64), (b" bytes=", _bytes as u64), (b" for=", exclude as u64)]);
                    self.write_shares();
                    return true;
                }
                Err(_error) => {
                    crate::log::note(b"ROLE_PREFIX_RAM reclaim_refused instance=", &[(b"", id as u64), (b" code=", _error as u64)]);
                }
            }
        }
        false
    }
    pub(crate) fn parked(&self) -> impl Iterator<Item = &Resident> {
        self.slots.iter().filter(|owner| owner.wakeable())
    }
    /// Wake and reclaim share one VRAM ordering over their eligible waiters.
    pub(super) unsafe fn wake_next_within(
        &self,
        waiting: impl IntoIterator<Item = crate::engine::policy::budget::Waiting>,
    ) -> Option<crate::engine::policy::budget::Waiting> {
        crate::engine::policy::budget::wake_next_within(crate::platform::envelope::role_now_ns(), waiting, |id| {
            let need = self.vram_need(id);
            need != 0 && need > crate::engine::owner::registry::vram_share(id).unwrap_or(0)
        })
    }
    /// A yielded pipeline still requests the original reclaim paths. A
    /// neighbour that becomes idle can park even while no activation fits.
    pub(crate) unsafe fn reclaim_suspended(&mut self) -> bool {
        // Select the head before testing room. A fitting earlier wake must
        // not quiesce live neighbours on behalf of a later blocked Image.
        let waiting = self.slots.iter().filter(|o| o.down.is_none() && (o.suspended.is_some()
            || o.wakeable() && super::request(o).is_some_and(|r| r.resident)))
            .filter_map(|o| super::waiting(o.instance));
        // In-share wakes first (`budget::wake_next_within`): a wake over
        // its published share must not hold the floor's wakes behind it.
        let Some(head) = self.wake_next_within(waiting) else {
            return false;
        };
        let Some(pause) = self.slots.iter().find(|o| o.instance == head.instance)
            .and_then(|o| o.suspended.as_ref()) else {
            return false;
        };
        let peers = (pause.stage == super::owner::Stage::UploadStarted).then_some(head.instance);
        let Ok(ResourcePlan::NeedsRoom(tier)) = pause.room.admission(peers) else {
            return false;
        };
        self.request_room(tier, head.instance)
    }
    /// The VRAM `instance` holds when Ready: its fixed device bytes and its
    /// KV; 0 when its resources are not known.
    fn vram_need(&self, instance: u64) -> u64 {
        self.slots
            .iter()
            .find(|owner| owner.instance == instance)
            .and_then(|owner| owner.resources.as_ref())
            .map_or(0, |r| {
                r.fixed_vram_bytes().saturating_add(r.kv_vram_bytes())
            })
    }
    /// Move the owner selected by `parked` and its resident request into the
    /// vacant common pipeline, without repeating its room admission.
    pub(crate) fn take_wake(
        &mut self,
        instance: u64,
        request: crate::step::PlacementRequest,
    ) -> Result<Resident> {
        let index = self
            .slots
            .iter()
            .position(|owner| owner.instance == instance)
            .ok_or(Error::Invalid)?;
        if let Some(pause) = self.slots[index].suspended.as_ref() {
            unsafe { crate::engine::owner::registry::get(instance)? }.state = if pause.initial {
                crate::InstanceState::Activating
            } else {
                crate::InstanceState::Restoring
            };
            let owner = self.slots.remove(index);
            unsafe {
                crate::platform::objects::with_memory(|m| { let _ = m.hold(instance, owner.wake_ram); });
                self.write_shares();
            }
            return Ok(owner);
        }
        // Body takes the Image's returned reader and its next_step. A RAM
        // refusal can leave this cursor behind a later resident ticket even
        // though the common Owner cursor advances. Rebase only unposted work
        // before taking any channel or removing this retained owner.
        let owner = &mut self.slots[index];
        let next = unsafe { &mut (*owner.image.state).next };
        *next = (*next).max(owner.next).max(request.ticket);
        owner.next = *next;
        // An unload left the channel on the engine (`Gpu::released`), its
        // metadata with this owner. A deferred first activation has none.
        if owner.channel.is_none() && !owner.unbound {
            let (id, rm_handle, compute) = owner.released_meta.unwrap();
            // Serialized with the registry owner, as every read of it here.
            let channel = unsafe { crate::engine::owner::registry::get(instance) }?
                .engine
                .released
                .take()
                .ok_or(Error::State)?;
            owner.channel = Some(crate::gpu::device::channels::Taken {
                id,
                rm_handle,
                compute,
                channel,
            });
            owner.released_meta = None;
        }
        let mut owner = self.slots.remove(index);
        // The wake still needs its RAM back; keep it held until it returns.
        unsafe { crate::platform::objects::with_memory(|m| { let _ = m.hold(instance, owner.wake_ram); }); }
        owner.request = request;
        unsafe { self.write_shares(); }
        Ok(owner)
    }
    /// A new graph's capture addresses must not alias a Ready neighbour.
    /// Retire its actual conflicting mappings and body through the same
    /// pressure path before preparing this one's residency.
    pub(crate) unsafe fn request_graph_aliases(
        &mut self,
        exclude: u64,
        directory: &crate::image::Directory<'_>,
    ) -> bool {
        if self.slots.iter().any(|owner| owner.suspended.is_none()
            && owner.instance != exclude && owner.image.graph().is_some()
            && matches!(owner.down, Some(Down::Pressure(_) | Down::Evicting)))
        {
            return true;
        }
        for owner in self.slots.iter_mut().filter(|o| o.suspended.is_none()) {
            if owner.instance == exclude
                || owner.operation.is_some()
                || owner.growing
                || (owner.down == Some(Down::Retiring))
            {
                continue;
            }
            let conflict = owner.body.as_ref()
                .and_then(|body| body.banks.residency.as_ref()?.as_ref().ok())
                .is_some_and(|r| r.conflicts(directory));
            if !conflict {
                continue;
            }
            let Ok(instance) = crate::engine::owner::registry::get(owner.instance) else {
                continue;
            };
            if !instance.engine.prefix.is_idle() {
                continue;
            }
            if instance.park_idle().unwrap_or(false) {
                owner.down = Some(Down::Pressure(crate::memory::Tier::Ram));
            }
            // A live neighbour must drain before its captured VAs can move;
            // continue serving it instead of failing a new reservation.
            return true;
        }
        false
    }
}
