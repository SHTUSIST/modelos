// SPDX-License-Identifier: MIT
//! A placed tensor or KV block's COPY Step, followed by replacement of its
//! original VA. The activation owner ticks this beside the original queues.
use crate::{
    gpu::{copy, device::{mover::Mover, space::{Reservation, Space}},
        execution::GpuDevice, page_tables::{Mapping, PendingUpdate}, program::CopyOperands},
    memory::{CoherentRam, MemoryRegion, Move, Tier},
    platform::objects,
    step::{Device, Node, Op, Status, Step},
    Error, Result,
};
use alloc::{boxed::Box, vec::Vec};

#[derive(Clone, Copy)]
enum Phase { Setup, Alias, Copy, Remap, Unalias }

/// Stationary through the COPY/MMU fences, including the owner's reset drain.
pub(crate) struct BlockMove {
    pub(crate) instance: u64,
    source: &'static Mapping,
    plan: Option<Move>,
    lease: Option<copy::Lease<'static>>,
    device: Option<GpuDevice<'static, 'static>>,
    alias: Option<Reservation>,
    update: Option<PendingUpdate<u64>>,
    step: Option<Step<'static>>,
    operands: Vec<CopyOperands>,
    phase: Phase,
}
impl BlockMove {
    /// # Safety
    /// The source is a whole placed block with one mapping pin, held by its
    /// activation. Instance submission/admission are held and all old users
    /// drained. Keep that hold through completion, including on error.
    pub(crate) unsafe fn begin(
        instance: u64, source: &'static Mapping, tier: Tier, pool: &'static copy::Pool<'static>,
    ) -> Result<Option<Box<Self>>> {
        let lease = pool.take(false);
        if lease.is_none() && pool.independent() { return Ok(None) }
        let plan = match objects::with_memory(|m| m.begin_mapped_move(source.owner(), tier)) {
            Ok(plan) => plan,
            Err(error) => {
                // No destination or device operation was admitted.
                if let Some(lease) = lease { let _ = lease.release(); }
                return if matches!(error, crate::memory::Error::NoSpace | crate::memory::Error::Busy) {
                    Ok(None)
                } else { Err(Error::Capacity) };
            }
        };
        Ok(Some(Box::new(Self {
            instance, source, plan: Some(plan), lease, device: None,
            alias: None, update: None,
            step: None, operands: Vec::new(),
            phase: Phase::Setup,
        })))
    }
    /// Completion releases the hold only after COPY and all MMU updates fence.
    /// The existing owner retains its idle command staging and supplies reset
    /// after an error; no new work is posted during reset.
    pub(crate) unsafe fn poll(
        &mut self, space: &mut Space<'_>, native: &mut GpuDevice<'static, 'static>,
        (command, mapping): (&MemoryRegion<CoherentRam>, &'static Mapping), reset: bool,
    ) -> Result<bool> {
        let result = (|| {
            if let Some(update) = self.update.as_mut() {
                if !space.poll_update(update).map_err(|_| Error::Engine)? { return Ok(false) }
                self.update = None;
            }
            match self.phase {
                Phase::Setup => {
                    let plan = self.plan.as_ref().unwrap();
                    self.alias = Some(space.reserve(plan.object().bytes, 2 << 20).map_err(|_| Error::Capacity)?);
                    self.update = Some(space.update_move(plan, self.source, self.alias.as_ref(), 0)
                        .map_err(|_| Error::Engine)?);
                    self.phase = Phase::Alias;
                }
                Phase::Alias => {
                    if let Some(lease) = self.lease.as_mut() {
                        let taken = lease.take().ok_or(Error::State)?;
                        self.device = Some(GpuDevice::new(taken.channel));
                    }
                    self.operands.extend(CopyOperands::chunks(self.source.virtual_address(),
                        self.alias.as_ref().unwrap().range().address, self.source.bytes(), crate::gpu::dma::COPY_CHUNK_BYTES));
                    self.plan = Some(self.plan.take().unwrap().listed(self.operands.as_ptr() as u64, self.operands.len() as u32));
                    let plan: &'static Move = &*(self.plan.as_ref().unwrap() as *const Move);
                    self.step = Some(Step::new(1, &[Node { device: 0, op: Op::Move { plan }, after: 0 }], &[]));
                    self.phase = Phase::Copy;
                }
                Phase::Copy => {
                    if let Some(step) = self.step.as_mut() {
                        let mut device = Mover::over_command(command, self.device.as_mut().unwrap_or(native), mapping);
                        if let Some(done) = device.poll()? { step.complete(done)? }
                        if reset {
                            step.cancel();
                            // Post errors precede visibility; accepted work must
                            // give poll its original native ticket before release.
                            if device.in_flight() { return Ok(false) }
                        } else {
                            if let Some(error) = step.failure() { return Err(error) }
                            if step.status() != Status::Complete {
                                step.post_ready(&mut [&mut device])?;
                                return Ok(false);
                            }
                        }
                        self.step = None;
                    }
                    let plan = self.plan.as_ref().unwrap();
                    let original = Move::reserved(plan.object(), plan.object().location);
                    self.update = Some(space.update_move(if reset { &original } else { plan }, self.source,
                        self.alias.as_ref(), 1).map_err(|_| Error::Engine)?);
                    self.phase = Phase::Remap;
                }
                Phase::Remap => {
                    if self.alias.is_some() {
                        self.update = Some(space.update_move(self.plan.as_ref().unwrap(), self.source,
                            self.alias.as_ref(), 2).map_err(|_| Error::Engine)?);
                    }
                    self.phase = Phase::Unalias;
                }
                Phase::Unalias => {
                    if let Some(alias) = self.alias.take() {
                        if let Err((_, alias)) = space.release(alias) { self.alias = Some(alias); return Err(Error::Engine) }
                    }
                    if let Some(plan) = self.plan.take() {
                        let (object, tier) = (plan.object(), plan.destination().tier);
                        if let Err((_, plan)) = objects::with_memory(|m| if reset { m.abort_move(plan) } else { m.commit_move(plan) }) {
                            self.plan = Some(plan); return Err(Error::Engine);
                        }
                        if !reset {
                            let heat = objects::with_memory(|m| m.block_heat(object.id, crate::platform::envelope::now_ns()));
                            crate::log::note(if object.kind == crate::memory::Kind::Tensor { b"ROLE_WEIGHT_BLOCK moved instance=" } else { b"ROLE_KV_BLOCK moved instance=" },
                                &[(b"", self.instance),
                                (b" object=", u64::from(object.id.slot)), (b" from=", object.location.tier as u64),
                                (b" to=", tier as u64), (b" bytes=", object.bytes), (b" heat=", heat)]);
                        }
                    }
                    if let Some(device) = self.device.take() {
                        match device.into_channel() {
                            Ok(channel) => self.lease.as_mut().unwrap().restore(channel),
                            Err(device) => { self.device = Some(device); return Err(Error::State) }
                        }
                    }
                    if let Some(lease) = self.lease.take() {
                        if let Err(lease) = lease.release() { self.lease = Some(lease); return Err(Error::State) }
                    }
                    return Ok(true);
                }
            }
            Ok(false)
        })();
        if result.is_err() && !reset && self.plan.is_some() { self.phase = Phase::Copy; }
        result
    }
}
